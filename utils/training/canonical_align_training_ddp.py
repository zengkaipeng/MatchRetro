import torch
from tqdm import tqdm

from model.canonical_align import (
    TOKEN_TYPE_ATOM,
    TOKEN_TYPE_LG,
    TOKEN_TYPE_SYMBOL,
)
from .common import (
    MetricCollector,
    MetricManager,
    calc_trans_loss,
    correct_trans_output,
    ensure_no_unk_token_batch,
    eval_seq_acc,
    eval_token_acc,
    warmup_lr_scheduler,
)
from ..tensor_utils import generate_cat_mask


def _build_stage1_inputs(
    tgt_tokens,
    tokenizer,
    pad_token,
    device,
    non_blocking=False,
):
    ensure_no_unk_token_batch(
        tgt_tokens,
        tokenizer,
        unk_token="<UNK>",
        context="canonical-align stage-I inputs",
    )
    pad_idx = tokenizer.token2idx[pad_token]
    tgt_idx, token_atom_idx = tokenizer.encode2d(
        tgt_tokens,
        pad_token=pad_token,
        return_corr_atom=True,
    )
    tgt_idx = torch.LongTensor(tgt_idx).to(
        device=device,
        non_blocking=non_blocking,
    )
    token_atom_idx = torch.LongTensor(token_atom_idx).to(
        device=device,
        non_blocking=non_blocking,
    )

    token_type = torch.full_like(token_atom_idx, TOKEN_TYPE_SYMBOL)
    token_type[token_atom_idx != 0] = TOKEN_TYPE_ATOM
    tgt_padding_mask = tgt_idx == pad_idx
    tgt_attn_mask = generate_cat_mask(tgt_idx.shape[1] - 1, device=device)
    return tgt_idx, token_type, tgt_padding_mask, tgt_attn_mask


def _build_stage2_inputs(
    tgt_tokens,
    lg_labels,
    tokenizer,
    pad_token,
    device,
    non_blocking=False,
):
    tgt_idx, token_type, tgt_padding_mask, tgt_attn_mask = \
        _build_stage1_inputs(
            tgt_tokens,
            tokenizer,
            pad_token,
            device,
            non_blocking=non_blocking,
        )
    _, token_atom_idx = tokenizer.encode2d(
        tgt_tokens,
        pad_token=pad_token,
        return_corr_atom=True,
    )
    token_atom_idx = torch.LongTensor(token_atom_idx).to(
        device=device,
        non_blocking=non_blocking,
    )
    lg_labels = lg_labels.to(device=device, non_blocking=non_blocking)

    atom_token_mask = token_atom_idx != 0
    valid_lg_mask = lg_labels != -100
    if torch.any(atom_token_mask.sum(dim=1) != valid_lg_mask.sum(dim=1)):
        raise ValueError(
            "Canonical reactant atom-token count does not match LG labels"
        )
    flat_labels = lg_labels[valid_lg_mask]
    if torch.any((flat_labels != 0) & (flat_labels != 1)):
        raise ValueError("LG labels must contain only 0, 1, or padding -100")
    token_type[atom_token_mask] = torch.where(
        flat_labels.bool(),
        TOKEN_TYPE_LG,
        TOKEN_TYPE_ATOM,
    )
    return tgt_idx, token_type, tgt_padding_mask, tgt_attn_mask


def _calc_lg_cls_loss(cls_logits, token_type):
    shifted_type = token_type[:, 1:]
    cls_target = torch.full_like(shifted_type, -1)
    valid_mask = shifted_type != TOKEN_TYPE_SYMBOL
    cls_target[valid_mask] = (
        shifted_type[valid_mask] == TOKEN_TYPE_LG
    ).long()
    return calc_trans_loss(
        cls_logits,
        cls_target,
        ignore_index=-1,
        lbsm=0,
    )


def train_canonical_align_stage1_ddp(
    loader,
    model,
    optimizer,
    device,
    tokenizer,
    unk_token="<UNK>",
    pad_token="<PAD>",
    warmup=False,
    verbose=False,
    grad_accum_steps=1,
    ema_wrapper=None,
):
    if grad_accum_steps < 1:
        raise ValueError("grad_accum_steps should be >= 1")
    model = model.train()
    losses = MetricCollector("loss", type_fmt=":.3f")
    token_losses = MetricCollector("token_loss", type_fmt=":.3f")
    manager = MetricManager([losses, token_losses])
    pad_idx = tokenizer.token2idx[pad_token]
    unk_idx = tokenizer.token2idx[unk_token]
    total_steps = len(loader)
    accum_steps = 1 if warmup else grad_accum_steps

    if warmup:
        warmup_sher = warmup_lr_scheduler(
            optimizer,
            len(loader) - 1,
            5e-2,
        )

    optimizer.zero_grad()
    iterator = tqdm(loader, desc="train") if verbose else loader
    for step, (graphs, tgt) in enumerate(iterator, 1):
        graphs = graphs.to(device, non_blocking=True)
        tgt_idx, token_type, padding_mask, attention_mask = \
            _build_stage1_inputs(
                tgt,
                tokenizer,
                pad_token,
                device,
                non_blocking=True,
            )
        assert torch.all(tgt_idx != unk_idx).item(), (
            "Unknown tokens found, require matched tokenizer"
        )

        token_logits, _ = model(
            graph=graphs,
            tgt=tgt_idx,
            token_type=token_type,
            tgt_mask=attention_mask,
            tgt_key_padding_mask=padding_mask,
        )
        token_loss = calc_trans_loss(
            token_logits,
            tgt_idx[:, 1:],
            pad_idx,
            lbsm=0,
        )
        (token_loss / accum_steps).backward()
        if (step % accum_steps == 0) or (step == total_steps):
            optimizer.step()
            if ema_wrapper is not None:
                ema_wrapper.update()
            optimizer.zero_grad()

        losses.update(token_loss.item())
        token_losses.update(token_loss.item())
        if warmup:
            warmup_sher.step()
        if verbose:
            iterator.set_postfix_str(manager.summary_all())
    return manager


def eval_canonical_align_stage1_ddp(
    loader,
    model,
    device,
    tokenizer,
    pad_token="<PAD>",
    end_token="<END>",
    unk_token="<UNK>",
    verbose=False,
):
    model = model.eval()
    trans_accs = MetricCollector("trans_acc", type_fmt=":.3f")
    token_accs = MetricCollector("token_acc", type_fmt=":.3f")
    manager = MetricManager([trans_accs, token_accs])
    end_idx = tokenizer.token2idx[end_token]
    pad_idx = tokenizer.token2idx[pad_token]
    unk_idx = tokenizer.token2idx[unk_token]

    iterator = tqdm(loader, desc="eval") if verbose else loader
    for graphs, tgt in iterator:
        graphs = graphs.to(device, non_blocking=True)
        tgt_idx, token_type, padding_mask, attention_mask = \
            _build_stage1_inputs(
                tgt,
                tokenizer,
                pad_token,
                device,
                non_blocking=True,
            )
        assert torch.all(tgt_idx != unk_idx).item(), (
            "Unknown tokens found, require matched tokenizer"
        )

        with torch.no_grad():
            token_logits, _ = model(
                graph=graphs,
                tgt=tgt_idx,
                token_type=token_type,
                tgt_mask=attention_mask,
                tgt_key_padding_mask=padding_mask,
            )
            token_pred_raw = torch.argmax(token_logits, dim=-1)
            token_pred = correct_trans_output(
                token_pred_raw.clone(),
                end_idx,
                pad_idx,
            )

        acc_num, acc_den = eval_seq_acc(
            token_pred,
            tgt_idx[:, 1:],
            False,
        )
        tok_num, tok_den = eval_token_acc(
            token_pred_raw,
            tgt_idx[:, 1:],
            pad_idx,
            False,
        )
        trans_accs.update(val=acc_num, num=acc_den)
        token_accs.update(val=tok_num, num=tok_den)
        if verbose:
            iterator.set_postfix_str(manager.summary_all())
    return manager


def train_canonical_align_stage2_ddp(
    loader,
    model,
    optimizer,
    device,
    tokenizer,
    cls_weight=1.0,
    unk_token="<UNK>",
    pad_token="<PAD>",
    warmup=False,
    verbose=False,
    grad_accum_steps=1,
    ema_wrapper=None,
):
    if grad_accum_steps < 1:
        raise ValueError("grad_accum_steps should be >= 1")
    model = model.train()
    losses = MetricCollector("loss", type_fmt=":.3f")
    token_losses = MetricCollector("token_loss", type_fmt=":.3f")
    cls_losses = MetricCollector("cls_loss", type_fmt=":.3f")
    weighted_cls_losses = MetricCollector(
        "weighted_cls_loss", type_fmt=":.3f"
    )
    manager = MetricManager([
        losses,
        token_losses,
        cls_losses,
        weighted_cls_losses,
    ])
    pad_idx = tokenizer.token2idx[pad_token]
    unk_idx = tokenizer.token2idx[unk_token]
    total_steps = len(loader)
    accum_steps = 1 if warmup else grad_accum_steps

    if warmup:
        warmup_sher = warmup_lr_scheduler(
            optimizer,
            len(loader) - 1,
            5e-2,
        )

    optimizer.zero_grad()
    iterator = tqdm(loader, desc="train") if verbose else loader
    for step, (graphs, tgt, lg_labels) in enumerate(iterator, 1):
        graphs = graphs.to(device, non_blocking=True)
        tgt_idx, token_type, padding_mask, attention_mask = \
            _build_stage2_inputs(
                tgt,
                lg_labels,
                tokenizer,
                pad_token,
                device,
                non_blocking=True,
            )
        assert torch.all(tgt_idx != unk_idx).item(), (
            "Unknown tokens found, require matched tokenizer"
        )

        token_logits, cls_logits = model(
            graph=graphs,
            tgt=tgt_idx,
            token_type=token_type,
            tgt_mask=attention_mask,
            tgt_key_padding_mask=padding_mask,
        )
        token_loss = calc_trans_loss(
            token_logits,
            tgt_idx[:, 1:],
            pad_idx,
            lbsm=0,
        )
        cls_loss = _calc_lg_cls_loss(cls_logits, token_type)
        loss = token_loss + cls_weight * cls_loss

        (loss / accum_steps).backward()
        if (step % accum_steps == 0) or (step == total_steps):
            optimizer.step()
            if ema_wrapper is not None:
                ema_wrapper.update()
            optimizer.zero_grad()

        losses.update(loss.item())
        token_losses.update(token_loss.item())
        cls_losses.update(cls_loss.item())
        weighted_cls_losses.update((cls_weight * cls_loss).item())
        if warmup:
            warmup_sher.step()
        if verbose:
            iterator.set_postfix_str(manager.summary_all())
    return manager


def eval_canonical_align_stage2_ddp(
    loader,
    model,
    device,
    tokenizer,
    pad_token="<PAD>",
    end_token="<END>",
    unk_token="<UNK>",
    verbose=False,
):
    model = model.eval()
    manager = MetricManager([
        MetricCollector("token_acc", type_fmt=":.3f"),
        MetricCollector("cls_acc", type_fmt=":.3f"),
        MetricCollector("overall_acc", type_fmt=":.3f"),
    ])
    end_idx = tokenizer.token2idx[end_token]
    pad_idx = tokenizer.token2idx[pad_token]
    unk_idx = tokenizer.token2idx[unk_token]

    iterator = tqdm(loader, desc="eval") if verbose else loader
    for graphs, tgt, lg_labels in iterator:
        graphs = graphs.to(device, non_blocking=True)
        tgt_idx, token_type, padding_mask, attention_mask = \
            _build_stage2_inputs(
                tgt,
                lg_labels,
                tokenizer,
                pad_token,
                device,
                non_blocking=True,
            )
        assert torch.all(tgt_idx != unk_idx).item(), (
            "Unknown tokens found, require matched tokenizer"
        )

        with torch.no_grad():
            token_logits, cls_logits = model(
                graph=graphs,
                tgt=tgt_idx,
                token_type=token_type,
                tgt_mask=attention_mask,
                tgt_key_padding_mask=padding_mask,
            )
            token_pred = correct_trans_output(
                torch.argmax(token_logits, dim=-1),
                end_idx,
                pad_idx,
            )
            token_ok = eval_seq_acc(
                token_pred,
                tgt_idx[:, 1:],
                True,
            )

            shifted_type = token_type[:, 1:]
            cls_valid = shifted_type != TOKEN_TYPE_SYMBOL
            cls_target = (shifted_type == TOKEN_TYPE_LG).long()
            cls_pred = torch.argmax(cls_logits, dim=-1)
            cls_ok = torch.all(
                torch.logical_or(
                    torch.logical_not(cls_valid),
                    cls_pred == cls_target,
                ),
                dim=-1,
            )
            overall_ok = token_ok.to(cls_ok.device) & cls_ok

        batch_size = token_ok.shape[0]
        manager.metrics[0].update(token_ok.sum().item(), batch_size)
        manager.metrics[1].update(cls_ok.sum().item(), batch_size)
        manager.metrics[2].update(overall_ok.sum().item(), batch_size)
        if verbose:
            iterator.set_postfix_str(manager.summary_all())
    return manager
