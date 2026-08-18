import torch
from tqdm import tqdm

from .common import (
    MetricCollector, MetricManager, calc_trans_loss, correct_trans_output,
    eval_seq_acc, eval_token_acc, warmup_lr_scheduler
)
from .matchretro_training import (
    _build_matchretro_ae_inputs,
    _build_matchretro_stage2_inputs,
    _calc_match_loss,
    _calc_stage2_cls_loss,
    _calc_stage2_match_loss,
)


def train_matchretro_ae_ddp(
    loader, model, optimizer, device, tokenizer, unk="<UNK>",
    pad_token="<PAD>", warmup=False, verbose=False, weight_match=1.0,
    grad_accum_steps=1
):
    if grad_accum_steps < 1:
        raise ValueError("grad_accum_steps should be >= 1")
    model = model.train()

    losses = MetricCollector("loss", type_fmt=":.3f")
    token_losses = MetricCollector("token_loss", type_fmt=":.3f")
    match_losses = MetricCollector("match_loss", type_fmt=":.3f")
    weighted_match_losses = MetricCollector(
        "weighted_match_loss", type_fmt=":.3f"
    )
    manager = MetricManager([
        losses, token_losses, match_losses, weighted_match_losses
    ])
    pad_idx = tokenizer.token2idx[pad_token]
    unk_idx = tokenizer.token2idx[unk]
    total_steps = len(loader)
    accum_steps = 1 if warmup else grad_accum_steps

    if warmup:
        warmup_iters = len(loader) - 1
        warmup_sher = warmup_lr_scheduler(optimizer, warmup_iters, 5e-2)

    optimizer.zero_grad()
    iterx = tqdm(loader, desc="train") if verbose else loader
    for step, (graphs, tgt, atom_syms) in enumerate(iterx, 1):
        graphs = graphs.to(device, non_blocking=True)
        (
            tgt_idx,
            token_atom_idx,
            token_pos,
            graph_atom_idx,
            idx_place_holder,
            tgt_padding_mask,
            tgt_attn_mask,
        ) = _build_matchretro_ae_inputs(
            graphs,
            tgt,
            atom_syms,
            tokenizer,
            pad_token,
            device=device,
            non_blocking=True,
        )

        assert torch.all(tgt_idx != unk_idx).item(), (
            "Unknown tokens found, require matched tokenizer"
        )
        match_valid_mask = token_pos[:, 1:] != -1

        token_logits, _, match_logits, match_batch_idx = model(
            G=graphs,
            tgt=tgt_idx,
            token_pos=token_pos,
            match_valid_mask=match_valid_mask,
            tgt_mask=tgt_attn_mask,
            tgt_key_padding_mask=tgt_padding_mask,
        )

        token_loss = calc_trans_loss(
            token_logits, tgt_idx[:, 1:], pad_idx, lbsm=0
        )
        match_loss = _calc_match_loss(
            match_logits=match_logits,
            token_atom_idx=token_atom_idx[:, 1:],
            token_pos=token_pos[:, 1:],
            graph_atom_idx=graph_atom_idx,
            idx_place_holder=idx_place_holder,
            graph_mask=graphs.batch_mask,
            match_batch_idx=match_batch_idx,
        )
        loss = token_loss + weight_match * match_loss

        (loss / accum_steps).backward()
        if (step % accum_steps == 0) or (step == total_steps):
            optimizer.step()
            optimizer.zero_grad()
        losses.update(loss.item())
        token_losses.update(token_loss.item())
        match_losses.update(match_loss.item())
        weighted_match_losses.update((weight_match * match_loss).item())

        if warmup:
            warmup_sher.step()

        if verbose:
            iterx.set_postfix_str(manager.summary_all())

    return manager


def eval_matchretro_ae_ddp(
    model, loader, device, tokenizer, pad_token="<PAD>",
    end_token="<END>", unk_token="<UNK>", verbose=False
):
    model = model.eval()

    trans_accs = MetricCollector("trans_acc", type_fmt=":.3f")
    token_accs = MetricCollector("token_acc", type_fmt=":.3f")
    manager = MetricManager([trans_accs, token_accs])

    end_idx = tokenizer.token2idx[end_token]
    pad_idx = tokenizer.token2idx[pad_token]
    unk_idx = tokenizer.token2idx[unk_token]

    iterx = tqdm(loader, desc="eval") if verbose else loader
    for graphs, tgt, atom_syms in iterx:
        graphs = graphs.to(device, non_blocking=True)
        (
            tgt_idx,
            _,
            token_pos,
            _,
            _,
            tgt_padding_mask,
            tgt_attn_mask,
        ) = _build_matchretro_ae_inputs(
            graphs,
            tgt,
            atom_syms,
            tokenizer,
            pad_token,
            device=device,
            non_blocking=True,
        )

        assert torch.all(tgt_idx != unk_idx).item(), (
            "Unknown tokens found, require matched tokenizer"
        )
        match_valid_mask = torch.zeros_like(
            token_pos[:, 1:], dtype=torch.bool
        )

        with torch.no_grad():
            token_logits, _, _, _ = model(
                G=graphs,
                tgt=tgt_idx,
                token_pos=token_pos,
                match_valid_mask=match_valid_mask,
                tgt_mask=tgt_attn_mask,
                tgt_key_padding_mask=tgt_padding_mask,
            )
            token_pred_raw = torch.argmax(token_logits, dim=-1)
            token_pred = correct_trans_output(
                token_pred_raw.clone(), end_idx, pad_idx
            )

        acc_num, acc_den = eval_seq_acc(token_pred, tgt_idx[:, 1:], False)
        tok_num, tok_den = eval_token_acc(
            token_pred_raw, tgt_idx[:, 1:], pad_idx, False
        )
        trans_accs.update(val=acc_num, num=acc_den)
        token_accs.update(val=tok_num, num=tok_den)
        if verbose:
            iterx.set_postfix_str(manager.summary_all())

    return manager


def train_matchretro_stage2_ddp(
    loader, model, optimizer, device, tokenizer, cls_weight=1.0, verbose=False,
    match_weight=1.0, unk="<UNK>", pad_token="<PAD>", warmup=False,
    grad_accum_steps=1, ema_wrapper=None
):
    if grad_accum_steps < 1:
        raise ValueError("grad_accum_steps should be >= 1")
    model = model.train()
    losses = MetricCollector("loss", type_fmt=":.3f")
    token_losses = MetricCollector("token_loss", type_fmt=":.3f")
    cls_losses = MetricCollector("cls_loss", type_fmt=":.3f")
    match_losses = MetricCollector("match_loss", type_fmt=":.3f")
    weighted_cls_losses = MetricCollector("weighted_cls_loss", type_fmt=":.3f")
    weighted_match_losses = MetricCollector(
        "weighted_match_loss", type_fmt=":.3f"
    )
    manager = MetricManager([
        losses,
        token_losses,
        cls_losses,
        match_losses,
        weighted_cls_losses,
        weighted_match_losses,
    ])
    pad_idx = tokenizer.token2idx[pad_token]
    unk_idx = tokenizer.token2idx[unk]
    total_steps = len(loader)
    accum_steps = 1 if warmup else grad_accum_steps

    if warmup:
        warmup_iters = len(loader) - 1
        warmup_sher = warmup_lr_scheduler(optimizer, warmup_iters, 5e-2)

    optimizer.zero_grad()
    iterx = tqdm(loader, desc="train") if verbose else loader
    for step, (graphs, tgt, atom_syms, reac_am_info) in enumerate(iterx, 1):
        graphs = graphs.to(device, non_blocking=True)
        (
            tgt_idx,
            token_atom_idx,
            token_pos,
            graph_atom_idx,
            tgt_padding_mask,
            tgt_attn_mask,
        ) = _build_matchretro_stage2_inputs(
            graphs,
            tgt,
            atom_syms,
            reac_am_info,
            tokenizer,
            pad_token,
            device=device,
            non_blocking=True,
        )

        assert torch.all(tgt_idx != unk_idx).item(), (
            "Unknown tokens found, require matched tokenizer"
        )
        match_valid_mask = torch.logical_and(
            token_pos[:, 1:] != -1, token_pos[:, 1:] != -2
        )

        token_logits, cls_logits, match_logits, match_batch_idx = model(
            G=graphs,
            tgt=tgt_idx,
            token_pos=token_pos,
            match_valid_mask=match_valid_mask,
            tgt_mask=tgt_attn_mask,
            tgt_key_padding_mask=tgt_padding_mask,
        )

        token_loss = calc_trans_loss(
            token_logits, tgt_idx[:, 1:], pad_idx, lbsm=0
        )
        cls_loss = _calc_stage2_cls_loss(cls_logits, token_pos)
        match_loss = _calc_stage2_match_loss(
            match_logits, token_atom_idx[:, 1:],
            token_pos[:, 1:], graph_atom_idx,
            match_batch_idx=match_batch_idx,
        )
        loss = token_loss + cls_weight * cls_loss + match_weight * match_loss

        (loss / accum_steps).backward()
        if (step % accum_steps == 0) or (step == total_steps):
            optimizer.step()
            if ema_wrapper is not None:
                ema_wrapper.update()
            optimizer.zero_grad()
        losses.update(loss.item())
        token_losses.update(token_loss.item())
        cls_losses.update(cls_loss.item())
        match_losses.update(match_loss.item())
        weighted_cls_losses.update((cls_weight * cls_loss).item())
        weighted_match_losses.update((match_weight * match_loss).item())

        if warmup:
            warmup_sher.step()

        if verbose:
            iterx.set_postfix_str(manager.summary_all())

    return manager


def eval_matchretro_stage2_ddp(
    model, loader, device, tokenizer, pad_token="<PAD>", end_token="<END>",
    unk_token="<UNK>", verbose=False
):
    model = model.eval()
    manager = MetricManager([
        MetricCollector("token_acc", type_fmt=":.3f"),
        MetricCollector("cls_acc", type_fmt=":.3f"),
        MetricCollector("match_acc", type_fmt=":.3f"),
        MetricCollector("overall_acc", type_fmt=":.3f"),
    ])

    end_idx = tokenizer.token2idx[end_token]
    pad_idx = tokenizer.token2idx[pad_token]
    unk_idx = tokenizer.token2idx[unk_token]

    iterx = tqdm(loader, desc="eval") if verbose else loader
    for graphs, tgt, atom_syms, reac_am_info in iterx:
        graphs = graphs.to(device, non_blocking=True)
        (
            tgt_idx,
            token_atom_idx,
            token_pos,
            graph_atom_idx,
            tgt_padding_mask,
            tgt_attn_mask,
        ) = _build_matchretro_stage2_inputs(
            graphs,
            tgt,
            atom_syms,
            reac_am_info,
            tokenizer,
            pad_token,
            device=device,
            non_blocking=True,
        )
        assert torch.all(tgt_idx != unk_idx).item(), (
            "Unknown tokens found, require matched tokenizer"
        )
        match_valid_mask = torch.logical_and(
            token_pos[:, 1:] != -1, token_pos[:, 1:] != -2
        )

        with torch.no_grad():
            token_logits, cls_logits, match_logits, _ = model(
                G=graphs,
                tgt=tgt_idx,
                token_pos=token_pos,
                match_valid_mask=match_valid_mask,
                tgt_mask=tgt_attn_mask,
                tgt_key_padding_mask=tgt_padding_mask,
            )
            token_pred = torch.argmax(token_logits, dim=-1)
            token_pred = correct_trans_output(token_pred, end_idx, pad_idx)
            token_ok = eval_seq_acc(token_pred, tgt_idx[:, 1:], True)

            pos_shift = token_pos[:, 1:]
            cls_valid = pos_shift != -1
            cls_target = (pos_shift == -2).long()
            cls_pred = torch.argmax(cls_logits, dim=-1)
            cls_ok = torch.all(
                torch.logical_or(torch.logical_not(
                    cls_valid), cls_pred == cls_target),
                dim=-1,
            )

            atom_shift = token_atom_idx[:, 1:]
            eq_mask = atom_shift.unsqueeze(-1) == graph_atom_idx.unsqueeze(1)
            eq_mask = torch.logical_and(eq_mask, atom_shift.unsqueeze(-1) != 0)
            eq_mask = torch.logical_and(eq_mask, graph_atom_idx[:, None] != 0)
            match_valid = torch.logical_and(pos_shift != -1, pos_shift != -2)
            match_pred = torch.zeros_like(pos_shift)
            if torch.any(match_valid):
                flat_eq = eq_mask[match_valid]
                masked_match_logits = match_logits.masked_fill(
                    torch.logical_not(flat_eq), float('-inf')
                )
                flat_match_pred = torch.argmax(masked_match_logits, dim=-1)
                match_pred[match_valid] = flat_match_pred
            match_ok = torch.all(
                torch.logical_or(
                    torch.logical_not(match_valid), match_pred == pos_shift
                ),
                dim=-1,
            )
            overall_ok = torch.logical_and(
                token_ok.to(match_ok.device),
                torch.logical_and(cls_ok, match_ok)
            )

        bs = token_ok.shape[0]
        manager.metrics[0].update(token_ok.sum().item(), bs)
        manager.metrics[1].update(cls_ok.sum().item(), bs)
        manager.metrics[2].update(match_ok.sum().item(), bs)
        manager.metrics[3].update(overall_ok.sum().item(), bs)
        if verbose:
            iterx.set_postfix_str(manager.summary_all())

    return manager
