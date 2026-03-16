import torch
from tqdm import tqdm

from .common import (
    MetricCollector, MetricManager, calc_trans_loss, correct_trans_output,
    eval_seq_acc, warmup_lr_scheduler
)
from .expalign_training import _build_expalign_inputs, _calc_match_loss


def train_expalign_ae_ddp(
    loader, model, optimizer, device, tokenizer, unk="<UNK>",
    pad_token="<PAD>", warmup=False, verbose=False
):
    model = model.train()
    model.module.cls_layer.requires_grad_(False)
    model.module.lg_rep.requires_grad_(False)

    losses = MetricCollector("loss", type_fmt=":.3f")
    manager = MetricManager([losses])
    pad_idx = tokenizer.token2idx[pad_token]
    unk_idx = tokenizer.token2idx[unk]

    if warmup:
        warmup_iters = len(loader) - 1
        warmup_sher = warmup_lr_scheduler(optimizer, warmup_iters, 5e-2)

    iterx = tqdm(loader, desc="train") if verbose else loader
    for graphs, tgt, atom_syms in iterx:
        graphs = graphs.to(device, non_blocking=True)
        (
            tgt_idx,
            token_atom_idx,
            token_pos,
            graph_atom_idx,
            idx_place_holder,
            tgt_padding_mask,
            tgt_attn_mask,
        ) = _build_expalign_inputs(graphs, tgt, atom_syms, tokenizer, pad_token)

        assert torch.all(tgt_idx != unk_idx).item(), (
            "Unknown tokens found, require matched tokenizer"
        )

        token_logits, _, match_logits = model(
            G=graphs,
            tgt=tgt_idx,
            token_pos=token_pos,
            tgt_mask=tgt_attn_mask,
            tgt_key_padding_mask=tgt_padding_mask,
        )

        token_loss = calc_trans_loss(token_logits, tgt_idx[:, 1:], pad_idx, lbsm=0)
        match_loss = _calc_match_loss(
            match_logits=match_logits,
            token_atom_idx=token_atom_idx,
            token_pos=token_pos,
            graph_atom_idx=graph_atom_idx,
            idx_place_holder=idx_place_holder,
            graph_mask=graphs.batch_mask,
        )
        loss = token_loss + match_loss

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        losses.update(loss.item())

        if warmup:
            warmup_sher.step()

        if verbose:
            iterx.set_postfix_str(manager.summary_all())

    return manager


def eval_expalign_ae_ddp(
    model, loader, device, tokenizer, pad_token="<PAD>",
    end_token="<END>", unk_token="<UNK>", verbose=False
):
    model = model.eval()
    model.module.cls_layer.requires_grad_(False)
    model.module.lg_rep.requires_grad_(False)

    trans_accs = MetricCollector("trans_acc", type_fmt=":.3f")
    manager = MetricManager([trans_accs])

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
        ) = _build_expalign_inputs(graphs, tgt, atom_syms, tokenizer, pad_token)

        assert torch.all(tgt_idx != unk_idx).item(), (
            "Unknown tokens found, require matched tokenizer"
        )

        with torch.no_grad():
            token_logits, _, _ = model(
                G=graphs,
                tgt=tgt_idx,
                token_pos=token_pos,
                tgt_mask=tgt_attn_mask,
                tgt_key_padding_mask=tgt_padding_mask,
            )
            token_pred = torch.argmax(token_logits, dim=-1)
            token_pred = correct_trans_output(token_pred, end_idx, pad_idx)

        acc_num, acc_den = eval_seq_acc(token_pred, tgt_idx[:, 1:], False)
        trans_accs.update(val=acc_num, num=acc_den)
        if verbose:
            iterx.set_postfix_str(manager.summary_all())

    return manager
