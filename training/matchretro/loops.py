import numpy as np
import torch
from torch.nn.functional import nll_loss
from tqdm import tqdm

from training.common.ops import (
    calc_trans_loss, correct_trans_output, eval_seq_acc,
    eval_token_acc, warmup_lr_scheduler, ensure_no_unk_token_batch
)
from utils.tensor_utils import generate_cat_mask


def _build_matchretro_ae_inputs(
    graphs, tgt_tokens, atom_syms, tokenizer,
    pad_token, device, non_blocking=False
):
    ensure_no_unk_token_batch(
        tgt_tokens, tokenizer, unk_token="<UNK>",
        context="_build_matchretro_ae_inputs"
    )
    pad_idx = tokenizer.token2idx[pad_token]
    tgt_idx, token_atom_idx = tokenizer.encode2d(
        tgt_tokens, pad_token=pad_token, return_corr_atom=True
    )
    tgt_idx = torch.LongTensor(tgt_idx).to(
        device=device, non_blocking=non_blocking
    )
    token_atom_idx = torch.LongTensor(token_atom_idx).to(
        device=device, non_blocking=non_blocking
    )

    bs, max_atom = graphs.batch_mask.shape
    idx_place_holder = torch.arange(max_atom, device=device)
    idx_place_holder = idx_place_holder.unsqueeze(0).repeat(bs, 1)

    token_pos = torch.ones_like(token_atom_idx) * -1
    atom_token_mask = token_atom_idx != 0
    if atom_token_mask.sum().item() != graphs.batch_mask.sum().item():
        raise ValueError(
            "Number of atom tokens does not match " +
            "number of graph atoms in batch"
        )
    token_pos[atom_token_mask] = idx_place_holder[graphs.batch_mask]

    graph_atom_idx = tokenizer.encode_atom_2d(atom_syms, max_len=max_atom)
    graph_atom_idx = torch.LongTensor(graph_atom_idx).to(
        device=device, non_blocking=non_blocking
    )

    tgt_padding_mask = tgt_idx == pad_idx
    tgt_attn_mask = generate_cat_mask(tgt_idx.shape[1] - 1, device=device)

    return (
        tgt_idx,
        token_atom_idx,
        token_pos,
        graph_atom_idx,
        idx_place_holder,
        tgt_padding_mask,
        tgt_attn_mask,
    )


def _build_match_eq_mask(token_atom_idx, graph_atom_idx):
    eq_mask = token_atom_idx.unsqueeze(-1) == graph_atom_idx.unsqueeze(1)
    eq_mask = torch.logical_and(eq_mask, token_atom_idx.unsqueeze(-1) != 0)
    eq_mask = torch.logical_and(eq_mask, graph_atom_idx.unsqueeze(1) != 0)
    return eq_mask


def _calc_match_loss_from_labels(
    match_logits, match_labels, flat_eq_mask, batch_idx, batch_size
):
    if match_logits.shape[0] == 0:
        raise ValueError("No valid token found in batch for match loss")
    if match_logits.shape[0] != match_labels.shape[0]:
        raise ValueError(
            "match_logits and match_labels should have the same "
            "number of valid tokens"
        )
    if flat_eq_mask.shape != match_logits.shape:
        raise ValueError(
            "flat_eq_mask shape should match match_logits shape, got "
            f"{tuple(flat_eq_mask.shape)} vs {tuple(match_logits.shape)}"
        )

    if torch.any(torch.logical_not(torch.any(flat_eq_mask, dim=-1))):
        raise ValueError(
            "Found train token without any matching "
            "atom symbol candidate in graph"
        )

    masked_logits = match_logits.masked_fill(
        torch.logical_not(flat_eq_mask), float('-inf')
    )
    match_log_probs = torch.log_softmax(masked_logits, dim=-1)
    token_losses = nll_loss(
        match_log_probs, match_labels.long(),
        reduction='none'
    )
    batch_losses = torch.zeros(
        batch_size, dtype=token_losses.dtype, device=token_losses.device
    )
    batch_losses.index_add_(0, batch_idx, token_losses)
    return batch_losses.mean()


def _calc_match_loss(
    match_logits, token_atom_idx, token_pos,
    graph_atom_idx, idx_place_holder, graph_mask, match_batch_idx
):
    eq_mask = _build_match_eq_mask(token_atom_idx, graph_atom_idx)
    match_valid_mask = token_pos != -1
    bs = token_pos.shape[0]
    per_batch_token_cnt = match_valid_mask.sum(dim=1)
    per_batch_atom_cnt = graph_mask.sum(dim=1)
    if torch.any(per_batch_token_cnt != per_batch_atom_cnt):
        raise ValueError(
            "Atom token count and graph atom count "
            "mismatch within batch samples"
        )

    match_labels = idx_place_holder[graph_mask]
    flat_eq_mask = eq_mask[match_valid_mask]
    if match_batch_idx.shape[0] != match_labels.shape[0]:
        raise ValueError(
            "match_batch_idx size should match number of valid tokens, got "
            f"{match_batch_idx.shape[0]} vs {match_labels.shape[0]}"
        )
    return _calc_match_loss_from_labels(
        match_logits=match_logits,
        match_labels=match_labels,
        flat_eq_mask=flat_eq_mask,
        batch_idx=match_batch_idx,
        batch_size=bs,
    )


def _build_matchretro_stage2_inputs(
    graphs,
    tgt_tokens,
    atom_syms,
    reac_am_info,
    tokenizer,
    pad_token,
    device,
    non_blocking=False,
):
    ensure_no_unk_token_batch(
        tgt_tokens, tokenizer, unk_token="<UNK>",
        context="_build_matchretro_stage2_inputs"
    )
    pad_idx = tokenizer.token2idx[pad_token]
    tgt_idx, token_atom_idx = tokenizer.encode2d(
        tgt_tokens, pad_token=pad_token, return_corr_atom=True
    )
    tgt_idx = torch.LongTensor(tgt_idx).to(
        device=device, non_blocking=non_blocking
    )
    token_atom_idx = torch.LongTensor(token_atom_idx).to(
        device=device, non_blocking=non_blocking
    )
    reac_am_info = reac_am_info.to(device=device, non_blocking=non_blocking)

    bs, max_atom = graphs.batch_mask.shape
    graph_atom_idx = tokenizer.encode_atom_2d(atom_syms, max_len=max_atom)
    graph_atom_idx = torch.LongTensor(graph_atom_idx).to(
        device=device, non_blocking=non_blocking
    )

    token_pos = torch.ones_like(token_atom_idx) * -1
    atom_token_mask = token_atom_idx != 0
    valid_reac_mask = reac_am_info != -100
    if torch.any(atom_token_mask.sum(dim=1) != valid_reac_mask.sum(dim=1)):
        raise ValueError(
            "Number of atom tokens does not match "
            "number of aligned reactant atoms"
        )
    token_pos[atom_token_mask] = reac_am_info[valid_reac_mask]

    tgt_padding_mask = tgt_idx == pad_idx
    tgt_attn_mask = generate_cat_mask(tgt_idx.shape[1] - 1, device=device)

    return (
        tgt_idx, token_atom_idx, token_pos, graph_atom_idx,
        tgt_padding_mask, tgt_attn_mask
    )


def _calc_stage2_cls_loss(cls_logits, token_pos):
    token_pos = token_pos[:, 1:]
    cls_target = torch.full_like(token_pos, -1)
    cls_valid_mask = token_pos != -1
    cls_target[cls_valid_mask] = (token_pos[cls_valid_mask] == -2).long()
    return calc_trans_loss(cls_logits, cls_target, ignore_index=-1, lbsm=0)


def _calc_stage2_match_loss(
    match_logits, token_atom_idx, token_pos, graph_atom_idx, match_batch_idx
):
    eq_mask = _build_match_eq_mask(token_atom_idx, graph_atom_idx)
    match_valid_mask = torch.logical_and(token_pos != -1, token_pos != -2)
    bs = token_pos.shape[0]
    match_labels = token_pos[match_valid_mask]
    flat_eq_mask = eq_mask[match_valid_mask]
    if match_batch_idx.shape[0] != match_labels.shape[0]:
        raise ValueError(
            "match_batch_idx size should match number of valid tokens, got "
            f"{match_batch_idx.shape[0]} vs {match_labels.shape[0]}"
        )
    return _calc_match_loss_from_labels(
        match_logits=match_logits,
        match_labels=match_labels,
        flat_eq_mask=flat_eq_mask,
        batch_idx=match_batch_idx,
        batch_size=bs,
    )


def train_matchretro_ae(
    loader, model, optimizer, device, tokenizer, verbose=True,
    warmup=False, pad="<PAD>", unk="<UNK>", weight_match=1.0,
    grad_accum_steps=1
):
    if grad_accum_steps < 1:
        raise ValueError("grad_accum_steps should be >= 1")
    model = model.train()

    pad_idx = tokenizer.token2idx[pad]
    unk_idx = tokenizer.token2idx[unk]
    total_losses, token_losses, match_losses = [], [], []
    weighted_match_losses = []
    total_steps = len(loader)
    accum_steps = 1 if warmup else grad_accum_steps

    if warmup:
        warmup_iters = len(loader) - 1
        warmup_sher = warmup_lr_scheduler(optimizer, warmup_iters, 5e-2)

    optimizer.zero_grad()
    iterx = tqdm(loader) if verbose else loader
    for step, (graphs, tgt, atom_syms) in enumerate(iterx, 1):
        graphs = graphs.to(device)
        (
            tgt_idx,
            token_atom_idx,
            token_pos,
            graph_atom_idx,
            idx_place_holder,
            tgt_padding_mask,
            tgt_attn_mask,
        ) = _build_matchretro_ae_inputs(
            graphs, tgt, atom_syms, tokenizer, pad, device=device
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

        token_lb = tgt_idx[:, 1:]
        token_loss = calc_trans_loss(token_logits, token_lb, pad_idx, lbsm=0)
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
        total_losses.append(loss.item())
        token_losses.append(token_loss.item())
        match_losses.append(match_loss.item())
        weighted_match_losses.append((weight_match * match_loss).item())

        if warmup:
            warmup_sher.step()

    return {
        "loss": float(np.mean(total_losses)),
        "token_loss": float(np.mean(token_losses)),
        "match_loss": float(np.mean(match_losses)),
        "weighted_match_loss": float(np.mean(weighted_match_losses)),
    }


def eval_matchretro_ae(
    loader, model, device, tokenizer, verbose=True,
    pad="<PAD>", unk="<UNK>", end="<END>"
):
    model = model.eval()

    end_idx = tokenizer.token2idx[end]
    pad_idx = tokenizer.token2idx[pad]
    unk_idx = tokenizer.token2idx[unk]
    trans_accs, token_accs = [], []

    iterx = tqdm(loader) if verbose else loader
    for graphs, tgt, atom_syms in iterx:
        graphs = graphs.to(device)
        (
            tgt_idx,
            _,
            token_pos,
            _,
            _,
            tgt_padding_mask,
            tgt_attn_mask,
        ) = _build_matchretro_ae_inputs(
            graphs, tgt, atom_syms, tokenizer, pad, device=device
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
        trans_accs.append(eval_seq_acc(token_pred, tgt_idx[:, 1:], True))
        token_accs.append(
            eval_token_acc(token_pred_raw, tgt_idx[:, 1:], pad_idx, True)
        )

    trans_accs = torch.cat(trans_accs, dim=0).float()
    token_accs = torch.cat(token_accs, dim=0).float()
    return {
        "seq_acc": trans_accs.mean().item(),
        "token_acc": token_accs.mean().item(),
    }


def train_matchretro_stage2(
    loader, model, optimizer, device, tokenizer, cls_weight=1.0,
    match_weight=1.0, verbose=True, warmup=False, pad="<PAD>", unk="<UNK>",
    grad_accum_steps=1, ema_wrapper=None
):
    if grad_accum_steps < 1:
        raise ValueError("grad_accum_steps should be >= 1")
    model = model.train()
    pad_idx = tokenizer.token2idx[pad]
    unk_idx = tokenizer.token2idx[unk]
    total_losses = []
    token_losses, cls_losses, match_losses = [], [], []
    weighted_cls_losses, weighted_match_losses = [], []
    total_steps = len(loader)
    accum_steps = 1 if warmup else grad_accum_steps

    if warmup:
        warmup_iters = len(loader) - 1
        warmup_sher = warmup_lr_scheduler(optimizer, warmup_iters, 5e-2)

    optimizer.zero_grad()
    iterx = tqdm(loader) if verbose else loader
    for step, (graphs, tgt, atom_syms, reac_am_info) in enumerate(iterx, 1):
        graphs = graphs.to(device)
        (
            tgt_idx,
            token_atom_idx,
            token_pos,
            graph_atom_idx,
            tgt_padding_mask,
            tgt_attn_mask,
        ) = _build_matchretro_stage2_inputs(
            graphs, tgt, atom_syms, reac_am_info, tokenizer, pad, device=device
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
        total_losses.append(loss.item())
        token_losses.append(token_loss.item())
        cls_losses.append(cls_loss.item())
        match_losses.append(match_loss.item())
        weighted_cls_losses.append((cls_weight * cls_loss).item())
        weighted_match_losses.append((match_weight * match_loss).item())

        if warmup:
            warmup_sher.step()

    return {
        "loss": float(np.mean(total_losses)),
        "token_loss": float(np.mean(token_losses)),
        "cls_loss": float(np.mean(cls_losses)),
        "match_loss": float(np.mean(match_losses)),
        "weighted_cls_loss": float(np.mean(weighted_cls_losses)),
        "weighted_match_loss": float(np.mean(weighted_match_losses)),
    }


def eval_matchretro_stage2(
    loader, model, device, tokenizer, verbose=True,
    pad="<PAD>", unk="<UNK>", end="<END>"
):
    model = model.eval()
    end_idx = tokenizer.token2idx[end]
    pad_idx = tokenizer.token2idx[pad]
    unk_idx = tokenizer.token2idx[unk]

    token_accs, cls_accs, match_accs, overall_accs = [], [], [], []
    iterx = tqdm(loader) if verbose else loader
    for graphs, tgt, atom_syms, reac_am_info in iterx:
        graphs = graphs.to(device)
        (
            tgt_idx,
            token_atom_idx,
            token_pos,
            graph_atom_idx,
            tgt_padding_mask,
            tgt_attn_mask,
        ) = _build_matchretro_stage2_inputs(
            graphs, tgt, atom_syms, reac_am_info, tokenizer, pad, device=device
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
                torch.logical_or(
                    torch.logical_not(cls_valid), cls_pred == cls_target
                ),
                dim=-1,
            ).cpu()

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
            ).cpu()

            overall_ok = token_ok & cls_ok & match_ok

        token_accs.append(token_ok)
        cls_accs.append(cls_ok)
        match_accs.append(match_ok)
        overall_accs.append(overall_ok)

    token_acc = torch.cat(token_accs, dim=0).float().mean().item()
    cls_acc = torch.cat(cls_accs, dim=0).float().mean().item()
    match_acc = torch.cat(match_accs, dim=0).float().mean().item()
    overall_acc = torch.cat(overall_accs, dim=0).float().mean().item()
    return {
        "token_acc": token_acc,
        "cls_acc": cls_acc,
        "match_acc": match_acc,
        "overall_acc": overall_acc,
    }
