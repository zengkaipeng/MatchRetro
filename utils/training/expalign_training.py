import numpy as np
import torch
from torch.nn.functional import cross_entropy, nll_loss
from tqdm import tqdm

from .common import (
    calc_trans_loss, correct_trans_output, eval_seq_acc, warmup_lr_scheduler
)
from ..tensor_utils import generate_cat_mask


def _build_expalign_ae_inputs(
    graphs, tgt_tokens, atom_syms, tokenizer,
    pad_token, device, non_blocking=False
):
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


def _aggregate_loss_by_batch(token_losses, valid_mask):
    batch_size = valid_mask.shape[0]
    batch_idx = torch.arange(batch_size, device=valid_mask.device)
    batch_idx = batch_idx.unsqueeze(1).expand_as(valid_mask)[valid_mask]
    batch_losses = torch.zeros(
        batch_size, dtype=token_losses.dtype, device=token_losses.device
    )
    batch_losses.index_add_(0, batch_idx, token_losses)
    return batch_losses.mean()


def _calc_match_loss_from_labels(
    match_logits, match_labels, match_valid_mask, eq_mask
):
    flat_logits = match_logits[match_valid_mask]
    if flat_logits.shape[0] == 0:
        raise ValueError("No valid token found in batch for match loss")

    flat_mask = eq_mask[match_valid_mask]
    if torch.any(torch.logical_not(torch.any(flat_mask, dim=-1))):
        raise ValueError(
            "Found train token without any matching "
            "atom symbol candidate in graph"
        )

    masked_logits = flat_logits.masked_fill(
        torch.logical_not(flat_mask), float('-inf')
    )
    match_log_probs = torch.log_softmax(masked_logits, dim=-1)
    token_losses = nll_loss(
        match_log_probs, match_labels[match_valid_mask].long(),
        reduction='none'
    )
    return _aggregate_loss_by_batch(token_losses, match_valid_mask)


def _calc_match_loss(
    match_logits, token_atom_idx, token_pos,
    graph_atom_idx, idx_place_holder, graph_mask
):
    eq_mask = _build_match_eq_mask(token_atom_idx, graph_atom_idx)
    match_valid_mask = token_pos != -1
    per_batch_token_cnt = match_valid_mask.sum(dim=1)
    per_batch_atom_cnt = graph_mask.sum(dim=1)
    if torch.any(per_batch_token_cnt != per_batch_atom_cnt):
        raise ValueError(
            "Atom token count and graph atom count "
            "mismatch within batch samples"
        )

    match_labels = torch.full_like(token_pos, -1)
    match_labels[match_valid_mask] = idx_place_holder[graph_mask]
    return _calc_match_loss_from_labels(
        match_logits=match_logits,
        match_labels=match_labels,
        match_valid_mask=match_valid_mask,
        eq_mask=eq_mask,
    )


def _build_expalign_stage2_inputs(
    graphs,
    tgt_tokens,
    atom_syms,
    reac_am_info,
    tokenizer,
    pad_token,
    device,
    non_blocking=False,
):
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
    cls_valid_mask = token_pos != -1
    if not torch.any(cls_valid_mask):
        return cls_logits.sum() * 0

    cls_target = (token_pos == -2).long()
    cls_losses = cross_entropy(
        cls_logits[cls_valid_mask], cls_target[cls_valid_mask],
        reduction='none'
    )
    return _aggregate_loss_by_batch(cls_losses, cls_valid_mask)


def _calc_stage2_match_loss(
    match_logits, token_atom_idx, token_pos, graph_atom_idx
):
    eq_mask = _build_match_eq_mask(token_atom_idx, graph_atom_idx)
    match_valid_mask = torch.logical_and(token_pos != -1, token_pos != -2)
    return _calc_match_loss_from_labels(
        match_logits=match_logits,
        match_labels=token_pos,
        match_valid_mask=match_valid_mask,
        eq_mask=eq_mask,
    )


def train_expalign_ae(
    loader, model, optimizer, device, tokenizer, verbose=True,
    warmup=False, pad="<PAD>", unk="<UNK>"
):
    model = model.train()

    pad_idx = tokenizer.token2idx[pad]
    unk_idx = tokenizer.token2idx[unk]
    total_losses, token_losses, match_losses = [], [], []

    if warmup:
        warmup_iters = len(loader) - 1
        warmup_sher = warmup_lr_scheduler(optimizer, warmup_iters, 5e-2)

    iterx = tqdm(loader) if verbose else loader
    for graphs, tgt, atom_syms in iterx:
        graphs = graphs.to(device)
        (
            tgt_idx,
            token_atom_idx,
            token_pos,
            graph_atom_idx,
            idx_place_holder,
            tgt_padding_mask,
            tgt_attn_mask,
        ) = _build_expalign_ae_inputs(
            graphs, tgt, atom_syms, tokenizer, pad, device=device
        )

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

        token_lb = tgt_idx[:, 1:]
        token_loss = calc_trans_loss(token_logits, token_lb, pad_idx, lbsm=0)
        match_loss = _calc_match_loss(
            match_logits=match_logits,
            token_atom_idx=token_atom_idx[:, 1:],
            token_pos=token_pos[:, 1:],
            graph_atom_idx=graph_atom_idx,
            idx_place_holder=idx_place_holder,
            graph_mask=graphs.batch_mask,
        )
        loss = token_loss + match_loss

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_losses.append(loss.item())
        token_losses.append(token_loss.item())
        match_losses.append(match_loss.item())

        if warmup:
            warmup_sher.step()

    return {
        "loss": float(np.mean(total_losses)),
        "token_loss": float(np.mean(token_losses)),
        "match_loss": float(np.mean(match_losses)),
    }


def eval_expalign_ae(
    loader, model, device, tokenizer, verbose=True,
    pad="<PAD>", unk="<UNK>", end="<END>"
):
    model = model.eval()

    end_idx = tokenizer.token2idx[end]
    pad_idx = tokenizer.token2idx[pad]
    unk_idx = tokenizer.token2idx[unk]
    trans_accs = []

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
        ) = _build_expalign_ae_inputs(
            graphs, tgt, atom_syms, tokenizer, pad, device=device
        )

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
        trans_accs.append(eval_seq_acc(token_pred, tgt_idx[:, 1:], True))

    trans_accs = torch.cat(trans_accs, dim=0).float()
    return trans_accs.mean().item()


def train_expalign_stage2(
    loader, model, optimizer, device, tokenizer, cls_weight=1.0,
    match_weight=1.0, verbose=True, warmup=False, pad="<PAD>", unk="<UNK>"
):
    model = model.train()
    pad_idx = tokenizer.token2idx[pad]
    unk_idx = tokenizer.token2idx[unk]
    total_losses = []
    token_losses, cls_losses, match_losses = [], [], []
    weighted_cls_losses, weighted_match_losses = [], []

    if warmup:
        warmup_iters = len(loader) - 1
        warmup_sher = warmup_lr_scheduler(optimizer, warmup_iters, 5e-2)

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
        ) = _build_expalign_stage2_inputs(
            graphs, tgt, atom_syms, reac_am_info, tokenizer, pad, device=device
        )

        assert torch.all(tgt_idx != unk_idx).item(), (
            "Unknown tokens found, require matched tokenizer"
        )

        token_logits, cls_logits, match_logits = model(
            G=graphs,
            tgt=tgt_idx,
            token_pos=token_pos,
            tgt_mask=tgt_attn_mask,
            tgt_key_padding_mask=tgt_padding_mask,
        )

        token_loss = calc_trans_loss(
            token_logits, tgt_idx[:, 1:], pad_idx, lbsm=0
        )
        cls_loss = _calc_stage2_cls_loss(cls_logits, token_pos)
        match_loss = _calc_stage2_match_loss(
            match_logits, token_atom_idx[:, 1:], 
            token_pos[:, 1:], graph_atom_idx
        )
        loss = token_loss + cls_weight * cls_loss + match_weight * match_loss

        loss.backward()
        optimizer.step()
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


def eval_expalign_stage2(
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
        ) = _build_expalign_stage2_inputs(
            graphs, tgt, atom_syms, reac_am_info, tokenizer, pad, device=device
        )
        assert torch.all(tgt_idx != unk_idx).item(), (
            "Unknown tokens found, require matched tokenizer"
        )

        with torch.no_grad():
            token_logits, cls_logits, match_logits = model(
                G=graphs,
                tgt=tgt_idx,
                token_pos=token_pos,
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

            masked_match_logits = match_logits.masked_fill(
                torch.logical_not(eq_mask), float('-inf')
            )
            match_pred = torch.argmax(masked_match_logits, dim=-1)
            match_valid = torch.logical_and(pos_shift != -1, pos_shift != -2)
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
