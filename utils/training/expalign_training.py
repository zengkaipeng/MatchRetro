import numpy as np
import torch
from torch.nn.functional import nll_loss
from tqdm import tqdm

from .common import (
    calc_trans_loss, correct_trans_output, eval_seq_acc, warmup_lr_scheduler
)
from ..tensor_utils import generate_cat_mask


def _build_expalign_inputs(graphs, tgt_tokens, atom_syms, tokenizer, pad_token):
    pad_idx = tokenizer.token2idx[pad_token]
    tgt_idx, token_atom_idx = tokenizer.encode2d(
        tgt_tokens, pad_token=pad_token, return_corr_atom=True
    )
    tgt_idx = torch.LongTensor(tgt_idx).to(graphs.batch_mask.device)
    token_atom_idx = torch.LongTensor(token_atom_idx).to(graphs.batch_mask.device)

    bs, max_atom = graphs.batch_mask.shape
    idx_place_holder = torch.arange(max_atom, device=graphs.batch_mask.device)
    idx_place_holder = idx_place_holder.unsqueeze(0).repeat(bs, 1)

    token_pos = torch.ones_like(token_atom_idx) * -1
    atom_token_mask = token_atom_idx != 0
    if atom_token_mask.sum().item() != graphs.batch_mask.sum().item():
        raise ValueError(
            "Number of atom tokens does not match number of graph atoms in batch"
        )
    token_pos[atom_token_mask] = idx_place_holder[graphs.batch_mask]

    graph_atom_idx = tokenizer.encode_atom_2d(atom_syms, max_len=max_atom)
    graph_atom_idx = torch.LongTensor(graph_atom_idx).to(graphs.batch_mask.device)

    tgt_padding_mask = tgt_idx == pad_idx
    tgt_attn_mask = generate_cat_mask(
        tgt_idx.shape[1] - 1, device=graphs.batch_mask.device
    )

    return (
        tgt_idx,
        token_atom_idx,
        token_pos,
        graph_atom_idx,
        idx_place_holder,
        tgt_padding_mask,
        tgt_attn_mask,
    )


def _calc_match_loss(
    match_logits, token_atom_idx, token_pos, graph_atom_idx, idx_place_holder, graph_mask
):
    eq_mask = token_atom_idx.unsqueeze(-1) == graph_atom_idx.unsqueeze(1)
    eq_mask = torch.logical_and(eq_mask, token_atom_idx.unsqueeze(-1) != 0)
    eq_mask = torch.logical_and(eq_mask, graph_atom_idx.unsqueeze(1) != 0)

    valid_token_mask = token_pos != -1
    per_batch_token_cnt = valid_token_mask.sum(dim=1)
    per_batch_atom_cnt = graph_mask.sum(dim=1)
    if torch.any(per_batch_token_cnt != per_batch_atom_cnt):
        raise ValueError(
            "Atom token count and graph atom count mismatch within batch samples"
        )

    flat_logits = match_logits[valid_token_mask]
    flat_mask = eq_mask[valid_token_mask]

    if flat_logits.shape[0] == 0:
        raise ValueError("No atom token found in batch for match loss")
    if torch.any(torch.logical_not(torch.any(flat_mask, dim=-1))):
        raise ValueError(
            "Found atom token without any matching atom symbol candidate in graph"
        )

    masked_logits = flat_logits.masked_fill(torch.logical_not(flat_mask), float('-inf'))
    match_log_probs = torch.log_softmax(masked_logits, dim=-1)
    match_labels = idx_place_holder[graph_mask]
    token_losses = nll_loss(match_log_probs, match_labels, reduction='none')

    batch_idx = torch.arange(token_pos.shape[0], device=token_pos.device)
    batch_idx = batch_idx.unsqueeze(1).expand_as(token_pos)[valid_token_mask]
    batch_losses = torch.zeros(
        token_pos.shape[0], dtype=token_losses.dtype, device=token_losses.device
    )
    batch_losses.index_add_(0, batch_idx, token_losses)
    return batch_losses.mean()


def train_expalign_ae(
    loader, model, optimizer, device, tokenizer, verbose=True,
    warmup=False, pad="<PAD>", unk="<UNK>"
):
    model = model.train()
    model.cls_layer.requires_grad_(False)
    model.lg_rep.requires_grad_(False)

    pad_idx = tokenizer.token2idx[pad]
    unk_idx = tokenizer.token2idx[unk]
    train_loss = []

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
        ) = _build_expalign_inputs(graphs, tgt, atom_syms, tokenizer, pad)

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
        train_loss.append(loss.item())

        if warmup:
            warmup_sher.step()

    return np.mean(train_loss)


def eval_expalign_ae(
    loader, model, device, tokenizer, verbose=True,
    pad="<PAD>", unk="<UNK>", end="<END>"
):
    model = model.eval()
    model.cls_layer.requires_grad_(False)
    model.lg_rep.requires_grad_(False)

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
        ) = _build_expalign_inputs(graphs, tgt, atom_syms, tokenizer, pad)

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
