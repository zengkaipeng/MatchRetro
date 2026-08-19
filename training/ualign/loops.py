from tqdm import tqdm
import numpy as np
import torch

from training.common.ops import (
    calc_trans_loss, eval_seq_acc, eval_token_acc,
    correct_trans_output, warmup_lr_scheduler,
    ensure_no_unk_token_batch
)
from utils.tensor_utils import generate_tgt_mask


def train_g2s(
    loader, model, optimizer, device, tokenizer, verbose=True,
    warmup=False, pad="<PAD>", unk='<UNK>', grad_accum_steps=1,
    ema_wrapper=None
):
    if grad_accum_steps < 1:
        raise ValueError("grad_accum_steps should be >= 1")
    model, pad_idx = model.train(), tokenizer.token2idx[pad]
    unk_idx, train_loss = tokenizer.token2idx[unk], []
    total_steps = len(loader)
    accum_steps = 1 if warmup else grad_accum_steps
    if warmup:
        warmup_iters = len(loader) - 1
        warmup_sher = warmup_lr_scheduler(optimizer, warmup_iters, 5e-2)

    optimizer.zero_grad()
    iterx = tqdm(loader) if verbose else loader
    for step, (graphs, tgt) in enumerate(iterx, 1):
        graphs = graphs.to(device)
        ensure_no_unk_token_batch(
            tgt, tokenizer, unk_token=unk, context="train_g2s"
        )
        tgt_idx = tokenizer.encode2d(tgt, pad_token=pad)
        tgt_idx = torch.LongTensor(tgt_idx).to(device)
        assert torch.all(tgt_idx != unk_idx).item(), \
            "Unknown tokens founded, required matched tokenizer"

        tgt_input, tgt_output = tgt_idx[:, :-1], tgt_idx[:, 1:]
        pad_mask, sub_mask = generate_tgt_mask(tgt_input, pad_idx, device)
        trans_logits = model(
            G=graphs, tgt=tgt_input, tgt_mask=sub_mask,
            tgt_key_padding_mask=pad_mask
        )

        loss = calc_trans_loss(trans_logits, tgt_output, pad_idx, lbsm=0)
        (loss / accum_steps).backward()
        if (step % accum_steps == 0) or (step == total_steps):
            optimizer.step()
            if ema_wrapper is not None:
                ema_wrapper.update()
            optimizer.zero_grad()
        train_loss.append(loss.item())

        if warmup:
            warmup_sher.step()

    return np.mean(train_loss)


def eval_g2s(
    loader, model,  device, tokenizer, verbose=True,
    pad='<PAD>', unk='<UNK>', end='<END>'
):
    model, trans_accs, token_accs = model.eval(), [], []
    end_idx = tokenizer.token2idx[end]
    pad_idx = tokenizer.token2idx[pad]
    unk_idx = tokenizer.token2idx[unk]

    for graph, tran in tqdm(loader) if verbose else loader:
        graph = graph.to(device)
        ensure_no_unk_token_batch(
            tran, tokenizer, unk_token=unk, context="eval_g2s"
        )
        tops = tokenizer.encode2d(tran, pad_token=pad)
        tops = torch.LongTensor(tops).to(device)
        assert torch.all(tops != unk_idx).item(), \
            "Unknown tokens founded, required matched tokenizer"
        trans_dec_ip = tops[:, :-1]
        trans_dec_op = tops[:, 1:]
        trans_op_mask, diag_mask = \
            generate_tgt_mask(trans_dec_ip, pad_idx, device)

        with torch.no_grad():
            trans_logs = model(
                G=graph, tgt=trans_dec_ip, tgt_mask=diag_mask,
                tgt_key_padding_mask=trans_op_mask
            )
            trans_pred_raw = torch.argmax(trans_logs, dim=-1)
            trans_pred = correct_trans_output(
                trans_pred_raw.clone(), end_idx, pad_idx
            )
        trans_acc = eval_seq_acc(trans_pred, trans_dec_op, True)
        token_acc = eval_token_acc(
            trans_pred_raw, trans_dec_op, pad_idx, return_tensor=True
        )
        trans_accs.append(trans_acc)
        token_accs.append(token_acc)

    trans_accs = torch.cat(trans_accs, dim=0).float()
    token_accs = torch.cat(token_accs, dim=0).float()
    return {
        "seq_acc": trans_accs.mean().item(),
        "token_acc": token_accs.mean().item(),
    }
