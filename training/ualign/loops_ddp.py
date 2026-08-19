from tqdm import tqdm
import numpy as np
import torch

from utils.tensor_utils import generate_tgt_mask
from training.common.ops import (
    warmup_lr_scheduler, calc_trans_loss, eval_seq_acc, eval_token_acc,
    correct_trans_output, MetricCollector, MetricManager,
    ensure_no_unk_token_batch
)


def train_g2s_ddp(
    loader, model, optimizer, device, tokenizer, unk='<UNK>',
    pad_token='<PAD>',  warmup=False, verbose=False, grad_accum_steps=1,
    ema_wrapper=None
):
    if grad_accum_steps < 1:
        raise ValueError("grad_accum_steps should be >= 1")
    model = model.train()
    losses = MetricCollector('loss', type_fmt=':.3f')
    manager = MetricManager([losses])
    ignore_idx = tokenizer.token2idx[pad_token]
    unk_idx = tokenizer.token2idx[unk]
    total_len = len(loader)
    accum_steps = 1 if warmup else grad_accum_steps
    if warmup:
        warmup_iters = len(loader) - 1
        warmup_sher = warmup_lr_scheduler(optimizer, warmup_iters, 5e-2)

    optimizer.zero_grad()
    iterx = tqdm(loader, desc='train') if verbose else loader
    for step, (graph, tran) in enumerate(iterx, 1):
        graph = graph.to(device, non_blocking=True)
        ensure_no_unk_token_batch(
            tran, tokenizer, unk_token=unk, context="train_g2s_ddp"
        )
        tops = torch.LongTensor(tokenizer.encode2d(tran))
        tops = tops.to(device, non_blocking=True)
        assert torch.all(tops != unk_idx).item(), \
            "Unknown tokens founded, required matched tokenizer"
        trans_dec_ip = tops[:, :-1]
        trans_dec_op = tops[:, 1:]

        trans_op_mask, diag_mask = \
            generate_tgt_mask(trans_dec_ip, ignore_idx, 'cpu')

        trans_op_mask = trans_op_mask.to(device, non_blocking=True)
        diag_mask = diag_mask.to(device, non_blocking=True)

        trans_logs = model(
            G=graph, tgt=trans_dec_ip, tgt_mask=diag_mask,
            tgt_key_padding_mask=trans_op_mask
        )

        loss = calc_trans_loss(trans_logs, trans_dec_op, ignore_idx, lbsm=0)
        (loss / accum_steps).backward()
        if (step % accum_steps == 0) or (step == total_len):
            optimizer.step()
            if ema_wrapper is not None:
                ema_wrapper.update()
            optimizer.zero_grad()
        losses.update(loss.item())

        if warmup:
            warmup_sher.step()

        if verbose:
            iterx.set_postfix_str(manager.summary_all())

    return manager


def eval_g2s_ddp(
    model, loader, device, tokenizer, pad_token="<PAD>",
    end_token="<END>", unk_token="<UNK>", verbose=False
):
    model = model.eval()

    trans_accs = MetricCollector('trans_acc', type_fmt=':.3f')
    token_accs = MetricCollector('token_acc', type_fmt=':.3f')
    manager = MetricManager([trans_accs, token_accs])

    end_idx = tokenizer.token2idx[end_token]
    pad_idx = tokenizer.token2idx[pad_token]
    unk_idx = tokenizer.token2idx[unk_token]

    iterx = tqdm(loader, desc='eval') if verbose else loader

    for graph, tran in iterx:
        graph = graph.to(device, non_blocking=True)
        ensure_no_unk_token_batch(
            tran, tokenizer, unk_token=unk_token, context="eval_g2s_ddp"
        )
        tops = torch.LongTensor(tokenizer.encode2d(tran))
        tops = tops.to(device, non_blocking=True)
        assert torch.all(tops != unk_idx).item(), \
            "Unknown tokens founded, required matched tokenizer"

        trans_dec_ip = tops[:, :-1]
        trans_dec_op = tops[:, 1:]

        trans_op_mask, diag_mask = \
            generate_tgt_mask(trans_dec_ip, pad_idx, 'cpu')

        trans_op_mask = trans_op_mask.to(device, non_blocking=True)
        diag_mask = diag_mask.to(device, non_blocking=True)

        with torch.no_grad():
            trans_logits = model(
                G=graph, tgt=trans_dec_ip, tgt_mask=diag_mask,
                tgt_key_padding_mask=trans_op_mask
            )
            trans_pred_raw = torch.argmax(trans_logits, dim=-1)
            trans_pred = correct_trans_output(
                trans_pred_raw.clone(), end_idx, pad_idx
            )
        A, B = eval_seq_acc(trans_pred, trans_dec_op, False)
        C, D = eval_token_acc(trans_pred_raw, trans_dec_op, pad_idx, False)
        trans_accs.update(val=A, num=B)
        token_accs.update(val=C, num=D)
        if verbose:
            iterx.set_postfix_str(manager.summary_all())

    return manager
