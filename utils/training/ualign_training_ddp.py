from tqdm import tqdm
import numpy as np
import torch

from ..tensor_utils import (
    generate_tgt_mask, generate_square_subsequent_mask
)
from .common import (
    warmup_lr_scheduler, calc_trans_loss,
    eval_seq_acc, correct_trans_output
)

import torch.distributed as torch_dist
from enum import Enum


class Summary(Enum):
    NONE, SUM, AVERAGE, COUNT = 0, 1, 2, 3


class MetricCollector(object):
    def __init__(self, name, type_fmt=':f', summary_type=Summary.AVERAGE):
        super(MetricCollector, self).__init__()
        self.name, self.type_fmt = name, type_fmt
        self.summary_type = summary_type
        self.reset()

    def reset(self):
        self.val, self.sum, self.cnt, self.avg = [0] * 4

    def update(self, val, num=1):
        self.val = val
        self.sum += val
        self.cnt += num
        self.avg = self.sum / self.cnt

    def all_reduce(self, device):
        infos = torch.FloatTensor([self.sum, self.cnt]).to(device)
        torch_dist.all_reduce(infos, torch_dist.ReduceOp.SUM)
        self.sum, self.cnt = infos.tolist()
        self.avg = self.sum / self.cnt

    def __str__(self):
        return ''.join([
            '{name}: {val', self.type_fmt, '} avg: {avg', self.type_fmt, '}'
        ]).format(**self.__dict__)

    def summary(self):
        if self.summary_type is Summary.NONE:
            fmtstr = ''
        elif self.summary_type is Summary.AVERAGE:
            fmtstr = '{name} {avg:.3f}'
        elif self.summary_type is Summary.SUM:
            fmtstr = '{name} {sum:.3f}'
        elif self.summary_type is Summary.COUNT:
            fmtstr = '{name} {cnt:.3f}'
        else:
            raise ValueError(f'Invaild summary type {self.summary_type} found')

        return fmtstr.format(**self.__dict__)

    def get_value(self):
        if self.summary_type is Summary.AVERAGE:
            return self.avg
        elif self.summary_type is Summary.SUM:
            return self.sum
        elif self.summary_type is Summary.COUNT:
            return self.cnt
        else:
            raise ValueError(
                f'Invaild summary type {self.summary_type} '
                'for get_value()'
            )


class MetricManager(object):
    def __init__(self, metrics):
        super(MetricManager, self).__init__()
        self.metrics = metrics

    def all_reduct(self, device):
        for idx in range(len(self.metrics)):
            self.metrics[idx].all_reduce(device)

    def summary_all(self, split_string='  '):
        return split_string.join(x.summary() for x in self.metrics)

    def get_all_value_dict(self):
        return {x.name: x.get_value() for x in self.metrics}


def train_g2s_ddp(
    loader, model, optimizer, device, tokenizer, unk='<UNK>',
    pad_token='<PAD>',  warmup=False, verbose=False
):
    model = model.train()
    losses = MetricCollector('loss', type_fmt=':.3f')
    manager = MetricManager([losses])
    ignore_idx = tokenizer.token2idx[pad_token]
    unk_idx = tokenizer.token2idx[unk]
    its, total_len = 1, len(loader)
    if warmup:
        warmup_iters = len(loader) - 1
        warmup_sher = warmup_lr_scheduler(optimizer, warmup_iters, 5e-2)

    iterx = tqdm(loader, desc='train') if verbose else loader
    for graph, tran in iterx:
        graph = graph.to(device, non_blocking=True)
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
        loss.backward()

        optimizer.step()
        optimizer.zero_grad()
        its += 1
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
    manager = MetricManager([trans_accs])

    end_idx = tokenizer.token2idx[end_token]
    pad_idx = tokenizer.token2idx[pad_token]
    unk_idx = tokenizer.token2idx[unk_token]

    iterx = tqdm(loader, desc='eval') if verbose else loader

    for graph, tran in iterx:
        graph = graph.to(device, non_blocking=True)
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
            trans_pred = torch.argmax(trans_logits, dim=-1)
            trans_pred = correct_trans_output(trans_pred, end_idx, pad_idx)
        A, B = eval_seq_acc(trans_pred, trans_dec_op, False)
        trans_accs.update(val=A, num=B)
        if verbose:
            iterx.set_postfix_str(manager.summary_all())

    return manager
