import torch


def generate_topk_mask(belong, max_num, k):
    # belong: [bs]
    x_idx = torch.arange(max_num).to(belong)
    eq_mask = belong == x_idx[:, None]
    # i row: which index of belong equal to i
    cir_x = torch.cumsum(eq_mask, dim=-1)
    # i row: how many belong equal to i
    top_k_mask = torch.logical_and(cir_x <= k, eq_mask)
    # i row: top-k of belong i
    return torch.any(top_k_mask, dim=0)


def generate_square_subsequent_mask(sz, device='cpu'):
    return torch.ones(
        (sz, sz), dtype=torch.bool, device=device
    ).triu(diagonal=1)


def generate_tgt_mask(tgt, padding_idx, device='cpu'):
    tgt_pad_mask = (tgt == padding_idx).to(device)
    tgt_sub_mask = generate_square_subsequent_mask(tgt.shape[1], device)
    return tgt_pad_mask, tgt_sub_mask


def graph2batch(node_feat, batch_mask, prefill=0):
    answer_shape = (*batch_mask.shape, *node_feat.shape[1:])
    answer = torch.zeros(answer_shape).to(node_feat)
    answer[:] = prefill
    answer[batch_mask] = node_feat
    return answer
