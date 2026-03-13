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
    mask = (torch.triu(torch.ones((sz, sz))) == 1).transpose(0, 1)
    # mask = mask.float().masked_fill(mask == 0, float('-inf'))
    # mask = mask.masked_fill(mask == 1, float(0.0)).to(device)
    mask = (mask == 0).to(device)
    return mask


def generate_tgt_mask(tgt, padding_idx, device='cpu'):
    tgt_pad_mask = (tgt == padding_idx).to(device)
    tgt_sub_mask = generate_square_subsequent_mask(tgt.shape[1], device)
    return tgt_pad_mask, tgt_sub_mask


def generate_cat_mask(sz, device='cpu'):
    x11 = generate_square_subsequent_mask(sz, 'cpu')
    x12 = torch.ones((sz, sz), dtype=bool)
    x21 = torch.triu(torch.ones((sz, sz))) == 1
    x22 = torch.eye(sz) == 0
    return torch.cat([
        torch.cat([x11, x12], dim=1),
        torch.cat([x21, x22], dim=1)
    ], dim=0).to(device)


def generate_delta_mask(sz, device='cpu'):
    left_up = torch.triu(torch.ones((sz, sz))) == 0
    right_up = torch.triu(torch.ones((sz, sz))) == 1
    right_down = generate_square_subsequent_mask(sz)
    left_down = torch.logical_not(right_down)

    return torch.cat([
        torch.cat([left_up, right_up], dim=1),
        torch.cat([left_down, right_down], dim=1)
    ], dim=0).to(device)


def graph2batch(node_feat, batch_mask, prefill=0):
    answer_shape = (*batch_mask.shape, *node_feat.shape[1:])
    answer = torch.zeros(answer_shape).to(node_feat)
    answer[:] = prefill
    answer[batch_mask] = node_feat
    return answer
