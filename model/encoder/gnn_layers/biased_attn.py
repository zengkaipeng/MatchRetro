import torch
import math


class BaisedAttention(torch.nn.Module):
    def __init__(
        self, q_dim, k_dim, v_dim, head_dim,
        pair_dim, heads, dropout=0
    ):
        super(BaisedAttention, self).__init__()
        total_dim = heads * head_dim
        self.q_dim, self.k_dim, self.v_dim = q_dim, k_dim, v_dim
        self.pair_dim, self.heads, self.head_dim = pair_dim, heads, head_dim

        self.drop_fn = torch.nn.Dropout(dropout)
        self.pair_ln = torch.nn.Linear(pair_dim, heads)
        self.ln_q = torch.nn.Linear(q_dim, total_dim, bias=False)
        self.ln_k = torch.nn.Linear(k_dim, total_dim, bias=False)
        self.ln_v = torch.nn.Linear(v_dim, total_dim, bias=False)
        self.ln_o = torch.nn.Linear(total_dim, q_dim)
        self.temperature = math.sqrt(head_dim)

    def forward(
        self, q, k, v, pair, local_pe=None,
        key_padding_mask=None, attn_mask=None
    ):
        (bs, ql), kl, vl = q.shape[:2], k.shape[1], v.shape[1]
        assert kl == vl, "key and values are not matched"
        qh = self.ln_q(q).reshape((bs, ql, self.heads, -1)) / self.temperature
        kh = self.ln_k(k).reshape((bs, kl, self.heads, -1))
        vh = self.ln_v(v).reshape((bs, vl, self.heads, -1))

        qk_dot = torch.einsum('bqhd,bkhd->bkqh', qh, kh)
        attn = qk_dot + self.pair_ln(pair).transpose(1, 2)
        if local_pe is not None:
            pes = (*local_pe.shape[:-1], self.heads, -1)
            pe_key = self.ln_k(local_pe).reshape(pes)
            pe_bias = torch.einsum('bqhd,bqkhd->bkqh', qh, pe_key)
            qk_dot = qk_dot + pe_bias

        if key_padding_mask is not None:
            assert key_padding_mask.shape == (bs, kl), \
                f'shape of key_padding_mask should be ({bs}, {kl})'
            attn[key_padding_mask] = float('-inf')

        if attn_mask is not None:
            if attn_mask.dim() == 2:
                assert attn_mask.shape == (ql, kl), \
                    f'shape of attn_mask should be ({ql}, {kl})'
                attn_mask = attn_mask.transpose(0, 1).unsqueeze(dim=0)
                attn_mask = attn_mask.repeat(bs, 1, 1)
                attn[attn_mask] = float('-inf')
            elif attn_mask.dim() == 3:
                assert attn_mask.shape == (bs, ql, kl), \
                    f'shape of attn_mask should be ({bs}, {ql}, {kl})'
                attn_mask = attn_mask.transpose(-1, -2)
                attn[attn_mask] = float('-inf')
            else:
                assert attn_mask.dim() == 4, \
                    "available attn_mask dims are 2, 3 or 4"
                assert attn_mask.shape == (bs, ql, kl, self.heads), \
                    'shape of attn_mask should be' + \
                    f' ({bs}, {ql}, {kl}, {self.heads})'

                attn_mask = attn_mask.transpose(1, 2)
                attn[attn_mask] = float('-inf')

        attn = self.drop_fn(torch.softmax(attn, dim=1))
        o = torch.einsum('bkqh,bkhd->bqhd', attn, vh)
        if local_pe is not None:
            pes = (*local_pe.shape[:-1], self.heads, -1)
            pe_val = self.ln_v(local_pe).reshape(pes)
            pe_bias = torch.einsum('bkqh,bqkhd->bqhd', attn, pe_val)
            o = o + pe_bias
        o = o.reshape((bs, ql, -1))
        return self.ln_o(o), qk_dot.transpose(1, 2)
