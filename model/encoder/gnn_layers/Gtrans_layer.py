import torch
from .GMs import FullBondExtend
from .ChiralAwareGATConv import ChiralAwareGATConv
from .biased_attn import BaisedAttention
from utils.tensor_utils import graph2batch


class GTSLayer(torch.nn.Module):
    def __init__(
        self, in_channels, out_channels, heads, edge_dim, dropout=0,
        negative_slope=0.2, local_pe=False, **kwargs
    ):
        super(GTSLayer, self).__init__()
        self.local_passing = ChiralAwareGATConv(
            in_channels=in_channels, out_channels=out_channels,
            heads=heads, negative_slope=negative_slope, dropout=dropout,
            edge_dim=edge_dim, local_pe=local_pe, **kwargs
        )
        total_out = out_channels * heads
        if local_pe:
            assert total_out == in_channels, "local pe are shared by " + \
                "local and global passing, the output dim should be " + \
                'the same as the input dim'

        self.global_passing = BaisedAttention(
            q_dim=total_out, k_dim=total_out, v_dim=total_out, heads=heads,
            head_dim=out_channels, pair_dim=edge_dim, dropout=dropout
        )

        self.edge_ext = FullBondExtend(edge_dim)
        self.dis_emb = torch.nn.Embedding(512, edge_dim)
        self.actf = torch.nn.SiLU()
        self.drop_fn = torch.nn.Dropout(dropout)
        self.lin_film = torch.nn.Linear(in_channels, in_channels << 1)
        self.with_local_pe = local_pe

    def forward(
        self, x, edge_index, org_edge_index, edge_attr, batch_mask, short_path,
        node_batch, pe=None, full_pe=None, access_mask=None, attn_mask=None
    ):
        conv_res = self.drop_fn(self.actf(self.local_passing(
            x=x, edge_index=edge_index, edge_attr=edge_attr,
            pe=pe, return_attention_weights=False
        ))) + x

        batched_node = graph2batch(conv_res, batch_mask)
        batch_size, max_node = batched_node.shape[:2]
        edge_batch = node_batch[edge_index[0]]

        full_edge = self.edge_ext(
            org_ex=org_edge_index, edge_batch=edge_batch,
            edge_feat=edge_attr, batch_size=batch_size,
            max_node=max_node, access_mask=access_mask
        ) + self.dis_emb(short_path)

        if self.with_local_pe:
            assert pe is not None and full_pe is not None, \
                'Require both padded and unpadded pe matrix'

        attn_res, _ = self.global_passing(
            q=batched_node, k=batched_node, v=batched_node,
            pair=full_edge, local_pe=full_pe, attn_mask=attn_mask,
            key_padding_mask=torch.logical_not(batch_mask)
        )

        attn_res_fl = attn_res[batch_mask]
        gamma, beta = torch.chunk(self.lin_film(attn_res_fl), 2, dim=-1)
        return (1 + gamma) * conv_res + beta
