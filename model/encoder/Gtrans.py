import torch
from typing import Optional

from .gnn_layers import (
    SparseEdgeUpdateLayer, GTSLayer, SparseAtomEncoder,
    SparseBondEncoder, FullBondExtend
)


class GTS(torch.nn.Module):
    def __init__(
        self, emb_dim: int, n_layers: int, heads: int = 1,
        dropout: float = 0, negative_slope: float = 0.2,
        with_local_pe: bool = False, n_class: Optional[int] = None
    ):
        super(GTS, self).__init__()
        self.atom_encoder = SparseAtomEncoder(emb_dim, n_class)
        self.bond_encoder = SparseBondEncoder(emb_dim, n_class)
        self.num_layers = n_layers
        self.lns = torch.nn.ModuleList()
        self.convs = torch.nn.ModuleList()
        self.edge_update = torch.nn.ModuleList()
        self.dropout_fun = torch.nn.Dropout(dropout)
        self.act_fn = torch.nn.SiLU()
        self.with_local_pe = with_local_pe
        if with_local_pe:
            self.local_pe = torch.nn.Embedding(5, emb_dim)
            self.pe_ext = FullBondExtend(emb_dim)

        assert emb_dim % heads == 0, \
            'The embedding dim should be evenly divided by num_heads'
        for i in range(self.num_layers):
            self.lns.append(torch.nn.LayerNorm(emb_dim))
            self.convs.append(GTSLayer(
                in_channels=emb_dim, out_channels=emb_dim // heads,
                heads=heads, dropout=dropout, local_pe=with_local_pe,
                negative_slope=negative_slope, edge_dim=emb_dim
            ))
            if i > 0:
                this_l = SparseEdgeUpdateLayer(emb_dim, emb_dim)
                self.edge_update.append(this_l)

    def forward(self, G):
        node_feats = self.atom_encoder(
            G.x, G.get('node_rxn', None), G.get('isotopes', None)
        )
        edge_feats = self.bond_encoder(G.edge_attr, G.get('edge_rxn', None))

        if self.with_local_pe:
            x_pe = G.get('local_pe', None)
            assert x_pe is not None, "Require local pe as input"
            e_pe = self.local_pe(x_pe)
            batch_size, max_node = G.batch_mask.shape
            edge_batch = G.batch[G.edge_index[0]]
            full_pe = self.pe_ext(
                org_ex=G.org_edge_index, edge_batch=edge_batch,
                edge_feat=e_pe, batch_size=batch_size,
                max_node=max_node, access_mask=G.access_mask
            )
        else:
            e_pe = full_pe = None

        for i in range(self.num_layers):
            conv_res = self.dropout_fun(self.convs[i](
                x=node_feats, edge_attr=edge_feats, edge_index=G.edge_index,
                batch_mask=G.batch_mask, short_path=G.short_path,
                attn_mask=G.get('attn_mask', None), node_batch=G.batch,
                org_edge_index=G.org_edge_index, access_mask=G.access_mask,
                pe=e_pe, full_pe=full_pe
            ))

            node_feats = self.lns[i](conv_res + node_feats)
            if i != self.num_layers - 1:
                edge_feats = self.act_fn(self.edge_update[i](
                    edge_feats=edge_feats, node_feats=node_feats,
                    edge_index=G.edge_index
                )) + edge_feats

        return node_feats
