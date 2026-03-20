import torch
from typing import Optional

from .gnn_layers import (
    SparseAtomEncoder, SparseBondEncoder,
    ChiralAwareGATConv as MyGATConv, SparseEdgeUpdateLayer
)


class GATBase(torch.nn.Module):
    def __init__(
        self, num_layers: int = 4, num_heads: int = 4, embedding_dim: int = 64,
        dropout: float = 0.7, negative_slope: float = 0.2,
        n_class: Optional[int] = None, with_local_pe: bool = True
    ):
        super(GATBase, self).__init__()
        if num_layers < 2:
            raise ValueError("Number of GNN layers must be greater than 1.")
        self.convs = torch.nn.ModuleList()
        self.batch_norms = torch.nn.ModuleList()
        self.edge_update = torch.nn.ModuleList()
        self.num_layers, self.num_heads = num_layers, num_heads
        self.dropout_fun = torch.nn.Dropout(dropout)
        self.actf = torch.nn.SiLU()
        self.with_local_pe = with_local_pe
        if with_local_pe:
            self.local_pe = torch.nn.Embedding(5, embedding_dim)

        assert embedding_dim % num_heads == 0, \
            'The embedding dim should be evenly divided by num_heads'
        for layer in range(self.num_layers):
            self.convs.append(MyGATConv(
                in_channels=embedding_dim, heads=num_heads, dropout=dropout,
                negative_slope=negative_slope, local_pe=with_local_pe,
                out_channels=embedding_dim // num_heads, edge_dim=embedding_dim
            ))
            self.batch_norms.append(torch.nn.LayerNorm(embedding_dim))
            if layer > 0:
                thil = SparseEdgeUpdateLayer(embedding_dim, embedding_dim)
                self.edge_update.append(thil)
        self.atom_encoder = SparseAtomEncoder(embedding_dim, n_class)
        self.bond_encoder = SparseBondEncoder(embedding_dim, n_class)

    def forward(self, G) -> torch.Tensor:
        node_feats = self.atom_encoder(
            G.x, G.get('node_rxn', None), G.get('isotopes', None)
        )
        edge_feats = self.bond_encoder(G.edge_attr, G.get('edge_rxn', None))

        if self.with_local_pe:
            x_pe = G.get('local_pe', None)
            assert x_pe is not None, "Require local pe as input"
            e_pe = self.local_pe(x_pe)
        else:
            e_pe = None

        for layer in range(self.num_layers):
            conv_res = self.batch_norms[layer](self.convs[layer](
                x=node_feats, edge_attr=edge_feats, edge_index=G.edge_index,
                pe=e_pe, return_attention_weights=False
            ))
            node_feats = self.dropout_fun(self.actf(conv_res)) + node_feats

            if layer != self.num_layers - 1:
                edge_feats = torch.relu(self.edge_update[layer](
                    edge_feats=edge_feats, node_feats=node_feats,
                    edge_index=G.edge_index
                ))

        return node_feats
