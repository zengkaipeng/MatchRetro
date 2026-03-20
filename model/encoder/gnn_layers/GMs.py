import torch
from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder


class SparseEdgeUpdateLayer(torch.nn.Module):
    def __init__(self, edge_dim: int = 64, node_dim: int = 64):
        super(SparseEdgeUpdateLayer, self).__init__()
        input_dim = node_dim * 2 + edge_dim
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(input_dim, input_dim),
            torch.nn.LayerNorm(input_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(input_dim, edge_dim)
        )

    def forward(
        self,
        node_feats: torch.Tensor, edge_feats: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        node_i = torch.index_select(
            input=node_feats, dim=0, index=edge_index[0]
        )
        node_j = torch.index_select(
            input=node_feats, dim=0, index=edge_index[1]
        )

        x = torch.cat([node_i, node_j, edge_feats], dim=-1)
        return self.mlp(x) + edge_feats


class SparseAtomEncoder(torch.nn.Module):
    def __init__(self, dim, n_class=None):
        super(SparseAtomEncoder, self).__init__()
        self.atom_encoder = AtomEncoder(dim)
        self.isotope_emb = torch.nn.Embedding(1000, dim)
        self.n_class = n_class
        if n_class is not None:
            self.rxn_class_emb = torch.nn.Embedding(n_class, dim)
            self.lin = torch.nn.Linear(dim + dim, dim)
        self.dim = dim

    def forward(self, node_feat, rxn_class=None, isotopes=None):
        result = self.atom_encoder(node_feat)
        if isotopes is None:
            isotopes = torch.zeros(
                result.shape[0], dtype=torch.long, device=result.device
            )
        elif isotopes.shape[0] != result.shape[0]:
            raise ValueError(
                "isotopes length must match number of nodes, got "
                f"{isotopes.shape[0]} vs {result.shape[0]}"
            )
        if isotopes.dtype != torch.long:
            isotopes = isotopes.long()
        if torch.any((isotopes < 0) | (isotopes >= 1000)).item():
            raise ValueError("isotopes should be in range [0, 999]")
        result = result + self.isotope_emb(isotopes)
        if self.n_class is not None:
            if rxn_class is None:
                raise ValueError('missing reaction class information')
            else:
                rxn_class_emb = self.rxn_class_emb(rxn_class)
                result = torch.cat([rxn_class_emb, result], dim=-1)
                result = self.lin(result)
        return result


class SparseBondEncoder(torch.nn.Module):
    def __init__(self, dim, n_class=None):
        super(SparseBondEncoder, self).__init__()
        self.bond_encoder = BondEncoder(dim)
        self.n_class = n_class
        if n_class is not None:
            self.rxn_class_emb = torch.nn.Embedding(n_class, dim)
            self.lin = torch.nn.Linear(dim + dim, dim)
        self.dim = dim

    def forward(self, edge_feat, rxn_class=None):
        result = self.bond_encoder(edge_feat)
        if self.n_class is not None:
            if rxn_class is None:
                raise ValueError('missing reaction class information')
            else:
                rxn_class_emb = self.rxn_class_emb(rxn_class)
                result = torch.cat([rxn_class_emb, result], dim=-1)
                result = self.lin(result)
        return result


class FullBondExtend(torch.nn.Module):
    def __init__(self, dim):
        super(FullBondExtend, self).__init__()
        self.dim = dim
        self.empty_f = torch.nn.Parameter(torch.randn(1, 1, 1, dim))
        self.dis_f = torch.nn.Parameter(torch.randn(dim))
        self.self_f = torch.nn.Parameter(torch.randn(dim))

    def forward(
        self, org_ex, edge_feat, edge_batch, batch_size,
        max_node, access_mask=None
    ):
        source, target = org_ex
        identy = torch.arange(0, max_node, 1).to(edge_feat.device)
        full_matrix = self.empty_f.repeat(batch_size, max_node, max_node, 1)
        full_matrix[:, identy, identy] = self.self_f
        full_matrix[edge_batch, target, source] = edge_feat
        if access_mask is not None:
            full_matrix[torch.logical_not(access_mask)] = self.dis_f

        return full_matrix
