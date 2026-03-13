from typing import Optional

import torch

from .encoder import GATBase, GTS
from .shared_layers import PositionalEncoding
from utils.tensor_utils import graph2batch


class UAlign(torch.nn.Module):
    def __init__(
        self,
        model: str,
        encoder_layer: int,
        decoder_layer: int,
        dim: int = 64,
        n_heads: int = 4,
        dropout: float = 0.0,
        negative_slope: float = 0.2,
        n_class: Optional[int] = None,
        with_local_pe: bool = False,
        max_len: int = 512,
    ):
        super(UAlign, self).__init__()
        self.model = model
        self.dim = dim

        if model == "gat":
            self.encoder = GATBase(
                num_layers=encoder_layer,
                num_heads=n_heads,
                embedding_dim=dim,
                dropout=dropout,
                negative_slope=negative_slope,
                n_class=n_class,
                with_local_pe=with_local_pe,
            )
        elif model == "GTS":
            self.encoder = GTS(
                n_layers=encoder_layer,
                heads=n_heads,
                emb_dim=dim,
                dropout=dropout,
                negative_slope=negative_slope,
                n_class=n_class,
                with_local_pe=with_local_pe,
            )
        else:
            raise NotImplementedError(
                f"Unsupported model '{model}'. Expected one of: gat, GTS."
            )
        self.pe = PositionalEncoding(emb_size=dim, dropout=dropout, maxlen=max_len)

        decoder_layer_module = torch.nn.TransformerDecoderLayer(
            d_model=dim,
            nhead=n_heads,
            dim_feedforward=2 * dim,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder = torch.nn.TransformerDecoder(
            decoder_layer=decoder_layer_module,
            num_layers=decoder_layer,
        )

    def encode(self, G):
        node_feats = self.encoder(G)
        batched_node_feats = graph2batch(node_feats, G.batch_mask)
        padding_mask = torch.logical_not(G.batch_mask)
        return batched_node_feats, padding_mask

    def forward(self, *args, **kwargs):
        raise NotImplementedError("UAlign.forward is not implemented yet.")
