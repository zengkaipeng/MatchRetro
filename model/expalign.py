from typing import Optional

import torch

from .decoder import RoPETransformerDecoder, RoPETransformerDecoderLayer
from .encoder import GATBase, GTS
from .shared_layers import PositionalEncoding
from utils.tensor_utils import graph2batch


class ExpAlign(torch.nn.Module):
    def __init__(
        self,
        model: str,
        n_words: int,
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
        super(ExpAlign, self).__init__()
        self.model = model
        self.dim = dim
        self.word_emb = torch.nn.Embedding(n_words, dim)
        self.out_layer = torch.nn.Sequential(
            torch.nn.Linear(dim, dim),
            torch.nn.SiLU(),
            torch.nn.Linear(dim, n_words),
        )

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

        self.pe = PositionalEncoding(
            emb_size=dim, dropout=dropout, maxlen=max_len
        )
        decoder_layer_module = RoPETransformerDecoderLayer(
            d_model=dim,
            nhead=n_heads,
            dim_feedforward=2 * dim,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder = RoPETransformerDecoder(
            decoder_layer=decoder_layer_module,
            num_layers=decoder_layer,
        )

        self.symbol_rep = torch.nn.Parameter(torch.randn(dim))
        self.lg_rep = torch.nn.Parameter(torch.randn(dim))
        self.matcher = torch.nn.Sequential(
            torch.nn.Linear(2 * dim, dim),
            torch.nn.SiLU(),
            torch.nn.Linear(dim, 1),
        )
        self.cls_layer = torch.nn.Sequential(
            torch.nn.Linear(dim, dim),
            torch.nn.SiLU(),
            torch.nn.Linear(dim, 2),
        )

    def encode(self, G):
        node_feats = self.encoder(G)
        batched_node_feats = graph2batch(node_feats, G.batch_mask)
        batched_node_feats = self.pe(batched_node_feats)
        padding_mask = torch.logical_not(G.batch_mask)
        return batched_node_feats, padding_mask

    def _build_type_embedding(
        self, token_pos: torch.Tensor, dtype: torch.dtype
    ):
        if token_pos.dtype != torch.long:
            raise TypeError("token_pos must be a torch.long tensor")
        invalid_mask = token_pos < -2
        if torch.any(invalid_mask):
            raise ValueError("token_pos only supports values >=0, -1, and -2")

        type_emb = torch.zeros(
            (*token_pos.shape, self.dim),
            device=token_pos.device,
            dtype=dtype,
        )

        symbol_mask = token_pos == -1
        lg_mask = token_pos == -2
        pos_mask = token_pos >= 0

        if torch.any(symbol_mask):
            type_emb[symbol_mask] = self.symbol_rep.to(dtype=dtype)
        if torch.any(lg_mask):
            type_emb[lg_mask] = self.lg_rep.to(dtype=dtype)
        if torch.any(pos_mask):
            pos_emb = self.pe.get_from_position_idx(
                token_pos[pos_mask]
            ).to(dtype=dtype)
            type_emb[pos_mask] = pos_emb

        return type_emb

    def forward(
        self,
        G,
        tgt,
        token_pos,
        tgt_mask=None,
        tgt_key_padding_mask=None,
    ):
        if tgt.shape != token_pos.shape:
            raise ValueError(
                f"tgt and token_pos must have the same shape, got "
                f"{tuple(tgt.shape)} vs {tuple(token_pos.shape)}"
            )
        if tgt.shape[1] < 2:
            raise ValueError(
                "tgt length must be at least 2 for ExpAlign forward"
            )

        memory, memory_pad = self.encode(G)
        seq = self.word_emb(tgt)
        type_emb_seq = self._build_type_embedding(token_pos, dtype=seq.dtype)
        posed_seq = seq + type_emb_seq

        seq_len = posed_seq.shape[1]
        rope_tgt = torch.cat([posed_seq[:, : seq_len - 1], seq[:, 1:]], dim=1)

        if tgt_key_padding_mask is None:
            rope_tgt_padding = None
        else:
            rope_tgt_padding = torch.cat(
                [
                    tgt_key_padding_mask[:, : seq_len - 1],
                    tgt_key_padding_mask[:, 1:],
                ],
                dim=1,
            )

        decoded = self.decoder(
            tgt=rope_tgt,
            memory=memory,
            tgt_mask=tgt_mask,
            memory_mask=None,
            tgt_key_padding_mask=rope_tgt_padding,
            memory_key_padding_mask=memory_pad,
            sep_idx=seq_len - 1,
            start_idx=1,
        )

        left_seq = decoded[:, : seq_len - 1]
        right_seq = decoded[:, seq_len - 1:]

        token_logits = self.out_layer(left_seq)
        cls_logits = self.cls_layer(right_seq)

        num_memory = memory.shape[1]
        num_right_seq = right_seq.shape[1]
        right_exp = right_seq.unsqueeze(1).expand(-1, num_memory, -1, -1)
        memory_exp = memory.unsqueeze(2).expand(-1, -1, num_right_seq, -1)
        pair_feat = torch.cat([right_exp, memory_exp], dim=-1)
        match_logits = self.matcher(pair_feat).squeeze(-1).transpose(1, 2)

        return token_logits, cls_logits, match_logits
