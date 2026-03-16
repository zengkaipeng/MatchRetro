from typing import Optional

import torch

from .decoder import RoPETransformerDecoder, RoPETransformerDecoderLayer
from .encoder import GATBase, GTS
from .shared_layers import PositionalEncoding
from utils.tensor_utils import (
    graph2batch, generate_square_subsequent_mask, generate_topk_mask
)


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
        right_exp = right_seq.unsqueeze(2).expand(-1, -1, num_memory, -1)
        memory_exp = memory.unsqueeze(1).expand(-1, num_right_seq, -1, -1)
        pair_feat = torch.cat([right_exp, memory_exp], dim=-1)
        match_logits = self.matcher(pair_feat).squeeze(-1)

        return token_logits, cls_logits, match_logits

    def decode_token_a_step(
        self,
        memory,
        tgt,
        token_pos,
        memory_padding=None,
        tgt_mask=None,
    ):
        if tgt.shape != token_pos.shape:
            raise ValueError(
                f"tgt and token_pos must have the same shape, got "
                f"{tuple(tgt.shape)} vs {tuple(token_pos.shape)}"
            )
        if tgt.ndim != 2:
            raise ValueError(
                f"tgt and token_pos must be [bs, tgt_len], got ndim={tgt.ndim}"
            )

        seq = self.word_emb(tgt)
        type_emb = self._build_type_embedding(token_pos, dtype=seq.dtype)
        posed_seq = seq + type_emb

        dec_out = self.decoder(
            tgt=posed_seq,
            memory=memory,
            tgt_mask=tgt_mask,
            memory_mask=None,
            tgt_key_padding_mask=None,
            memory_key_padding_mask=memory_padding,
            sep_idx=None,
        )
        return self.out_layer(dec_out[:, -1])

    def decode_cls_a_step(
        self,
        memory,
        tgt,
        token_pos,
        memory_padding=None,
        tgt_mask=None,
    ):
        if tgt.ndim != 2 or token_pos.ndim != 2:
            raise ValueError(
                "tgt and token_pos must be 2D tensors with shapes "
                "[bs, tgt_len] and [bs, tgt_len - 1]"
            )
        if tgt.shape[0] != token_pos.shape[0]:
            raise ValueError(
                f"Batch size mismatch: tgt batch={tgt.shape[0]} "
                f"vs token_pos batch={token_pos.shape[0]}"
            )
        if token_pos.shape[1] != tgt.shape[1] - 1:
            raise ValueError(
                f"token_pos shape must be [bs, tgt_len - 1], got "
                f"{tuple(token_pos.shape)} for tgt shape {tuple(tgt.shape)}"
            )
        if tgt.shape[1] < 2:
            raise ValueError(
                "tgt length must be >= 2 for decode_cls_a_step"
            )

        seq = self.word_emb(tgt)
        type_emb = self._build_type_embedding(token_pos, dtype=seq.dtype)
        posed_seq = torch.cat([seq[:, :-1] + type_emb, seq[:, -1:]], dim=1)

        dec_out = self.decoder(
            tgt=posed_seq,
            memory=memory,
            tgt_mask=tgt_mask,
            memory_mask=None,
            tgt_key_padding_mask=None,
            memory_key_padding_mask=memory_padding,
            sep_idx=None,
        )
        # [token + token_pos_prefix, token_last] -> token_pos_last
        return self.cls_layer(dec_out[:, -1])

    def decode_match_a_step(
        self,
        memory,
        tgt,
        token_pos,
        memory_padding=None,
        tgt_mask=None,
    ):
        if tgt.ndim != 2 or token_pos.ndim != 2:
            raise ValueError(
                "tgt and token_pos must be 2D tensors with shapes "
                "[bs, tgt_len] and [bs, tgt_len - 1]"
            )
        if tgt.shape[0] != token_pos.shape[0]:
            raise ValueError(
                f"Batch size mismatch: tgt batch={tgt.shape[0]} "
                f"vs token_pos batch={token_pos.shape[0]}"
            )
        if token_pos.shape[1] != tgt.shape[1] - 1:
            raise ValueError(
                f"token_pos shape must be [bs, tgt_len - 1], got "
                f"{tuple(token_pos.shape)} for tgt shape {tuple(tgt.shape)}"
            )

        if tgt.shape[1] < 2:
            raise ValueError(
                "tgt length must be >= 2 for decode_match_a_step"
            )

        seq = self.word_emb(tgt)
        type_emb = self._build_type_embedding(token_pos, dtype=seq.dtype)
        posed_seq = torch.cat([seq[:, :-1] + type_emb, seq[:, -1:]], dim=1)

        dec_out = self.decoder(
            tgt=posed_seq,
            memory=memory,
            tgt_mask=tgt_mask,
            memory_mask=None,
            tgt_key_padding_mask=None,
            memory_key_padding_mask=memory_padding,
            sep_idx=None,
        )

        last_dec = dec_out[:, -1:]
        pair_feat = torch.cat(
            [
                last_dec.expand(-1, memory.shape[1], -1),
                memory,
            ],
            dim=-1,
        )
        return self.matcher(pair_feat).squeeze(-1)

    def _get_last_atom_sym_idx(self, tokenizer, last_token_ids, device):
        token_list = last_token_ids.detach().cpu().tolist()
        atom_sym_idx = tokenizer.find_atom_sym_from_token_id_1d(token_list)
        return torch.LongTensor(atom_sym_idx).to(device)

    def _build_eq_mask(
        self,
        last_atom_sym_idx,
        belong,
        memory_symbol_idx,
        memory_padding,
        occupied,
    ):
        mem_sym = memory_symbol_idx[belong]
        eq_mask = mem_sym == last_atom_sym_idx.unsqueeze(-1)
        eq_mask = torch.logical_and(eq_mask, mem_sym != 0)
        eq_mask = torch.logical_and(
            eq_mask, torch.logical_not(memory_padding[belong])
        )
        eq_mask = torch.logical_and(eq_mask, torch.logical_not(occupied))
        return eq_mask

    def decode_seq(
        self,
        G,
        res,
        token_pos,
        tokenizer,
        memory_symbol_idx,
        padding_idx,
        end_idx,
        max_len=400,
    ):
        memory, memory_padding = self.encode(G)
        device = memory.device
        bs = memory.shape[0]
        if res.shape != token_pos.shape:
            raise ValueError(
                "res and token_pos must have the same shape in decode_seq,"
                f" got {tuple(res.shape)} vs {tuple(token_pos.shape)}"
            )

        if not torch.is_tensor(memory_symbol_idx):
            raise TypeError("memory_symbol_idx must be a torch.LongTensor")
        if memory_symbol_idx.dtype != torch.long:
            raise TypeError("memory_symbol_idx must be torch.long")
        if memory_symbol_idx.shape != memory_padding.shape:
            raise ValueError(
                "memory_symbol_idx shape must match memory padding shape, got "
                f"{tuple(memory_symbol_idx.shape)} vs "
                f"{tuple(memory_padding.shape)}"
            )
        log_logits = torch.zeros(bs, device=device)
        alive = torch.ones(bs, dtype=torch.bool, device=device)
        occupied = torch.zeros(
            (bs, memory.shape[1]), dtype=torch.bool, device=device
        )
        cls_res = (token_pos == -2).long()

        for _ in range(max_len):
            neg_inf_mask = torch.logical_and(
                torch.isinf(log_logits), log_logits < 0
            )
            if torch.any(neg_inf_mask).item():
                bad_rows = torch.where(neg_inf_mask)[0].tolist()
                raise RuntimeError(
                    "decode_seq encountered -inf log_logits, which indicates "
                    f"invalid decoding logic. bad rows: {bad_rows}"
                )
            if not torch.any(alive).item():
                break

            new_tokens = torch.full(
                (bs,), padding_idx, dtype=torch.long, device=device
            )
            alive_mask = alive.clone()
            res_alive = res[alive_mask]
            pos_alive = token_pos[alive_mask]
            token_logits = self.decode_token_a_step(
                memory=memory[alive_mask],
                tgt=res_alive,
                token_pos=pos_alive,
                memory_padding=memory_padding[alive_mask],
                tgt_mask=generate_square_subsequent_mask(
                    res_alive.shape[1], device
                ),
            )
            token_logp = torch.log_softmax(token_logits, dim=-1)
            pred = torch.argmax(token_logp, dim=-1)
            pred_log = token_logp[
                torch.arange(pred.shape[0], device=device), pred
            ]
            new_tokens[alive_mask] = pred
            log_logits[alive_mask] = log_logits[alive_mask] + pred_log

            res = torch.cat([res, new_tokens.unsqueeze(-1)], dim=-1)
            token_pos = torch.cat(
                [
                    token_pos,
                    torch.ones((bs, 1), dtype=torch.long, device=device) * -1,
                ],
                dim=-1,
            )
            cls_res = torch.cat(
                [
                    cls_res,
                    torch.zeros((bs, 1), dtype=torch.long, device=device)
                ],
                dim=-1,
            )

            alive = torch.logical_and(alive, new_tokens != end_idx)
            atom_cand = alive.clone()
            if not torch.any(atom_cand).item():
                continue

            atom_idx = self._get_last_atom_sym_idx(
                tokenizer, new_tokens, device=device
            )
            atom_cand = torch.logical_and(atom_cand, atom_idx != 0)
            if not torch.any(atom_cand).item():
                continue

            eq_mask = self._build_eq_mask(
                atom_idx[atom_cand],
                atom_cand,
                memory_symbol_idx,
                memory_padding,
                occupied[atom_cand],
            )
            can_match = torch.any(eq_mask, dim=-1)

            no_match_mask = torch.zeros_like(atom_cand)
            no_match_mask[atom_cand] = torch.logical_not(can_match)
            token_pos[no_match_mask, -1] = -2
            cls_res[no_match_mask, -1] = 1

            remain_mask = torch.zeros_like(atom_cand)
            remain_mask[atom_cand] = can_match
            if not torch.any(remain_mask).item():
                continue

            cls_logits = self.decode_cls_a_step(
                memory=memory[remain_mask],
                tgt=res[remain_mask],
                token_pos=token_pos[remain_mask, :-1],
                memory_padding=memory_padding[remain_mask],
                tgt_mask=generate_square_subsequent_mask(
                    res[remain_mask].shape[1], device
                ),
            )
            cls_logp = torch.log_softmax(cls_logits, dim=-1)
            cls_pred = torch.argmax(cls_logits, dim=-1)
            cls_pred_log = cls_logp[
                torch.arange(cls_pred.shape[0], device=device),
                cls_pred
            ]
            cls_neg2 = cls_pred == 1
            neg2_mask = torch.zeros_like(remain_mask)
            neg2_mask[remain_mask] = cls_neg2
            token_pos[neg2_mask, -1] = -2
            cls_res[remain_mask, -1] = cls_pred.long()

            log_logits[remain_mask] = log_logits[remain_mask] + cls_pred_log

            match_mask = torch.zeros_like(remain_mask)
            match_mask[remain_mask] = torch.logical_not(cls_neg2)
            if not torch.any(match_mask).item():
                continue

            match_logits = self.decode_match_a_step(
                memory=memory[match_mask],
                tgt=res[match_mask],
                token_pos=token_pos[match_mask, :-1],
                memory_padding=memory_padding[match_mask],
                tgt_mask=generate_square_subsequent_mask(
                    res[match_mask].shape[1], device
                ),
            )

            eq_match = eq_mask[can_match][torch.logical_not(cls_neg2)]
            if torch.any(~(torch.any(eq_match, dim=-1))).item():
                raise RuntimeError(
                    "decode_seq match stage got candidate with "
                    "no valid eq_match after can_match filter."
                )

            masked_match = match_logits.masked_fill(
                torch.logical_not(eq_match), float("-inf")
            )
            match_logp = torch.log_softmax(masked_match, dim=-1)
            match_pred = torch.argmax(masked_match, dim=-1)
            match_pred_log = match_logp[
                torch.arange(match_pred.shape[0], device=device),
                match_pred,
            ]
            token_pos[match_mask, -1] = match_pred
            occupied[match_mask, match_pred] = True

            log_logits[match_mask] = log_logits[match_mask] + match_pred_log

        return res, log_logits, token_pos

    def beam_search(
        self,
        G,
        res,
        token_pos,
        tokenizer,
        memory_symbol_idx,
        padding_idx,
        end_idx,
        beam=10,
        max_len=400,
        left_parenthesis_idx=-1,
        right_parenthesis_idx=-1,
    ):
        if (
            (left_parenthesis_idx != -1 and right_parenthesis_idx == -1)
            or (left_parenthesis_idx == -1 and right_parenthesis_idx != -1)
        ):
            raise ValueError(
                "The idx of left and right parenthesis should "
                + "be given at the same time"
            )

        memory, memory_padding = self.encode(G)
        device = memory.device
        bs = memory.shape[0]
        if res.shape != token_pos.shape:
            raise ValueError(
                "res and token_pos must have the same shape in beam_search,"
                f" got {tuple(res.shape)} vs {tuple(token_pos.shape)}"
            )

        if not torch.is_tensor(memory_symbol_idx):
            raise TypeError("memory_symbol_idx must be a torch.LongTensor")
        if memory_symbol_idx.dtype != torch.long:
            raise TypeError("memory_symbol_idx must be torch.long")
        if memory_symbol_idx.shape != memory_padding.shape:
            raise ValueError(
                "memory_symbol_idx shape must match memory padding shape, got "
                f"{tuple(memory_symbol_idx.shape)} vs"
                f" {tuple(memory_padding.shape)}"
            )

        belong = torch.arange(bs, device=device)
        log_logits = torch.zeros(bs, device=device)
        alive = torch.ones(bs, dtype=torch.bool, device=device)
        n_close = torch.zeros(bs, dtype=torch.long, device=device)
        occupied = torch.zeros(
            (bs, memory.shape[1]), dtype=torch.bool, device=device
        )

        for _ in range(max_len):
            invalid = torch.logical_and(
                torch.isinf(log_logits), log_logits < 0
            )
            valid = torch.logical_not(invalid)
            if not torch.any(valid).item():
                break
            if torch.any(torch.logical_not(valid)).item():
                res = res[valid]
                token_pos = token_pos[valid]
                belong = belong[valid]
                log_logits = log_logits[valid]
                alive = alive[valid]
                n_close = n_close[valid]
                occupied = occupied[valid]

            dead = torch.logical_not(alive)
            seq_cand, pos_cand, bel_cand = [], [], []
            log_cand, alive_cand, close_cand, occ_cand = [], [], [], []

            if torch.any(dead).item():
                n_dead = dead.sum().item()
                seq_cand.append(
                    torch.cat(
                        [
                            res[dead],
                            torch.full(
                                (n_dead, 1),
                                padding_idx,
                                dtype=torch.long,
                                device=device,
                            ),
                        ],
                        dim=-1,
                    )
                )
                pos_cand.append(
                    torch.cat(
                        [
                            token_pos[dead],
                            torch.ones(
                                (n_dead, 1), dtype=torch.long, device=device
                            ) * -1,
                        ],
                        dim=-1,
                    )
                )
                bel_cand.append(belong[dead])
                log_cand.append(log_logits[dead])
                alive_cand.append(torch.zeros(
                    n_dead, dtype=torch.bool, device=device))
                close_cand.append(n_close[dead])
                occ_cand.append(occupied[dead])

            if not torch.any(alive).item():
                res = torch.cat(seq_cand, dim=0)
                token_pos = torch.cat(pos_cand, dim=0)
                belong = torch.cat(bel_cand, dim=0)
                log_logits = torch.cat(log_cand, dim=0)
                alive = torch.cat(alive_cand, dim=0)
                n_close = torch.cat(close_cand, dim=0)
                occupied = torch.cat(occ_cand, dim=0)
            else:
                res_alive = res[alive]
                pos_alive = token_pos[alive]
                bel_alive = belong[alive]
                log_alive = log_logits[alive]
                close_alive = n_close[alive]
                occ_alive = occupied[alive]

                token_logits = self.decode_token_a_step(
                    memory=memory[bel_alive],
                    tgt=res_alive,
                    token_pos=pos_alive,
                    memory_padding=memory_padding[bel_alive],
                    tgt_mask=generate_square_subsequent_mask(
                        res_alive.shape[1], device
                    ),
                )
                token_logp = torch.log_softmax(token_logits, dim=-1)
                dup = min(token_logp.shape[-1], beam)
                top = torch.topk(token_logp, k=dup, dim=-1, largest=True)

                res_tok = torch.cat(
                    [
                        res_alive[:, None].repeat(1, dup, 1),
                        top.indices.unsqueeze(-1),
                    ],
                    dim=-1,
                ).reshape(-1, res_alive.shape[1] + 1)
                pos_tok = torch.cat(
                    [
                        pos_alive[:, None].repeat(1, dup, 1),
                        torch.ones(
                            (pos_alive.shape[0], dup, 1),
                            dtype=torch.long,
                            device=device,
                        ) * -1,
                    ],
                    dim=-1,
                ).reshape(-1, pos_alive.shape[1] + 1)
                bel_tok = bel_alive[:, None].repeat(1, dup).reshape(-1)
                log_tok = (log_alive[:, None] + top.values).reshape(-1)
                alive_tok = (top.indices != end_idx).reshape(-1)
                close_tok = close_alive[:, None].repeat(1, dup).reshape(-1)
                occ_tok = occ_alive[:, None].repeat(1, dup, 1).reshape(
                    -1, occ_alive.shape[1]
                )

                if left_parenthesis_idx != -1:
                    is_left = (top.indices ==
                               left_parenthesis_idx).long().reshape(-1)
                    is_right = (top.indices ==
                                right_parenthesis_idx).long().reshape(-1)
                    close_tok = close_tok + is_left - is_right

                last_token = res_tok[:, -1]
                atom_sym_idx = self._get_last_atom_sym_idx(
                    tokenizer, last_token, device=device
                )

                ended_mask = torch.logical_not(alive_tok)
                if torch.any(ended_mask).item():
                    pos_tok[ended_mask, -1] = -1
                    seq_cand.append(res_tok[ended_mask])
                    pos_cand.append(pos_tok[ended_mask])
                    bel_cand.append(bel_tok[ended_mask])
                    log_cand.append(log_tok[ended_mask])
                    alive_cand.append(alive_tok[ended_mask])
                    close_cand.append(close_tok[ended_mask])
                    occ_cand.append(occ_tok[ended_mask])

                atom_alive = torch.logical_and(alive_tok, atom_sym_idx != 0)
                non_atom_alive = torch.logical_and(
                    alive_tok, atom_sym_idx == 0)
                if torch.any(non_atom_alive).item():
                    pos_tok[non_atom_alive, -1] = -1
                    seq_cand.append(res_tok[non_atom_alive])
                    pos_cand.append(pos_tok[non_atom_alive])
                    bel_cand.append(bel_tok[non_atom_alive])
                    log_cand.append(log_tok[non_atom_alive])
                    alive_cand.append(alive_tok[non_atom_alive])
                    close_cand.append(close_tok[non_atom_alive])
                    occ_cand.append(occ_tok[non_atom_alive])

                if torch.any(atom_alive).item():
                    atom_rows = torch.where(atom_alive)[0]
                    eq_mask = self._build_eq_mask(
                        atom_sym_idx[atom_rows],
                        bel_tok[atom_rows],
                        memory_symbol_idx,
                        memory_padding,
                        occ_tok[atom_rows],
                    )
                    can_match = torch.any(eq_mask, dim=-1)

                    no_match_rows = atom_rows[torch.logical_not(can_match)]
                    if no_match_rows.numel() > 0:
                        pos_tok[no_match_rows, -1] = -2
                        seq_cand.append(res_tok[no_match_rows])
                        pos_cand.append(pos_tok[no_match_rows])
                        bel_cand.append(bel_tok[no_match_rows])
                        log_cand.append(log_tok[no_match_rows])
                        alive_cand.append(alive_tok[no_match_rows])
                        close_cand.append(close_tok[no_match_rows])
                        occ_cand.append(occ_tok[no_match_rows])

                    rem_rows = atom_rows[can_match]
                    if rem_rows.numel() > 0:
                        res_rem = res_tok[rem_rows]
                        pos_rem = pos_tok[rem_rows]
                        bel_rem = bel_tok[rem_rows]
                        log_rem = log_tok[rem_rows]
                        alive_rem = alive_tok[rem_rows]
                        close_rem = close_tok[rem_rows]
                        occ_rem = occ_tok[rem_rows]
                        eq_rem = eq_mask[can_match]

                        cls_logits = self.decode_cls_a_step(
                            memory=memory[bel_rem],
                            tgt=res_rem,
                            token_pos=pos_rem[:, :-1],
                            memory_padding=memory_padding[bel_rem],
                            tgt_mask=generate_square_subsequent_mask(
                                res_rem.shape[1], device
                            ),
                        )
                        cls_logp = torch.log_softmax(cls_logits, dim=-1)

                        cls_dup = 2
                        res_cls = res_rem[:, None].repeat(1, cls_dup, 1).reshape(
                            -1, res_rem.shape[1]
                        )
                        pos_cls = pos_rem[:, None].repeat(1, cls_dup, 1).reshape(
                            -1, pos_rem.shape[1]
                        )
                        bel_cls = bel_rem[:, None].repeat(
                            1, cls_dup).reshape(-1)
                        log_cls = (log_rem[:, None] +
                                   cls_logp[:, :2]).reshape(-1)
                        alive_cls = alive_rem[:, None].repeat(
                            1, cls_dup).reshape(-1)
                        close_cls = close_rem[:, None].repeat(
                            1, cls_dup).reshape(-1)
                        occ_cls = occ_rem[:, None].repeat(1, cls_dup, 1).reshape(
                            -1, occ_rem.shape[1]
                        )
                        eq_cls = eq_rem[:, None].repeat(1, cls_dup, 1).reshape(
                            -1, eq_rem.shape[1]
                        )
                        cls_idx = torch.arange(cls_dup, device=device)
                        cls_idx = cls_idx.unsqueeze(
                            0).repeat(res_rem.shape[0], 1)
                        cls_idx = cls_idx.reshape(-1)

                        cls_neg2 = cls_idx == 1
                        if torch.any(cls_neg2).item():
                            pos_cls[cls_neg2, -1] = -2
                            seq_cand.append(res_cls[cls_neg2])
                            pos_cand.append(pos_cls[cls_neg2])
                            bel_cand.append(bel_cls[cls_neg2])
                            log_cand.append(log_cls[cls_neg2])
                            alive_cand.append(alive_cls[cls_neg2])
                            close_cand.append(close_cls[cls_neg2])
                            occ_cand.append(occ_cls[cls_neg2])

                        cls_match = torch.logical_not(cls_neg2)
                        if torch.any(cls_match).item():
                            res_mt = res_cls[cls_match]
                            pos_mt = pos_cls[cls_match]
                            bel_mt = bel_cls[cls_match]
                            log_mt = log_cls[cls_match]
                            alive_mt = alive_cls[cls_match]
                            close_mt = close_cls[cls_match]
                            occ_mt = occ_cls[cls_match]
                            eq_mt = eq_cls[cls_match]

                            match_logits = self.decode_match_a_step(
                                memory=memory[bel_mt],
                                tgt=res_mt,
                                token_pos=pos_mt[:, :-1],
                                memory_padding=memory_padding[bel_mt],
                                tgt_mask=generate_square_subsequent_mask(
                                    res_mt.shape[1], device
                                ),
                            )
                            masked_match = match_logits.masked_fill(
                                torch.logical_not(eq_mt), float("-inf")
                            )
                            match_logp = torch.log_softmax(
                                masked_match, dim=-1)
                            mdup = min(masked_match.shape[-1], beam)
                            mtop = torch.topk(
                                match_logp, k=mdup, dim=-1, largest=True)

                            res_out = res_mt[:, None].repeat(1, mdup, 1).reshape(
                                -1, res_mt.shape[1]
                            )
                            pos_out = pos_mt[:, None].repeat(1, mdup, 1).reshape(
                                -1, pos_mt.shape[1]
                            )
                            bel_out = bel_mt[:, None].repeat(
                                1, mdup).reshape(-1)
                            log_out = (log_mt[:, None] +
                                       mtop.values).reshape(-1)
                            alive_out = alive_mt[:, None].repeat(
                                1, mdup).reshape(-1)
                            close_out = close_mt[:, None].repeat(
                                1, mdup).reshape(-1)
                            occ_out = occ_mt[:, None].repeat(1, mdup, 1).reshape(
                                -1, occ_mt.shape[1]
                            )

                            chosen = mtop.indices.reshape(-1)
                            pos_out[:, -1] = chosen
                            ridx = torch.arange(
                                occ_out.shape[0], device=device)
                            occ_out[ridx, chosen] = True

                            seq_cand.append(res_out)
                            pos_cand.append(pos_out)
                            bel_cand.append(bel_out)
                            log_cand.append(log_out)
                            alive_cand.append(alive_out)
                            close_cand.append(close_out)
                            occ_cand.append(occ_out)

                if len(seq_cand) == 0:
                    break
                res = torch.cat(seq_cand, dim=0)
                token_pos = torch.cat(pos_cand, dim=0)
                belong = torch.cat(bel_cand, dim=0)
                log_logits = torch.cat(log_cand, dim=0)
                alive = torch.cat(alive_cand, dim=0)
                n_close = torch.cat(close_cand, dim=0)
                occupied = torch.cat(occ_cand, dim=0)

            illegal = (n_close < 0) | ((~alive) & (n_close != 0))
            log_logits[illegal] = float("-inf")

            sort_out = torch.sort(log_logits, descending=True)
            order = sort_out.indices
            log_logits = sort_out.values
            res = res[order]
            token_pos = token_pos[order]
            belong = belong[order]
            n_close = n_close[order]
            alive = alive[order]
            occupied = occupied[order]

            topk_mask = generate_topk_mask(belong, bs, beam)
            log_logits = log_logits[topk_mask]
            res = res[topk_mask]
            token_pos = token_pos[topk_mask]
            belong = belong[topk_mask]
            n_close = n_close[topk_mask]
            alive = alive[topk_mask]
            occupied = occupied[topk_mask]

            if not torch.any(alive).item():
                break

        return res, log_logits, belong, token_pos
