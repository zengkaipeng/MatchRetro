from typing import Optional

import torch

from .decoder import (
    RoPETransformerDecoder,
    RoPETransformerDecoderLayer,
    select_kv_cache,
)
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

    def _compose_typed_token(self, token_ids: torch.Tensor, token_pos: torch.Tensor):
        tok_emb = self.word_emb(token_ids)
        type_emb = self._build_type_embedding(token_pos, dtype=tok_emb.dtype)
        return tok_emb + type_emb

    def _forward_token_step_kv(
        self,
        token_ids: torch.Tensor,
        token_pos: torch.Tensor,
        self_cache,
        memory_cache,
        memory_padding: torch.Tensor,
        memory_select_idx: torch.Tensor,
        step_idx: int,
    ):
        posed_tok = self._compose_typed_token(token_ids, token_pos)
        out_step, new_cache = self.decoder.forward_kv_cache(
            tgt=posed_tok,
            self_cache=self_cache,
            memory_cache=memory_cache,
            memory_key_padding_mask=memory_padding,
            memory_select_idx=memory_select_idx,
            step_idx=step_idx,
        )
        return out_step[:, -1], new_cache

    def _prefill_kv_hidden(
        self,
        res: torch.Tensor,
        token_pos: torch.Tensor,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
    ):
        memory_cache = self.decoder.build_memory_cache(memory)
        alive_cache = [None for _ in self.decoder.layers]
        alive_hidden = None
        init_idx = torch.arange(res.shape[0], device=res.device)
        for step_idx in range(res.shape[1]):
            tok_step = res[:, step_idx: step_idx + 1]
            pos_step = token_pos[:, step_idx: step_idx + 1]
            alive_hidden, alive_cache = self._forward_token_step_kv(
                token_ids=tok_step,
                token_pos=pos_step,
                self_cache=alive_cache,
                memory_cache=memory_cache,
                memory_padding=memory_padding,
                memory_select_idx=init_idx,
                step_idx=step_idx,
            )
        return memory_cache, alive_cache, alive_hidden

    def _replay_token_prefix_no_cache(
        self,
        res: torch.Tensor,
        token_pos: torch.Tensor,
        memory: torch.Tensor,
        memory_padding: torch.Tensor,
    ):
        if res.shape != token_pos.shape:
            raise ValueError(
                "res and token_pos must have the same shape in prefix replay, "
                f"got {tuple(res.shape)} vs {tuple(token_pos.shape)}"
            )

        memory_cache = self.decoder.build_memory_cache(memory)
        replay_cache = [None for _ in self.decoder.layers]
        replay_hidden = None
        replay_idx = torch.arange(res.shape[0], device=res.device)
        for step_idx in range(res.shape[1]):
            replay_hidden, replay_cache = self._forward_token_step_kv(
                token_ids=res[:, step_idx: step_idx + 1],
                token_pos=token_pos[:, step_idx: step_idx + 1],
                self_cache=replay_cache,
                memory_cache=memory_cache,
                memory_padding=memory_padding,
                memory_select_idx=replay_idx,
                step_idx=step_idx,
            )
        return memory_cache, replay_cache, replay_hidden

    def _recompute_token_hidden_no_cache(
        self,
        memory: torch.Tensor,
        res: torch.Tensor,
        token_pos: torch.Tensor,
        memory_padding: torch.Tensor,
    ):
        _, _, replay_hidden = self._replay_token_prefix_no_cache(
            res=res,
            token_pos=token_pos,
            memory=memory,
            memory_padding=memory_padding,
        )
        return replay_hidden

    def _recompute_cls_hidden_no_cache(
        self,
        memory: torch.Tensor,
        tgt: torch.Tensor,
        token_pos: torch.Tensor,
        memory_padding: torch.Tensor,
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
                "tgt length must be >= 2 for _recompute_cls_hidden_no_cache"
            )

        memory_cache, replay_cache, _ = self._replay_token_prefix_no_cache(
            res=tgt[:, :-1],
            token_pos=token_pos,
            memory=memory,
            memory_padding=memory_padding,
        )
        replay_idx = torch.arange(tgt.shape[0], device=tgt.device)
        cls_query = self.word_emb(tgt[:, -1:])
        cls_out, _ = self.decoder.forward_kv_cache(
            tgt=cls_query,
            self_cache=replay_cache,
            memory_cache=memory_cache,
            memory_key_padding_mask=memory_padding,
            memory_select_idx=replay_idx,
            step_idx=tgt.shape[1] - 1,
        )
        return cls_out[:, -1]

    def forward(
        self,
        G,
        tgt,
        token_pos,
        match_valid_mask=None,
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

        bs = right_seq.shape[0]
        num_memory = memory.shape[1]
        num_right_seq = right_seq.shape[1]
        cls_logits = self.cls_layer(right_seq)

        batch_idx = torch.arange(bs, device=right_seq.device)
        batch_idx = batch_idx.unsqueeze(1).expand(bs, num_right_seq)

        if match_valid_mask is None:
            match_valid_mask = torch.ones(
                (bs, num_right_seq), dtype=torch.bool, device=right_seq.device
            )
        else:
            if match_valid_mask.shape != (bs, num_right_seq):
                raise ValueError(
                    "match_valid_mask shape must be [bs, tgt_len-1], got "
                    f"{tuple(match_valid_mask.shape)} expected "
                    f"({bs}, {num_right_seq})"
                )
            if match_valid_mask.dtype != torch.bool:
                raise TypeError("match_valid_mask must be torch.bool")
            match_valid_mask = match_valid_mask.to(right_seq.device)

        if torch.any(match_valid_mask):
            match_batch_idx = batch_idx[match_valid_mask]

            right_valid = right_seq[match_valid_mask]
            memory_valid = memory[match_batch_idx]
            right_exp = right_valid.unsqueeze(1).expand(-1, num_memory, -1)
            pair_feat = torch.cat([right_exp, memory_valid], dim=-1)
            match_logits = self.matcher(pair_feat).squeeze(-1)
        else:
            match_logits = right_seq.new_empty((0, num_memory))
            match_batch_idx = torch.empty(
                0, dtype=torch.long, device=right_seq.device
            )

        return (
            token_logits,
            cls_logits,
            match_logits,
            match_batch_idx,
        )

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

    def _decode_cls_hidden_a_step(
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
        last_dec = dec_out[:, -1]
        cls_logits = self.cls_layer(last_dec)
        return cls_logits, last_dec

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

    @torch.no_grad()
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
        use_kv_cache=True,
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
        vocab_size = self.word_emb.num_embeddings
        vocab_ids = torch.arange(vocab_size, device=device, dtype=torch.long)
        vocab_atom_idx = tokenizer.find_atom_sym_from_token_id_1d(
            vocab_ids.tolist()
        )
        vocab_atom_idx = torch.LongTensor(vocab_atom_idx).to(device)
        if vocab_atom_idx.shape[0] != vocab_size:
            raise RuntimeError(
                "tokenizer atom-symbol mapping size mismatch with vocabulary"
            )

        if use_kv_cache:
            memory_cache, alive_cache, alive_hidden = self._prefill_kv_hidden(
                res=res,
                token_pos=token_pos,
                memory=memory,
                memory_padding=memory_padding,
            )
        else:
            memory_cache = None
            alive_cache = None
            alive_hidden = None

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
            new_pos = torch.ones((bs,), dtype=torch.long, device=device) * -1
            alive_mask = alive
            alive_idx = torch.where(alive_mask)[0]
            n_alive = alive_idx.shape[0]
            if use_kv_cache:
                if alive_hidden is None or alive_hidden.shape[0] != n_alive:
                    raise RuntimeError(
                        "decode_seq KV-cache state mismatch with alive "
                        "candidates."
                    )
                token_logits = self.out_layer(alive_hidden)
            else:
                token_hidden = self._recompute_token_hidden_no_cache(
                    memory=memory[alive_idx],
                    res=res[alive_idx],
                    token_pos=token_pos[alive_idx],
                    memory_padding=memory_padding[alive_idx],
                )
                token_logits = self.out_layer(token_hidden)
            token_logp = torch.log_softmax(token_logits, dim=-1)
            step_scores = token_logp.clone()
            cand_pos = torch.ones(
                (n_alive, vocab_size), dtype=torch.long, device=device
            ) * -1

            atom_idx = vocab_atom_idx.unsqueeze(0).expand(n_alive, -1)
            atom_cand = atom_idx != 0

            mem_sym = memory_symbol_idx[alive_idx]
            mem_pad = memory_padding[alive_idx]
            occ_alive = occupied[alive_idx]
            eq_mask = atom_idx.unsqueeze(-1) == mem_sym.unsqueeze(1)
            eq_mask = torch.logical_and(eq_mask, atom_idx.unsqueeze(-1) != 0)
            eq_mask = torch.logical_and(eq_mask, mem_sym.unsqueeze(1) != 0)
            eq_mask = torch.logical_and(
                eq_mask,
                torch.logical_not(mem_pad).unsqueeze(1)
            )
            eq_mask = torch.logical_and(
                eq_mask,
                torch.logical_not(occ_alive).unsqueeze(1)
            )
            has_eq = torch.any(eq_mask, dim=-1)
            no_valid_eq = torch.logical_and(atom_cand, torch.logical_not(has_eq))
            cand_pos[no_valid_eq] = -2

            cls_need = torch.logical_and(atom_cand, has_eq)
            cls_row, cls_col = torch.where(cls_need)
            if cls_row.numel() > 0:
                if use_kv_cache:
                    cls_cache = select_kv_cache(alive_cache, cls_row)
                    cls_token = vocab_ids[cls_col].unsqueeze(-1)
                    cls_query = self.word_emb(cls_token)
                    cls_out, _ = self.decoder.forward_kv_cache(
                        tgt=cls_query,
                        self_cache=cls_cache,
                        memory_cache=memory_cache,
                        memory_key_padding_mask=memory_padding,
                        memory_select_idx=alive_idx[cls_row],
                        step_idx=res.shape[1],
                    )
                    cls_last_hidden = cls_out[:, -1]
                    cls_logits = self.cls_layer(cls_last_hidden)
                else:
                    cls_tgt = torch.cat(
                        [
                            res[alive_idx[cls_row]],
                            vocab_ids[cls_col].unsqueeze(-1),
                        ],
                        dim=-1,
                    )
                    cls_last_hidden = self._recompute_cls_hidden_no_cache(
                        memory=memory[alive_idx[cls_row]],
                        tgt=cls_tgt,
                        token_pos=token_pos[alive_idx[cls_row]],
                        memory_padding=memory_padding[alive_idx[cls_row]],
                    )
                    cls_logits = self.cls_layer(cls_last_hidden)
                cls_prob = torch.softmax(cls_logits, dim=-1)
                cls_no_match = cls_prob[:, 1] > 0.5

                not_match_row = cls_row[cls_no_match]
                not_match_col = cls_col[cls_no_match]
                if not_match_row.numel() > 0:
                    cand_pos[not_match_row, not_match_col] = -2
                    step_scores[not_match_row, not_match_col] = (
                        step_scores[not_match_row, not_match_col]
                        + torch.log(cls_prob[cls_no_match, 1].clamp_min(1e-12))
                    )

                match_mask = torch.logical_not(cls_no_match)
                match_row = cls_row[match_mask]
                match_col = cls_col[match_mask]
                if match_row.numel() > 0:
                    if use_kv_cache:
                        match_hidden = cls_last_hidden[match_mask]
                        match_memory = memory[alive_idx[match_row]]
                        pair_feat = torch.cat(
                            [
                                match_hidden.unsqueeze(1).expand(
                                    -1, match_memory.shape[1], -1
                                ),
                                match_memory,
                            ],
                            dim=-1,
                        )
                        match_logits = self.matcher(pair_feat).squeeze(-1)
                    else:
                        match_hidden = cls_last_hidden[match_mask]
                        match_memory = memory[alive_idx[match_row]]
                        pair_feat = torch.cat(
                            [
                                match_hidden.unsqueeze(1).expand(
                                    -1, match_memory.shape[1], -1
                                ),
                                match_memory,
                            ],
                            dim=-1,
                        )
                        match_logits = self.matcher(pair_feat).squeeze(-1)
                    eq_match = eq_mask[match_row, match_col]
                    if torch.any(torch.logical_not(torch.any(eq_match, dim=-1))):
                        raise RuntimeError(
                            "decode_seq match stage got candidate with "
                            "no valid eq_match after cls filter."
                        )
                    masked_match_logits = match_logits.masked_fill(
                        torch.logical_not(eq_match), float("-inf")
                    )
                    match_logp = torch.log_softmax(masked_match_logits, dim=-1)
                    match_pred = torch.argmax(masked_match_logits, dim=-1)
                    cand_pos[match_row, match_col] = match_pred
                    step_scores[match_row, match_col] = (
                        step_scores[match_row, match_col]
                        + torch.log(
                            cls_prob[match_mask, 0].clamp_min(1e-12)
                        )
                        + match_logp[
                            torch.arange(
                                match_pred.shape[0], device=device
                            ),
                            match_pred,
                        ]
                    )

            best_col = torch.argmax(step_scores, dim=-1)
            best_token = vocab_ids[best_col]
            best_score = step_scores[
                torch.arange(n_alive, device=device), best_col
            ]
            best_pos = cand_pos[
                torch.arange(n_alive, device=device), best_col
            ]

            new_tokens[alive_idx] = best_token
            new_pos[alive_idx] = best_pos
            log_logits[alive_idx] = log_logits[alive_idx] + best_score

            res = torch.cat([res, new_tokens.unsqueeze(-1)], dim=-1)
            token_pos = torch.cat(
                [
                    token_pos, new_pos.unsqueeze(-1),
                ],
                dim=-1,
            )

            next_alive = torch.logical_and(alive, new_tokens != end_idx)
            matched = new_pos >= 0
            if torch.any(matched).item():
                occupied[matched, new_pos[matched]] = True
            if use_kv_cache:
                survive_in_alive = new_tokens[alive_idx] != end_idx
                if torch.any(survive_in_alive).item():
                    keep_local = torch.where(survive_in_alive)[0]
                    keep_global = alive_idx[keep_local]
                    keep_cache = select_kv_cache(alive_cache, keep_local)
                    keep_tok = new_tokens[keep_global].unsqueeze(-1)
                    keep_pos = new_pos[keep_global].unsqueeze(-1)
                    alive_hidden, alive_cache = self._forward_token_step_kv(
                        token_ids=keep_tok,
                        token_pos=keep_pos,
                        self_cache=keep_cache,
                        memory_cache=memory_cache,
                        memory_padding=memory_padding,
                        memory_select_idx=keep_global,
                        step_idx=res.shape[1] - 1,
                    )
                else:
                    alive_cache = [None for _ in self.decoder.layers]
                    alive_hidden = None
            alive = next_alive

        return res, log_logits, token_pos

    @torch.no_grad()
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
        beam_token=None,
        beam_match=5,
        max_len=400,
        left_parenthesis_idx=-1,
        right_parenthesis_idx=-1,
        use_kv_cache=True,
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
        if beam_token is None:
            beam_token = beam
        if beam_token <= 0:
            raise ValueError(f"beam_token should be positive, got {beam_token}")
        if beam_match <= 0:
            raise ValueError(f"beam_match should be positive, got {beam_match}")

        belong = torch.arange(bs, device=device)
        log_logits = torch.zeros(bs, device=device)
        alive = torch.ones(bs, dtype=torch.bool, device=device)
        n_close = torch.zeros(bs, dtype=torch.long, device=device)
        occupied = torch.zeros(
            (bs, memory.shape[1]), dtype=torch.bool, device=device
        )
        if use_kv_cache:
            memory_cache, alive_cache, alive_hidden = self._prefill_kv_hidden(
                res=res,
                token_pos=token_pos,
                memory=memory,
                memory_padding=memory_padding,
            )
        else:
            memory_cache = None
            alive_cache = None
            alive_hidden = None

        for _ in range(max_len):
            invalid = torch.logical_and(
                torch.isinf(log_logits), log_logits < 0
            )
            valid = torch.logical_not(invalid)
            if not torch.any(valid).item():
                break
            if torch.any(torch.logical_not(valid)).item():
                old_alive = alive.clone()
                if use_kv_cache and torch.any(old_alive).item():
                    keep_alive = valid[old_alive]
                    if torch.any(keep_alive).item():
                        alive_hidden = alive_hidden[keep_alive]
                        alive_cache = select_kv_cache(
                            alive_cache, torch.where(keep_alive)[0]
                        )
                    else:
                        alive_hidden = None
                        alive_cache = [None for _ in self.decoder.layers]
                res = res[valid]
                token_pos = token_pos[valid]
                belong = belong[valid]
                log_logits = log_logits[valid]
                alive = alive[valid]
                n_close = n_close[valid]
                occupied = occupied[valid]
            if not torch.any(alive).item():
                break

            dead = torch.logical_not(alive)
            seq_cand, pos_cand, bel_cand = [], [], []
            log_cand, alive_cand, close_cand, occ_cand = [], [], [], []
            ref_cand = []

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
                    n_dead, dtype=torch.bool, device=device
                ))
                close_cand.append(n_close[dead])
                occ_cand.append(occupied[dead])
                if use_kv_cache:
                    ref_cand.append(
                        torch.full((n_dead,), -1, dtype=torch.long, device=device)
                    )

            res_alive = res[alive]
            pos_alive = token_pos[alive]
            bel_alive = belong[alive]
            log_alive = log_logits[alive]
            close_alive = n_close[alive]
            occ_alive = occupied[alive]
            n_alive = res_alive.shape[0]
            if use_kv_cache:
                if alive_hidden is None or alive_hidden.shape[0] != n_alive:
                    raise RuntimeError(
                        "beam_search KV-cache state mismatch with alive "
                        "candidates."
                    )
                token_logits = self.out_layer(alive_hidden)
            else:
                token_hidden = self._recompute_token_hidden_no_cache(
                    memory=memory[bel_alive],
                    res=res_alive,
                    token_pos=pos_alive,
                    memory_padding=memory_padding[bel_alive],
                )
                token_logits = self.out_layer(token_hidden)
            token_logp = torch.log_softmax(token_logits, dim=-1)
            dup = min(token_logp.shape[-1], beam_token)
            top_res = torch.topk(token_logp, k=dup, dim=-1, largest=True)
            alive_row = torch.where(alive)[0]
            tok_parent_row = alive_row[:, None].expand(-1, dup).reshape(-1)
            tok_cache_ref = torch.arange(n_alive, device=device)[:, None]
            tok_cache_ref = tok_cache_ref.expand(-1, dup).reshape(-1)
            tok_next_token = top_res.indices.reshape(-1)
            tok_belong = bel_alive[:, None].expand(-1, dup).reshape(-1)
            tok_log = (log_alive[:, None] + top_res.values).reshape(-1)
            tok_alive = tok_next_token != end_idx
            is_left = (top_res.indices == left_parenthesis_idx).long()
            is_right = (top_res.indices == right_parenthesis_idx).long()
            tok_close = (
                close_alive[:, None] + is_left - is_right
            ).reshape(-1)

            last_token = tok_next_token
            atom_sym_idx = self._get_last_atom_sym_idx(
                tokenizer, last_token, device=device
            )

            skip_cls_match = torch.logical_or(
                torch.logical_not(tok_alive), atom_sym_idx == 0
            )
            if torch.any(skip_cls_match).item():
                skip_rows = torch.where(skip_cls_match)[0]
                skip_parent = tok_parent_row[skip_rows]
                seq_cand.append(
                    torch.cat(
                        [
                            res[skip_parent],
                            tok_next_token[skip_rows].unsqueeze(-1),
                        ],
                        dim=-1,
                    )
                )
                pos_cand.append(
                    torch.cat(
                        [
                            token_pos[skip_parent],
                            torch.ones(
                                (skip_rows.shape[0], 1),
                                dtype=torch.long,
                                device=device,
                            ) * -1,
                        ],
                        dim=-1,
                    )
                )
                bel_cand.append(tok_belong[skip_rows])
                log_cand.append(tok_log[skip_rows])
                alive_cand.append(tok_alive[skip_rows])
                close_cand.append(tok_close[skip_rows])
                occ_cand.append(occupied[skip_parent])
                ref_cand.append(tok_cache_ref[skip_rows])

            atom_alive = torch.logical_and(tok_alive, atom_sym_idx != 0)

            if torch.any(atom_alive).item():
                atom_rows = torch.where(atom_alive)[0]
                atom_parent = tok_parent_row[atom_rows]
                eq_mask = self._build_eq_mask(
                    atom_sym_idx[atom_rows],
                    tok_belong[atom_rows],
                    memory_symbol_idx,
                    memory_padding,
                    occupied[atom_parent],
                )
                can_match = torch.any(eq_mask, dim=-1)

                no_match_rows = atom_rows[torch.logical_not(can_match)]
                if no_match_rows.numel() > 0:
                    no_match_parent = tok_parent_row[no_match_rows]
                    seq_cand.append(
                        torch.cat(
                            [
                                res[no_match_parent],
                                tok_next_token[no_match_rows].unsqueeze(-1),
                            ],
                            dim=-1,
                        )
                    )
                    pos_cand.append(
                        torch.cat(
                            [
                                token_pos[no_match_parent],
                                torch.ones(
                                    (no_match_rows.shape[0], 1),
                                    dtype=torch.long,
                                    device=device,
                                ) * -2,
                            ],
                            dim=-1,
                        )
                    )
                    bel_cand.append(tok_belong[no_match_rows])
                    log_cand.append(tok_log[no_match_rows])
                    alive_cand.append(tok_alive[no_match_rows])
                    close_cand.append(tok_close[no_match_rows])
                    occ_cand.append(occupied[no_match_parent])
                    ref_cand.append(tok_cache_ref[no_match_rows])

                rem_rows = atom_rows[can_match]
                if rem_rows.numel() > 0:
                    rem_parent = tok_parent_row[rem_rows]
                    res_rem = torch.cat(
                        [
                            res[rem_parent],
                            tok_next_token[rem_rows].unsqueeze(-1),
                        ],
                        dim=-1,
                    )
                    pos_rem = torch.cat(
                        [
                            token_pos[rem_parent],
                            torch.ones(
                                (rem_rows.shape[0], 1),
                                dtype=torch.long,
                                device=device,
                            ) * -1,
                        ],
                        dim=-1,
                    )
                    bel_rem = tok_belong[rem_rows]
                    log_rem = tok_log[rem_rows]
                    alive_rem = tok_alive[rem_rows]
                    close_rem = tok_close[rem_rows]
                    occ_rem = occupied[rem_parent]
                    eq_rem = eq_mask[can_match]
                    rem_cache_ref = tok_cache_ref[rem_rows]
                    if use_kv_cache:
                        cache_rem = select_kv_cache(alive_cache, rem_cache_ref)
                        cls_query = self.word_emb(res_rem[:, -1:])
                        cls_out, _ = self.decoder.forward_kv_cache(
                            tgt=cls_query,
                            self_cache=cache_rem,
                            memory_cache=memory_cache,
                            memory_key_padding_mask=memory_padding,
                            memory_select_idx=bel_rem,
                            step_idx=res.shape[1],
                        )
                        cls_hidden = cls_out[:, -1]
                        cls_logits = self.cls_layer(cls_hidden)
                    else:
                        cls_hidden = self._recompute_cls_hidden_no_cache(
                            memory=memory[bel_rem],
                            tgt=res_rem,
                            token_pos=pos_rem[:, :-1],
                            memory_padding=memory_padding[bel_rem],
                        )
                        cls_logits = self.cls_layer(cls_hidden)
                    cls_logp = torch.log_softmax(cls_logits, dim=-1)

                    neg2_log = log_rem + cls_logp[:, 1]
                    seq_cand.append(res_rem)
                    pos_neg2 = pos_rem.clone()
                    pos_neg2[:, -1] = -2
                    pos_cand.append(pos_neg2)
                    bel_cand.append(bel_rem)
                    log_cand.append(neg2_log)
                    alive_cand.append(alive_rem)
                    close_cand.append(close_rem)
                    occ_cand.append(occ_rem)
                    ref_cand.append(rem_cache_ref)

                    res_mt = res_rem
                    pos_mt = pos_rem
                    bel_mt = bel_rem
                    log_mt = log_rem + cls_logp[:, 0]
                    alive_mt = alive_rem
                    close_mt = close_rem
                    occ_mt = occ_rem
                    eq_mt = eq_rem
                    ref_mt = rem_cache_ref
                    if res_mt.shape[0] > 0:
                        if use_kv_cache:
                            match_hidden = cls_hidden
                            mem_mt = memory[bel_mt]
                            pair_feat = torch.cat(
                                [
                                    match_hidden.unsqueeze(1).expand(
                                        -1, mem_mt.shape[1], -1
                                    ),
                                    mem_mt,
                                ],
                                dim=-1,
                            )
                            match_logits = self.matcher(pair_feat).squeeze(-1)
                        else:
                            match_hidden = cls_hidden
                            mem_mt = memory[bel_mt]
                            pair_feat = torch.cat(
                                [
                                    match_hidden.unsqueeze(1).expand(
                                        -1, mem_mt.shape[1], -1
                                    ),
                                    mem_mt,
                                ],
                                dim=-1,
                            )
                            match_logits = self.matcher(pair_feat).squeeze(-1)
                        masked_match = match_logits.masked_fill(
                            torch.logical_not(eq_mt), float("-inf")
                        )
                        match_logp = torch.log_softmax(masked_match, dim=-1)
                        mdup = min(masked_match.shape[-1], min(beam_match, beam))
                        mtop = torch.topk(
                            match_logp, k=mdup, dim=-1, largest=True
                        )
                        mt_parent = torch.arange(
                            res_mt.shape[0], device=device
                        )[:, None].expand(-1, mdup).reshape(-1)
                        chosen = mtop.indices.reshape(-1)
                        seq_cand.append(res_mt[mt_parent])
                        pos_out = pos_mt[mt_parent].clone()
                        pos_out[:, -1] = chosen
                        pos_cand.append(pos_out)
                        bel_cand.append(
                            bel_mt[:, None].expand(-1, mdup).reshape(-1)
                        )
                        log_cand.append(
                            (log_mt[:, None] + mtop.values).reshape(-1)
                        )
                        alive_cand.append(
                            alive_mt[:, None].expand(-1, mdup).reshape(-1)
                        )
                        close_cand.append(
                            close_mt[:, None].expand(-1, mdup).reshape(-1)
                        )
                        occ_out = occ_mt[mt_parent].clone()
                        occ_out[
                            torch.arange(occ_out.shape[0], device=device),
                            chosen,
                        ] = True
                        occ_cand.append(occ_out)
                        ref_cand.append(ref_mt[mt_parent])

            res = torch.cat(seq_cand, dim=0)
            token_pos = torch.cat(pos_cand, dim=0)
            belong = torch.cat(bel_cand, dim=0)
            log_logits = torch.cat(log_cand, dim=0)
            alive = torch.cat(alive_cand, dim=0)
            n_close = torch.cat(close_cand, dim=0)
            occupied = torch.cat(occ_cand, dim=0)
            if use_kv_cache:
                cache_ref = torch.cat(ref_cand, dim=0)

            unfinished_memory = torch.any(
                torch.logical_and(
                    torch.logical_not(occupied),
                    torch.logical_not(memory_padding[belong]),
                ),
                dim=-1,
            )
            illegal = (
                (n_close < 0)
                | ((~alive) & (n_close != 0))
                | ((~alive) & unfinished_memory)
            )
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
            if use_kv_cache:
                cache_ref = cache_ref[order]

            topk_mask = generate_topk_mask(belong, bs, beam)
            log_logits = log_logits[topk_mask]
            res = res[topk_mask]
            token_pos = token_pos[topk_mask]
            belong = belong[topk_mask]
            n_close = n_close[topk_mask]
            alive = alive[topk_mask]
            occupied = occupied[topk_mask]
            if use_kv_cache:
                cache_ref = cache_ref[topk_mask]

                if torch.any(alive).item():
                    ref_alive = cache_ref[alive]
                    if torch.any(ref_alive < 0).item():
                        raise RuntimeError(
                            "Invalid cache reference found for alive beam "
                            "candidate."
                        )
                    base_cache = select_kv_cache(alive_cache, ref_alive)
                    tok_alive = res[alive, -1:]
                    pos_alive_last = token_pos[alive, -1:]
                    alive_hidden, alive_cache = self._forward_token_step_kv(
                        token_ids=tok_alive,
                        token_pos=pos_alive_last,
                        self_cache=base_cache,
                        memory_cache=memory_cache,
                        memory_padding=memory_padding,
                        memory_select_idx=belong[alive],
                        step_idx=res.shape[1] - 1,
                    )
                else:
                    alive_hidden = None
                    alive_cache = [None for _ in self.decoder.layers]

            if not torch.any(alive).item():
                break

        return res, log_logits, belong, token_pos
