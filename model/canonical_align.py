from typing import Optional

import torch

from .decoder import (
    RoPETransformerDecoder,
    RoPETransformerDecoderLayer,
    select_kv_cache,
)
from .encoder import GATBase, GTS
from utils.tensor_utils import (
    generate_square_subsequent_mask,
    generate_topk_mask,
    graph2batch,
)


TOKEN_TYPE_ATOM = 0
TOKEN_TYPE_SYMBOL = 1
TOKEN_TYPE_LG = 2


class CanonicalAlign(torch.nn.Module):
    """Permutation-invariant graph-to-canonical-SMILES ablation model."""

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
        with_lg_modules: bool = True,
    ):
        super(CanonicalAlign, self).__init__()
        del max_len
        self.model = model
        self.dim = dim
        self.register_buffer(
            "_canonical_align_model",
            torch.tensor(1, dtype=torch.uint8),
        )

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
        self.with_lg_modules = bool(with_lg_modules)
        if self.with_lg_modules:
            self.lg_rep = torch.nn.Parameter(torch.randn(dim))
            self.cls_layer = torch.nn.Sequential(
                torch.nn.Linear(dim, dim),
                torch.nn.SiLU(),
                torch.nn.Linear(dim, 2),
            )

    def encode(self, graph):
        node_feats = self.encoder(graph)
        memory = graph2batch(node_feats, graph.batch_mask)
        padding_mask = torch.logical_not(graph.batch_mask)
        return memory, padding_mask

    def _add_type_embedding(self, token_embedding, token_type):
        if token_embedding.shape[:2] != token_type.shape:
            raise ValueError(
                "token embeddings and token_type must share [batch, length]"
            )
        if token_type.dtype != torch.long:
            raise TypeError("token_type must be a torch.long tensor")
        if torch.any((token_type < TOKEN_TYPE_ATOM) | (token_type > TOKEN_TYPE_LG)):
            raise ValueError("token_type values must be atom=0, symbol=1, or lg=2")
        if not self.with_lg_modules and torch.any(token_type == TOKEN_TYPE_LG):
            raise ValueError("LG token types require LG modules")

        symbol_mask = (token_type == TOKEN_TYPE_SYMBOL).unsqueeze(-1)
        type_embedding = (
            symbol_mask.to(token_embedding.dtype)
            * self.symbol_rep.to(token_embedding)
        )
        if self.with_lg_modules:
            lg_mask = (token_type == TOKEN_TYPE_LG).unsqueeze(-1)
            type_embedding = type_embedding + (
                lg_mask.to(token_embedding.dtype)
                * self.lg_rep.to(token_embedding)
            )
        return token_embedding + type_embedding

    def _compose_typed_token(self, token_ids, token_type):
        return self._add_type_embedding(self.word_emb(token_ids), token_type)

    def _forward_token_step_kv(
        self,
        token_ids,
        token_type,
        self_cache,
        memory_cache,
        memory_padding,
        memory_select_idx,
        step_idx,
    ):
        typed_token = self._compose_typed_token(token_ids, token_type)
        output, new_cache = self.decoder.forward_kv_cache(
            tgt=typed_token,
            self_cache=self_cache,
            memory_cache=memory_cache,
            memory_key_padding_mask=memory_padding,
            memory_select_idx=memory_select_idx,
            step_idx=step_idx,
        )
        return output[:, -1], new_cache

    def _prefill_kv_hidden(self, res, token_type, memory, memory_padding):
        memory_cache = self.decoder.build_memory_cache(memory)
        alive_cache = [None for _ in self.decoder.layers]
        alive_hidden = None
        memory_select_idx = torch.arange(res.shape[0], device=res.device)
        for step_idx in range(res.shape[1]):
            alive_hidden, alive_cache = self._forward_token_step_kv(
                token_ids=res[:, step_idx: step_idx + 1],
                token_type=token_type[:, step_idx: step_idx + 1],
                self_cache=alive_cache,
                memory_cache=memory_cache,
                memory_padding=memory_padding,
                memory_select_idx=memory_select_idx,
                step_idx=step_idx,
            )
        return memory_cache, alive_cache, alive_hidden

    def decode_token_a_step(
        self,
        memory,
        tgt,
        token_type,
        memory_padding=None,
        tgt_mask=None,
    ):
        if tgt.shape != token_type.shape:
            raise ValueError("tgt and token_type must have the same shape")
        typed_sequence = self._compose_typed_token(tgt, token_type)
        decoded = self.decoder(
            tgt=typed_sequence,
            memory=memory,
            tgt_mask=tgt_mask,
            memory_mask=None,
            tgt_key_padding_mask=None,
            memory_key_padding_mask=memory_padding,
            sep_idx=None,
        )
        return self.out_layer(decoded[:, -1])

    def decode_cls_a_step(
        self,
        memory,
        tgt,
        token_type,
        memory_padding=None,
        tgt_mask=None,
    ):
        if not self.with_lg_modules:
            raise RuntimeError("LG classification is disabled for this model")
        if tgt.ndim != 2 or token_type.ndim != 2:
            raise ValueError("tgt and token_type must be 2D tensors")
        if tgt.shape[0] != token_type.shape[0]:
            raise ValueError("tgt and token_type batch sizes must match")
        if token_type.shape[1] != tgt.shape[1] - 1:
            raise ValueError(
                "token_type must describe the typed prefix before the "
                "untyped classification candidate"
            )

        raw_sequence = self.word_emb(tgt)
        typed_prefix = self._add_type_embedding(
            raw_sequence[:, :-1], token_type
        )
        decoder_input = torch.cat(
            [typed_prefix, raw_sequence[:, -1:]], dim=1
        )
        decoded = self.decoder(
            tgt=decoder_input,
            memory=memory,
            tgt_mask=tgt_mask,
            memory_mask=None,
            tgt_key_padding_mask=None,
            memory_key_padding_mask=memory_padding,
            sep_idx=None,
        )
        return self.cls_layer(decoded[:, -1])

    @staticmethod
    def _get_atom_token_mask(tokenizer, token_ids, device):
        token_list = token_ids.detach().cpu().tolist()
        atom_indices = tokenizer.find_atom_sym_from_token_id_1d(token_list)
        return torch.tensor(atom_indices, device=device, dtype=torch.long) != 0

    def _beam_search_uses_lg(self):
        return self.with_lg_modules

    @torch.no_grad()
    def beam_search(
        self,
        graph,
        res,
        token_type,
        tokenizer,
        padding_idx,
        end_idx,
        beam=10,
        max_len=400,
        left_parenthesis_idx=-1,
        right_parenthesis_idx=-1,
        use_kv_cache=True,
    ):
        if res.shape != token_type.shape:
            raise ValueError("res and token_type must have the same shape")
        if (
            left_parenthesis_idx == -1
        ) != (right_parenthesis_idx == -1):
            raise ValueError(
                "left and right parenthesis indices must be provided together"
            )
        if tokenizer.token_to_atom is None:
            raise ValueError(
                "symbol/LG inference requires tokenizer.token_to_atom"
            )

        memory, memory_padding = self.encode(graph)
        batch_size, device = memory.shape[0], memory.device
        belong = torch.arange(batch_size, device=device)
        log_scores = torch.zeros(batch_size, device=device)
        alive = torch.ones(batch_size, dtype=torch.bool, device=device)
        open_parentheses = torch.zeros(
            batch_size, dtype=torch.long, device=device
        )

        if use_kv_cache:
            memory_cache, alive_cache, alive_hidden = self._prefill_kv_hidden(
                res, token_type, memory, memory_padding
            )
        else:
            memory_cache = None
            alive_cache = None
            alive_hidden = None

        for _ in range(max_len):
            valid = ~torch.isneginf(log_scores)
            if not torch.any(valid).item():
                break
            if not torch.all(valid).item():
                previous_alive = alive.clone()
                if use_kv_cache and torch.any(previous_alive).item():
                    keep_alive = valid[previous_alive]
                    if torch.any(keep_alive).item():
                        alive_hidden = alive_hidden[keep_alive]
                        alive_cache = select_kv_cache(
                            alive_cache, torch.where(keep_alive)[0]
                        )
                    else:
                        alive_hidden = None
                        alive_cache = [None for _ in self.decoder.layers]
                res = res[valid]
                token_type = token_type[valid]
                belong = belong[valid]
                log_scores = log_scores[valid]
                alive = alive[valid]
                open_parentheses = open_parentheses[valid]
            if not torch.any(alive).item():
                break

            candidate_parent = []
            candidate_token = []
            candidate_type = []
            candidate_belong = []
            candidate_score = []
            candidate_alive = []
            candidate_parentheses = []
            candidate_cache_ref = []

            dead_rows = torch.where(~alive)[0]
            if dead_rows.numel() > 0:
                dead_count = dead_rows.shape[0]
                candidate_parent.append(dead_rows)
                candidate_token.append(torch.full(
                    (dead_count,), padding_idx, dtype=torch.long, device=device
                ))
                candidate_type.append(torch.full(
                    (dead_count,), TOKEN_TYPE_SYMBOL,
                    dtype=torch.long, device=device
                ))
                candidate_belong.append(belong[dead_rows])
                candidate_score.append(log_scores[dead_rows])
                candidate_alive.append(torch.zeros(
                    dead_count, dtype=torch.bool, device=device
                ))
                candidate_parentheses.append(open_parentheses[dead_rows])
                if use_kv_cache:
                    candidate_cache_ref.append(torch.full(
                        (dead_count,), -1, dtype=torch.long, device=device
                    ))

            alive_rows = torch.where(alive)[0]
            alive_res = res[alive]
            alive_types = token_type[alive]
            alive_belong = belong[alive]
            alive_scores = log_scores[alive]
            alive_parentheses = open_parentheses[alive]
            alive_count = alive_res.shape[0]

            if use_kv_cache:
                if alive_hidden is None or alive_hidden.shape[0] != alive_count:
                    raise RuntimeError(
                        "symbol/LG beam-search KV-cache state mismatch"
                    )
                token_logits = self.out_layer(alive_hidden)
            else:
                token_mask = generate_square_subsequent_mask(
                    alive_res.shape[1], device=device
                )
                token_logits = self.decode_token_a_step(
                    memory=memory[alive_belong],
                    tgt=alive_res,
                    token_type=alive_types,
                    memory_padding=memory_padding[alive_belong],
                    tgt_mask=token_mask,
                )

            token_logp = torch.log_softmax(token_logits, dim=-1)
            token_branches = min(token_logp.shape[-1], beam)
            top_tokens = torch.topk(
                token_logp, k=token_branches, dim=-1, largest=True
            )
            token_parent_local = torch.arange(
                alive_count, device=device
            )[:, None].expand(-1, token_branches).reshape(-1)
            token_parent = alive_rows[token_parent_local]
            next_token = top_tokens.indices.reshape(-1)
            next_belong = alive_belong[:, None].expand(
                -1, token_branches
            ).reshape(-1)
            next_score = (
                alive_scores[:, None] + top_tokens.values
            ).reshape(-1)
            next_alive = next_token != end_idx
            next_parentheses = (
                alive_parentheses[:, None]
                + (top_tokens.indices == left_parenthesis_idx).long()
                - (top_tokens.indices == right_parenthesis_idx).long()
            ).reshape(-1)
            token_cache_ref = token_parent_local

            atom_mask = torch.logical_and(
                next_alive,
                self._get_atom_token_mask(tokenizer, next_token, device),
            )
            symbol_rows = torch.where(~atom_mask)[0]
            if symbol_rows.numel() > 0:
                symbol_count = symbol_rows.shape[0]
                candidate_parent.append(token_parent[symbol_rows])
                candidate_token.append(next_token[symbol_rows])
                candidate_type.append(torch.full(
                    (symbol_count,), TOKEN_TYPE_SYMBOL,
                    dtype=torch.long, device=device
                ))
                candidate_belong.append(next_belong[symbol_rows])
                candidate_score.append(next_score[symbol_rows])
                candidate_alive.append(next_alive[symbol_rows])
                candidate_parentheses.append(next_parentheses[symbol_rows])
                if use_kv_cache:
                    candidate_cache_ref.append(
                        token_cache_ref[symbol_rows]
                    )

            atom_rows = torch.where(atom_mask)[0]
            if atom_rows.numel() > 0:
                atom_parent = token_parent[atom_rows]
                atom_token = next_token[atom_rows]
                atom_belong = next_belong[atom_rows]
                atom_base_score = next_score[atom_rows]
                atom_alive = next_alive[atom_rows]
                atom_parentheses = next_parentheses[atom_rows]
                atom_cache_ref = token_cache_ref[atom_rows]

                if not self._beam_search_uses_lg():
                    candidate_parent.append(atom_parent)
                    candidate_token.append(atom_token)
                    candidate_type.append(torch.full_like(
                        atom_token, TOKEN_TYPE_ATOM
                    ))
                    candidate_belong.append(atom_belong)
                    candidate_score.append(atom_base_score)
                    candidate_alive.append(atom_alive)
                    candidate_parentheses.append(atom_parentheses)
                    if use_kv_cache:
                        candidate_cache_ref.append(atom_cache_ref)
                else:
                    if use_kv_cache:
                        cls_cache = select_kv_cache(
                            alive_cache, atom_cache_ref
                        )
                        cls_output, _ = self.decoder.forward_kv_cache(
                            tgt=self.word_emb(atom_token).unsqueeze(1),
                            self_cache=cls_cache,
                            memory_cache=memory_cache,
                            memory_key_padding_mask=memory_padding,
                            memory_select_idx=atom_belong,
                            step_idx=res.shape[1],
                        )
                        cls_logits = self.cls_layer(cls_output[:, -1])
                    else:
                        cls_res = torch.cat(
                            [res[atom_parent], atom_token.unsqueeze(1)], dim=1
                        )
                        cls_mask = generate_square_subsequent_mask(
                            cls_res.shape[1], device=device
                        )
                        cls_logits = self.decode_cls_a_step(
                            memory=memory[atom_belong],
                            tgt=cls_res,
                            token_type=token_type[atom_parent],
                            memory_padding=memory_padding[atom_belong],
                            tgt_mask=cls_mask,
                        )

                    cls_logp = torch.log_softmax(cls_logits, dim=-1)
                    class_count = cls_logp.shape[-1]
                    if class_count != 2:
                        raise RuntimeError(
                            "symbol/LG classifier must output exactly two "
                            "classes"
                        )
                    class_parent = torch.arange(
                        atom_rows.shape[0], device=device
                    )[:, None].expand(-1, class_count).reshape(-1)
                    class_ids = torch.arange(
                        class_count, device=device
                    )[None, :].expand(atom_rows.shape[0], -1).reshape(-1)
                    class_types = torch.where(
                        class_ids == 0,
                        torch.full_like(class_ids, TOKEN_TYPE_ATOM),
                        torch.full_like(class_ids, TOKEN_TYPE_LG),
                    )
                    candidate_parent.append(atom_parent[class_parent])
                    candidate_token.append(atom_token[class_parent])
                    candidate_type.append(class_types)
                    candidate_belong.append(atom_belong[class_parent])
                    candidate_score.append(
                        atom_base_score[class_parent]
                        + cls_logp.reshape(-1)
                    )
                    candidate_alive.append(atom_alive[class_parent])
                    candidate_parentheses.append(
                        atom_parentheses[class_parent]
                    )
                    if use_kv_cache:
                        candidate_cache_ref.append(
                            atom_cache_ref[class_parent]
                        )

            candidate_parent = torch.cat(candidate_parent)
            candidate_token = torch.cat(candidate_token)
            candidate_type = torch.cat(candidate_type)
            belong = torch.cat(candidate_belong)
            log_scores = torch.cat(candidate_score)
            alive = torch.cat(candidate_alive)
            open_parentheses = torch.cat(candidate_parentheses)
            if use_kv_cache:
                cache_ref = torch.cat(candidate_cache_ref)

            illegal = (open_parentheses < 0) | (
                (~alive) & (open_parentheses != 0)
            )
            log_scores[illegal] = float("-inf")

            order = torch.argsort(log_scores, descending=True)
            log_scores = log_scores[order]
            candidate_parent = candidate_parent[order]
            candidate_token = candidate_token[order]
            candidate_type = candidate_type[order]
            belong = belong[order]
            alive = alive[order]
            open_parentheses = open_parentheses[order]
            if use_kv_cache:
                cache_ref = cache_ref[order]

            topk_mask = generate_topk_mask(belong, batch_size, beam)
            log_scores = log_scores[topk_mask]
            candidate_parent = candidate_parent[topk_mask]
            candidate_token = candidate_token[topk_mask]
            candidate_type = candidate_type[topk_mask]
            belong = belong[topk_mask]
            alive = alive[topk_mask]
            open_parentheses = open_parentheses[topk_mask]
            if use_kv_cache:
                cache_ref = cache_ref[topk_mask]

            res = torch.cat(
                [res[candidate_parent], candidate_token.unsqueeze(1)], dim=1
            )
            token_type = torch.cat(
                [
                    token_type[candidate_parent],
                    candidate_type.unsqueeze(1),
                ],
                dim=1,
            )

            if use_kv_cache:
                if torch.any(alive).item():
                    alive_cache_ref = cache_ref[alive]
                    if torch.any(alive_cache_ref < 0).item():
                        raise RuntimeError(
                            "invalid cache reference for an alive beam"
                        )
                    base_cache = select_kv_cache(
                        alive_cache, alive_cache_ref
                    )
                    alive_hidden, alive_cache = self._forward_token_step_kv(
                        token_ids=res[alive, -1:],
                        token_type=token_type[alive, -1:],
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

        return res, log_scores, belong, token_type

    def forward(
        self,
        graph,
        tgt,
        token_type,
        tgt_mask=None,
        tgt_key_padding_mask=None,
    ):
        if tgt.shape != token_type.shape:
            raise ValueError(
                f"tgt and token_type must have the same shape, got "
                f"{tuple(tgt.shape)} vs {tuple(token_type.shape)}"
            )
        if tgt.shape[1] < 2:
            raise ValueError("tgt length must be at least 2")

        memory, memory_padding = self.encode(graph)
        sequence = self.word_emb(tgt)
        typed_sequence = self._add_type_embedding(sequence, token_type)
        sequence_length = typed_sequence.shape[1]

        decoder_input = torch.cat(
            [
                typed_sequence[:, :sequence_length - 1],
                sequence[:, 1:],
            ],
            dim=1,
        )
        if tgt_key_padding_mask is None:
            decoder_padding = None
        else:
            decoder_padding = torch.cat(
                [
                    tgt_key_padding_mask[:, :sequence_length - 1],
                    tgt_key_padding_mask[:, 1:],
                ],
                dim=1,
            )

        decoded = self.decoder(
            tgt=decoder_input,
            memory=memory,
            tgt_mask=tgt_mask,
            memory_mask=None,
            tgt_key_padding_mask=decoder_padding,
            memory_key_padding_mask=memory_padding,
            sep_idx=sequence_length - 1,
            start_idx=1,
        )
        token_hidden = decoded[:, :sequence_length - 1]
        cls_hidden = decoded[:, sequence_length - 1:]
        return self.out_layer(token_hidden), self.cls_layer(cls_hidden)
