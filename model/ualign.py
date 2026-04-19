from typing import Optional

import torch

from .decoder import (
    CachedTransformerDecoder,
    CachedTransformerDecoderLayer,
    select_kv_cache,
)
from .encoder import GATBase, GTS
from .shared_layers import PositionalEncoding
from utils.tensor_utils import (
    graph2batch, generate_topk_mask
)


class UAlign(torch.nn.Module):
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
        super(UAlign, self).__init__()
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
            emb_size=dim, dropout=dropout, maxlen=max_len)

        decoder_layer_module = CachedTransformerDecoderLayer(
            d_model=dim,
            nhead=n_heads,
            dim_feedforward=2 * dim,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder = CachedTransformerDecoder(
            decoder_layer=decoder_layer_module,
            num_layers=decoder_layer,
        )

    def encode(self, G):
        node_feats = self.encoder(G)
        batched_node_feats = graph2batch(node_feats, G.batch_mask)
        batched_node_feats = self.pe(batched_node_feats)
        padding_mask = torch.logical_not(G.batch_mask)
        return batched_node_feats, padding_mask

    def decode_a_step(
        self,
        memory,
        seq,
        tgt_mask=None,
        memory_key_padding_mask=None,
        tgt_key_padding_mask=None,
    ):
        seq_emb = self.pe(self.word_emb(seq))
        seq = self.decoder(
            tgt=seq_emb,
            memory=memory,
            tgt_mask=tgt_mask,
            memory_mask=None,
            memory_key_padding_mask=memory_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        return self.out_layer(seq)

    def forward(self, G, tgt, tgt_mask=None, tgt_key_padding_mask=None):
        memory, memory_pad = self.encode(G)
        return self.decode_a_step(
            memory=memory,
            seq=tgt,
            tgt_mask=tgt_mask,
            memory_key_padding_mask=memory_pad,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )

    def _embed_last_step(self, token_ids, step_idx):
        x = self.word_emb(token_ids)
        pos = self.pe.pos_embedding[step_idx: step_idx + 1].to(x)
        return self.pe.dropout(x + pos)

    def _decode_last_step_kv(
        self,
        token_ids,
        step_idx,
        self_cache,
        memory_cache,
        memory_padding,
        memory_select_idx,
    ):
        x = self._embed_last_step(
            token_ids=token_ids.contiguous(),
            step_idx=step_idx,
        )
        out, new_cache = self.decoder.forward_kv_cache(
            x=x,
            self_cache=self_cache,
            memory_cache=memory_cache,
            memory_key_padding_mask=memory_padding,
            memory_select_idx=memory_select_idx,
        )
        return out[:, -1], new_cache

    def _recompute_last_hidden_no_cache(
        self,
        memory,
        seq,
        memory_padding,
    ):
        memory_cache = self.decoder.build_memory_cache(memory)
        replay_cache = [None for _ in self.decoder.layers]
        last_hidden = None
        replay_idx = torch.arange(seq.shape[0], device=seq.device)
        for step_idx in range(seq.shape[1]):
            last_hidden, replay_cache = self._decode_last_step_kv(
                token_ids=seq[:, step_idx: step_idx + 1],
                step_idx=step_idx,
                self_cache=replay_cache,
                memory_cache=memory_cache,
                memory_padding=memory_padding,
                memory_select_idx=replay_idx,
            )
        return last_hidden

    @torch.no_grad()
    def decode_seq(
        self,
        G,
        res,
        padding_idx,
        end_idx,
        max_len=400,
        use_kv_cache=True,
    ):
        memory, memory_padding = self.encode(G)
        bs, device = memory.shape[0], memory.device
        log_logits = torch.zeros(bs, device=device)
        alive = torch.ones(bs, dtype=torch.bool, device=device)
        if use_kv_cache:
            memory_cache = self.decoder.build_memory_cache(memory)
            alive_cache = [None for _ in self.decoder.layers]
        else:
            memory_cache = None
            alive_cache = None

        for _ in range(max_len):
            if not torch.any(alive).item():
                break

            alive_idx = torch.where(alive)[0]
            if use_kv_cache:
                last_hidden, alive_cache = self._decode_last_step_kv(
                    token_ids=res[alive, -1:],
                    step_idx=res.shape[1] - 1,
                    self_cache=alive_cache,
                    memory_cache=memory_cache,
                    memory_padding=memory_padding,
                    memory_select_idx=alive_idx,
                )
                token_logits = self.out_layer(last_hidden)
            else:
                last_hidden = self._recompute_last_hidden_no_cache(
                    memory=memory[alive_idx],
                    seq=res[alive_idx],
                    memory_padding=memory_padding[alive_idx],
                )
                token_logits = self.out_layer(last_hidden)
            out = torch.log_softmax(token_logits, dim=-1)
            pred = torch.argmax(out, dim=-1)
            pred_log = out[torch.arange(pred.shape[0], device=device), pred]

            to_pad = torch.full(
                (bs,), padding_idx, dtype=torch.long, device=device
            )
            to_pad[alive] = pred
            res = torch.cat([res, to_pad.unsqueeze(-1)], dim=-1)

            log_add = torch.zeros(bs, device=device)
            log_add[alive] = pred_log
            log_logits = log_logits + log_add

            next_alive = alive.clone()
            next_alive[alive] = pred != end_idx
            alive = next_alive
            if use_kv_cache:
                keep_alive = pred != end_idx
                if torch.any(keep_alive).item():
                    alive_cache = select_kv_cache(
                        alive_cache, torch.where(keep_alive)[0]
                    )
                else:
                    alive_cache = [None for _ in self.decoder.layers]

        return res, log_logits

    @torch.no_grad()
    def beam_search(
        self,
        G,
        res,
        padding_idx,
        end_idx,
        beam=10,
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
        bs, device = memory.shape[0], memory.device
        log_logits = torch.zeros(bs, device=device)
        belong = torch.arange(0, bs, device=device)
        n_close = torch.zeros(bs, dtype=torch.long, device=device)
        alive = torch.ones(bs, dtype=bool, device=device)
        if use_kv_cache:
            memory_cache = self.decoder.build_memory_cache(memory)
            alive_cache = [None for _ in self.decoder.layers]
        else:
            memory_cache = None
            alive_cache = None

        for _ in range(max_len):
            dead = torch.logical_not(alive)
            n_alive, n_dead = alive.sum().item(), dead.sum().item()

            if n_alive == 0:
                break

            cand_base_row, cand_next_token = [], []
            bel_cand, log_cand = [], []
            close_cand, alive_cand = [], []
            cache_ref = []

            if n_dead > 0:
                dead_row = torch.where(dead)[0]
                cand_base_row.append(dead_row)
                cand_next_token.append(torch.full(
                    (n_dead,), padding_idx, dtype=torch.long, device=device
                ))
                bel_cand.append(belong[dead_row])
                log_cand.append(log_logits[dead_row])
                close_cand.append(n_close[dead_row])
                alive_cand.append(torch.zeros(n_dead, dtype=bool, device=device))
                if use_kv_cache:
                    cache_ref.append(
                        torch.full((n_dead,), -1, dtype=torch.long, device=device)
                    )

            n_close_alive = n_close[alive]
            res_alive = res[alive]
            log_alive = log_logits[alive]
            bel_alive = belong[alive]

            if use_kv_cache:
                last_hidden, alive_cache = self._decode_last_step_kv(
                    token_ids=res_alive[:, -1:],
                    step_idx=res.shape[1] - 1,
                    self_cache=alive_cache,
                    memory_cache=memory_cache,
                    memory_padding=memory_padding,
                    memory_select_idx=bel_alive,
                )
                token_logits = self.out_layer(last_hidden)
            else:
                last_hidden = self._recompute_last_hidden_no_cache(
                    memory=memory[bel_alive],
                    seq=res_alive,
                    memory_padding=memory_padding[bel_alive],
                )
                token_logits = self.out_layer(last_hidden)
            rc_out = torch.log_softmax(token_logits, dim=-1)

            dup = min(rc_out.shape[-1], beam)
            top_res = torch.topk(rc_out, k=dup, dim=-1, largest=True)
            alive_row = torch.where(alive)[0]
            next_token = top_res.indices.reshape(-1)
            cand_base_row.append(
                alive_row[:, None].expand(-1, dup).reshape(-1)
            )
            cand_next_token.append(next_token)
            bel_cand.append(
                bel_alive[:, None].expand(-1, dup).reshape(-1)
            )
            log_cand.append(
                (log_alive[:, None] + top_res.values).reshape(-1)
            )
            is_left = (top_res.indices == left_parenthesis_idx).long()
            is_right = (top_res.indices == right_parenthesis_idx).long()
            close_cand.append(
                (n_close_alive[:, None] + is_left - is_right).reshape(-1)
            )
            alive_cand.append((next_token != end_idx))
            if use_kv_cache:
                cache_ref.append(
                    torch.arange(n_alive, device=device)[:, None]
                    .expand(-1, dup)
                    .reshape(-1)
                )

            cand_base_row = torch.cat(cand_base_row, dim=0)
            cand_next_token = torch.cat(cand_next_token, dim=0)
            belong = torch.cat(bel_cand, dim=0)
            log_logits = torch.cat(log_cand, dim=0)
            n_close = torch.cat(close_cand, dim=0)
            alive = torch.cat(alive_cand, dim=0)
            if use_kv_cache:
                cache_ref = torch.cat(cache_ref, dim=0)

            illegal = (n_close < 0) | ((~alive) & (n_close != 0))
            log_logits[illegal] = float("-inf")

            sort_out = torch.sort(log_logits, descending=True)
            order = sort_out.indices
            log_logits = sort_out.values
            cand_base_row = cand_base_row[order]
            cand_next_token = cand_next_token[order]
            belong = belong[order]
            n_close = n_close[order]
            alive = alive[order]
            if use_kv_cache:
                cache_ref = cache_ref[order]

            topk_mask = generate_topk_mask(belong, bs, beam)
            log_logits = log_logits[topk_mask]
            cand_base_row = cand_base_row[topk_mask]
            cand_next_token = cand_next_token[topk_mask]
            belong = belong[topk_mask]
            n_close = n_close[topk_mask]
            alive = alive[topk_mask]
            if use_kv_cache:
                cache_ref = cache_ref[topk_mask]

            res = torch.cat(
                [res[cand_base_row], cand_next_token.unsqueeze(-1)], dim=-1
            )

            if use_kv_cache:
                if torch.any(alive).item():
                    alive_cache_idx = cache_ref[alive]
                    if torch.any(alive_cache_idx < 0).item():
                        raise RuntimeError(
                            "Invalid cache reference found for alive beam "
                            "candidate."
                        )
                    alive_cache = select_kv_cache(alive_cache, alive_cache_idx)
                else:
                    alive_cache = [None for _ in self.decoder.layers]

            if not torch.any(alive).item():
                break

        return res, log_logits, belong
