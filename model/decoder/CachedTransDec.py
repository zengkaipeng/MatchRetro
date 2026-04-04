from typing import Optional, Tuple

import torch
import torch.nn.functional as F


class CachedTransformerDecoderLayer(torch.nn.TransformerDecoderLayer):
    @staticmethod
    def _split_heads(x: torch.Tensor, num_heads: int):
        bs, seq_len, dim = x.shape
        head_dim = dim // num_heads
        x = x.view(bs, seq_len, num_heads, head_dim)
        return x.permute(0, 2, 1, 3).contiguous()

    @staticmethod
    def _merge_heads(x: torch.Tensor):
        bs, num_heads, seq_len, head_dim = x.shape
        x = x.permute(0, 2, 1, 3).contiguous()
        return x.view(bs, seq_len, num_heads * head_dim)

    @staticmethod
    def _project_q_only(mha, query: torch.Tensor):
        dim = mha.embed_dim
        wq = mha.in_proj_weight[:dim]
        bq = None if mha.in_proj_bias is None else mha.in_proj_bias[:dim]
        q = F.linear(query, wq, bq)
        return CachedTransformerDecoderLayer._split_heads(q, mha.num_heads)

    @staticmethod
    def _project_kv_for_cache(mha, x: torch.Tensor):
        # x: [bs, src_len, dim] -> cache: [bs, heads, src_len, head_dim]
        dim = mha.embed_dim
        wk = mha.in_proj_weight[dim: 2 * dim]
        wv = mha.in_proj_weight[2 * dim:]
        if mha.in_proj_bias is None:
            bk = bv = None
        else:
            bk = mha.in_proj_bias[dim: 2 * dim]
            bv = mha.in_proj_bias[2 * dim:]
        k_proj = F.linear(x, wk, bk)
        v_proj = F.linear(x, wv, bv)
        k = CachedTransformerDecoderLayer._split_heads(k_proj, mha.num_heads)
        v = CachedTransformerDecoderLayer._split_heads(v_proj, mha.num_heads)
        return k, v

    @staticmethod
    def _project_step_kv_for_cache(mha, x: torch.Tensor):
        # x: [bs, 1, dim] -> [bs, heads, 1, head_dim]
        dim = mha.embed_dim
        wk = mha.in_proj_weight[dim: 2 * dim]
        wv = mha.in_proj_weight[2 * dim:]
        if mha.in_proj_bias is None:
            bk = bv = None
        else:
            bk = mha.in_proj_bias[dim: 2 * dim]
            bv = mha.in_proj_bias[2 * dim:]
        k_proj = F.linear(x, wk, bk)
        v_proj = F.linear(x, wv, bv)
        k = CachedTransformerDecoderLayer._split_heads(k_proj, mha.num_heads)
        v = CachedTransformerDecoderLayer._split_heads(v_proj, mha.num_heads)
        return k, v

    @staticmethod
    def _to_batch_first(x: torch.Tensor, batch_first: bool):
        return x if batch_first else x.transpose(0, 1).contiguous()

    @staticmethod
    def _from_batch_first(x: torch.Tensor, batch_first: bool):
        return x if batch_first else x.transpose(0, 1).contiguous()

    @staticmethod
    def _mha_with_static_kv(
        mha,
        query: torch.Tensor,
        static_k: torch.Tensor,
        static_v: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        training: bool = False,
    ):
        if mha.add_zero_attn or mha.bias_k is not None or mha.bias_v is not None:
            raise NotImplementedError(
                "KV-cache path does not support add_zero_attn/bias_k/bias_v."
            )
        q = CachedTransformerDecoderLayer._project_q_only(mha, query)
        bs = query.shape[0]
        src_len = static_k.shape[2]

        attn_mask = None
        if key_padding_mask is not None:
            attn_mask = torch.zeros(
                (bs, 1, 1, src_len), dtype=q.dtype, device=q.device
            )
            attn_mask = attn_mask.masked_fill(
                key_padding_mask[:, None, None, :], float("-inf")
            )
        dropout_p = mha.dropout if training else 0.0
        out = F.scaled_dot_product_attention(
            q,
            static_k,
            static_v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=False,
        )
        out = CachedTransformerDecoderLayer._merge_heads(out)
        return mha.out_proj(out)

    def project_memory_kv_cache(self, memory: torch.Tensor):
        memory_bf = self._to_batch_first(
            memory, batch_first=self.self_attn.batch_first
        )
        return self._project_kv_for_cache(self.multihead_attn, memory_bf)

    def forward_kv_cache(
        self,
        x: torch.Tensor,
        self_cache: Optional[Tuple[torch.Tensor, torch.Tensor]],
        memory_k: torch.Tensor,
        memory_v: torch.Tensor,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ):
        batch_first = self.self_attn.batch_first
        x_bf = self._to_batch_first(x, batch_first=batch_first)
        if x_bf.shape[1] != 1:
            raise ValueError(
                f"forward_kv_cache expects one-step input, got {tuple(x.shape)}"
            )

        sa = self.self_attn
        ca = self.multihead_attn
        train_flag = self.training

        if self.norm_first:
            x1 = self.norm1(x_bf)
            k_new, v_new = self._project_step_kv_for_cache(sa, x1)
            if self_cache is None:
                k_all, v_all = k_new, v_new
            else:
                k_all = torch.cat([self_cache[0], k_new], dim=2)
                v_all = torch.cat([self_cache[1], v_new], dim=2)
            sa_out = self._mha_with_static_kv(
                sa, x1, k_all, v_all, key_padding_mask=None, training=train_flag
            )
            x_bf = x_bf + self.dropout1(sa_out)

            x2 = self.norm2(x_bf)
            ca_out = self._mha_with_static_kv(
                ca,
                x2,
                memory_k,
                memory_v,
                key_padding_mask=memory_key_padding_mask,
                training=train_flag,
            )
            x_bf = x_bf + self.dropout2(ca_out)

            x3 = self.norm3(x_bf)
            x_bf = x_bf + self._ff_block(x3)
        else:
            k_new, v_new = self._project_step_kv_for_cache(sa, x_bf)
            if self_cache is None:
                k_all, v_all = k_new, v_new
            else:
                k_all = torch.cat([self_cache[0], k_new], dim=2)
                v_all = torch.cat([self_cache[1], v_new], dim=2)
            sa_out = self._mha_with_static_kv(
                sa, x_bf, k_all, v_all, key_padding_mask=None, training=train_flag
            )
            x_bf = self.norm1(x_bf + self.dropout1(sa_out))

            ca_out = self._mha_with_static_kv(
                ca,
                x_bf,
                memory_k,
                memory_v,
                key_padding_mask=memory_key_padding_mask,
                training=train_flag,
            )
            x_bf = self.norm2(x_bf + self.dropout2(ca_out))

            x_bf = self.norm3(x_bf + self._ff_block(x_bf))

        return self._from_batch_first(x_bf, batch_first=batch_first), (k_all, v_all)


class CachedTransformerDecoder(torch.nn.TransformerDecoder):
    def build_memory_cache(self, memory: torch.Tensor):
        cache = []
        for layer in self.layers:
            if not isinstance(layer, CachedTransformerDecoderLayer):
                raise TypeError(
                    "CachedTransformerDecoder requires "
                    "CachedTransformerDecoderLayer layers."
                )
            cache.append(layer.project_memory_kv_cache(memory))
        return cache

    def forward_kv_cache(
        self,
        x: torch.Tensor,
        self_cache,
        memory_cache,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
        memory_select_idx: Optional[torch.Tensor] = None,
    ):
        new_cache = []
        for layer_idx, layer in enumerate(self.layers):
            mem_k, mem_v = memory_cache[layer_idx]
            if memory_select_idx is not None:
                mem_k = mem_k[memory_select_idx]
                mem_v = mem_v[memory_select_idx]
                mem_pad = (
                    memory_key_padding_mask[memory_select_idx]
                    if memory_key_padding_mask is not None else None
                )
            else:
                mem_pad = memory_key_padding_mask

            x, layer_new_cache = layer.forward_kv_cache(
                x=x,
                self_cache=self_cache[layer_idx],
                memory_k=mem_k,
                memory_v=mem_v,
                memory_key_padding_mask=mem_pad,
            )
            new_cache.append(layer_new_cache)

        if self.norm is not None:
            x = self.norm(x)
        return x, new_cache

    @staticmethod
    def cache_index(cache, index):
        out = []
        for layer_cache in cache:
            if layer_cache is None:
                out.append(None)
            else:
                out.append((layer_cache[0][index], layer_cache[1][index]))
        return out

    @staticmethod
    def cache_expand(cache, dup):
        out = []
        for layer_cache in cache:
            if layer_cache is None:
                out.append(None)
                continue
            key, value = layer_cache
            key = key[:, None].expand(-1, dup, -1, -1, -1).reshape(
                -1, key.shape[1], key.shape[2], key.shape[3]
            )
            value = value[:, None].expand(-1, dup, -1, -1, -1).reshape(
                -1, value.shape[1], value.shape[2], value.shape[3]
            )
            out.append((key, value))
        return out
