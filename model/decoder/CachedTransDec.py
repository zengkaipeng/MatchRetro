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
    def _shape_step_attn_mask(
        attn_mask: torch.Tensor,
        bs: int,
        num_heads: int,
        src_len: int,
        attn_dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        if attn_mask.dim() == 1:
            if attn_mask.shape[0] != src_len:
                raise ValueError(
                    "1D attn_mask shape must be [S], got "
                    f"{tuple(attn_mask.shape)} with S={src_len}"
                )
            mask = attn_mask.view(1, 1, 1, src_len)
        elif attn_mask.dim() == 2:
            if attn_mask.shape == (1, src_len):
                mask = attn_mask.view(1, 1, 1, src_len)
            elif attn_mask.shape == (bs, src_len):
                mask = attn_mask[:, None, None, :]
            else:
                raise ValueError(
                    "2D attn_mask shape must be [1, S] or [bs, S], got "
                    f"{tuple(attn_mask.shape)} with bs={bs}, S={src_len}"
                )
        elif attn_mask.dim() == 3:
            if attn_mask.shape == (bs * num_heads, 1, src_len):
                mask = attn_mask.view(bs, num_heads, 1, src_len)
            elif attn_mask.shape == (bs, 1, src_len):
                mask = attn_mask[:, None, :, :]
            else:
                raise ValueError(
                    "3D attn_mask shape must be [bs*heads, 1, S] or "
                    f"[bs, 1, S], got {tuple(attn_mask.shape)}"
                )
        elif attn_mask.dim() == 4:
            if attn_mask.shape == (bs, num_heads, 1, src_len):
                mask = attn_mask
            elif attn_mask.shape == (bs, 1, 1, src_len):
                mask = attn_mask
            else:
                raise ValueError(
                    "4D attn_mask shape must be [bs, heads, 1, S] or "
                    f"[bs, 1, 1, S], got {tuple(attn_mask.shape)}"
                )
        else:
            raise ValueError(
                "attn_mask for KV-step must be 1D/2D/3D/4D, got "
                f"ndim={attn_mask.dim()}"
            )

        if mask.dtype == torch.bool:
            return mask.to(device=device)
        return mask.to(device=device, dtype=attn_dtype)

    @staticmethod
    def _mha_with_static_kv(
        mha,
        query: torch.Tensor,
        static_k: torch.Tensor,
        static_v: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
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

        merged_mask = None
        if attn_mask is not None:
            user_mask = CachedTransformerDecoderLayer._shape_step_attn_mask(
                attn_mask=attn_mask,
                bs=bs,
                num_heads=mha.num_heads,
                src_len=src_len,
                attn_dtype=q.dtype,
                device=q.device,
            )
            if user_mask.dtype == torch.bool:
                merged_mask = torch.zeros(
                    (bs, 1, 1, src_len),
                    dtype=q.dtype,
                    device=q.device,
                ).masked_fill(user_mask, float("-inf"))
            else:
                merged_mask = user_mask

        if key_padding_mask is not None:
            if merged_mask is None:
                merged_mask = torch.zeros(
                    (bs, 1, 1, src_len), dtype=q.dtype, device=q.device
                )
            merged_mask = merged_mask.masked_fill(
                key_padding_mask[:, None, None, :], float("-inf")
            )
        dropout_p = mha.dropout if training else 0.0
        out = F.scaled_dot_product_attention(
            q,
            static_k,
            static_v,
            attn_mask=merged_mask,
            dropout_p=dropout_p,
            is_causal=False,
        )
        out = CachedTransformerDecoderLayer._merge_heads(out)
        return mha.out_proj(out)

    @staticmethod
    def _select_step_attn_mask(
        attn_mask: Optional[torch.Tensor],
        select_idx: Optional[torch.Tensor],
        num_heads: int,
    ) -> Optional[torch.Tensor]:
        if attn_mask is None or select_idx is None:
            return attn_mask
        if attn_mask.dim() == 2 and attn_mask.shape[0] > 1:
            return attn_mask.index_select(0, select_idx)
        if attn_mask.dim() == 3:
            if attn_mask.shape[0] > 1 and attn_mask.shape[0] % num_heads == 0:
                bs_full = attn_mask.shape[0] // num_heads
                view = attn_mask.view(
                    bs_full, num_heads, attn_mask.shape[1], attn_mask.shape[2]
                )
                view = view.index_select(0, select_idx)
                return view.reshape(-1, attn_mask.shape[1], attn_mask.shape[2])
            if attn_mask.shape[0] > 1:
                return attn_mask.index_select(0, select_idx)
        if attn_mask.dim() == 4 and attn_mask.shape[0] > 1:
            return attn_mask.index_select(0, select_idx)
        return attn_mask

    def project_memory_kv_cache(self, memory: torch.Tensor):
        if self.self_attn.batch_first != self.multihead_attn.batch_first:
            raise ValueError(
                "batch_first mismatch between self_attn and multihead_attn"
            )
        memory_bf = self._to_batch_first(
            memory, batch_first=self.multihead_attn.batch_first
        )
        return self._project_kv_for_cache(self.multihead_attn, memory_bf)

    def forward_kv_cache(
        self,
        x: torch.Tensor,
        self_cache: Optional[Tuple[torch.Tensor, torch.Tensor]],
        memory_k: torch.Tensor,
        memory_v: torch.Tensor,
        sa_attn_mask: Optional[torch.Tensor] = None,
        ca_attn_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ):
        if self.self_attn.batch_first != self.multihead_attn.batch_first:
            raise ValueError(
                "batch_first mismatch between self_attn and multihead_attn"
            )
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
                sa,
                x1,
                k_all,
                v_all,
                attn_mask=sa_attn_mask,
                key_padding_mask=None,
                training=train_flag,
            )
            x_bf = x_bf + self.dropout1(sa_out)

            x2 = self.norm2(x_bf)
            ca_out = self._mha_with_static_kv(
                ca,
                x2,
                memory_k,
                memory_v,
                attn_mask=ca_attn_mask,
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
                sa,
                x_bf,
                k_all,
                v_all,
                attn_mask=sa_attn_mask,
                key_padding_mask=None,
                training=train_flag,
            )
            x_bf = self.norm1(x_bf + self.dropout1(sa_out))

            ca_out = self._mha_with_static_kv(
                ca,
                x_bf,
                memory_k,
                memory_v,
                attn_mask=ca_attn_mask,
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
        sa_attn_mask: Optional[torch.Tensor] = None,
        ca_attn_mask: Optional[torch.Tensor] = None,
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

            layer_sa_mask = layer._select_step_attn_mask(
                sa_attn_mask,
                memory_select_idx,
                layer.self_attn.num_heads,
            )
            layer_ca_mask = layer._select_step_attn_mask(
                ca_attn_mask,
                memory_select_idx,
                layer.self_attn.num_heads,
            )
            x, layer_new_cache = layer.forward_kv_cache(
                x=x,
                self_cache=self_cache[layer_idx],
                memory_k=mem_k,
                memory_v=mem_v,
                sa_attn_mask=layer_sa_mask,
                ca_attn_mask=layer_ca_mask,
                memory_key_padding_mask=mem_pad,
            )
            new_cache.append(layer_new_cache)

        if self.norm is not None:
            x = self.norm(x)
        return x, new_cache
