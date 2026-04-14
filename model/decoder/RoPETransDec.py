import copy
import math
from typing import Optional

import torch
import torch.nn.functional as F


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x_even = x[..., ::2]
    x_odd = x[..., 1::2]
    return torch.stack((-x_odd, x_even), dim=-1).flatten(start_dim=-2)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [bs, heads, seq, head_dim], cos/sin: [seq, head_dim]
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return x * cos + _rotate_half(x) * sin


class RoPEMultiheadSelfAttention(torch.nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        rope_base: float = 10000.0,
        batch_first: bool = True,
    ):
        super(RoPEMultiheadSelfAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even when using RoPE")

        self.rope_base = rope_base
        self.batch_first = batch_first
        self.dropout = torch.nn.Dropout(dropout)
        self.in_proj = torch.nn.Linear(embed_dim, 3 * embed_dim, bias=bias)
        self.out_proj = torch.nn.Linear(embed_dim, embed_dim, bias=bias)

    @staticmethod
    def _split_heads(x: torch.Tensor, num_heads: int):
        bs, seq_len, dim = x.shape
        head_dim = dim // num_heads
        x = x.view(bs, seq_len, num_heads, head_dim)
        return x.permute(0, 2, 1, 3).contiguous()

    @staticmethod
    def _merge_heads(x: torch.Tensor):
        bs, heads, seq_len, head_dim = x.shape
        x = x.permute(0, 2, 1, 3).contiguous()
        return x.view(bs, seq_len, heads * head_dim)

    @staticmethod
    def _to_batch_first(x: torch.Tensor, batch_first: bool):
        return x if batch_first else x.transpose(0, 1).contiguous()

    @staticmethod
    def _from_batch_first(x: torch.Tensor, batch_first: bool):
        return x if batch_first else x.transpose(0, 1).contiguous()

    def _build_rope_freqs(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ):
        inv_freq = 1.0 / (
            self.rope_base
            ** (
                torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32)
                / self.head_dim
            )
        )
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        cos = torch.repeat_interleave(torch.cos(freqs), 2, dim=-1).to(dtype=dtype)
        sin = torch.repeat_interleave(torch.sin(freqs), 2, dim=-1).to(dtype=dtype)
        return cos, sin

    def _rotate_qk(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        seq_len: int,
        sep_idx: Optional[int] = None,
        start_idx: int = 0,
    ):
        if seq_len == 0:
            return q, k

        if sep_idx is None:
            position_idx = torch.arange(seq_len, device=q.device)
        else:
            if sep_idx < 0 or sep_idx > seq_len:
                raise ValueError(
                    "sep_idx must satisfy 0 <= sep_idx <= seq_len, got "
                    f"sep_idx={sep_idx}, seq_len={seq_len}"
                )
            if start_idx < 0:
                raise ValueError(f"start_idx must be >= 0, got {start_idx}")
            left_pos = torch.arange(sep_idx, device=q.device)
            right_len = seq_len - sep_idx
            right_pos = torch.arange(
                start_idx, start_idx + right_len, device=q.device
            )
            position_idx = torch.cat([left_pos, right_pos], dim=0)

        max_position = int(position_idx.max().item())
        cos_full, sin_full = self._build_rope_freqs(
            seq_len=max_position + 1, device=q.device, dtype=q.dtype
        )
        cos = cos_full[position_idx]
        sin = sin_full[position_idx]
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        return q, k

    def _shape_attn_mask(
        self,
        attn_mask: torch.Tensor,
        bs: int,
        tgt_len: int,
        src_len: int,
        attn_dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        if attn_mask.dim() == 2:
            if attn_mask.shape != (tgt_len, src_len):
                raise ValueError(
                    "2D attn_mask shape must be [L, S], got "
                    f"{tuple(attn_mask.shape)} with L={tgt_len}, S={src_len}"
                )
            mask = attn_mask.unsqueeze(0).unsqueeze(0)
        elif attn_mask.dim() == 3:
            expected = (bs * self.num_heads, tgt_len, src_len)
            if attn_mask.shape != expected:
                raise ValueError(
                    "3D attn_mask shape must be [bs*heads, L, S], got "
                    f"{tuple(attn_mask.shape)} expected {expected}"
                )
            mask = attn_mask.view(bs, self.num_heads, tgt_len, src_len)
        else:
            raise ValueError(
                "attn_mask must be 2D [L, S] or 3D [bs*heads, L, S]"
            )

        if mask.dtype == torch.bool:
            return mask.to(device=device)
        return mask.to(device=device, dtype=attn_dtype)

    def _shape_step_attn_mask(
        self,
        attn_mask: torch.Tensor,
        bs: int,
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
            if attn_mask.shape == (bs * self.num_heads, 1, src_len):
                mask = attn_mask.view(bs, self.num_heads, 1, src_len)
            elif attn_mask.shape == (bs, 1, src_len):
                mask = attn_mask[:, None, :, :]
            else:
                raise ValueError(
                    "3D attn_mask shape must be [bs*heads, 1, S] or "
                    f"[bs, 1, S], got {tuple(attn_mask.shape)}"
                )
        elif attn_mask.dim() == 4:
            if attn_mask.shape == (bs, self.num_heads, 1, src_len):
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

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        sep_idx: Optional[int] = None,
        start_idx: int = 0,
    ) -> torch.Tensor:
        if self.batch_first:
            x_b = x
        else:
            x_b = x.transpose(0, 1)

        bs, tgt_len, _ = x_b.shape
        qkv = self.in_proj(x_b)
        q, k, v = torch.chunk(qkv, 3, dim=-1)

        q = self._split_heads(q, self.num_heads)
        k = self._split_heads(k, self.num_heads)
        v = self._split_heads(v, self.num_heads)

        q, k = self._rotate_qk(
            q, k, tgt_len, sep_idx=sep_idx, start_idx=start_idx
        )

        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        src_len = attn.shape[-1]

        if attn_mask is not None:
            mask = self._shape_attn_mask(
                attn_mask=attn_mask,
                bs=bs,
                tgt_len=tgt_len,
                src_len=src_len,
                attn_dtype=attn.dtype,
                device=attn.device,
            )
            if mask.dtype == torch.bool:
                attn = attn.masked_fill(mask, float("-inf"))
            else:
                attn = attn + mask

        if key_padding_mask is not None:
            if key_padding_mask.shape != (bs, src_len):
                raise ValueError(
                    "key_padding_mask shape must be [bs, S], got "
                    f"{tuple(key_padding_mask.shape)} expected ({bs}, {src_len})"
                )
            attn = attn.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf")
            )

        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        out = self._merge_heads(out)
        out = self.out_proj(out)
        if self.batch_first:
            return out
        return out.transpose(0, 1)

    def forward_kv_cache(
        self,
        x: torch.Tensor,
        kv_cache=None,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        step_idx: Optional[int] = None,
    ):
        x_b = self._to_batch_first(x, self.batch_first)
        if x_b.shape[1] != 1:
            raise ValueError(
                "forward_kv_cache expects one-step input, got "
                f"{tuple(x.shape)}"
            )

        qkv = self.in_proj(x_b)
        q, k_new, v_new = torch.chunk(qkv, 3, dim=-1)
        q = self._split_heads(q, self.num_heads)
        k_new = self._split_heads(k_new, self.num_heads)
        v_new = self._split_heads(v_new, self.num_heads)

        if step_idx is None:
            prev_len = 0 if kv_cache is None else kv_cache[0].shape[2]
            step_idx = prev_len
        if step_idx < 0:
            raise ValueError(f"step_idx must be >= 0, got {step_idx}")

        q, k_new = self._rotate_qk(
            q=q,
            k=k_new,
            seq_len=1,
            sep_idx=0,
            start_idx=step_idx,
        )

        if kv_cache is None:
            k_all, v_all = k_new, v_new
        else:
            k_all = torch.cat([kv_cache[0], k_new], dim=2)
            v_all = torch.cat([kv_cache[1], v_new], dim=2)

        attn = torch.matmul(q, k_all.transpose(-2, -1)) / math.sqrt(self.head_dim)
        src_len = attn.shape[-1]

        if attn_mask is not None:
            mask = self._shape_step_attn_mask(
                attn_mask=attn_mask,
                bs=x_b.shape[0],
                src_len=src_len,
                attn_dtype=attn.dtype,
                device=attn.device,
            )
            if mask.dtype == torch.bool:
                attn = attn.masked_fill(mask, float("-inf"))
            else:
                attn = attn + mask

        if key_padding_mask is not None:
            if key_padding_mask.shape != (x_b.shape[0], src_len):
                raise ValueError(
                    "key_padding_mask shape must be [bs, S], got "
                    f"{tuple(key_padding_mask.shape)} expected "
                    f"({x_b.shape[0]}, {src_len})"
                )
            attn = attn.masked_fill(
                key_padding_mask[:, None, None, :], float("-inf")
            )

        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v_all)
        out = self._merge_heads(out)
        out = self.out_proj(out)
        out = self._from_batch_first(out, self.batch_first)
        return out, (k_all, v_all)


class RoPETransformerDecoderLayer(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        layer_norm_eps: float = 1e-5,
        batch_first: bool = True,
        norm_first: bool = False,
        rope_base: float = 10000.0,
    ):
        super(RoPETransformerDecoderLayer, self).__init__()
        self.batch_first = batch_first

        self.self_attn = RoPEMultiheadSelfAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            rope_base=rope_base,
            batch_first=batch_first,
        )
        self.multihead_attn = torch.nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=batch_first,
        )
        if self.self_attn.batch_first != self.multihead_attn.batch_first:
            raise ValueError(
                "batch_first mismatch between self_attn and multihead_attn"
            )

        self.linear1 = torch.nn.Linear(d_model, dim_feedforward)
        self.dropout = torch.nn.Dropout(dropout)
        self.linear2 = torch.nn.Linear(dim_feedforward, d_model)

        self.norm_first = norm_first
        self.norm1 = torch.nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = torch.nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm3 = torch.nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.dropout1 = torch.nn.Dropout(dropout)
        self.dropout2 = torch.nn.Dropout(dropout)
        self.dropout3 = torch.nn.Dropout(dropout)

        if activation == "relu":
            self.activation = F.relu
        elif activation == "gelu":
            self.activation = F.gelu
        else:
            raise ValueError(f"Unsupported activation '{activation}'")

    @staticmethod
    def _to_batch_first(x: torch.Tensor, batch_first: bool):
        return x if batch_first else x.transpose(0, 1).contiguous()

    @staticmethod
    def _from_batch_first(x: torch.Tensor, batch_first: bool):
        return x if batch_first else x.transpose(0, 1).contiguous()

    @staticmethod
    def _split_heads(x: torch.Tensor, num_heads: int):
        bs, seq_len, dim = x.shape
        head_dim = dim // num_heads
        x = x.view(bs, seq_len, num_heads, head_dim)
        return x.permute(0, 2, 1, 3).contiguous()

    @staticmethod
    def _merge_heads(x: torch.Tensor):
        bs, heads, seq_len, head_dim = x.shape
        x = x.permute(0, 2, 1, 3).contiguous()
        return x.view(bs, seq_len, heads * head_dim)

    @staticmethod
    def _project_q_only(mha, query: torch.Tensor):
        dim = mha.embed_dim
        wq = mha.in_proj_weight[:dim]
        bq = None if mha.in_proj_bias is None else mha.in_proj_bias[:dim]
        q = F.linear(query, wq, bq)
        return RoPETransformerDecoderLayer._split_heads(q, mha.num_heads)

    @staticmethod
    def _project_memory_kv(mha, memory: torch.Tensor):
        dim = mha.embed_dim
        wk = mha.in_proj_weight[dim: 2 * dim]
        wv = mha.in_proj_weight[2 * dim:]
        if mha.in_proj_bias is None:
            bk = bv = None
        else:
            bk = mha.in_proj_bias[dim: 2 * dim]
            bv = mha.in_proj_bias[2 * dim:]
        k = F.linear(memory, wk, bk)
        v = F.linear(memory, wv, bv)
        k = RoPETransformerDecoderLayer._split_heads(k, mha.num_heads)
        v = RoPETransformerDecoderLayer._split_heads(v, mha.num_heads)
        return k, v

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

    @staticmethod
    def _mha_with_static_kv(
        mha,
        query: torch.Tensor,
        static_k: torch.Tensor,
        static_v: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ):
        if mha.add_zero_attn or mha.bias_k is not None or mha.bias_v is not None:
            raise NotImplementedError(
                "KV-cache path does not support add_zero_attn/bias_k/bias_v."
            )
        q = RoPETransformerDecoderLayer._project_q_only(mha, query)
        bs = query.shape[0]
        src_len = static_k.shape[2]

        merged_mask = None
        if attn_mask is not None:
            user_mask = RoPETransformerDecoderLayer._shape_step_attn_mask(
                attn_mask=attn_mask,
                bs=bs,
                num_heads=mha.num_heads,
                src_len=src_len,
                attn_dtype=q.dtype,
                device=q.device,
            )
            if user_mask.dtype == torch.bool:
                merged_mask = torch.zeros(
                    (bs, 1, 1, src_len), dtype=q.dtype, device=q.device
                )
                merged_mask = merged_mask.masked_fill(user_mask, float("-inf"))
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

        out = F.scaled_dot_product_attention(
            q,
            static_k,
            static_v,
            attn_mask=merged_mask,
            dropout_p=0.0,
            is_causal=False,
        )
        out = RoPETransformerDecoderLayer._merge_heads(out)
        return mha.out_proj(out)

    def _sa_block(
        self,
        x: torch.Tensor,
        attn_mask,
        key_padding_mask,
        sep_idx: Optional[int] = None,
        start_idx: int = 0,
    ) -> torch.Tensor:
        x = self.self_attn(
            x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            sep_idx=sep_idx,
            start_idx=start_idx,
        )
        return self.dropout1(x)

    def _mha_block(
        self,
        x: torch.Tensor,
        mem: torch.Tensor,
        attn_mask,
        key_padding_mask,
    ) -> torch.Tensor:
        x = self.multihead_attn(
            query=x,
            key=mem,
            value=mem,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )[0]
        return self.dropout2(x)

    def _ff_block(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout3(x)

    def project_memory_kv_cache(self, memory: torch.Tensor):
        if self.batch_first != self.multihead_attn.batch_first:
            raise ValueError(
                "batch_first mismatch between layer and multihead_attn"
            )
        memory_bf = self._to_batch_first(memory, self.batch_first)
        return self._project_memory_kv(self.multihead_attn, memory_bf)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
        sep_idx: Optional[int] = None,
        start_idx: int = 0,
    ) -> torch.Tensor:
        x = tgt
        if self.norm_first:
            x = x + self._sa_block(
                self.norm1(x),
                tgt_mask,
                tgt_key_padding_mask,
                sep_idx=sep_idx,
                start_idx=start_idx,
            )
            x = x + self._mha_block(
                self.norm2(x), memory, memory_mask, memory_key_padding_mask
            )
            x = x + self._ff_block(self.norm3(x))
        else:
            x = self.norm1(
                x + self._sa_block(
                    x,
                    tgt_mask,
                    tgt_key_padding_mask,
                    sep_idx=sep_idx,
                    start_idx=start_idx,
                )
            )
            x = self.norm2(
                x + self._mha_block(x, memory, memory_mask, memory_key_padding_mask)
            )
            x = self.norm3(x + self._ff_block(x))
        return x

    def forward_kv_cache(
        self,
        tgt: torch.Tensor,
        self_cache,
        memory_k: torch.Tensor,
        memory_v: torch.Tensor,
        sa_attn_mask: Optional[torch.Tensor] = None,
        ca_attn_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
        step_idx: Optional[int] = None,
    ):
        if self.batch_first != self.multihead_attn.batch_first:
            raise ValueError(
                "batch_first mismatch between layer and multihead_attn"
            )
        x = self._to_batch_first(tgt, self.batch_first)
        if x.shape[1] != 1:
            raise ValueError(
                f"forward_kv_cache expects one-step input, got {tuple(tgt.shape)}"
            )

        if self.norm_first:
            x1 = self.norm1(x)
            sa_in = self._from_batch_first(x1, self.batch_first)
            sa_out, self_cache_out = self.self_attn.forward_kv_cache(
                sa_in,
                kv_cache=self_cache,
                attn_mask=sa_attn_mask,
                key_padding_mask=None,
                step_idx=step_idx,
            )
            sa_out = self._to_batch_first(sa_out, self.batch_first)
            x = x + self.dropout1(sa_out)
            x2 = self.norm2(x)
            ca_out = self._mha_with_static_kv(
                self.multihead_attn,
                query=x2,
                static_k=memory_k,
                static_v=memory_v,
                attn_mask=ca_attn_mask,
                key_padding_mask=memory_key_padding_mask,
            )
            x = x + self.dropout2(ca_out)
            x = x + self._ff_block(self.norm3(x))
        else:
            sa_in = self._from_batch_first(x, self.batch_first)
            sa_out, self_cache_out = self.self_attn.forward_kv_cache(
                sa_in,
                kv_cache=self_cache,
                attn_mask=sa_attn_mask,
                key_padding_mask=None,
                step_idx=step_idx,
            )
            sa_out = self._to_batch_first(sa_out, self.batch_first)
            x = self.norm1(x + self.dropout1(sa_out))
            ca_out = self._mha_with_static_kv(
                self.multihead_attn,
                query=x,
                static_k=memory_k,
                static_v=memory_v,
                attn_mask=ca_attn_mask,
                key_padding_mask=memory_key_padding_mask,
            )
            x = self.norm2(x + self.dropout2(ca_out))
            x = self.norm3(x + self._ff_block(x))

        x = self._from_batch_first(x, self.batch_first)
        return x, self_cache_out


class RoPETransformerDecoder(torch.nn.Module):
    def __init__(
        self,
        decoder_layer: RoPETransformerDecoderLayer,
        num_layers: int,
        norm: Optional[torch.nn.Module] = None,
    ):
        super(RoPETransformerDecoder, self).__init__()
        self.layers = torch.nn.ModuleList(
            [copy.deepcopy(decoder_layer) for _ in range(num_layers)]
        )
        self.norm = norm

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
        sep_idx: Optional[int] = None,
        start_idx: int = 0,
    ) -> torch.Tensor:
        output = tgt
        for layer in self.layers:
            output = layer(
                tgt=output,
                memory=memory,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
                sep_idx=sep_idx,
                start_idx=start_idx,
            )
        if self.norm is not None:
            output = self.norm(output)
        return output

    def build_memory_cache(self, memory: torch.Tensor):
        cache = []
        for layer in self.layers:
            cache.append(layer.project_memory_kv_cache(memory))
        return cache

    def forward_kv_cache(
        self,
        tgt: torch.Tensor,
        self_cache,
        memory_cache,
        sa_attn_mask: Optional[torch.Tensor] = None,
        ca_attn_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
        memory_select_idx: Optional[torch.Tensor] = None,
        step_idx: Optional[int] = None,
    ):
        output = tgt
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
                sa_attn_mask, memory_select_idx, layer.self_attn.num_heads
            )
            layer_ca_mask = layer._select_step_attn_mask(
                ca_attn_mask, memory_select_idx, layer.self_attn.num_heads
            )
            output, layer_cache = layer.forward_kv_cache(
                tgt=output,
                self_cache=self_cache[layer_idx],
                memory_k=mem_k,
                memory_v=mem_v,
                sa_attn_mask=layer_sa_mask,
                ca_attn_mask=layer_ca_mask,
                memory_key_padding_mask=mem_pad,
                step_idx=step_idx,
            )
            new_cache.append(layer_cache)

        if self.norm is not None:
            output = self.norm(output)
        return output, new_cache


__all__ = [
    "RoPEMultiheadSelfAttention",
    "RoPETransformerDecoderLayer",
    "RoPETransformerDecoder",
]
