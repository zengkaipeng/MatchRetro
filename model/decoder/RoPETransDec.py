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
        self.register_buffer("freqs_cos", None, persistent=False)
        self.register_buffer("freqs_sin", None, persistent=False)

    def _update_rope_cache(self, seq_len: int, device: torch.device):
        need_new_cache = (
            self.freqs_cos is None
            or self.freqs_sin is None
            or self.freqs_cos.size(0) < seq_len
            or self.freqs_cos.device != device
            or self.freqs_sin.device != device
        )
        if not need_new_cache:
            return

        inv_freq = 1.0 / (
            self.rope_base
            ** (
                torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32)
                / self.head_dim
            )
        )
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        self.freqs_cos = torch.repeat_interleave(torch.cos(freqs), 2, dim=-1)
        self.freqs_sin = torch.repeat_interleave(torch.sin(freqs), 2, dim=-1)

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
        self._update_rope_cache(seq_len=max_position + 1, device=q.device)
        cos = self.freqs_cos[position_idx].to(dtype=q.dtype)
        sin = self.freqs_sin[position_idx].to(dtype=q.dtype)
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

        q = q.view(bs, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bs, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bs, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)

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
        out = out.transpose(1, 2).contiguous().view(bs, tgt_len, self.embed_dim)
        out = self.out_proj(out)
        if self.batch_first:
            return out
        return out.transpose(0, 1)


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


__all__ = [
    "RoPEMultiheadSelfAttention",
    "RoPETransformerDecoderLayer",
    "RoPETransformerDecoder",
]
