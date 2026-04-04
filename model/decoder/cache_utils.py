from typing import List, Optional, Tuple

import torch


KVCache = List[Optional[Tuple[torch.Tensor, torch.Tensor]]]


def _normalize_index(index: torch.Tensor) -> torch.Tensor:
    if index.dtype == torch.bool:
        index = torch.where(index)[0]
    if index.dtype != torch.long:
        index = index.long()
    return index


def select_kv_cache(cache: KVCache, index: torch.Tensor) -> KVCache:
    index = _normalize_index(index)
    out: KVCache = []
    for layer_cache in cache:
        if layer_cache is None:
            out.append(None)
            continue
        key, value = layer_cache
        out.append((key.index_select(0, index), value.index_select(0, index)))
    return out


def repeat_kv_cache(cache: KVCache, repeat: int) -> KVCache:
    if repeat <= 0:
        raise ValueError(f"repeat must be positive, got {repeat}")
    out: KVCache = []
    for layer_cache in cache:
        if layer_cache is None:
            out.append(None)
            continue
        key, value = layer_cache
        out.append(
            (
                key.repeat_interleave(repeat, dim=0),
                value.repeat_interleave(repeat, dim=0),
            )
        )
    return out

