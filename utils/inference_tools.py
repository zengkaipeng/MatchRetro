import gc
import math
from collections.abc import Mapping

import torch

from model.canonical_align import TOKEN_TYPE_SYMBOL


EXPALIGN_MODE_AUTO = "auto"
EXPALIGN_MODE_FULL = "full"
EXPALIGN_MODE_MATCH_AUX = "match_aux"
EXPALIGN_MODE_CHOICES = (
    EXPALIGN_MODE_AUTO,
    EXPALIGN_MODE_FULL,
    EXPALIGN_MODE_MATCH_AUX,
)

SYMBOL_LG_VARIANT_CANONICAL = "canonical"
SYMBOL_LG_VARIANT_MEMORY = "memory"
SYMBOL_LG_VARIANT_MEMORY_SYMBOL = "memory_symbol"
SYMBOL_LG_VARIANT_CHOICES = (
    SYMBOL_LG_VARIANT_CANONICAL,
    SYMBOL_LG_VARIANT_MEMORY,
    SYMBOL_LG_VARIANT_MEMORY_SYMBOL,
)
SYMBOL_LG_VARIANT_MARKERS = {
    SYMBOL_LG_VARIANT_CANONICAL: "_canonical_align_model",
    SYMBOL_LG_VARIANT_MEMORY: "_memory_align_no_matcher_model",
    SYMBOL_LG_VARIANT_MEMORY_SYMBOL: "_memory_align_no_matcher_model",
}


def _load_weights_on_cpu(checkpoint):
    try:
        weight = torch.load(
            checkpoint, map_location="cpu", weights_only=True
        )
    except TypeError:
        weight = torch.load(checkpoint, map_location="cpu")
    if not isinstance(weight, Mapping):
        raise TypeError(
            "Inference checkpoint must contain a model state_dict mapping"
        )
    return weight


def resolve_expalign_inference_mode(
    state_dict,
    requested_mode=EXPALIGN_MODE_AUTO,
    arch_match_as_aux_loss=None,
):
    if requested_mode not in EXPALIGN_MODE_CHOICES:
        raise ValueError(
            f"Unsupported ExpAlign inference mode: {requested_mode}"
        )

    marker = state_dict.get("_match_as_aux_loss_mode")
    if marker is None:
        checkpoint_mode = EXPALIGN_MODE_FULL
        legacy_checkpoint = True
    else:
        if not torch.is_tensor(marker) or marker.numel() != 1:
            raise ValueError("Invalid ExpAlign checkpoint decoder-mode marker")
        marker_value = int(marker.item())
        if marker_value not in (0, 1):
            raise ValueError(
                "ExpAlign checkpoint decoder-mode marker must be 0 or 1"
            )
        checkpoint_mode = (
            EXPALIGN_MODE_MATCH_AUX
            if marker_value == 1 else EXPALIGN_MODE_FULL
        )
        legacy_checkpoint = False

    if arch_match_as_aux_loss is not None:
        arch_mode = (
            EXPALIGN_MODE_MATCH_AUX
            if bool(arch_match_as_aux_loss) else EXPALIGN_MODE_FULL
        )
        if arch_mode != checkpoint_mode:
            raise ValueError(
                "ExpAlign architecture/checkpoint mode mismatch: architecture "
                f"requests {arch_mode}, checkpoint is {checkpoint_mode}."
            )

    if (
        requested_mode != EXPALIGN_MODE_AUTO
        and requested_mode != checkpoint_mode
    ):
        raise ValueError(
            "ExpAlign CLI/checkpoint mode mismatch: CLI requests "
            f"{requested_mode}, checkpoint is {checkpoint_mode}."
        )

    return checkpoint_mode, legacy_checkpoint


def load_model_for_inference(
    model_cls,
    model_arch,
    checkpoint,
    device,
    expalign_mode=None,
):
    weight = _load_weights_on_cpu(checkpoint)
    resolved_mode = None
    legacy_checkpoint = False
    model_arch = dict(model_arch)

    if expalign_mode is not None:
        arch_mode = model_arch.get("match_as_aux_loss")
        if "match_as_aux_loss" not in model_arch:
            arch_mode = None
        resolved_mode, legacy_checkpoint = resolve_expalign_inference_mode(
            weight,
            requested_mode=expalign_mode,
            arch_match_as_aux_loss=arch_mode,
        )
        model_arch["match_as_aux_loss"] = (
            resolved_mode == EXPALIGN_MODE_MATCH_AUX
        )

    model = model_cls(**model_arch)
    model.load_state_dict(weight)
    del weight
    model = model.to(device).eval()
    return model, resolved_mode, legacy_checkpoint


def validate_symbol_lg_checkpoint(state_dict, model_variant):
    if model_variant not in SYMBOL_LG_VARIANT_CHOICES:
        raise ValueError(
            f"Unsupported symbol/LG model variant: {model_variant}"
        )

    expected_marker = SYMBOL_LG_VARIANT_MARKERS[model_variant]
    other_markers = {
        "_memory_align_no_matcher_model"
        if expected_marker == "_canonical_align_model"
        else "_canonical_align_model"
    }
    marker = state_dict.get(expected_marker)
    if marker is None:
        present_other = sorted(other_markers.intersection(state_dict))
        if present_other:
            raise ValueError(
                "Symbol/LG checkpoint variant mismatch: requested "
                f"{model_variant}, but checkpoint contains "
                f"{present_other[0]}."
            )
        raise ValueError(
            f"Checkpoint is missing required {model_variant} marker "
            f"'{expected_marker}'."
        )
    if not torch.is_tensor(marker) or marker.numel() != 1:
        raise ValueError(
            f"Invalid symbol/LG checkpoint marker '{expected_marker}'."
        )
    if int(marker.item()) != 1:
        raise ValueError(
            f"Symbol/LG checkpoint marker '{expected_marker}' must equal 1."
        )
    unexpected = sorted(other_markers.intersection(state_dict))
    if unexpected:
        raise ValueError(
            "Symbol/LG checkpoint contains conflicting model markers: "
            + ", ".join(unexpected)
        )

    if model_variant in (
        SYMBOL_LG_VARIANT_MEMORY,
        SYMBOL_LG_VARIANT_MEMORY_SYMBOL,
    ):
        mode_marker = state_dict.get("_memory_align_token_type_mode")
        if mode_marker is None:
            checkpoint_mode_id = 1
        elif not torch.is_tensor(mode_marker) or mode_marker.numel() != 1:
            raise ValueError(
                "Invalid memory no-matcher token-type mode marker"
            )
        else:
            checkpoint_mode_id = int(mode_marker.item())
        expected_mode_id = (
            0
            if model_variant == SYMBOL_LG_VARIANT_MEMORY_SYMBOL
            else 1
        )
        if checkpoint_mode_id != expected_mode_id:
            raise ValueError(
                "Memory no-matcher checkpoint mode mismatch: requested "
                f"{model_variant}, checkpoint mode id is "
                f"{checkpoint_mode_id}."
            )


def load_symbol_lg_model_for_inference(
    model_cls,
    model_arch,
    checkpoint,
    device,
    model_variant,
):
    weight = _load_weights_on_cpu(checkpoint)
    validate_symbol_lg_checkpoint(weight, model_variant)
    resolved_arch = dict(model_arch)
    if model_variant == SYMBOL_LG_VARIANT_MEMORY_SYMBOL:
        resolved_arch["token_type_mode"] = "symbol_only"
    elif model_variant == SYMBOL_LG_VARIANT_MEMORY:
        resolved_arch["token_type_mode"] = "symbol_lg"
    model = model_cls(**resolved_arch)
    model.load_state_dict(weight, strict=True)
    del weight
    return model.to(device).eval()


def _is_cuda_oom_error(exc):
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError):
        return "out of memory" in str(exc).lower()
    return False


def _cleanup_after_cuda_oom(device):
    gc.collect()
    if device.type == "cuda":
        try:
            torch.cuda.synchronize(device)
        except Exception:
            pass
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


def _run_with_kv_cache_fallback(run_fn, device, use_kv_cache):
    need_retry_without_kv = False
    try:
        return run_fn(use_kv_cache=use_kv_cache)
    except Exception as exc:
        if not use_kv_cache or not _is_cuda_oom_error(exc):
            raise
        need_retry_without_kv = True

    if need_retry_without_kv:
        _cleanup_after_cuda_oom(device)
        print(
            "[WARN] CUDA OOM with KV cache enabled during inference; "
            "retrying this batch with use_kv_cache=False."
        )
        return run_fn(use_kv_cache=False)


def _pack_beam_answers(seqs, logs, belong, tokenizer, pad_token, end_token, bs):
    final_answer = [[] for _ in range(bs)]
    for idx, p in enumerate(seqs):
        smiles = tokenizer.decode1d(p[1:].tolist())
        smiles = smiles.replace(end_token, '').replace(pad_token, '')
        xbelong = belong[idx].item()
        final_answer[xbelong].append((smiles, logs[idx].item()))

    for idx in range(bs):
        sm2log = {}
        for sm, vl in final_answer[idx]:
            sm2log[sm] = sm2log.get(sm, 0) + math.exp(vl)
        all_res = [(k, math.log(v + 1e-30)) for k, v in sm2log.items()]
        final_answer[idx] = sorted(all_res, key=lambda x: -x[1])

    return [
        {'answer': [x[0] for x in t], 'logits': [x[1] for x in t]}
        for t in final_answer
    ]


def greedy_inference_ualign(
    model, prod, start_tokens, device, tokenizer, max_len=500,
    pad_token='<PAD>', end_token='<END>', use_kv_cache=True
):
    model = model.eval()
    pad_index = tokenizer.token2idx[pad_token]
    end_index = tokenizer.token2idx[end_token]
    answers = tokenizer.encode1d(start_tokens)
    answers = torch.LongTensor(answers).reshape(-1, 1)
    prod, answers = prod.to(device), answers.to(device)
    with torch.no_grad():
        sm_seq, _ = _run_with_kv_cache_fallback(
            run_fn=lambda use_kv_cache: model.decode_seq(
                G=prod,
                res=answers,
                padding_idx=pad_index,
                end_idx=end_index,
                max_len=max_len,
                use_kv_cache=use_kv_cache,
            ),
            device=device,
            use_kv_cache=use_kv_cache,
        )

    sm_seq = tokenizer.decode2d(sm_seq.tolist())
    sm_seq = [x.replace(pad_token, '').replace(end_token, '') for x in sm_seq]
    return sm_seq


def beam_search_ualign(
    model, prod, start_tokens, device, tokenizer, beam_size=20,
    max_len=500, end_token='<END>', pad_token='<PAD>', use_kv_cache=True
):
    model, prod = model.eval(), prod.to(device)
    pad_index = tokenizer.token2idx[pad_token]
    end_index = tokenizer.token2idx[end_token]
    left_idx = tokenizer.token2idx.get('(', -1)
    right_idx = tokenizer.token2idx.get(')', -1)
    start_tokens = torch.LongTensor(tokenizer.encode1d(start_tokens))
    start_tokens = start_tokens.reshape(-1, 1).to(device)
    bs = start_tokens.shape[0]

    with torch.no_grad():
        sm_seq, sm_logs, sm_belong = _run_with_kv_cache_fallback(
            run_fn=lambda use_kv_cache: model.beam_search(
                G=prod,
                res=start_tokens,
                padding_idx=pad_index,
                end_idx=end_index,
                beam=beam_size,
                max_len=max_len,
                left_parenthesis_idx=left_idx,
                right_parenthesis_idx=right_idx,
                use_kv_cache=use_kv_cache,
            ),
            device=device,
            use_kv_cache=use_kv_cache,
        )

    return _pack_beam_answers(
        sm_seq, sm_logs, sm_belong, tokenizer, pad_token, end_token, bs
    )


def beam_search_symbol_lg(
    model,
    prod,
    start_tokens,
    device,
    tokenizer,
    beam_size=20,
    max_len=500,
    end_token='<END>',
    pad_token='<PAD>',
    use_kv_cache=True,
    return_token_type=False,
):
    model, prod = model.eval(), prod.to(device)
    pad_index = tokenizer.token2idx[pad_token]
    end_index = tokenizer.token2idx[end_token]
    left_idx = tokenizer.token2idx.get('(', -1)
    right_idx = tokenizer.token2idx.get(')', -1)
    start_tokens = torch.LongTensor(tokenizer.encode1d(start_tokens))
    start_tokens = start_tokens.reshape(-1, 1).to(device)
    start_types = torch.full_like(start_tokens, TOKEN_TYPE_SYMBOL)
    batch_size = start_tokens.shape[0]

    with torch.no_grad():
        sequences, logs, belong, token_type = _run_with_kv_cache_fallback(
            run_fn=lambda use_kv_cache: model.beam_search(
                graph=prod,
                res=start_tokens,
                token_type=start_types,
                tokenizer=tokenizer,
                padding_idx=pad_index,
                end_idx=end_index,
                beam=beam_size,
                max_len=max_len,
                left_parenthesis_idx=left_idx,
                right_parenthesis_idx=right_idx,
                use_kv_cache=use_kv_cache,
            ),
            device=device,
            use_kv_cache=use_kv_cache,
        )

    answers = _pack_beam_answers(
        sequences,
        logs,
        belong,
        tokenizer,
        pad_token,
        end_token,
        batch_size,
    )
    if not return_token_type:
        return answers
    return answers, token_type


def greedy_inference_expalign(
    model,
    prod,
    start_tokens,
    atom_symbols,
    device,
    tokenizer,
    max_len=500,
    pad_token='<PAD>',
    end_token='<END>',
    return_token_pos=False,
    use_kv_cache=True,
    allow_repeated_memory_match=False,
):
    model = model.eval()
    pad_index = tokenizer.token2idx[pad_token]
    end_index = tokenizer.token2idx[end_token]
    start_tokens = torch.LongTensor(
        tokenizer.encode1d(start_tokens)
    ).reshape(-1, 1).to(device)
    prod = prod.to(device)
    if getattr(model, "match_as_aux_loss", False):
        if allow_repeated_memory_match:
            raise ValueError(
                "allow_repeated_memory_match requires full explicit-alignment "
                "inference"
            )
        left_idx = tokenizer.token2idx.get('(', -1)
        right_idx = tokenizer.token2idx.get(')', -1)
        with torch.no_grad():
            sm_seq, _, _ = _run_with_kv_cache_fallback(
                run_fn=lambda use_kv_cache: model.beam_search_token_only(
                    G=prod,
                    res=start_tokens,
                    padding_idx=pad_index,
                    end_idx=end_index,
                    beam=1,
                    max_len=max_len,
                    left_parenthesis_idx=left_idx,
                    right_parenthesis_idx=right_idx,
                    use_kv_cache=use_kv_cache,
                ),
                device=device,
                use_kv_cache=use_kv_cache,
            )
        token_pos = torch.full_like(sm_seq, -1)
    else:
        token_pos = torch.ones_like(start_tokens) * -1
        max_memory = prod.batch_mask.shape[1]
        memory_symbol_idx = tokenizer.encode_atom_2d(
            atom_symbols, max_len=max_memory
        )
        memory_symbol_idx = torch.LongTensor(memory_symbol_idx).to(device)

        with torch.no_grad():
            sm_seq, _, token_pos = _run_with_kv_cache_fallback(
                run_fn=lambda use_kv_cache: model.decode_seq(
                    G=prod,
                    res=start_tokens,
                    token_pos=token_pos,
                    tokenizer=tokenizer,
                    memory_symbol_idx=memory_symbol_idx,
                    padding_idx=pad_index,
                    end_idx=end_index,
                    max_len=max_len,
                    use_kv_cache=use_kv_cache,
                    allow_repeated_memory_match=allow_repeated_memory_match,
                ),
                device=device,
                use_kv_cache=use_kv_cache,
            )

    sm_seq = tokenizer.decode2d(sm_seq.tolist())
    sm_seq = [x.replace(pad_token, '').replace(end_token, '') for x in sm_seq]
    if not return_token_pos:
        return sm_seq
    return sm_seq, token_pos


def beam_search_expalign(
    model,
    prod,
    start_tokens,
    atom_symbols,
    device,
    tokenizer,
    beam_size=20,
    beam_token=None,
    beam_match=5,
    max_len=500,
    end_token='<END>',
    pad_token='<PAD>',
    return_token_pos=False,
    use_kv_cache=True,
    allow_repeated_memory_match=False,
):
    if beam_token is None:
        beam_token = beam_size

    model, prod = model.eval(), prod.to(device)
    pad_index = tokenizer.token2idx[pad_token]
    end_index = tokenizer.token2idx[end_token]
    left_idx = tokenizer.token2idx.get('(', -1)
    right_idx = tokenizer.token2idx.get(')', -1)
    start_tokens = torch.LongTensor(tokenizer.encode1d(start_tokens))
    start_tokens = start_tokens.reshape(-1, 1).to(device)
    bs = start_tokens.shape[0]

    if getattr(model, "match_as_aux_loss", False):
        if allow_repeated_memory_match:
            raise ValueError(
                "allow_repeated_memory_match requires full explicit-alignment "
                "inference"
            )
        with torch.no_grad():
            sm_seq, sm_logs, sm_belong = _run_with_kv_cache_fallback(
                run_fn=lambda use_kv_cache: model.beam_search_token_only(
                    G=prod,
                    res=start_tokens,
                    padding_idx=pad_index,
                    end_idx=end_index,
                    beam=beam_size,
                    max_len=max_len,
                    left_parenthesis_idx=left_idx,
                    right_parenthesis_idx=right_idx,
                    use_kv_cache=use_kv_cache,
                ),
                device=device,
                use_kv_cache=use_kv_cache,
            )
        out_pos = torch.full_like(sm_seq, -1)
    else:
        token_pos = torch.ones_like(start_tokens) * -1
        max_memory = prod.batch_mask.shape[1]
        memory_symbol_idx = tokenizer.encode_atom_2d(
            atom_symbols, max_len=max_memory
        )
        memory_symbol_idx = torch.LongTensor(memory_symbol_idx).to(device)

        with torch.no_grad():
            sm_seq, sm_logs, sm_belong, out_pos = _run_with_kv_cache_fallback(
                run_fn=lambda use_kv_cache: model.beam_search(
                    G=prod,
                    res=start_tokens,
                    token_pos=token_pos,
                    tokenizer=tokenizer,
                    memory_symbol_idx=memory_symbol_idx,
                    padding_idx=pad_index,
                    end_idx=end_index,
                    beam=beam_size,
                    beam_token=beam_token,
                    beam_match=beam_match,
                    max_len=max_len,
                    left_parenthesis_idx=left_idx,
                    right_parenthesis_idx=right_idx,
                    use_kv_cache=use_kv_cache,
                    allow_repeated_memory_match=allow_repeated_memory_match,
                ),
                device=device,
                use_kv_cache=use_kv_cache,
            )

    answers = _pack_beam_answers(
        sm_seq, sm_logs, sm_belong, tokenizer, pad_token, end_token, bs
    )
    if not return_token_pos:
        return answers
    return answers, out_pos
