import torch
import math
import gc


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

    # decode_seq returns the supplied start token as the first column. It is
    # decoder context, not part of the predicted reactant SMILES.
    sm_seq = tokenizer.decode2d(sm_seq[:, 1:].tolist())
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


def greedy_inference_matchretro(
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
):
    model = model.eval()
    pad_index = tokenizer.token2idx[pad_token]
    end_index = tokenizer.token2idx[end_token]
    start_tokens = torch.LongTensor(
        tokenizer.encode1d(start_tokens)
    ).reshape(-1, 1).to(device)
    token_pos = torch.ones_like(start_tokens) * -1

    prod = prod.to(device)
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
            ),
            device=device,
            use_kv_cache=use_kv_cache,
        )

    # decode_seq returns the supplied start token as the first column. It is
    # decoder context, not part of the predicted reactant SMILES.
    sm_seq = tokenizer.decode2d(sm_seq[:, 1:].tolist())
    sm_seq = [x.replace(pad_token, '').replace(end_token, '') for x in sm_seq]
    if not return_token_pos:
        return sm_seq
    return sm_seq, token_pos


def beam_search_matchretro(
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
    token_pos = torch.ones_like(start_tokens) * -1
    bs = start_tokens.shape[0]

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


def greedy_inference_by_model(
    model_type,
    model,
    prod,
    start_tokens,
    device,
    tokenizer,
    atom_symbols=None,
    **kwargs,
):
    if model_type == "ualign":
        return greedy_inference_ualign(
            model=model,
            prod=prod,
            start_tokens=start_tokens,
            device=device,
            tokenizer=tokenizer,
            **kwargs,
        )
    if model_type == "matchretro":
        if atom_symbols is None:
            raise ValueError("MatchRetro greedy inference requires atom_symbols")
        return greedy_inference_matchretro(
            model=model,
            prod=prod,
            start_tokens=start_tokens,
            atom_symbols=atom_symbols,
            device=device,
            tokenizer=tokenizer,
            **kwargs,
        )
    raise ValueError(f"Unsupported inference model: {model_type}")


def beam_search_by_model(
    model_type,
    model,
    prod,
    start_tokens,
    device,
    tokenizer,
    atom_symbols=None,
    beam_size=20,
    beam_token=None,
    beam_match=5,
    **kwargs,
):
    if model_type == "ualign":
        return beam_search_ualign(
            model=model,
            prod=prod,
            start_tokens=start_tokens,
            device=device,
            tokenizer=tokenizer,
            beam_size=beam_size,
            **kwargs,
        )
    if model_type == "matchretro":
        if atom_symbols is None:
            raise ValueError("MatchRetro beam search requires atom_symbols")
        return beam_search_matchretro(
            model=model,
            prod=prod,
            start_tokens=start_tokens,
            atom_symbols=atom_symbols,
            device=device,
            tokenizer=tokenizer,
            beam_size=beam_size,
            beam_token=beam_token,
            beam_match=beam_match,
            **kwargs,
        )
    raise ValueError(f"Unsupported inference model: {model_type}")
