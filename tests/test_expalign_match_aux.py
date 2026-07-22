import types

import pytest
import torch

from model.expalign import ExpAlign
from utils.inference_tools import (
    EXPALIGN_MODE_AUTO,
    EXPALIGN_MODE_FULL,
    EXPALIGN_MODE_MATCH_AUX,
    beam_search_expalign,
    load_model_for_inference,
    resolve_expalign_inference_mode,
)


class _TinyGraph:
    def to(self, device):
        return self


class _TinyTokenizer:
    def __init__(self):
        tokens = ["<PAD>", "<START>", "<END>", "(", ")", "C", "O"]
        self.token2idx = {token: idx for idx, token in enumerate(tokens)}
        self.idx2token = {idx: token for token, idx in self.token2idx.items()}

    def encode1d(self, tokens):
        return [self.token2idx[token] for token in tokens]

    def decode1d(self, token_ids):
        return "".join(self.idx2token[idx] for idx in token_ids)


def _make_model(match_as_aux_loss=True):
    torch.manual_seed(7)
    model = ExpAlign(
        model="gat",
        n_words=7,
        encoder_layer=2,
        decoder_layer=1,
        dim=8,
        n_heads=2,
        dropout=0.0,
        max_len=16,
        match_as_aux_loss=match_as_aux_loss,
    ).eval()

    memory = torch.randn(1, 3, 8)
    memory_padding = torch.tensor([[False, False, True]])

    def encode(_self, _graph):
        return memory, memory_padding

    model.encode = types.MethodType(encode, model)
    return model


def _model_arch():
    return {
        "model": "gat",
        "n_words": 7,
        "encoder_layer": 2,
        "decoder_layer": 1,
        "dim": 8,
        "n_heads": 2,
        "dropout": 0.0,
        "max_len": 16,
    }


def _run_tiny_beam(model, use_kv_cache):
    return beam_search_expalign(
        model=model,
        prod=_TinyGraph(),
        start_tokens=["<START>"],
        atom_symbols=None,
        device=torch.device("cpu"),
        tokenizer=_TinyTokenizer(),
        beam_size=3,
        max_len=4,
        use_kv_cache=use_kv_cache,
    )


def test_aux_inference_skips_matcher_and_lg_predictor():
    model = _make_model()
    calls = {"matcher": 0, "cls_layer": 0}

    def count_matcher(_module, _inputs, _output):
        calls["matcher"] += 1

    def count_cls(_module, _inputs, _output):
        calls["cls_layer"] += 1

    matcher_hook = model.matcher.register_forward_hook(count_matcher)
    cls_hook = model.cls_layer.register_forward_hook(count_cls)
    try:
        _run_tiny_beam(model, use_kv_cache=True)
    finally:
        matcher_hook.remove()
        cls_hook.remove()

    assert calls == {"matcher": 0, "cls_layer": 0}


def test_aux_beam_kv_cache_matches_uncached_decoding():
    model = _make_model()
    cached = _run_tiny_beam(model, use_kv_cache=True)
    uncached = _run_tiny_beam(model, use_kv_cache=False)

    assert cached[0]["answer"] == uncached[0]["answer"]
    assert cached[0]["logits"] == pytest.approx(
        uncached[0]["logits"], rel=1e-5, abs=1e-5
    )


def test_expalign_checkpoint_modes_cannot_be_cross_loaded():
    full_model = _make_model(match_as_aux_loss=False)
    aux_model = _make_model(match_as_aux_loss=True)

    with pytest.raises(RuntimeError, match="checkpoint mode mismatch"):
        aux_model.load_state_dict(full_model.state_dict(), strict=False)
    with pytest.raises(RuntimeError, match="checkpoint mode mismatch"):
        full_model.load_state_dict(aux_model.state_dict(), strict=False)

    legacy_full_state = full_model.state_dict()
    legacy_full_state.pop("_match_as_aux_loss_mode")
    _make_model(match_as_aux_loss=False).load_state_dict(
        legacy_full_state, strict=True
    )
    with pytest.raises(RuntimeError, match="unmarked legacy"):
        _make_model(match_as_aux_loss=True).load_state_dict(
            legacy_full_state, strict=False
        )


def test_inference_mode_auto_uses_checkpoint_marker():
    aux_state = _make_model(match_as_aux_loss=True).state_dict()
    mode, legacy = resolve_expalign_inference_mode(
        aux_state, requested_mode=EXPALIGN_MODE_AUTO
    )
    assert mode == EXPALIGN_MODE_MATCH_AUX
    assert not legacy

    legacy_full_state = _make_model(match_as_aux_loss=False).state_dict()
    legacy_full_state.pop("_match_as_aux_loss_mode")
    mode, legacy = resolve_expalign_inference_mode(
        legacy_full_state, requested_mode=EXPALIGN_MODE_AUTO
    )
    assert mode == EXPALIGN_MODE_FULL
    assert legacy

    with pytest.raises(ValueError, match="CLI/checkpoint mode mismatch"):
        resolve_expalign_inference_mode(
            aux_state, requested_mode=EXPALIGN_MODE_FULL
        )


def test_inference_loader_builds_mode_from_checkpoint(tmp_path):
    checkpoint = tmp_path / "aux_model.pth"
    torch.save(
        _make_model(match_as_aux_loss=True).state_dict(), checkpoint
    )

    model, mode, legacy = load_model_for_inference(
        ExpAlign,
        _model_arch(),
        checkpoint,
        torch.device("cpu"),
        expalign_mode=EXPALIGN_MODE_AUTO,
    )

    assert model.match_as_aux_loss
    assert mode == EXPALIGN_MODE_MATCH_AUX
    assert not legacy
