import torch

from .canonical_align import CanonicalAlign
from .canonical_align import TOKEN_TYPE_LG
from .shared_layers import PositionalEncoding
from utils.tensor_utils import graph2batch


TOKEN_TYPE_MODE_SYMBOL_LG = "symbol_lg"
TOKEN_TYPE_MODE_SYMBOL_ONLY = "symbol_only"
TOKEN_TYPE_MODE_CHOICES = (
    TOKEN_TYPE_MODE_SYMBOL_LG,
    TOKEN_TYPE_MODE_SYMBOL_ONLY,
)
_TOKEN_TYPE_MODE_TO_ID = {
    TOKEN_TYPE_MODE_SYMBOL_ONLY: 0,
    TOKEN_TYPE_MODE_SYMBOL_LG: 1,
}
_TOKEN_TYPE_MODE_MARKER = "_memory_align_token_type_mode"


class MemoryAlignNoMatcher(CanonicalAlign):
    """Full-memory-PE ablation without matched-index PE or matcher."""

    def __init__(
        self,
        *args,
        max_len=512,
        dropout=0.0,
        token_type_mode=TOKEN_TYPE_MODE_SYMBOL_LG,
        **kwargs,
    ):
        if token_type_mode not in TOKEN_TYPE_MODE_CHOICES:
            raise ValueError(
                f"Unsupported token_type_mode '{token_type_mode}'; "
                f"expected one of {TOKEN_TYPE_MODE_CHOICES}"
            )
        self.token_type_mode = token_type_mode
        super(MemoryAlignNoMatcher, self).__init__(
            *args,
            max_len=max_len,
            dropout=dropout,
            with_lg_modules=True,
            **kwargs,
        )
        del self._canonical_align_model
        self.register_buffer(
            "_memory_align_no_matcher_model",
            torch.tensor(1, dtype=torch.uint8),
        )
        self.register_buffer(
            _TOKEN_TYPE_MODE_MARKER,
            torch.tensor(
                _TOKEN_TYPE_MODE_TO_ID[token_type_mode],
                dtype=torch.uint8,
            ),
        )
        self.memory_pe = PositionalEncoding(
            emb_size=self.dim,
            dropout=dropout,
            maxlen=max_len,
        )
        self.set_token_type_mode(token_type_mode)

    def set_token_type_mode(self, token_type_mode):
        if token_type_mode not in TOKEN_TYPE_MODE_CHOICES:
            raise ValueError(
                f"Unsupported token_type_mode '{token_type_mode}'; "
                f"expected one of {TOKEN_TYPE_MODE_CHOICES}"
            )
        self.token_type_mode = token_type_mode
        mode_id = _TOKEN_TYPE_MODE_TO_ID[token_type_mode]
        getattr(self, _TOKEN_TYPE_MODE_MARKER).fill_(mode_id)
        enable_lg = token_type_mode == TOKEN_TYPE_MODE_SYMBOL_LG
        self.lg_rep.requires_grad_(enable_lg)
        self.cls_layer.requires_grad_(enable_lg)
        return self

    def _beam_search_uses_lg(self):
        return self.token_type_mode == TOKEN_TYPE_MODE_SYMBOL_LG

    def _add_type_embedding(self, token_embedding, token_type):
        if (
            self.token_type_mode == TOKEN_TYPE_MODE_SYMBOL_ONLY
            and torch.any(token_type == TOKEN_TYPE_LG)
        ):
            raise ValueError("symbol_only mode does not accept LG token types")
        return super(MemoryAlignNoMatcher, self)._add_type_embedding(
            token_embedding,
            token_type,
        )

    def encode(self, graph):
        node_feats = self.encoder(graph)
        memory = graph2batch(node_feats, graph.batch_mask)
        memory = self.memory_pe(memory)
        padding_mask = torch.logical_not(graph.batch_mask)
        return memory, padding_mask

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        marker_key = prefix + _TOKEN_TYPE_MODE_MARKER
        marker = state_dict.get(marker_key)
        expected_mode_id = _TOKEN_TYPE_MODE_TO_ID[self.token_type_mode]
        expected_marker = getattr(
            self, _TOKEN_TYPE_MODE_MARKER
        ).detach().clone()
        if marker is None:
            checkpoint_mode_id = 1
        elif not torch.is_tensor(marker) or marker.numel() != 1:
            checkpoint_mode_id = None
            error_msgs.append(
                f"Invalid memory no-matcher mode marker at '{marker_key}'"
            )
        else:
            checkpoint_mode_id = int(marker.item())

        if (
            checkpoint_mode_id is not None
            and checkpoint_mode_id not in _TOKEN_TYPE_MODE_TO_ID.values()
        ):
            error_msgs.append(
                f"Invalid memory no-matcher mode id {checkpoint_mode_id} "
                f"at '{marker_key}'"
            )
        elif (
            checkpoint_mode_id is not None
            and checkpoint_mode_id != expected_mode_id
        ):
            error_msgs.append(
                "Memory no-matcher checkpoint mode mismatch: checkpoint "
                f"mode id is {checkpoint_mode_id}, model mode is "
                f"'{self.token_type_mode}'."
            )
        state_dict[marker_key] = expected_marker
        super(MemoryAlignNoMatcher, self)._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(
        self,
        graph,
        tgt,
        token_type,
        tgt_mask=None,
        tgt_key_padding_mask=None,
    ):
        if self.token_type_mode == TOKEN_TYPE_MODE_SYMBOL_LG:
            return super(MemoryAlignNoMatcher, self).forward(
                graph=graph,
                tgt=tgt,
                token_type=token_type,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
            )
        if tgt.shape != token_type.shape:
            raise ValueError("tgt and token_type must have the same shape")
        if tgt.shape[1] < 2:
            raise ValueError("tgt length must be at least 2")
        if torch.any(token_type == TOKEN_TYPE_LG):
            raise ValueError("symbol_only mode does not accept LG token types")
        memory, memory_padding = self.encode(graph)
        decoder_input = self._compose_typed_token(
            tgt[:, :-1], token_type[:, :-1]
        )
        input_len = decoder_input.shape[1]
        if tgt_mask is not None:
            if tgt_mask.shape[0] < input_len or tgt_mask.shape[1] < input_len:
                raise ValueError("tgt_mask is shorter than the decoder input")
            tgt_mask = tgt_mask[:input_len, :input_len]
        decoder_padding = (
            None
            if tgt_key_padding_mask is None
            else tgt_key_padding_mask[:, :input_len]
        )
        decoded = self.decoder(
            tgt=decoder_input,
            memory=memory,
            tgt_mask=tgt_mask,
            memory_mask=None,
            tgt_key_padding_mask=decoder_padding,
            memory_key_padding_mask=memory_padding,
        )
        return self.out_layer(decoded), None
