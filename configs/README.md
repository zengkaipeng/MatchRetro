# Release configurations

Configuration files are grouped by purpose:

- `model_arch/` contains model architecture arguments passed through
  `--model_arch_path`.
- `ema/` contains EMA scheduler arguments passed through `--ema_config`.

The public `uspto_50k_wocls` variant does not use reaction-class embeddings.
Its model architecture was recovered from the `model_arch` block in
`results/ckpts/uspto-50k/tvx_512_wocls/log.json` in the development worktree.
The runtime `n_words` value is intentionally omitted because inference and
training derive it from the loaded tokenizer. Its EMA configuration uses the
same `uspto_50k_wocls` filename to make the intended pairing explicit.

The existing USPTO-Full and USPTO-MIT EMA schedules are retained under
`configs/ema/`; only their model architecture files remain pending.

## TODO

- Confirm and add the intended USPTO-Full model architecture.
- Confirm and add the intended USPTO-MIT model architecture.
- Clarify the public dataset sources, expected directory layouts,
  preprocessing commands, and integrity checks for all supported datasets.
- Clarify the released Stage-I and Stage-II checkpoints, tokenizer pairing,
  dataset/model pairing, download locations, and checksums.
