# ExpAlign Matching-as-Auxiliary Ablation

## Design

- `match_as_aux_loss` is opt-in and defaults to `False`.
- Decoder inputs use token embeddings only in this mode; `symbol_rep`, `lg_rep`, and absolute matching positional embeddings are not added. The two reps remain zero buffers solely to preserve checkpoint keys.
- Stage I keeps SMILES generation and matching losses.
- Stage II keeps SMILES generation, LG classification, and matching losses.
- Inference uses token-only beam search. LG prediction and matching are not called.
- Checkpoints carry a decoder-mode marker. Full and auxiliary-mode weights cannot be loaded across modes; unmarked legacy checkpoints are treated as full ExpAlign.
- Production inference defaults to `--expalign_mode auto`, loads weights on CPU, resolves the checkpoint mode before model construction, and records the resolved mode in output metadata.
- The existing explicit-alignment path and the completed four-seed repeat launcher are unchanged.

## Implemented

- Added the model flag and token-only ExpAlign beam-search path.
- Routed batch and single-example inference through token-only decoding when enabled.
- Added the flag to Stage I and Stage II entrypoints.
- Stage-II ablation checkpoint selection uses `token_acc`; normal ExpAlign still uses `overall_acc`.
- Corrected the default Stage-I log directory spelling to `log_expalign_ae`.
- Added `run_scripts/uspto_50k/expalign_shallow_ablation_matching_5seeds.sh`.

## Launcher Contract

The launcher trains one Stage-I checkpoint with seed `2026`, then starts five Stage-II runs from that same checkpoint using seeds `2026` through `2030`. By default all outputs are under `log_ablation/matching`.

The launcher also verifies that the modified RDKit fork is the imported package. Override paths or distributed settings with the environment variables used by the script when running on another host.

## Verification Status

- [x] Run `python -m compileall model utils` and the edited entrypoints.
- [x] Run CPU forward and token-only beam-search smoke tests with `match_as_aux_loss=True` and `False`.
- [x] Confirm the inference CLI exposes `--match_as_aux_loss`.
- [ ] Run the new launcher on the target cluster after confirming the configured RDKit and dataset paths.
