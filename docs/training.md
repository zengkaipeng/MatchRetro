# Training and inference guide

This guide describes the public training and inference workflow. Environment creation, Conda packages, and modified-RDKit installation belong in [Environment setup](environment_setup.md); this file assumes that the documented Conda environment is already activated.

## Public example

The repository includes one complete, portable USPTO-50K example. It runs MatchRetro Stage I and Stage II on one node and uses the same seed and reaction-class setting for both stages:

```bash
bash scripts/examples/uspto_50k/train.sh
```

The default `NUM_CLASS=0` runs the class-unknown variant. Use `NUM_CLASS=11 bash scripts/examples/uspto_50k/train.sh` for the class-known variant.

After training, run canonical beam inference and 20-view test-time augmentation with:

```bash
bash scripts/examples/uspto_50k/inference.sh
```

The scripts use `torchrun --standalone` and do not depend on Slurm, a site-specific GPU variable, an RDKit source-tree environment, or a package installation of this repository. Run them from the repository root or let the scripts change to it automatically.

## Data preparation

The public preparation commands are Python modules. They expect canonicalized CSV files with a `reactants>reagents>production` column and write flat JSON lists of randomized SMILES plus a tokenizer JSON:

```bash
python -m data_processing.make_multi_random_smiles_dataset --help
python -m data_processing.generate_tokens --help
```

The complete USPTO-50K launcher resolves the repository root automatically and prepares train, validation, and test corpora followed by the tokenizer:

```bash
bash scripts/examples/uspto_50k/prepare_data.sh
```

By default it reads `data/uspto-50k/canonicalized_raw_{train,val,test}.csv`, writes `processed_data/uspto-50k/cano_{train,val,test}_20x.json`, and creates `processed_data/uspto-50k/50k_tokens.json`. Set `DATA_ROOT`, `PROCESSED_ROOT`, `N_AUG`, `N_PROC`, or `SEED` to change those values. `N_PROC` controls both chunked molecule loading and randomized-SMILES generation. Randomized SMILES and output ordering are deterministic for a fixed seed and software environment. Canonical SMILES themselves remain defined by the RDKit version used to prepare the canonicalized CSV files.

The historical USPTO-50K tokenizer uses symbol-only `token_to_symbols` values. The current loader normalizes those values to `(symbol, 0)` so that the released non-isotope data remains compatible with isotope-aware MatchRetro code. Newly generated tokenizer JSON records `[symbol, isotope]` entries. The launcher passes `MAX_RING_NUMBER=10` to preserve the historical USPTO-50K ring-token range; larger datasets may select another explicit maximum.

## Data and configuration variables

The training example expects `data/uspto-50k/canonicalized_raw_{train,val,test}.csv`, `processed_data/uspto-50k/cano_val_20x.json`, and `processed_data/uspto-50k/50k_tokens.json`. Large data files are distributed separately from the code checkout, so set `DATA_ROOT`, `PROCESSED_ROOT`, `TRAIN_DATA_PATH`, `VALID_DATA_PATH`, and `TOKEN_PATH` when they are stored elsewhere.

Both variants use `configs/model_arch/uspto_50k.json` and the shared `configs/ema/uspto_50k.json` schedule. The architecture JSON records the shared backbone only. `NUM_CLASS=0` selects class-unknown mode, while `NUM_CLASS=11` prepares the class-token vocabulary in Stage I and activates the 11-class embeddings in Stage II and inference.

The training script defaults to four processes, seed 2026, Stage-I batch size 128, and Stage-II batch size 128. Set `NPROC_PER_NODE` and the `STAGE1_*` or `STAGE2_*` variables in the script environment to adapt those values. Stage I and Stage II must use the same `NUM_CLASS`; a mismatched Stage-I tokenizer is rejected before checkpoint loading.

The Stage-I outputs are written below `STAGE1_BASE_LOG/gat/STAGE1_LOG_NAME/`, and Stage II consumes its `model.pth` and `token.pkl` files. Stage-II outputs are written below `STAGE2_BASE_LOG/gat/STAGE2_LOG_NAME/`, which is the default checkpoint location used by `inference.sh`. Class-unknown training artifacts default to `log/uspto_50k_class_unknown/`, class-known artifacts default to `log/uspto_50k_class_known/`, and prediction outputs use the corresponding variant name below `results/`.

The one-seed example is intentionally separate from historical retry and multi-seed launchers. Those launchers record the experiments used for analysis and are not required to understand or run the public workflow.

## GPU count and memory

The USPTO-50K example is a single-node workflow whose reported run used four 80 GB GPUs. The reported USPTO-MIT and USPTO-FULL experiments used 144 GB NVIDIA H200 GPUs. On an 80 GB GPU, start with approximately half of the reported per-rank batch size for those larger experiments, then reduce it further if needed and increase gradient accumulation to preserve the effective batch size. This is a practical starting point rather than a hardware guarantee because memory use depends on graph size, target length, batch collation, and software versions.

The paper is the source of truth for the dataset-specific architecture, optimizer, scheduler, effective batch, and reported resource settings. The public script demonstrates the workflow and does not attempt to encode every historical experiment or require multi-node infrastructure. Distributed training synchronizes ranks; inference can instead be split into independent row ranges when throughput is needed.

## Custom training commands

Use `python -m training.matchretro.stage1 --help` and `python -m training.matchretro.stage2 --help` for single-device options. Use `torchrun --module training.matchretro.stage1_ddp` and `torchrun --module training.matchretro.stage2_ddp` for distributed training. The UAlign baseline has the corresponding `training.ualign` modules and uses its own loss path; do not substitute UAlign checkpoints or architecture files in a MatchRetro command.

Stage-II uses fast teacher-forced validation by default. Add `--use_greedy_eval` to select checkpoints with canonical-SMILES accuracy and valid-SMILES rate from free-running evaluation; `--eval_bs` defaults to the training batch size, and cached decoding has an out-of-memory fallback. This option is independent of the beam-search inference script.

## Inference settings

`inference.beam_dataset` is the normal released-model evaluation entry point. The example uses beam size 20, MatchRetro token beam 10, match beam 3, maximum length 500, and KV caching. It runs `aug_time=1` with `log_logits` ranking internally and `aug_time=20` with rank aggregation internally; there is no separate ranking-mode argument.

Set `NUM_CLASS` to the value used to train the checkpoint, then set `CHECKPOINT`, `TOKEN_CKPT`, `MODEL_ARCH_PATH`, `DATA_ROOT`, `DEVICE`, `CANONICAL_BS`, `TTA_BS`, and `OUTPUT_ROOT` to use another published bundle or machine. To process disjoint row ranges on multiple devices, run the same module with different `--start_id`, `--end_id`, and `--device` values and then evaluate the output directory with `python -m evaluation.directory --help`.

## Relationship to the paper

The paper reports the complete dataset-specific settings and results for USPTO-50K, USPTO-MIT, and USPTO-FULL. The repository intentionally provides one portable 50K launcher instead of exposing every cluster-specific historical shell script; larger datasets can use the same training modules with smaller per-rank batches, gradient accumulation, and a distributed launcher appropriate to the user's machine.
