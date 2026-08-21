# Training guide

This guide describes the public MatchRetro training workflow. Training uses the `modified` RDKit profile. Environment creation, Conda packages, and modified-RDKit installation belong in [Environment setup](environment_setup.md).

## Prerequisites

Activate the documented `modified` environment and run commands from the repository root. Training consumes MatchRetro-prepared reaction CSVs, an augmented validation JSON, and a token-vocabulary JSON. Follow the [Data preparation guide](data_preparation.md) to reproduce these files from raw USPTO data, or download one matching processed-data variant from [Published Data](../readme.md#published-data).

## Data setup

### Default layout

The USPTO-50K example works without path overrides when these files are present:

```text
data/uspto-50k/
|-- canonicalized_raw_train.csv
|-- canonicalized_raw_val.csv
`-- canonicalized_raw_test.csv

processed_data/uspto-50k/
|-- cano_val_20x.json
`-- 50k_tokens.json
```

Keep the prepared files, generated tokenizer, configuration, and checkpoint within the same dataset variant. The training launcher checks these inputs before starting Stage I.

### Custom data directories

Set the two root variables before launching when the files are stored elsewhere:

```bash
export DATA_ROOT=/path/to/prepared/uspto-50k
export PROCESSED_ROOT=/path/to/processed/uspto-50k
```

`DATA_ROOT` must contain `canonicalized_raw_{train,val,test}.csv`. `PROCESSED_ROOT` supplies the default `cano_val_20x.json` and `50k_tokens.json` paths. Advanced users can override `TRAIN_DATA_PATH`, `VALID_DATA_PATH`, and `TOKEN_PATH` individually, but `DATA_ROOT` is still required because Stage II reads the prepared split directory.

The example uses `configs/model_arch/uspto_50k.json` and `configs/ema/uspto_50k.json` by default. Set `MODEL_ARCH_PATH` or `EMA_CONFIG` only when using another compatible configuration.

## Hardware configuration

The unchanged USPTO-50K example targets one node with four 80 GB GPUs. It defaults to `NPROC_PER_NODE=4`, `STAGE1_BS=128`, `STAGE2_BS=128`, and one gradient-accumulation step in each stage. Running those defaults with fewer GPUs can cause device errors, while GPUs with less memory can run out of memory.

Set `NPROC_PER_NODE` to the available GPU count, reduce `STAGE1_BS` and `STAGE2_BS` as needed, and increase `STAGE1_GRAD_ACCUM_STEPS` and `STAGE2_GRAD_ACCUM_STEPS` when preserving the effective batch size. Memory use also depends on graph size, target length, batch collation, and software versions.

The reported USPTO-MIT and USPTO-FULL experiments used 144 GB NVIDIA H200 GPUs. On an 80 GB GPU, start with approximately half of the reported per-rank batch size for those larger experiments, then adjust batch size and gradient accumulation for the available hardware.

## MatchRetro training

The repository provides one portable, single-node USPTO-50K example. It runs Stage I and Stage II with one shared seed and defaults to class-unknown training (`NUM_CLASS=0`):

```bash
bash scripts/examples/uspto_50k/train.sh
```

Run the class-known variant with:

```bash
NUM_CLASS=11 bash scripts/examples/uspto_50k/train.sh
```

Stage I and Stage II must use the same `NUM_CLASS`; a mismatched Stage-I tokenizer is rejected before checkpoint loading. Both variants use the shared backbone architecture, while `NUM_CLASS=11` prepares the class-token vocabulary in Stage I and activates the 11-class embeddings in Stage II.

The launcher uses `torchrun --standalone` and does not depend on Slurm, a site-specific GPU variable, an RDKit source-tree environment, or package installation of this repository. It defaults to seed 2026; use `SEED` and the documented `STAGE1_*` or `STAGE2_*` variables to customize the run.

## Training outputs

Stage I writes `model.pth` and `token.pkl` below `STAGE1_BASE_LOG/gat/STAGE1_LOG_NAME/`. Stage II consumes those files and writes its final `model.pth` and `token.pkl` below `STAGE2_BASE_LOG/gat/STAGE2_LOG_NAME/`.

Class-unknown artifacts default to `log/uspto_50k_class_unknown/`, while class-known artifacts default to `log/uspto_50k_class_known/`. The inference example uses the Stage-II location selected by the same variant and seed. The one-seed public example is intentionally separate from historical retry and multi-seed launchers used for analysis.

## Custom MatchRetro training

Use `python -m training.matchretro.stage1 --help` and `python -m training.matchretro.stage2 --help` for single-device options. Use `torchrun --module training.matchretro.stage1_ddp` and `torchrun --module training.matchretro.stage2_ddp` for distributed training.

Stage-II uses fast teacher-forced validation by default. Add `--use_greedy_eval` to select checkpoints with canonical-SMILES accuracy and valid-SMILES rate from free-running evaluation; `--eval_bs` defaults to the training batch size, and cached decoding has an out-of-memory fallback. This option is independent of the beam-search inference script.

## UAlign baseline

The reproduced UAlign baseline provides corresponding single-device training modules:

```bash
python -m training.ualign.stage1 --help
python -m training.ualign.stage2 --help
```

For distributed training, use `training.ualign.stage1_ddp` or `training.ualign.stage2_ddp` with `torchrun --module`. UAlign uses its own model and loss path. Follow the official UAlign [`newgnn` branch](https://github.com/zengkaipeng/UAlign/tree/newgnn) for its dataset-specific architecture and training hyperparameters instead of copying values from the MatchRetro example, and use UAlign-produced tokenizers and checkpoints with these modules. MatchRetro checkpoints are not compatible with UAlign.

## Relationship to the paper

The paper reports the complete dataset-specific training settings and results for USPTO-50K, USPTO-MIT, and USPTO-FULL. The repository intentionally provides one portable 50K launcher instead of exposing every cluster-specific historical shell script; larger datasets can use the same training modules with smaller per-rank batches, gradient accumulation, and a distributed launcher appropriate to the user's machine.
