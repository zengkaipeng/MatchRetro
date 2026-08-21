# Training and inference guide

This guide describes the public training and inference workflow. Training uses the `modified` RDKit profile. Environment creation, Conda packages, and modified-RDKit installation belong in [Environment setup](environment_setup.md); this file assumes that the documented Conda environment is already activated.

## Public example

The repository includes one complete, portable USPTO-50K example. It runs MatchRetro Stage I and Stage II on one node and uses the same seed and reaction-class setting for both stages:

```bash
bash scripts/examples/uspto_50k/train.sh
```

The default `NUM_CLASS=0` runs the class-unknown variant. Use `NUM_CLASS=11 bash scripts/examples/uspto_50k/train.sh` for the class-known variant.

After training, run canonical inference (`aug_time=1`) and 20-view test-time augmentation (TTA, `aug_time=20`) with:

```bash
bash scripts/examples/uspto_50k/inference.sh
```

The scripts use `torchrun --standalone` and do not depend on Slurm, a site-specific GPU variable, an RDKit source-tree environment, or a package installation of this repository. Run them from the repository root or let the scripts change to it automatically.

## Prepared data

Training consumes MatchRetro-prepared reaction CSVs, an augmented validation JSON, and a token-vocabulary JSON. Follow the [Data preparation guide](data_preparation.md) to reproduce these files from raw USPTO data, or use one matching dataset variant from [Published Data](../readme.md#published-data). Keep the prepared files and resulting tokenizer, configuration, and checkpoint within the same variant.

## Data and configuration variables

The training example expects `data/uspto-50k/canonicalized_raw_{train,val,test}.csv`, `processed_data/uspto-50k/cano_val_20x.json`, and `processed_data/uspto-50k/50k_tokens.json`. Large data files are distributed separately from the code checkout, so set `DATA_ROOT`, `PROCESSED_ROOT`, `TRAIN_DATA_PATH`, `VALID_DATA_PATH`, and `TOKEN_PATH` when they are stored elsewhere.

Both variants use `configs/model_arch/uspto_50k.json` and the shared `configs/ema/uspto_50k.json` schedule. The architecture JSON records the shared backbone only. `NUM_CLASS=0` selects class-unknown mode, while `NUM_CLASS=11` prepares the class-token vocabulary in Stage I and activates the 11-class embeddings in Stage II and inference.

The training script defaults to four processes, seed 2026, Stage-I batch size 128, and Stage-II batch size 128. Set `NPROC_PER_NODE` and the `STAGE1_*` or `STAGE2_*` variables in the script environment to adapt those values. Stage I and Stage II must use the same `NUM_CLASS`; a mismatched Stage-I tokenizer is rejected before checkpoint loading.

The Stage-I outputs are written below `STAGE1_BASE_LOG/gat/STAGE1_LOG_NAME/`, and Stage II consumes its `model.pth` and `token.pkl` files. Stage-II outputs are written below `STAGE2_BASE_LOG/gat/STAGE2_LOG_NAME/`, which is the default checkpoint location used by `inference.sh`. Class-unknown training artifacts default to `log/uspto_50k_class_unknown/`, class-known artifacts default to `log/uspto_50k_class_known/`, and prediction outputs use the corresponding variant name below `results/`.

The one-seed example is intentionally separate from historical retry and multi-seed launchers. Those launchers record the experiments used for analysis and are not required to understand or run the public workflow.

## GPU count and memory

The USPTO-50K example is a single-node workflow whose reported run used four 80 GB GPUs. The reported USPTO-MIT and USPTO-FULL experiments used 144 GB NVIDIA H200 GPUs. On an 80 GB GPU, start with approximately half of the reported per-rank batch size for those larger experiments, then reduce it further if needed and increase gradient accumulation to preserve the effective batch size. This is a practical starting point rather than a hardware guarantee because memory use depends on graph size, target length, batch collation, and software versions.

The paper is the source of truth for the dataset-specific architecture, optimizer, scheduler, effective batch, and reported resource settings. The public script demonstrates the workflow and does not attempt to encode every historical experiment or require multi-node infrastructure. Distributed training synchronizes ranks; inference can instead be split into independent row ranges when throughput is needed.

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

## Inference

`inference.beam_dataset` is the normal released-model evaluation entry point. The example uses beam size 20, MatchRetro token beam 10, match beam 3, maximum length 500, and KV caching. It runs canonical inference with `aug_time=1` and log-probability ranking, then 20-view TTA inference with `aug_time=20` and rank aggregation; there is no separate ranking-mode argument. Published directories beginning with `aug1` correspond to the paper's canonical setting, while `augN` directories for `N > 1` correspond to its TTA setting.

Set `NUM_CLASS` to the value used to train the checkpoint, then set `CHECKPOINT`, `TOKEN_CKPT`, `MODEL_ARCH_PATH`, `DATA_ROOT`, `DEVICE`, `CANONICAL_BS`, `TTA_BS`, and `OUTPUT_ROOT` to use another published bundle or machine. To process disjoint row ranges on multiple devices, run the same module with different `--start_id`, `--end_id`, and `--device` values and then evaluate the output directory with `python -m evaluation.directory --help`.

### Single-product and greedy inference

Use `python -m inference.beam_single --help` to run beam search for one product. Use `python -m inference.greedy_dataset --help` for diagnostic one-candidate dataset decoding. Greedy inference uses one unaugmented product view and writes one SMILES string at `prediction.answer`:

```json
{
  "args": {"...": "..."},
  "answer": [
    {
      "query": "reactants>>product",
      "idx": 1,
      "rxn_class": null,
      "prediction": {"answer": "predicted_reactants"},
      "answer": "reference_reactants"
    }
  ]
}
```

## Evaluation

### Top-k accuracy

Run canonical-SMILES Top-k evaluation with:

```bash
python -m evaluation.directory \
  --path <prediction-directory> \
  --top_k 1 3 5 10
```

`evaluation.directory` reads every directly contained `.json` file as an inference shard and does not select files by prefix. The directory must therefore contain only shards from one seed and one inference profile, each with the expected `args` and `answer` fields. Keep `index.json`, metric summaries, single-product outputs, and JSON files from other runs outside this directory. Non-JSON files and subdirectories are ignored. Use `--beam N` to search at most the first `N` predictions; it is automatically raised to at least the largest requested Top-k value.

### Round-trip accuracy

Round-trip evaluation uses MatchRetro's retrosynthesis candidates as inputs to a fixed forward-reaction model and checks whether the predicted product recovers the original product. The reported evaluation protocol uses the MatchRetro environment for RDKit-sensitive input preparation and metric calculation and uses the Molecular Transformer environment only for forward inference. This separation is part of the evaluation protocol: the legacy Molecular Transformer environment contains RDKit 2018.03.4, whose SMILES parsing and canonicalization behavior differs from RDKit 2024.09.2 and can mark or normalize MatchRetro predictions differently.

For exact reproduction, first activate the `modified` MatchRetro environment from [Environment setup](environment_setup.md), which is the profile used to prepare and score the reported round-trip artifacts, and verify that it is running with RDKit 2024.09.2 rather than the Molecular Transformer environment. The `official` profile remains sufficient for ordinary inference and evaluation with released assets. Prepare the forward-model inputs from a clean inference directory:

```bash
python -m data_processing.prepare_round_input \
  --data_path <prediction-directory> \
  --output_folder <round-trip-directory>
```

This creates `<round-trip-directory>/index.json` and `<round-trip-directory>/src.txt`. The preparation command inspects all directly contained `.json` files with a list-valued `answer`, so the prediction directory should follow the same one-run-only rule as Top-k evaluation.

Next, use a separate environment that follows the [Molecular Transformer](https://github.com/pschwllr/MolecularTransformer) installation requirements. The reference forward environment uses Python 3.5.6 and RDKit 2018.03.4. If an in-tree modified RDKit was activated through `RDBASE`, `PYTHONPATH`, and `LD_LIBRARY_PATH`, start a clean shell or remove those overrides before activating Molecular Transformer. Run `translate.py` from the Molecular Transformer checkout with the stereochemistry-aware averaged checkpoint `STEREO_mixed_augm_model_average_20.pt`:

```bash
cd /path/to/MolecularTransformer

python translate.py \
  -model /path/to/STEREO_mixed_augm_model_average_20.pt \
  -src <round-trip-directory>/src.txt \
  -output <round-trip-directory>/mol-trans-pred.txt \
  -fast \
  -gpu 0 \
  -batch_size 1024 \
  -max_length 500 \
  -verbose
```

This is the forward command used for the reported evaluation. Do not add `-beam_size 1`. The reference checkout defaults to `beam_size=5` and `n_best=1`, so it searches five beams and writes one product prediction per line of `src.txt`; changing to greedy forward decoding changes the results. The checkpoint choice, default beam behavior, `-fast`, and maximum length belong to the result-defining protocol; `-gpu` selects the device and `-batch_size` may be reduced if memory is insufficient.

Finally, leave the Molecular Transformer environment, reactivate the same MatchRetro environment used for preparation, and calculate round-trip accuracy from the MatchRetro repository root:

```bash
python -m evaluation.round_trip \
  --query_file <round-trip-directory>/index.json \
  --prediction_file <round-trip-directory>/mol-trans-pred.txt \
  --beams 20
```

Do not calculate the reported metric in the Molecular Transformer environment. With `--beams 20`, the evaluator reports Top-1, Top-3, Top-5, Top-10, and Top-20 round-trip accuracy.

## Relationship to the paper

The paper reports the complete dataset-specific settings and results for USPTO-50K, USPTO-MIT, and USPTO-FULL. The repository intentionally provides one portable 50K launcher instead of exposing every cluster-specific historical shell script; larger datasets can use the same training modules with smaller per-rank batches, gradient accumulation, and a distributed launcher appropriate to the user's machine.
