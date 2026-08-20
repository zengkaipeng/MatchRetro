# MatchRetro

**Official implementation of _[paper title placeholder]_.**

MatchRetro predicts reactant SMILES from a product molecular graph. This repository provides:

- `MatchRetro`, the model introduced by this project, which uses explicit atom-to-token alignment labels constructed from an implicit-alignment procedure;
- `UAlign`, a reproduced baseline of [*UAlign: pushing the limit of template-free retrosynthesis prediction with unsupervised SMILES alignment*](https://link.springer.com/article/10.1186/s13321-024-00877-2). This implementation follows the algorithm described in the paper more closely than the accompanying [official UAlign repository](https://github.com/zengkaipeng/UAlign).

Both implementations provide Stage-I graph-to-SMILES training, Stage-II retrosynthesis training, beam decoding, greedy decoding, EMA support, and KV-cached inference.

## Published Data

Datasets and model assets are identified by explicit variant names so that the dataset, tokenizer, architecture, EMA schedule, and checkpoint can be matched unambiguously. Architecture and EMA configurations are provided for USPTO-50K, USPTO-FULL, and USPTO-MIT under `configs/model_arch/` and `configs/ema/`. USPTO-50K class-known and class-unknown runs share the same files:

```text
configs/model_arch/uspto_50k.json
configs/ema/uspto_50k.json
```

Use `--num_class 0` for the `uspto_50k_class_unknown` variant and `--num_class 11` for the `uspto_50k_class_known` variant. Stage I uses this value to construct a Stage-II-compatible tokenizer while keeping class embeddings disabled; Stage II and inference use the same value to activate class conditioning. As dataset, tokenizer, and checkpoint bundles are added, this section will link each matched bundle and its usage command. Do not combine files from different variants unless the corresponding manifest says that they are compatible.

## Environment Setup

MatchRetro was trained on Linux with Python 3.10, PyTorch 2.3.0, CUDA 12.1, and PyG 2.6.1. The setup script creates either a named Conda environment or a path-based prefix, installs this software stack in stages, and verifies the result. Training and practical inference are GPU workloads; use `--allow-cpu` only for an intentional CPU-only smoke test.

### Setup

Training and aligned-label construction call `Chem.MolToSmilesGivenOrder` and therefore use the MatchRetro-modified RDKit. The following command shows the complete recommended training setup, including the installation location, RDKit installation mode, PyG acceleration packages, and RDKit build parallelism:

```bash
bash scripts/env/setup_environment.sh \
  --env-name matchretro-training \
  --rdkit-profile modified \
  --install-mode conda \
  --pyg-extensions always \
  --jobs 8
```

If you only want to load already-trained checkpoints for inference, use the `official` profile. It installs official RDKit 2024.09.2 directly from conda-forge and skips the modified-RDKit C++ compilation:

```bash
bash scripts/env/setup_environment.sh \
  --env-name matchretro-inference \
  --rdkit-profile official \
  --pyg-extensions always
```

The examples use named environments. Replace `--env-name NAME` with `--env-prefix /path/to/environment` when the environment should live on a particular disk; the names and paths are user-selected examples. The two environment selectors are mutually exclusive. Repository-local prefixes under `envs/` are supported, and that directory is ignored so environments are not accidentally committed.

The environment entry points live under `scripts/env/`, while end-to-end workflow examples live under `scripts/examples/`. The modified build starts from the official RDKit `Release_2024_09` source, applies the tracked [`rdkit_modified/`](rdkit_modified/) overlay, and installs into the selected Conda environment. Normal downstream commands then need only `conda activate`; repeated `RDBASE`, `PYTHONPATH`, and `LD_LIBRARY_PATH` exports are not required. The compiled PyG operators are recommended for both inference and training, although their speed benefit depends on graph size, batch size, and workload.

These commands show the recommended configurations. For every setup option, including named versus prefix environments, modified-RDKit installation modes, working and source directories, PyG extensions, parallel jobs, and CPU-only verification, see [Environment setup](docs/environment_setup.md). That guide also documents the package order, verification, and troubleshooting paths.

To compile only the modified RDKit inside an existing Conda environment or another pipeline, see [Modified RDKit build](docs/modified_rdkit_build.md). That standalone path does not install PyTorch, PyG, or Numba.

### Environment verification

After activating an environment, run the verifier for the selected RDKit profile:

```bash
MATCHRETRO_RDKIT_PROFILE=official bash scripts/env/test_environment.sh
```

or:

```bash
MATCHRETRO_RDKIT_PROFILE=modified bash scripts/env/test_environment.sh
```

The verifier checks dependency versions, the selected RDKit profile, CUDA availability, MatchRetro/UAlign imports, and a model-layer forward pass. The modified build additionally runs RDKit's CTest suite and focused traversal/chemical-equivalence tests for `MolToSmilesGivenOrder`. Set `MATCHRETRO_ALLOW_CPU=1` only for an intentional CPU-only check.

#### Modified RDKit marker

A correctly installed modified training package reports:

```python
import rdkit
from rdkit import Chem

assert rdkit.__version__ == "2024.09.2"
assert rdkit.__matchretro_version__ == "2024.09.2+matchretro.1"
assert hasattr(Chem, "MolToSmilesGivenOrder")
```

The upstream `rdkit.__version__` is preserved for compatibility; `rdkit.__matchretro_version__` is the explicit MatchRetro patch marker.

## Data Preparation

Obtain the raw USPTO datasets by following the procedure in the [UAlign paper](https://link.springer.com/article/10.1186/s13321-024-00877-2), or use the raw and processed files in [UAlign's published data](https://drive.google.com/drive/folders/1hADgJ_Sga7xVao73ChlQy74bieS-5kYX?usp=drive_link), as linked from its [`newgnn` branch](https://github.com/zengkaipeng/UAlign/tree/newgnn). From the repository root, clean each USPTO-50K or USPTO-FULL CSV split with the shared cleaner, or clean all three USPTO-MIT text splits together:

```bash
python -m data_processing.clear_uspto_full_and_50k RAW_SPLIT.csv OUTPUT_DIR
python -m data_processing.clear_uspto_mit --input_folder RAW_MIT_DIR --output_dir OUTPUT_DIR
```

These commands write the `canonicalized_*` files consumed by the remaining preparation steps. Matching canonicalized files will also be distributed through MatchRetro's Google Drive; its link will be added to [Published Data](#published-data) with the completed data release.

For each train, validation, and test split, run `python -m data_processing.make_multi_random_smiles_dataset` to create `cano_<split>_<N>x.json`, then pass all three JSON files to `python -m data_processing.generate_tokens`. Use `N=20` for USPTO-50K, `N=5` for USPTO-FULL, and `N=10` for USPTO-MIT. Only the augmented validation JSON is used during training; the train and test augmented JSON files are generated solely to build a more comprehensive tokenizer, because randomized SMILES can expose syntax tokens such as additional ring-closure tokens. Run either module with `--help` for its complete arguments; the paper provides the detailed preparation procedure.

## Training

Training has two stages. Stage I trains graph-to-SMILES reconstruction, and Stage II trains retrosynthesis. The aligned-label construction path is the only part that requires the modified RDKit described above.

Run training commands from the repository root. MatchRetro does not require package installation; Python loads the training modules directly from the checkout.

### MatchRetro

```bash
python -m training.matchretro.stage1 --help
python -m training.matchretro.stage2 --help
```

The complete single-node USPTO-50K example runs Stage I and Stage II with one shared seed. It defaults to the class-unknown variant:

```bash
bash scripts/examples/uspto_50k/train.sh
```

Use `NUM_CLASS=11 bash scripts/examples/uspto_50k/train.sh` for the class-known variant. Set `NPROC_PER_NODE`, `DATA_ROOT`, `PROCESSED_ROOT`, `MODEL_ARCH_PATH`, and the other variables documented in [Training](docs/training.md) to adapt the example to your files or GPU count.

### UAlign

```bash
python -m training.ualign.stage1 --help
python -m training.ualign.stage2 --help
```

For a custom distributed run, use the corresponding `stage1_ddp` or `stage2_ddp` module with `torchrun --module`. For example:

```bash
torchrun \
  --standalone \
  --nproc-per-node 4 \
  --module training.matchretro.stage2_ddp \
  <other required arguments>
```

Select the dataset, tokenizer, architecture, EMA schedule, and checkpoints from one matching published-data variant. The [Training guide](docs/training.md) explains the public 50K workflow and how the paper relates to the larger USPTO-MIT and USPTO-FULL experiments.

### Stage-II evaluation

The Stage-II trainers use the existing fast, teacher-forced evaluation by default. Add `--use_greedy_eval` when validation and checkpoint selection should instead reflect free-running generation:

```bash
python -m training.matchretro.stage2 <other required arguments> --use_greedy_eval
```

This mode greedily decodes one reactant SMILES for each validation product and compares the canonicalized prediction with the canonicalized reference. It reports `canonical_acc` and `valid_smiles_rate`, selects checkpoints by canonical accuracy with validity as the tie-breaker, and stops early only after neither metric has improved within the configured early-stop window. The test split is decoded once after reloading the selected checkpoint.

Greedy evaluation uses KV-cached decoding and retries a batch once without the cache if CUDA runs out of memory. `--eval_bs` controls its validation/test batch size and defaults to the training `--bs`. `--max_len` controls its generation limit and defaults to 500, subject to the model architecture limit. Both arguments are accepted only together with `--use_greedy_eval`. The option is available in the single-GPU and DDP Stage-II trainers for MatchRetro and UAlign. DDP trainers also accept `--silence` to hide progress bars while retaining epoch and final summaries.

## Inference

When the task is limited to loading already-trained checkpoints for inference, no aligned training labels are constructed. In that case, the `official` profile provides the required RDKit runtime directly from conda-forge and avoids compiling the modified C++ package. Use the `modified` profile for workflows that construct aligned labels or train models.

### Batch beam-search inference

`inference.beam_dataset` is the primary inference module for dataset evaluation with MatchRetro or the UAlign baseline. It supports batched beam search, optional SMILES augmentation, internal reranking, sharded row ranges, KV-cached decoding, and incremental JSON output. `evaluation.directory` evaluates one directory of output shards with canonical-SMILES Top-k accuracy.

```bash
python -m inference.beam_dataset --help
python -m evaluation.directory --help
```

Prepare its forward-prediction inputs with `python -m data_processing.prepare_round_input --help`, then run round-trip evaluation with `python -m evaluation.round_trip --help`.

The complete USPTO-50K example runs canonical and 20-view test-time-augmentation inference for one checkpoint:

```bash
bash scripts/examples/uspto_50k/inference.sh
```

Use the same `NUM_CLASS` value used for training. Set `CHECKPOINT`, `TOKEN_CKPT`, `DATA_ROOT`, `DEVICE`, and the other variables documented in [Training](docs/training.md) when using a different bundle or machine.

Replace the data, checkpoint, and tokenizer paths with files from one matching published bundle. To run the reproduced baseline, use `--model_type ualign` with its matching model architecture, tokenizer, and checkpoint; MatchRetro-specific `--beam_token` and `--beam_match` settings are then ignored.

The augmentation count determines how the beam candidates are combined:

- With `--aug_time 1`, the model decodes one canonical product view. Invalid reactant SMILES are removed, chemically equivalent predictions are canonicalized and merged, and the final order follows their accumulated model probabilities from beam search.
- With `--aug_time N` for `N > 1`, the model decodes the canonical product view plus `N - 1` randomized SMILES views independently. Each branch is canonicalized and deduplicated before the ranked lists are combined. If $c_{n,r}$ is the candidate at one-based rank $r$ in view $n$, its final score is

$$
\operatorname{Score}(c)=\sum_{n=1}^{N}\sum_{r=1}^{K_n}\frac{\mathbb{I}(c=c_{n,r})}{1+\alpha(r-1)}.
$$

Contributions are therefore summed across views, so candidates supported near the top of multiple views move upward. `--score_alpha` sets $\alpha$ and defaults to `0.1`.

There is no separate reranking-mode option: `aug_time` selects the rule required for that setting. The JSON score array keeps the historical field name `prediction.logits` for compatibility. For one view it contains log accumulated probabilities; for multiple views it contains the rank-aggregation scores described above.

Use the dataset, tokenizer, model configuration, EMA configuration, and checkpoint from one matching bundle in [Published Data](#published-data).

### Single-product beam-search inference

`inference.beam_single` runs beam search for one product SMILES and prints the ranked prediction object. It supports the same MatchRetro/UAlign model selection, augmentation-dependent reranking, beam controls, and KV cache as the dataset entry point. Use `--output_json` to save the result; models whose architecture defines reaction classes also require `--input_class`.

```bash
python -m inference.beam_single --help
```

### Optional greedy inference

`inference.greedy_dataset` provides batched one-candidate decoding for MatchRetro and UAlign. It is intended for diagnostics, lightweight checks, and workflows that explicitly need greedy decoding; beam search remains the normal released-model evaluation path. MatchRetro does not provide separate greedy prediction-result files in the released data.

```bash
python -m inference.greedy_dataset --help
```

Greedy decoding uses one unaugmented product view and writes one decoded SMILES string at `prediction.answer`. Its output has the following structure:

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

The root `answer` field contains the output records; within each record, `prediction.answer` is the greedy prediction and the record-level `answer` is the reference from the input file. Greedy decoding enables the KV cache by default; if a batch raises a CUDA out-of-memory error, the shared inference helper clears the failed cache state and retries that batch once without KV caching. Use `--disable_kv_cache` to disable cached decoding from the start. Generation length, batch size, row range, and output location are configurable through the options shown by `--help`.
