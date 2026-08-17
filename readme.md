# MatchRetro

MatchRetro is a molecular retrosynthesis project that predicts reactant SMILES from a product molecular graph. This release retains two model families:

- `ExpAlign`, which uses explicit atom-to-token alignment;
- `UAlign`, the retained implicit-alignment model.

Both families include Stage-I graph-to-SMILES training, Stage-II retrosynthesis training, beam decoding, greedy decoding, EMA support, and KV-cached inference.

## Release status

The current public model configuration is `uspto_50k_wocls`, the USPTO-50K variant without reaction-class embeddings:

```text
configs/model_arch/uspto_50k_wocls.json
configs/ema/uspto_50k_wocls.json
```

USPTO-Full and USPTO-MIT model architectures, public datasets, checkpoints, tokenizers, and their final pairings are still being prepared. They are intentionally marked as TODOs instead of being reconstructed from uncertain private artifacts.

## Getting started

MatchRetro supports Linux with Python 3.10, PyTorch 2.3.0, CUDA 12.1, and PyG 2.6.1. The setup script creates either a named Conda environment or a path-based prefix, installs dependencies in understandable stages, and verifies the result. Because training and practical inference are GPU workloads, setup requires a working CUDA device during its final smoke tests by default; use `--allow-cpu` only for a deliberately CPU-only smoke test.

### Inference environment

Inference uses the official RDKit 2024.09.2 package from conda-forge:

```bash
bash scripts/setup_environment.sh \
  -n matchretro-inference \
  --rdkit-profile official \
  --pyg-extensions always
```

Setup installs the five compatible PyG compiled operators by default. They are recommended for inference as well as training because their benefit depends on graph size, batch size, and the complete workload. Pass `--pyg-extensions never` only for minimal correctness testing or troubleshooting.

The official profile installs the validated NumPy/SciPy/MKL stack, including exactly `numpy=1.24.3`, with a solver-compatible Numba first and then lets Conda resolve the remaining RDKit runtime dependencies automatically. The modified profile enforces the same NumPy pin. The compiler, CMake, Catch2, Pytest, and other source-build prerequisites are installed only for the modified training profile.

### Training environment

Training-label construction requires the MatchRetro-modified RDKit because it calls the added `Chem.MolToSmilesGivenOrder` API:

```bash
bash scripts/setup_environment.sh \
  -n matchretro-training \
  --rdkit-profile modified \
  --install-mode conda \
  --pyg-extensions always \
  --jobs 8
```

The modified RDKit is installed into the Conda prefix by default, so later commands need only `conda activate`; they do not require repeated RDKit environment-variable exports.

### Environment location and customization

Use `-n/--env-name` for a normal named environment. Use `-p/--env-prefix` when the environment should live on a particular disk:

```bash
bash scripts/setup_environment.sh \
  -p /data/conda-envs/matchretro-inference \
  --rdkit-profile official
```

The two selectors are mutually exclusive. Prefix environments are activated by path, for example `conda activate /data/conda-envs/matchretro-inference`.

The setup script is also an executable description of the environment rather than a black box. It performs these main stages:

1. create Python 3.10.16;
2. install the tested numerical stack and the selected RDKit profile;
3. install PyTorch 2.3.0 with CUDA 12.1, followed by PyG 2.6.1 and OGB;
4. install the remaining runtime or source-build dependencies;
5. compile the modified RDKit last when training support is requested;
6. run the core tests, install the recommended PyG acceleration modules, and test again.

Users can adapt these stages to local package mirrors, storage layouts, or cluster policies. Keep the matched PyTorch/CUDA/PyG versions together, retain exactly `numpy=1.24.3`, and keep a modified-RDKit build after the other Conda package transactions so it is not replaced later.

See [the environment setup guide](docs/environment_setup.md) for named and prefix examples, the manual installation outline, source-build procedure, offline-server workflow, verification, and troubleshooting.

## Main entry points

### Inference

- `inference.py`: batch beam inference for ExpAlign and UAlign;
- `inference_one.py`: beam inference for one product SMILES;
- `greedy_inference.py`: batch greedy inference for ExpAlign and UAlign.

Beam inference selects its reranking behavior from augmentation count:

- `aug_time == 1` preserves the original `log_logits` behavior;
- `aug_time > 1` uses ensemble aggregation.

There is no CLI switch that can select a conflicting reranking mode. Greedy output stores one decoded SMILES string under `prediction.answer`.

Run an entry point with `--help` to inspect its current argument contract:

```bash
python inference.py --help
python inference_one.py --help
python greedy_inference.py --help
```

Complete public inference examples will be added with the checkpoint/tokenizer manifest so that paths and asset pairings are accurate.

### Training

ExpAlign:

```text
train_ae_expalign.py
train_ae_expalign_ddp.py
train_stageII_expalign.py
train_stageII_expalign_ddp.py
```

UAlign:

```text
train_ae_ualign.py
train_ae_ualign_ddp.py
train_stageII_ualign.py
train_stageII_ualign_ddp.py
```

Stage-I checkpoint, Stage-II checkpoint, data, tokenizer, and EMA pairings will be documented together when the public assets are finalized. Until then, use `python <entrypoint> --help` for the code-level interface and do not infer a production command from an unrelated experiment log.

## Repository layout

```text
configs/                 Model architecture and EMA configurations
data_processing/         Dataset preparation utilities
model/                   ExpAlign, UAlign, encoders, and decoders
rdkit_modified/          Minimal modified-RDKit source overlay
scripts/                 Environment, RDKit build, and verification scripts
smiles_tokens/           Available tokenizer assets
utils/                   Datasets, chemistry, inference, and training helpers
```

Evaluation utilities include `evaluate_dir.py`, `calc_round_trip.py`, and the data preparation program `data_processing/prepare_round_input.py`.

## Modified RDKit in one minute

Only training and aligned-label construction require the modified package. Ordinary inference should use:

```bash
conda install conda-forge::rdkit=2024.09.2
```

The training build uses the official `Release_2024_09` source plus [`rdkit_modified_code.zip`](rdkit_modified_code.zip). A correctly installed modified package reports:

```python
import rdkit
from rdkit import Chem

assert rdkit.__version__ == "2024.09.2"
assert rdkit.__matchretro_version__ == "2024.09.2+matchretro.1"
assert hasattr(Chem, "MolToSmilesGivenOrder")
```

The upstream `rdkit.__version__` is preserved for compatibility; `rdkit.__matchretro_version__` is the explicit patch marker.

## Verification

After activating an environment, run:

```bash
MATCHRETRO_RDKIT_PROFILE=official bash scripts/test_environment.sh
```

or, for the modified training profile:

```bash
MATCHRETRO_RDKIT_PROFILE=modified bash scripts/test_environment.sh
```

The verifier checks the selected RDKit profile, dependency versions, CUDA availability, ExpAlign/UAlign imports, and a model-layer forward pass. Set `MATCHRETRO_ALLOW_CPU=1` only for an intentional CPU-only smoke test. The modified source build additionally runs the complete RDKit CTest suite and focused traversal/chemical-equivalence tests for `MolToSmilesGivenOrder`.

## Pending public assets

- USPTO-Full model architecture;
- USPTO-MIT model architecture;
- dataset sources, layouts, preprocessing commands, and integrity checks;
- Stage-I and Stage-II checkpoints;
- tokenizer, model, dataset, checkpoint, and EMA pairings;
- download locations and checksums;
- end-to-end public training and inference examples;
- cloud storage layout, if the final release uses one.

These gaps do not change the released code paths; they are documentation and asset-publication tasks still in progress.
