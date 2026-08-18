# MatchRetro

**Official implementation of _[paper title placeholder]_.**

MatchRetro predicts reactant SMILES from a product molecular graph. The codebase contains two model families:

- `ExpAlign`, the explicit atom-to-token alignment model introduced in the MatchRetro paper;
- `UAlign`, a reimplementation of [*UAlign: pushing the limit of template-free retrosynthesis prediction with unsupervised SMILES alignment*](https://link.springer.com/article/10.1186/s13321-024-00877-2).

The UAlign implementation in this repository follows the algorithm described in the paper more closely than the accompanying [official UAlign repository](https://github.com/zengkaipeng/UAlign). It is included as a reimplementation of that separate work; the "official implementation" label above refers to the MatchRetro paper, not to UAlign.

Both families provide Stage-I graph-to-SMILES training, Stage-II retrosynthesis training, beam decoding, greedy decoding, EMA support, and KV-cached inference.

## Published Data

Datasets and model assets are identified by a shared variant name so that the dataset, tokenizer, model configuration, EMA configuration, and checkpoint can be matched unambiguously. The first public configuration identifier is `uspto_50k_wocls`, the USPTO-50K variant without reaction-class embeddings:

```text
configs/model_arch/uspto_50k_wocls.json
configs/ema/uspto_50k_wocls.json
```

As dataset, tokenizer, checkpoint, and additional configuration bundles are added, this section will link each matched bundle and its usage command. Do not combine files from different variant names unless the corresponding manifest says that they are compatible.

## Environment Setup

MatchRetro is tested with Linux, Python 3.10, PyTorch 2.3.0, CUDA 12.1, and PyG 2.6.1. The setup script creates either a named Conda environment or a path-based prefix, installs dependencies in stages, and verifies the result. Training and practical inference are GPU workloads; use `--allow-cpu` only for an intentional CPU-only smoke test.

### Quick setup

If you only want to load already-trained checkpoints for inference, select the `official` profile below. It installs the official RDKit package from conda-forge and skips the more complex and time-consuming modified-RDKit C++ compilation:

```bash
bash scripts/setup_environment.sh \
  -n matchretro-inference \
  --rdkit-profile official \
  --pyg-extensions always
```

Training-label construction calls `Chem.MolToSmilesGivenOrder` and therefore uses the MatchRetro-modified RDKit:

```bash
bash scripts/setup_environment.sh \
  -n matchretro-training \
  --rdkit-profile modified \
  --install-mode conda \
  --pyg-extensions always
```

The training build starts from the official RDKit `Release_2024_09` source and applies [`rdkit_modified_code.zip`](rdkit_modified_code.zip). It is installed into the Conda prefix, so normal downstream commands need only `conda activate`; repeated `RDBASE`, `PYTHONPATH`, and `LD_LIBRARY_PATH` exports are not required. For a manually assembled checkpoint-only inference environment, the corresponding official package can be installed directly with `conda install conda-forge::rdkit=2024.09.2`.

The compiled PyG operators are recommended for both inference and training. Their speed benefit depends on graph size, batch size, and workload; pass `--pyg-extensions never` only for minimal correctness testing or troubleshooting.

### Environment location and customization

Use `-n/--env-name` for a normal named environment, or `-p/--env-prefix` when the environment should live on a particular disk. The selectors are mutually exclusive:

```bash
bash scripts/setup_environment.sh \
  -p /data/conda-envs/matchretro-inference \
  --rdkit-profile official
```

Activate a prefix environment with `conda activate /data/conda-envs/matchretro-inference`. Repository-local prefixes such as `-p envs/matchretro-training` are also supported; `envs/` is ignored so the environment is not accidentally committed.

The script is an executable description of the environment and can be adapted to local mirrors, storage layouts, or cluster policies. Keep the matched PyTorch/CUDA/PyG versions together, retain exactly `numpy=1.24.3`, and build the modified RDKit after the other Conda transactions.

See [Environment setup](docs/environment_setup.md) for the complete MatchRetro environment, package order, PyG extensions, verification, and troubleshooting.

To compile only the modified RDKit inside an existing Conda environment or another pipeline, see [Modified RDKit build](docs/modified_rdkit_build.md). That standalone path does not install PyTorch, PyG, or Numba.

### Environment verification

After activating an environment, run the verifier for the selected RDKit profile:

```bash
MATCHRETRO_RDKIT_PROFILE=official bash scripts/test_environment.sh
```

or:

```bash
MATCHRETRO_RDKIT_PROFILE=modified bash scripts/test_environment.sh
```

The verifier checks dependency versions, the selected RDKit profile, CUDA availability, ExpAlign/UAlign imports, and a model-layer forward pass. The modified build additionally runs RDKit's CTest suite and focused traversal/chemical-equivalence tests for `MolToSmilesGivenOrder`. Set `MATCHRETRO_ALLOW_CPU=1` only for an intentional CPU-only check.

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

## Training

Training has two stages. Stage I trains graph-to-SMILES reconstruction, and Stage II trains retrosynthesis. The aligned-label construction path is the only part that requires the modified RDKit described above.

### ExpAlign

```text
train_ae_expalign.py
train_ae_expalign_ddp.py
train_stageII_expalign.py
train_stageII_expalign_ddp.py
```

### UAlign

```text
train_ae_ualign.py
train_ae_ualign_ddp.py
train_stageII_ualign.py
train_stageII_ualign_ddp.py
```

Use `python <entrypoint> --help` to inspect the current argument contract. Select the dataset, tokenizer, model architecture, EMA configuration, and checkpoints from one matching published-data variant; the corresponding entries will be linked in [Published Data](#published-data) as they are added.

## Inference

When the task is limited to loading already-trained checkpoints for inference, no aligned training labels are constructed. In that case, the `official` profile provides the required RDKit runtime directly from conda-forge and avoids compiling the modified C++ package. Use the `modified` profile for workflows that construct aligned labels or train models.

### Entry points

- `inference.py`: batch beam inference for ExpAlign and UAlign;
- `inference_one.py`: beam inference for one product SMILES;
- `greedy_inference.py`: batch greedy inference for ExpAlign and UAlign.

Inspect the current argument contract with:

```bash
python inference.py --help
python inference_one.py --help
python greedy_inference.py --help
```

### Beam reranking behavior

The reranking mode is determined by the augmentation count; there is no CLI switch that can select a conflicting mode:

- `aug_time == 1` preserves the original `log_logits` behavior;
- `aug_time > 1` uses ensemble aggregation internally.

### Greedy output

Greedy inference emits one decoded SMILES string under `prediction.answer` in the answer JSON. Complete public inference commands will be linked with the matching checkpoint and tokenizer manifest in [Published Data](#published-data).
