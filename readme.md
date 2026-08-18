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

### Setup

Training and aligned-label construction call `Chem.MolToSmilesGivenOrder` and therefore use the MatchRetro-modified RDKit. The following command shows the complete recommended training setup, including the installation location, RDKit installation mode, PyG acceleration packages, and RDKit build parallelism:

```bash
bash scripts/setup_environment.sh \
  --env-name matchretro-training \
  --rdkit-profile modified \
  --install-mode conda \
  --pyg-extensions always \
  --jobs 8
```

If you only want to load already-trained checkpoints for inference, use the `official` profile. It installs official RDKit 2024.09.2 directly from conda-forge and skips the modified-RDKit C++ compilation:

```bash
bash scripts/setup_environment.sh \
  --env-name matchretro-inference \
  --rdkit-profile official \
  --pyg-extensions always
```

The examples use named environments. Replace `--env-name NAME` with `--env-prefix /path/to/environment` when the environment should live on a particular disk; the names and paths are user-selected examples. The two environment selectors are mutually exclusive. Repository-local prefixes under `envs/` are supported, and that directory is ignored so environments are not accidentally committed.

The modified build starts from the official RDKit `Release_2024_09` source, applies [`rdkit_modified_code.zip`](rdkit_modified_code.zip), and installs into the selected Conda environment. Normal downstream commands then need only `conda activate`; repeated `RDBASE`, `PYTHONPATH`, and `LD_LIBRARY_PATH` exports are not required. The compiled PyG operators are recommended for both inference and training, although their speed benefit depends on graph size, batch size, and workload.

These commands show the recommended configurations. For every setup option—including named versus prefix environments, modified-RDKit installation modes, working and source directories, PyG extensions, parallel jobs, and CPU-only verification—see [Environment setup](docs/environment_setup.md). That guide also documents the package order, verification, and troubleshooting paths.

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
