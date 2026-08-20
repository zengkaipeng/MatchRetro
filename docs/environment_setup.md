# MatchRetro environment setup

MatchRetro runs on Linux with Python 3.10, PyTorch 2.3.0, CUDA 12.1, and PyG 2.6.1. The repository provides one setup script for both inference and training:

```bash
bash scripts/env/setup_environment.sh [options]
```

The script creates or reuses a Conda environment, installs the packages in a tested order, and checks the result. Environment-only entry points are grouped under `scripts/env/`, while model workflow examples are grouped under `scripts/examples/`. You can use the setup script as-is or follow the installation outline below when adapting the environment to your own server. To compile only the MatchRetro-modified RDKit inside an existing environment, use the separate [modified RDKit build guide](modified_rdkit_build.md).

## 1. Choose checkpoint-only inference or training

The difference is the RDKit package:

| What you want to run | Option | RDKit installation |
| --- | --- | --- |
| Run already-trained checkpoints for inference or evaluation | `--rdkit-profile official` | Official RDKit 2024.09.2 from conda-forge |
| Training and aligned-label construction | `--rdkit-profile modified` | MatchRetro-modified RDKit built from source |

`Chem.MolToSmilesGivenOrder` is required when constructing aligned training labels. If you only want to load already-trained checkpoints for inference, select `--rdkit-profile official`. This profile installs the official RDKit package directly from conda-forge and skips the more complex and time-consuming modified-RDKit C++ compilation.

Both profiles are GPU-oriented. A CUDA-capable machine is strongly recommended for training and practical inference. The setup checks for a working CUDA device by default.

## 2. Run setup

The following full example creates or reuses a named training environment, installs the modified RDKit into that environment, installs the recommended PyG extensions, and uses eight parallel workers for the RDKit build and tests:

```bash
bash scripts/env/setup_environment.sh \
  --env-name matchretro-training \
  --rdkit-profile modified \
  --install-mode conda \
  --pyg-extensions always \
  --jobs 8
```

For checkpoint-only inference, select the official RDKit profile instead. No source compilation is performed, so `--install-mode` and `--jobs` do not affect this profile:

```bash
bash scripts/env/setup_environment.sh \
  --env-name matchretro-inference \
  --rdkit-profile official \
  --pyg-extensions always
```

The names above are examples. Use any valid Conda environment name, or replace `--env-name NAME` with `--env-prefix /path/to/environment` when the environment should live on a particular disk. Activate the result using the same selector value:

```bash
conda activate matchretro-training
conda activate /path/to/environment
```

If the selected environment already exists, the script reuses it and verifies its packages. Otherwise, it creates Python 3.10.16 first.

## Setup script option reference

Run `bash scripts/env/setup_environment.sh --help` for the command-line summary. The table below is the detailed reference. Environment names, paths, and job counts are user-selected values; those shown in this guide are examples rather than fixed requirements.

| Option | Accepted value | Default | Applies to | Behavior |
| --- | --- | --- | --- | --- |
| `-n NAME`, `--env-name NAME` | Any valid Conda environment name | `matchretro` when no prefix is given | Both profiles | Create or reuse a named environment. This cannot be combined with `--env-prefix`. |
| `-p PATH`, `--env-prefix PATH` | Writable environment path | None | Both profiles | Create or reuse an environment at an explicit path. This cannot be combined with `--env-name`. |
| `--rdkit-profile PROFILE` | `official` or `modified` | `modified` | Both profiles | Select official conda-forge RDKit for checkpoint-only inference, or compile MatchRetro-modified RDKit for aligned-label construction and training. |
| `--install-mode MODE` | `conda` or `intree` | `conda` | Modified profile | Install modified RDKit into the selected Conda environment, or install development artifacts into its source tree. It has no build effect with the official profile. |
| `--work-dir PATH` | Writable directory | `REPO/.build` | Both profiles | Store setup-owned Conda, Pip, and temporary caches. The modified profile also stores downloaded RDKit source and default build files here. Existing contents are reused when possible. |
| `--rdkit-source PATH` | Existing RDKit source directory | Download `Release_2024_09` under the work directory | Modified profile | Reuse an already extracted RDKit tree instead of downloading one. The setup still applies the tracked MatchRetro overlay and verifies the resulting API before compilation. Passing this option with the official profile is an error. |
| `--pyg-extensions MODE` | `always` or `never` | `always` | Both profiles | Install the five matching compiled PyG extension packages, or deliberately skip them for minimal correctness testing and troubleshooting. |
| `--jobs N` | Positive integer | `8` | Modified profile | Set parallel workers for both `cmake --build --parallel N` and `ctest --parallel N`. It does not control Conda solving, downloads, or the official profile. |
| `--allow-cpu` | Flag; no value | Disabled | Both profiles | Skip the CUDA-device smoke-test gate. It does not replace the CUDA-enabled PyTorch packages with CPU-only builds. |
| `-h`, `--help` | Flag; no value | N/A | Both profiles | Print the command-line summary and exit without creating or changing an environment. |

### Environment location

Use exactly one environment selector. The short forms `-n` and `-p` are equivalent to `--env-name` and `--env-prefix`. If neither is passed, the script uses the named environment `matchretro`.

Prefix mode is useful when the default Conda environment directory has limited space or a server requires project-owned storage. Repository-local prefixes such as `--env-prefix envs/matchretro-training` are supported; `envs/` is ignored so an environment is not accidentally committed.

### RDKit profile and installation mode

The profile controls which RDKit package the workflow provides. The official profile installs RDKit 2024.09.2 from conda-forge. The modified profile builds the official `Release_2024_09` source with the MatchRetro overlay.

For the modified profile, `--install-mode conda` is recommended for normal training: the compiled package is installed into the environment and later shells need only `conda activate`. `--install-mode intree` is intended for RDKit development. Every later shell must reactivate the build environment and export `RDBASE`, `PYTHONPATH`, and `LD_LIBRARY_PATH` as described in the [modified RDKit build guide](modified_rdkit_build.md#build-and-install).

### Working files and an existing RDKit source

`--work-dir` controls setup-owned caches independently of the Conda environment location. This separation is useful when environments and package/build caches belong on different disks. For the modified profile, it also contains the downloaded source and default build directory.

Use `--rdkit-source` when a complete RDKit source tree has already been downloaded or transferred to a restricted-network server. The path is not an installed RDKit package: the setup script applies the tracked overlay, verifies the resulting API, and compiles it normally.

### PyG extensions, parallelism, and CUDA verification

The compiled PyG operators are recommended for inference as well as training. Their speed benefit depends on graph size, batch size, and workload, but installing them avoids leaving available PyG acceleration paths unused.

Eight parallel workers provide a predictable RDKit default for compilation and CTest. Reduce `--jobs` on a memory-constrained machine; increase it when the available CPU and memory support more concurrent compiler and test processes. This option is unrelated to Conda solver parallelism.

The setup is GPU-oriented. `--allow-cpu` supports an intentional import-only or CPU smoke test by relaxing the CUDA-device check; the installed PyTorch stack remains the CUDA 12.1 build.

## What the setup script installs

The installation is intentionally split into understandable stages:

1. Create Python 3.10.16. Pip is included with the Python environment.
2. For the official profile, establish the tested numerical stack and install official RDKit 2024.09.2.
3. For the modified profile, install the C++ compiler and RDKit build/test requirements, including Catch2 3.4.0. Catch2 validates C++ tests but is not loaded by RDKit during training or inference.
4. Install PyTorch 2.3.0, torchvision 0.18.0, torchaudio 2.3.0, and the CUDA 12.1 runtime.
5. Install PyG 2.6.1 and OGB.
6. Install the remaining runtime packages and confirm `numpy=1.24.3` with the tested SciPy/MKL stack. Numba is allowed to resolve to a compatible version.
7. For the modified profile, download the official RDKit `Release_2024_09` source, apply the MatchRetro overlay, and compile it.
8. Run RDKit, CUDA, MatchRetro/UAlign import, and model-layer tests.
9. Install the recommended compiled PyG operators and run the tests again.

Numba belongs to the complete MatchRetro Python environment; it is not required to compile RDKit. The full setup resolves Numba together with the pinned numerical stack so Conda can choose a compatible version efficiently. A standalone modified-RDKit build does not require Numba, PyTorch, or PyG unless another downstream pipeline needs them.

This layout is also a guide for custom installations. For example, you can change the environment location, provide an existing RDKit source tree, or run the package stages manually. Preserve the matched PyTorch/CUDA/PyG versions and keep the modified RDKit build last so a later Conda transaction does not replace it.

The key package commands used by the script are:

```bash
conda install \
  pytorch=2.3.0 torchvision=0.18.0 torchaudio=2.3.0 pytorch-cuda=12.1 \
  -c pytorch -c nvidia

conda install pyg=2.6.1 -c pyg
conda install ogb=1.3.6 -c conda-forge
```

The checkpoint-only inference profile then installs:

```bash
conda install conda-forge::rdkit=2024.09.2
```

Training uses the source-build stage instead of that final RDKit package command.

## PyG acceleration packages

The PyG package alone does not provide all compiled operators in the tested PyTorch 2.3.0/CUDA 12.1 environment. The setup therefore installs:

```text
pyg_lib
torch_scatter
torch_sparse
torch_cluster
torch_spline_conv
```

from the matching PyG wheel index and verifies that every module imports. This is the recommended profile for both inference and training.

Use `--pyg-extensions never` only when you deliberately want a minimal correctness environment or are troubleshooting a wheel-installation problem. The model can run without these packages, but it may miss workload-dependent acceleration.

## Modified RDKit within the full setup

The `modified` profile downloads the official RDKit `Release_2024_09` source, applies the tracked MatchRetro overlay, verifies the resulting API, invokes `scripts/env/build_rdkit.sh`, installs RDKit into the selected Conda environment, and runs the RDKit tests. Its supported source-build profile enables Cairo, InChI, Avalon, FreeSASA, and XYZ2Mol in addition to the normal RDKit Python wrappers and `MolToSmilesGivenOrder`. Normal downstream commands then need only `conda activate`; repeated `RDBASE`, `PYTHONPATH`, and `LD_LIBRARY_PATH` exports are not required.

If the target server cannot download the RDKit source, prepare it on another machine:

1. Download and extract `Release_2024_09` on another machine.
2. Transfer the complete source directory to the server.
3. Pass it to the setup script:

   ```bash
   bash scripts/env/setup_environment.sh \
     -p /data/conda-envs/matchretro-training \
     --rdkit-profile modified \
     --rdkit-source /data/src/rdkit-Release_2024_09
   ```

The setup script still applies the tracked MatchRetro overlay to this source tree and verifies the resulting API. Source preparation, build dependencies, enabled integrations, optional CMake components, Ninja and Make behavior, parallel compilation, CTest, installation modes, and external-source fallbacks are documented in [Modified RDKit build](modified_rdkit_build.md).

## Verification

The setup script runs verification automatically. You can repeat it after activating the environment.

Official checkpoint-inference profile:

```bash
MATCHRETRO_RDKIT_PROFILE=official bash scripts/env/test_environment.sh
```

Modified training profile:

```bash
MATCHRETRO_RDKIT_PROFILE=modified bash scripts/env/test_environment.sh
```

The verifier checks dependency versions, the selected RDKit profile, CUDA, MatchRetro/UAlign imports, and a model-layer forward pass. The modified build additionally runs RDKit's CTest suite and the focused tests for `MolToSmilesGivenOrder`.

For an intentional CPU-only import test, pass `--allow-cpu` during setup or set `MATCHRETRO_ALLOW_CPU=1` during standalone verification. This skips the CUDA device check; it does not replace the CUDA-enabled PyTorch packages with CPU-only builds.

## Common problems

### The environment is on the wrong disk

Use `-p /absolute/path/to/environment` instead of a name. This is useful on servers where the default Conda environment directory is small.

### Modified RDKit download or build fails

Prepare the RDKit source on another machine and use `--rdkit-source`. For compiler, CMake, generator, CoordGen, and test failures, follow the [standalone build troubleshooting](modified_rdkit_build.md#troubleshooting) instructions; the same builder is used by the complete setup.

### CUDA is unavailable during setup

For a temporary import-only check, use `--allow-cpu`. Training and practical inference remain GPU workloads, so validate CUDA before relying on that environment for model runs.
