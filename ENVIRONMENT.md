# Environment setup

MatchRetro runs on Linux with Python 3.10, PyTorch 2.3.0, CUDA 12.1, and PyG 2.6.1. The repository provides one setup script for both inference and training:

```bash
bash scripts/setup_environment.sh [options]
```

The script creates or reuses a Conda environment, installs the packages in a tested order, and checks the result. You can use it as-is or follow the installation outline below when adapting the environment to your own server.

## 1. Choose checkpoint-only inference or training

The difference is the RDKit package:

| What you want to run | Option | RDKit installation |
| --- | --- | --- |
| Run already-trained checkpoints for inference or evaluation | `--rdkit-profile official` | Official RDKit 2024.09.2 from conda-forge |
| Training and aligned-label construction | `--rdkit-profile modified` | MatchRetro-modified RDKit built from source |

`Chem.MolToSmilesGivenOrder` is required when constructing aligned training labels. If you only want to load already-trained checkpoints for inference, select `--rdkit-profile official`. This profile installs the official RDKit package directly from conda-forge and skips the more complex and time-consuming modified-RDKit C++ compilation.

Both profiles are GPU-oriented. A CUDA-capable machine is strongly recommended for training and practical inference. The setup checks for a working CUDA device by default.

## 2. Choose an environment location and run setup

Use either a Conda environment name or an explicit filesystem path. Do not pass both options in the same command. The environment selector and RDKit profile are independent: either `--rdkit-profile official` or `--rdkit-profile modified` can be combined with a name or a prefix. The names and paths below are examples; replace them with values suitable for your system.

### Example: named environment

Choose any valid Conda environment name. For example, the following command creates or reuses an environment named `matchretro-inference`; it is equivalent to creating an environment with `conda create -n matchretro-inference`:

```bash
bash scripts/setup_environment.sh \
  -n matchretro-inference \
  --rdkit-profile official \
  --pyg-extensions always
```

Activate it later using the name you selected:

```bash
conda activate matchretro-inference
```

### Example: prefix environment

Choose any suitable prefix path under a writable parent directory when the environment should live on a particular disk or inside a project-owned environment directory. For example:

```bash
bash scripts/setup_environment.sh \
  -p /data/conda-envs/matchretro-training \
  --rdkit-profile modified \
  --install-mode conda \
  --pyg-extensions always
```

Activate it later using the path you selected:

```bash
conda activate /data/conda-envs/matchretro-training
```

The long forms `--env-name` and `--env-prefix` are equivalent to `-n` and `-p`. If the selected environment already exists, the script reuses it and verifies its packages. Otherwise, it creates Python 3.10.16 first.

Repository-local prefix environments such as `-p envs/matchretro-training` are supported. The repository ignores `envs/` so an environment is not accidentally committed.

The compiled PyG operators are recommended for inference as well as training. Their speed benefit depends on graph size, batch size, and workload, but installing them avoids leaving available PyG acceleration paths unused.

With `--install-mode conda`, the modified RDKit is installed into the selected Conda environment. After setup, normal use requires only `conda activate`; you do not need to export `RDBASE`, `PYTHONPATH`, or `LD_LIBRARY_PATH` each time.

Run the following to see every option:

```bash
bash scripts/setup_environment.sh --help
```

## Setup script option reference

The environment setup script accepts the following options. Values such as names, paths, and job counts are user-selectable; the examples in this guide are not fixed requirements.

| Option | Default | Meaning |
| --- | --- | --- |
| `-n NAME`, `--env-name NAME` | `matchretro` when no prefix is given | Create or reuse a named Conda environment. This cannot be combined with `--env-prefix`. |
| `-p PATH`, `--env-prefix PATH` | None | Create or reuse a Conda environment at an explicit path. This cannot be combined with `--env-name`. |
| `--rdkit-profile official` or `modified` | `modified` | Use official conda-forge RDKit for checkpoint-only inference, or build the MatchRetro-modified RDKit for aligned-label construction and training. |
| `--install-mode conda` or `intree` | `conda` | Choose where a modified RDKit source build is installed. `conda` installs into the selected environment and is recommended for normal use. `intree` is intended for RDKit development and requires temporary environment-variable exports. This option has no build effect with the `official` profile. |
| `--work-dir PATH` | `REPO/.build` | Set the root for RDKit downloads, build files, and setup-owned Conda, Pip, and temporary caches. Existing contents are reused when possible. |
| `--rdkit-source PATH` | Download `Release_2024_09` under the work directory | Reuse an existing RDKit source tree instead of downloading one. This is valid only with the `modified` profile; the setup script still verifies and applies the bundled MatchRetro overlay. |
| `--pyg-extensions always` or `never` | `always` | Install or deliberately skip the five matching compiled PyG extension packages. `always` is recommended for both training and practical inference. |
| `--jobs N` | `8` | Set the parallel worker count for both `cmake --build --parallel N` and `ctest --parallel N` when compiling the modified RDKit. It does not control Conda solving, downloads, or the official RDKit profile. |
| `--allow-cpu` | Disabled | Skip the CUDA-device smoke-test gate. This does not replace the CUDA-enabled PyTorch packages with CPU-only builds. |
| `-h`, `--help` | N/A | Print the command-line help and exit. |

Eight parallel workers provide a predictable default for both compilation and CTest. Reduce `--jobs` on a memory-constrained server; increase it only when the available CPU and memory can support more concurrent compiler or test processes.

## What the setup script installs

The installation is intentionally split into understandable stages:

1. Create Python 3.10.16. Pip is included with the Python environment.
2. For the official profile, establish the tested numerical stack and install official RDKit 2024.09.2.
3. For the modified profile, install the C++ compiler and RDKit build requirements.
4. Install PyTorch 2.3.0, torchvision 0.18.0, torchaudio 2.3.0, and the CUDA 12.1 runtime.
5. Install PyG 2.6.1 and OGB.
6. Install the remaining runtime packages and confirm `numpy=1.24.3` with the tested SciPy/MKL stack. Numba is allowed to resolve to a compatible version.
7. For the modified profile, download the official RDKit `Release_2024_09` source, apply the MatchRetro overlay, and compile it.
8. Run RDKit, CUDA, ExpAlign/UAlign import, and model-layer tests.
9. Install the recommended compiled PyG operators and run the tests again.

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

## Building the modified RDKit

The training profile starts from the official RDKit `Release_2024_09` source and applies the bundled `rdkit_modified_code.zip` overlay. The setup script checks the overlay automatically before using it; users do not need to calculate or compare file hashes manually.

The default installation mode is:

```bash
--install-mode conda
```

This installs RDKit into the active environment. `--install-mode intree` is available for RDKit development, but it requires temporary RDKit environment variables and is not recommended for ordinary MatchRetro use.

### Build tools

CMake and the C++ compiler are installed in the Conda environment. The build uses Ninja when Ninja is already available; otherwise it uses GNU Make. Ninja is optional and affects build speed, not correctness.

For a new build, you can install Ninja before setup if desired:

```bash
conda install -c conda-forge ninja
```

### Rebuild an existing source tree

If you already have an overlaid RDKit source tree:

```bash
conda activate matchretro-training

bash scripts/build_rdkit.sh \
  --source /path/to/rdkit-Release_2024_09 \
  --install-mode conda
```

The build script runs RDKit's tests and then checks the installed package.

If `--jobs` is omitted here, the standalone build also defaults to eight workers. The same value is used for CMake compilation and CTest; pass a smaller value when the machine cannot support eight concurrent jobs.

## Servers without GitHub access

If the target server cannot download the RDKit source:

1. Download and extract `Release_2024_09` on another machine.
2. Transfer the complete source directory to the server.
3. Pass it to the setup script:

   ```bash
   bash scripts/setup_environment.sh \
     -p /data/conda-envs/matchretro-training \
     --rdkit-profile modified \
     --rdkit-source /data/src/rdkit-Release_2024_09
   ```

RDKit's CMake configuration also downloads CoordGen sources. The build first tries the normal CMake download and then retries with the active Python environment. If neither works, the script stops and tells you which files to download and where to place them under `External/CoordGen/`.

You do not need to diagnose a partial archive manually: an incomplete or invalid file causes configuration to stop. Replace the partial file with a complete download and rerun the same command. The existing build directory is reused when possible.

## Verification

The setup script runs verification automatically. You can repeat it after activating the environment.

Official checkpoint-inference profile:

```bash
MATCHRETRO_RDKIT_PROFILE=official bash scripts/test_environment.sh
```

Modified training profile:

```bash
MATCHRETRO_RDKIT_PROFILE=modified bash scripts/test_environment.sh
```

The verifier checks dependency versions, the selected RDKit profile, CUDA, ExpAlign/UAlign imports, and a model-layer forward pass. The modified build additionally runs RDKit's CTest suite and the focused tests for `MolToSmilesGivenOrder`.

For an intentional CPU-only import test, pass `--allow-cpu` during setup or set `MATCHRETRO_ALLOW_CPU=1` during standalone verification. This skips the CUDA device check; it does not replace the CUDA-enabled PyTorch packages with CPU-only builds.

## Common problems

### The environment is on the wrong disk

Use `-p /absolute/path/to/environment` instead of a name. This is useful on servers where the default Conda environment directory is small.

### GitHub downloads fail

Prepare the RDKit source on another machine and use `--rdkit-source`. If only CoordGen fails, follow the paths printed by `build_rdkit.sh` and rerun it after placing complete archives there.

### CMake stops during configuration

Read the final error first. Missing or incomplete downloaded files stop configuration automatically. Replace the indicated file and rerun the same command; do not delete a working source tree unless the error specifically requires a fresh configuration.

### CUDA is unavailable during setup

For a temporary import-only check, use `--allow-cpu`. Training and practical inference remain GPU workloads, so validate CUDA before relying on that environment for model runs.
