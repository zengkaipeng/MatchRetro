# Modified RDKit build

This guide builds only the MatchRetro-modified RDKit inside an existing Conda environment. Use this path when the full MatchRetro dependency stack is unnecessary, when another pipeline supplies its own packages, or when the target environment intentionally uses different PyTorch, PyG, or Numba versions.

For a complete MatchRetro inference or training environment, use [MatchRetro environment setup](environment_setup.md) instead. Its `modified` profile prepares the build dependencies and invokes the same `scripts/build_rdkit.sh` builder automatically.

## Scope

`scripts/build_rdkit.sh` configures the Python wrappers against the active environment, compiles RDKit, installs it, runs the upstream CTest suite, and performs focused MatchRetro RDKit checks. It does not create a Conda environment or install Python, NumPy, PyTorch, PyG, Numba, or the C++ build dependencies.

Numba, PyTorch, and PyG are not RDKit compilation dependencies. They may be selected independently for a downstream pipeline. Python and NumPy are different: the RDKit Python wrappers are compiled against the active environment's Python interpreter and NumPy headers, so rebuild RDKit after moving to an incompatible Python or NumPy ABI.

## Prerequisites

The builder targets Linux and requires an already activated Conda environment. At minimum, that environment must provide:

- Python and NumPy;
- CMake;
- a Conda C compiler and C++ compiler;
- Boost, Boost.C++, and the Python Boost bindings;
- Eigen, Cairo, Pillow, pkg-config, and Catch2;
- either Ninja or host GNU Make.

The complete MatchRetro setup was validated with the following source-build and test package set. A standalone pipeline may use compatible alternatives where appropriate; Pytest is test tooling rather than a C++ compiler dependency.

```text
gxx_linux-64=12.4.0
catch2=3.4.0
cmake=3.31.2
boost=1.82.0
boost-cpp=1.82.0
py-boost=1.82.0
eigen=3.4.0
cairo=1.16.0
pillow=11.1.0
pkg-config=0.29.2
pytest=8.3.4
```

The script verifies that CMake and the C/C++ compilers come from the active Conda prefix. Ninja is optional and may be installed into that environment for faster builds:

```bash
conda install -c conda-forge ninja
```

Git, Curl, and Unzip are not Conda environment dependencies for the compilation itself. Obtain and extract the source before invoking the standalone builder. The builder uses the active Python environment for its CoordGen download fallback, so host Curl is not required.

## Prepare the source tree

Start from the official RDKit [`Release_2024_09` source archive](https://github.com/rdkit/rdkit/archive/refs/tags/Release_2024_09.zip) and apply the repository's [`rdkit_modified_code.zip`](../rdkit_modified_code.zip) overlay. RDKit's upstream [build-from-source documentation](https://github.com/rdkit/rdkit/blob/master/Docs/Book/Install.md) provides additional platform background. Paths below are examples and should be replaced with paths suitable for your system.

One extraction method that needs no system `unzip` command is:

```bash
python -m zipfile -e \
  rdkit_modified_code.zip \
  /path/to/rdkit-Release_2024_09
```

Run this command from the MatchRetro repository root, or replace `rdkit_modified_code.zip` with its absolute path. The overlay replaces only the provided code paths in the official source tree. `build_rdkit.sh` stops before configuration if the resulting tree does not contain `MolToSmilesGivenOrder`.

The end-to-end `setup_environment.sh --rdkit-profile modified` path performs source download, overlay verification, and extraction automatically. The standalone builder assumes those preparation steps are already complete.

## Build and install

Activate the environment that should own the compiled RDKit, then run:

```bash
conda activate <your-environment>

bash scripts/build_rdkit.sh \
  --source /path/to/rdkit-Release_2024_09 \
  --install-mode conda
```

`<your-environment>` and `/path/to/rdkit-Release_2024_09` are placeholders. With the default `conda` installation mode, RDKit is installed into the active Conda prefix. Later use requires only normal environment activation; repeated `RDBASE`, `PYTHONPATH`, and `LD_LIBRARY_PATH` exports are unnecessary.

The alternative `intree` mode is intended for RDKit development:

```bash
bash scripts/build_rdkit.sh \
  --source /path/to/rdkit-Release_2024_09 \
  --install-mode intree
```

An in-tree build is not installed into the Conda prefix. A later shell must expose the source tree and its libraries before importing RDKit:

```bash
export RDBASE=/path/to/rdkit-Release_2024_09
export PYTHONPATH="$RDBASE${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$RDBASE/lib:$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

## Build script option reference

Run `bash scripts/build_rdkit.sh --help` to view the current command-line interface.

| Option | Default | Meaning |
| --- | --- | --- |
| `--source PATH` | Required | Use an existing RDKit source root containing the MatchRetro overlay. |
| `--install-mode conda` or `intree` | `conda` | Install into the active Conda prefix, or retain a development-style in-tree installation. |
| `--build-dir PATH` | `SOURCE/build-matchretro-MODE` | Select the CMake build directory. Existing configuration and build outputs are reused when possible. |
| `--jobs N` | `8` | Set the parallel worker count used for both CMake compilation and CTest. |
| `--fresh` | Disabled | Ask CMake to create a fresh configuration and reselect the available build generator. |
| `--skip-ctest` | Disabled | Skip the upstream CTest suite. The focused MatchRetro RDKit smoke test still runs. |
| `-h`, `--help` | N/A | Print the command-line help and exit. |

## Build backend and parallelism

Generator selection is automatic. For a new build directory, the builder uses Ninja when `ninja` is available on `PATH`; otherwise it uses Unix Makefiles and host GNU Make. Ninja is optional and changes build speed, not correctness. An existing build directory keeps its previously configured generator unless `--fresh` is passed.

The same `--jobs N` value is used for compilation and the upstream test suite:

```bash
cmake --build <build-dir> --parallel N
ctest --test-dir <build-dir> --parallel N
```

With Ninja, CMake passes this limit to Ninja's own dependency-aware parallel scheduler, effectively using `ninja -j N`. With Unix Makefiles, CMake passes the corresponding parallel limit to Make. The default is eight workers for either generator and for CTest. Reduce `--jobs` on a memory-constrained machine; increase it only when the available CPU and memory support more concurrent compiler and test processes.

## Verification

Unless `--skip-ctest` is supplied, the builder runs the upstream RDKit CTest suite after compilation and installation. It then always runs the repository's RDKit-only verifier. This verifier does not import PyTorch, PyG, or Numba.

The focused checks confirm:

- RDKit upstream version `2024.09.2`;
- MatchRetro patch marker `2024.09.2+matchretro.1`;
- availability of `Chem.MolToSmilesGivenOrder`;
- requested traversal order, including atom-mapped molecules and ring cases;
- chemical equivalence after canonicalization;
- tetrahedral and double-bond stereo preservation;
- rejection of invalid traversal orders;
- installation under the expected Conda prefix for `conda` mode.

A correctly installed modified package reports:

```python
import rdkit
from rdkit import Chem

assert rdkit.__version__ == "2024.09.2"
assert rdkit.__matchretro_version__ == "2024.09.2+matchretro.1"
assert hasattr(Chem, "MolToSmilesGivenOrder")
```

## Offline and restricted-network builds

If the build server cannot access GitHub, download and extract the official `Release_2024_09` source on another machine, apply the overlay, transfer the complete tree, and pass that directory through `--source`.

RDKit's CMake configuration also obtains CoordGen sources. The builder follows three steps:

1. try the normal upstream CMake download;
2. if configuration fails, use the active Python environment to download and validate the CoordGen archives;
3. if that also fails, stop and print the exact archive names, URLs, checksums, and destination paths under `External/CoordGen/` for manual transfer.

An incomplete archive causes configuration to stop. Replace the partial file with the complete archive and rerun the same build command. The existing build directory is reused when possible, and no host Curl package is required.

## Troubleshooting

### The target Conda environment is not active

Activate the intended environment before running the builder. The script requires `CONDA_PREFIX` and checks that the target Python exists under that prefix.

### CMake or the compilers are rejected

The builder deliberately requires CMake and the C/C++ compilers to resolve inside the active Conda environment. Install the missing build packages into that environment rather than mixing them with unrelated host compiler paths.

### The overlay is missing

Apply `rdkit_modified_code.zip` to the official source root. The builder checks for `MolToSmilesGivenOrder` before starting CMake.

### The configured generator is unavailable

Install the generator recorded in the existing CMake cache, or rerun with `--fresh` so the script can select the currently available Ninja or Unix Makefiles backend.

### Compilation or CTest runs out of memory

Rerun with a lower worker count, for example `--jobs 2`. The same build directory is reused, so completed compilation work is retained where the backend supports it.

### Python or NumPy changed after installation

Rebuild RDKit inside the final target environment. PyTorch, PyG, and Numba versions are independent of the RDKit build, but the generated Python wrappers must remain compatible with the active Python and NumPy ABI.
