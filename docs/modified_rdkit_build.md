# Modified RDKit build

This guide builds only the MatchRetro-modified RDKit inside an existing Conda environment. Use this path when the full MatchRetro dependency stack is unnecessary, when another pipeline supplies its own packages, or when the target environment intentionally uses different PyTorch, PyG, or Numba versions.

For a complete MatchRetro inference or training environment, use [MatchRetro environment setup](environment_setup.md) instead. Its `modified` profile prepares the build dependencies and invokes the same `scripts/env/build_rdkit.sh` builder automatically.

## Scope

`scripts/env/build_rdkit.sh` configures the Python wrappers against the active environment, compiles RDKit, installs it, runs the upstream CTest suite, and performs focused MatchRetro RDKit checks. The supported build profile also enables Cairo, InChI, Avalon, FreeSASA, and XYZ2Mol. It does not create a Conda environment or install Python, NumPy, PyTorch, PyG, Numba, or the C++ build dependencies.

Numba, PyTorch, and PyG are not RDKit compilation dependencies. They may be selected independently for a downstream pipeline. Python and NumPy are different: the RDKit Python wrappers are compiled against the active environment's Python interpreter and NumPy headers, so rebuild RDKit after moving to an incompatible Python or NumPy ABI.

Catch2 has a narrower role: it is required to compile and validate RDKit's C++ tests, including the focused `smilesGivenOrderTest`, but it is not loaded by the installed RDKit Python modules during training or inference. The verified builder keeps `RDK_BUILD_CPP_TESTS=ON`, so Catch2 remains a build-and-test prerequisite even though it is not a runtime dependency.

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

The script verifies that CMake, the C/C++ compilers, and Catch2 come from the active Conda prefix. Pinning Catch2 to the environment prevents an unrelated host or WSL-inherited Windows package from entering the Linux link command. Ninja is optional and may be installed into that environment for faster builds:

```bash
conda install -c conda-forge ninja
```

Git, Curl, and Unzip are not Conda environment dependencies for the compilation itself. Obtain and extract the source before invoking the standalone builder. The builder uses the active Python environment for its external-source download fallback, so host Curl is not required.

## Supported RDKit feature profile

RDKit leaves several useful integrations disabled in its default source configuration. MatchRetro's builder enables the following supported set explicitly:

| Feature | CMake option | Purpose |
| --- | --- | --- |
| Cairo drawing | `RDK_BUILD_CAIRO_SUPPORT=ON` | Provides `MolDraw2DCairo` and supports PNG/grid rendering used by RDKit utilities and tests. |
| InChI | `RDK_BUILD_INCHI_SUPPORT=ON` | Adds InChI and InChIKey conversion for standardized structure identifiers. |
| Avalon | `RDK_BUILD_AVALON_SUPPORT=ON` | Adds Avalon fingerprints and the Avalon structure-processing wrappers. |
| FreeSASA | `RDK_BUILD_FREESASA_SUPPORT=ON` | Adds solvent-accessible surface-area calculations. |
| XYZ2Mol | `RDK_BUILD_XYZ2MOL_SUPPORT=ON` | Adds RDKit's `DetermineBonds` implementation for constructing molecular connectivity and bond orders from XYZ coordinates. |

These integrations are not required by `MolToSmilesGivenOrder` itself. They are included because the published package is intended to remain a generally useful RDKit build in addition to exposing the MatchRetro-specific API. Cairo is supplied by the active Conda environment. RDKit's CMake configuration obtains the InChI, Avalon, and FreeSASA sources and compiles their wrappers as part of the same build; XYZ2Mol is built from the `DetermineBonds` sources already present in the RDKit source tree, so it does not add another external archive.

The builder does not accept a silent feature downgrade. It checks the configured options and, after installation, imports or exercises all four capabilities. A build that cannot provide one of them stops with an actionable error.

## Prepare the source tree

Start from the official RDKit [`Release_2024_09` source archive](https://github.com/rdkit/rdkit/archive/refs/tags/Release_2024_09.zip) and apply the repository's [`rdkit_modified_code.zip`](../rdkit_modified_code.zip) overlay. This ZIP is the canonical tracked overlay; the repository does not keep a second extracted copy. RDKit's upstream [build-from-source documentation](https://github.com/rdkit/rdkit/blob/master/Docs/Book/Install.md) provides additional platform background. Paths below are examples and should be replaced with paths suitable for your system.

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

bash scripts/env/build_rdkit.sh \
  --source /path/to/rdkit-Release_2024_09 \
  --install-mode conda
```

`<your-environment>` and `/path/to/rdkit-Release_2024_09` are placeholders. With the default `conda` installation mode, RDKit is installed into the active Conda prefix. Later use requires only normal environment activation; repeated `RDBASE`, `PYTHONPATH`, and `LD_LIBRARY_PATH` exports are unnecessary.

The alternative `intree` mode is intended for RDKit development:

```bash
bash scripts/env/build_rdkit.sh \
  --source /path/to/rdkit-Release_2024_09 \
  --install-mode intree
```

An in-tree build is not installed into the Conda prefix. The builder's install stage places the compiled Python extensions and libraries back into the RDKit source tree. Environment exports made inside the builder cannot modify its parent shell, so every later shell must reactivate the build environment and expose that installed source tree before importing RDKit:

```bash
conda activate <your-environment>
export RDBASE=/path/to/rdkit-Release_2024_09
export PYTHONPATH="$RDBASE${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$RDBASE/lib:$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

The builder prints these exports with the selected source path when an in-tree build finishes. Merely changing into the source directory is not activation: Python can see `rdkit/__init__.py` there before it can load the compiled `rdBase` extension, producing a misleading "partially initialized module" or "circular import" error. After a successful in-tree install, `$RDBASE/rdkit/rdBase.so` should exist.

## Build script option reference

Run `bash scripts/env/build_rdkit.sh --help` to view the current command-line interface.

| Option | Default | Meaning |
| --- | --- | --- |
| `--source PATH` | Required | Use an existing RDKit source root containing the MatchRetro overlay. |
| `--install-mode conda` or `intree` | `conda` | Install into the active Conda prefix, or retain a development-style in-tree installation. |
| `--build-dir PATH` | `SOURCE/build-matchretro-MODE` | Select the CMake build directory. Existing configuration and build outputs are reused when possible. |
| `--jobs N` | `8` | Set the parallel worker count used for both CMake compilation and CTest. |
| `--cmake-arg NAME=VALUE` | None | Add a CMake cache setting for an additional RDKit component. Repeat the option to add more than one setting. The five supported-profile features remain required. |
| `--fresh` | Disabled | Reset and regenerate the CMake configuration and reselect the available build generator. Existing compiled objects may still be reused; this is not a full clean rebuild. |
| `--skip-ctest` | Disabled | Skip the upstream CTest suite. The focused MatchRetro RDKit smoke test still runs. |
| `-h`, `--help` | N/A | Print the command-line help and exit. |

## Build backend and parallelism

Generator selection is automatic. For a new build directory, the builder uses Ninja when `ninja` is available on `PATH`; otherwise it uses Unix Makefiles and host GNU Make. Ninja is optional and changes build speed, not correctness. An existing build directory keeps its previously configured generator unless `--fresh` is passed.

`--fresh` asks CMake to discard its cache and configuration metadata before regenerating the build system. It does not delete the source tree, Conda environment, downloaded archives, complete build directory, or every compiled object. After reconfiguration, Ninja or Make may report that no compilation is needed when the existing objects are still valid. This is intentional: rerunning after an interrupted script should preserve completed work. For a completely independent rebuild, pass a new empty path through `--build-dir` instead of treating `--fresh` as a clean-build option.

The same `--jobs N` value is used for compilation and the upstream test suite:

```bash
cmake --build <build-dir> --parallel N
ctest --test-dir <build-dir> --parallel N
```

With Ninja, CMake passes this limit to Ninja's own dependency-aware parallel scheduler, effectively using `ninja -j N`. With Unix Makefiles, CMake passes the corresponding parallel limit to Make. The default is eight workers for either generator and for CTest. Reduce `--jobs` on a memory-constrained machine; increase it only when the available CPU and memory support more concurrent compiler and test processes.

## Customize other RDKit components

The MatchRetro profile focuses on Python use and does not enable every optional RDKit component. The standalone builder accepts repeatable `--cmake-arg NAME=VALUE` settings so an experienced user can opt into another component without editing the script. For example:

```bash
bash scripts/env/build_rdkit.sh \
  --source /path/to/rdkit-Release_2024_09 \
  --install-mode conda \
  --cmake-arg RDK_BUILD_COMPRESSED_SUPPLIERS=ON \
  --cmake-arg RDK_BUILD_CONTRIB=ON
```

The following user-facing or development components are disabled by RDKit 2024.09 or by the MatchRetro build profile unless explicitly requested:

| CMake option | Optional component or use case |
| --- | --- |
| `RDK_BUILD_COMPRESSED_SUPPLIERS=ON` | Compressed molecule suppliers. |
| `RDK_BUILD_PGSQL=ON` | PostgreSQL cartridge; requires a suitable PostgreSQL development installation and has additional cartridge-specific switches. |
| `RDK_BUILD_CONTRIB=ON` | Programs under RDKit's `Contrib` directory. |
| `RDK_BUILD_QT_SUPPORT=ON` and `RDK_BUILD_QT_DEMO=ON` | Qt drawing support and demo application; requires Qt development packages. |
| `RDK_BUILD_YAEHMOP_SUPPORT=ON` | YAeHMOP wrapper and its external source. |
| `RDK_BUILD_STRUCTCHECKER_SUPPORT=ON` | Experimental StructChecker integration; upstream recommends the MolVS integration instead. |
| `RDK_BUILD_SWIG_WRAPPERS=ON` | SWIG wrappers, with separate Java and C# wrapper switches and toolchains. |
| `RDK_BUILD_MINIMAL_LIB=ON` | MinimalLib JavaScript/WebAssembly bindings; requires the corresponding Emscripten workflow. |
| `RDK_BUILD_CFFI_LIB=ON` | CFFI wrapper for other programming languages. |
| `RDK_BUILD_FUZZ_TARGETS=ON` | Fuzzing targets for RDKit development. |
| `RDK_TEST_COVERAGE=ON` | Compiler coverage instrumentation for RDKit development. |
| `RDK_USE_FLEXBISON=ON` | Regenerate parsers with Flex and Bison instead of using the shipped generated sources. |
| `RDK_INSTALL_STATIC_LIBS=ON` | Install static RDKit libraries; the MatchRetro Python-oriented profile disables them. |

Some options require extra compilers, system libraries, source archives, or mutually compatible subordinate settings. They are outside the tested MatchRetro environment contract. Review RDKit's CMake output and upstream build documentation before enabling them; `cmake -LAH -N <build-dir>` lists the cache options available in the configured 2024.09 source tree.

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

The builder additionally confirms that InChI conversion, Avalon fingerprints, FreeSASA imports, Cairo drawing support, and the XYZ2Mol `DetermineBonds` wrapper are available from the installed package.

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

RDKit's CMake configuration also obtains source archives for CoordGen and the enabled InChI, Avalon, and FreeSASA integrations. The builder follows three steps:

1. try the normal upstream CMake download;
2. if configuration fails or InChI is silently unavailable, use the active Python environment to download and validate the required archives;
3. if that also fails, stop and print the exact archive names, URLs, and destination paths under the corresponding `External/` directories for manual transfer.

An incomplete archive causes configuration to stop. Replace the partial file with the complete archive and rerun the same build command. The existing build directory is reused when possible, and no host Curl package is required.

## Troubleshooting

### The target Conda environment is not active

Activate the intended environment before running the builder. The script requires `CONDA_PREFIX` and checks that the target Python exists under that prefix.

### CMake or the compilers are rejected

The builder deliberately requires CMake and the C/C++ compilers to resolve inside the active Conda environment. Install the missing build packages into that environment rather than mixing them with unrelated host compiler paths.

### CMake selects a host or Windows Catch2 package

Catch2 is a C++ build-and-test dependency, not an RDKit import dependency. The builder requires `Catch2Config.cmake` under the active Conda prefix and passes that directory to CMake explicitly. Install the tested package with `conda install --freeze-installed -c conda-forge catch2=3.4.0`, then use `--fresh` if an existing CMake cache records another package. This check is especially useful under WSL, where an inherited Windows `PATH` can otherwise expose an incompatible `.dll` or `.lib` package to Linux CMake.

### The overlay is missing

Apply `rdkit_modified_code.zip` to the official source root. The builder checks for `MolToSmilesGivenOrder` before starting CMake.

### The configured generator is unavailable

Install the generator recorded in the existing CMake cache, or rerun with `--fresh` so the script can select the currently available Ninja or Unix Makefiles backend.

### A supported integration cannot download its source

The supported build requires InChI, Avalon, and FreeSASA rather than silently disabling them. When the server cannot reach an upstream host, download the archives on another machine and place them at the exact paths printed by the builder, then rerun the same command. The Python fallback and manual staging paths are build conveniences; they do not add Curl or Unzip to the Conda environment requirements.

### Compilation or CTest runs out of memory

Rerun with a lower worker count, for example `--jobs 2`. The same build directory is reused, so completed compilation work is retained where the backend supports it.

### Python or NumPy changed after installation

Rebuild RDKit inside the final target environment. PyTorch, PyG, and Numba versions are independent of the RDKit build, but the generated Python wrappers must remain compatible with the active Python and NumPy ABI.

### An in-tree import reports a partially initialized `rdkit` module

Confirm that the build completed its install stage and that `$RDBASE/rdkit/rdBase.so` exists. Then reactivate the same Conda environment and export `RDBASE`, `PYTHONPATH`, and `LD_LIBRARY_PATH` exactly as shown in the in-tree build section. Running Python from the source directory without those steps exposes the pure-Python package before its compiled extensions are usable.
