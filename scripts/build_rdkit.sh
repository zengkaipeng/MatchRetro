#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Build, install, and test the MatchRetro-modified RDKit.

Usage:
  build_rdkit.sh --source PATH [options]

Options:
  --source PATH                 RDKit source root after applying the overlay.
  --install-mode conda|intree  Install into the active Conda environment or
                               the source tree (default: conda).
  --build-dir PATH              CMake build directory.
  --jobs N                     Parallel CMake build and CTest jobs (default: 8).
  --cmake-arg NAME=VALUE       Add a CMake cache setting. Repeat as needed.
  --fresh                      Reset CMake configuration; reuse valid objects.
  --skip-ctest                 Skip the upstream CTest suite.
  -h, --help                   Show this help.
EOF
}

SOURCE_DIR=""
INSTALL_MODE="conda"
BUILD_DIR=""
JOBS=8
FRESH=0
RUN_CTEST=1
EXTRA_CMAKE_ARGS=()

while (($#)); do
  case "$1" in
    --source)
      SOURCE_DIR="${2:?missing value for --source}"
      shift 2
      ;;
    --install-mode)
      INSTALL_MODE="${2:?missing value for --install-mode}"
      shift 2
      ;;
    --build-dir)
      BUILD_DIR="${2:?missing value for --build-dir}"
      shift 2
      ;;
    --jobs)
      JOBS="${2:?missing value for --jobs}"
      shift 2
      ;;
    --cmake-arg)
      if [[ "${2:-}" != *=* ]]; then
        echo "--cmake-arg requires NAME=VALUE" >&2
        exit 2
      fi
      EXTRA_CMAKE_ARGS+=("-D${2}")
      shift 2
      ;;
    --fresh)
      FRESH=1
      shift
      ;;
    --skip-ctest)
      RUN_CTEST=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$SOURCE_DIR" ]]; then
  echo "--source is required" >&2
  exit 2
fi
SOURCE_DIR="$(cd "$SOURCE_DIR" && pwd)"

if [[ ! -f "$SOURCE_DIR/CMakeLists.txt" ]]; then
  echo "Not an RDKit source root: $SOURCE_DIR" >&2
  exit 2
fi
if [[ ! -f "$SOURCE_DIR/Code/GraphMol/SmilesParse/SmilesWrite.cpp" ]] ||
   ! grep -q "MolToSmilesGivenOrder" \
     "$SOURCE_DIR/Code/GraphMol/SmilesParse/SmilesWrite.cpp"; then
  echo "The MatchRetro RDKit overlay is not present in $SOURCE_DIR" >&2
  exit 2
fi
if [[ -z "${CONDA_PREFIX:-}" ]] || [[ ! -x "$CONDA_PREFIX/bin/python" ]]; then
  echo "Activate the target Conda environment before running this script." >&2
  exit 2
fi
if [[ "$INSTALL_MODE" != "conda" && "$INSTALL_MODE" != "intree" ]]; then
  echo "--install-mode must be 'conda' or 'intree'" >&2
  exit 2
fi
if ! [[ "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
  echo "--jobs must be a positive integer" >&2
  exit 2
fi

if [[ -z "$BUILD_DIR" ]]; then
  BUILD_DIR="$SOURCE_DIR/build-matchretro-$INSTALL_MODE"
fi
mkdir -p "$BUILD_DIR"
BUILD_DIR="$(cd "$BUILD_DIR" && pwd)"

PYTHON_BIN="$CONDA_PREFIX/bin/python"
CMAKE_BIN="$(command -v cmake || true)"
CC_BIN="$(command -v "${CC:-x86_64-conda-linux-gnu-cc}" || true)"
CXX_BIN="$(command -v "${CXX:-x86_64-conda-linux-gnu-c++}" || true)"

require_conda_tool() {
  local label="$1"
  local path="$2"
  if [[ -z "$path" ]]; then
    echo "$label is not available." >&2
    exit 2
  fi
  path="$(readlink -f "$path")"
  case "$path" in
    "$CONDA_PREFIX"/*) ;;
    *)
      echo "$label must come from the active Conda environment: $path" >&2
      exit 2
      ;;
  esac
}

require_conda_tool "CMake" "$CMAKE_BIN"
require_conda_tool "C compiler" "$CC_BIN"
require_conda_tool "C++ compiler" "$CXX_BIN"

CATCH2_CONFIG="$CONDA_PREFIX/lib/cmake/Catch2/Catch2Config.cmake"
if [[ ! -f "$CATCH2_CONFIG" ]]; then
  CATCH2_CONFIG="$(find "$CONDA_PREFIX" -type f \
    -path '*/cmake/Catch2/Catch2Config.cmake' -print -quit)"
fi
if [[ -z "$CATCH2_CONFIG" ]] || [[ ! -f "$CATCH2_CONFIG" ]]; then
  cat >&2 <<EOF
Catch2 was not found in the active Conda environment.
Install the C++ test dependency and rerun this build:
  conda install --freeze-installed -c conda-forge catch2=3.4.0
EOF
  exit 2
fi

CONDA_PREFIX_REAL="$(readlink -f "$CONDA_PREFIX")"
CATCH2_CONFIG="$(readlink -f "$CATCH2_CONFIG")"
CATCH2_DIR="$(dirname "$CATCH2_CONFIG")"
case "$CATCH2_DIR" in
  "$CONDA_PREFIX_REAL"/*) ;;
  *)
    echo "Catch2 must come from the active Conda environment: $CATCH2_DIR" >&2
    exit 2
    ;;
esac

echo "CMake: $(readlink -f "$CMAKE_BIN")"
echo "C compiler: $(readlink -f "$CC_BIN")"
echo "C++ compiler: $(readlink -f "$CXX_BIN")"
echo "Python: $PYTHON_BIN"
echo "Catch2: $CATCH2_DIR"

# The official source archive does not vendor all optional third-party sources.
# This is a fallback for a failed upstream CMake download, not the normal first
# path. It deliberately uses active-environment Python rather than host curl.
stage_external_sources() {
  "$PYTHON_BIN" - "$SOURCE_DIR" <<'PY'
import hashlib
import os
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

source_root = Path(sys.argv[1])
archives = (
    (
        "External/CoordGen/maeparser-v1.3.1.tar.gz",
        "https://github.com/schrodinger/maeparser/archive/v1.3.1.tar.gz",
        "cfa40e29366f4b413e4ec15f959ee139",
    ),
    (
        "External/CoordGen/coordgenlibs-3.0.2.tar.gz",
        "https://github.com/schrodinger/coordgenlibs/archive/v3.0.2.tar.gz",
        "bc9dabbbb2b99ae426f3a1bf16c4d3cc",
    ),
    (
        "External/INCHI-API/INCHI-1-SRC.zip",
        "https://rdkit.org/downloads/INCHI-1-SRC.zip",
        "f2efa0c58cef32915686c04d7055b4e9",
    ),
    (
        "External/AvalonTools/AvalonToolkit_2.0.5-pre.3.tar.gz",
        "https://github.com/rdkit/ava-formake/archive/refs/tags/"
        "AvalonToolkit_2.0.5-pre.3.tar.gz",
        "7a20c25a7e79f3344e0f9f49afa03351",
    ),
    (
        "External/FreeSASA/master.tar.gz",
        "https://github.com/mittinatten/freesasa/releases/download/2.0.3/"
        "freesasa-2.0.3.tar.gz",
        "02462b11dd91f9c32b5b892886b55115",
    ),
)


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def archive_is_readable(path: Path, relative_path: str) -> bool:
    if relative_path.endswith(".zip"):
        return zipfile.is_zipfile(path)
    return tarfile.is_tarfile(path)


for relative_path, url, expected_md5 in archives:
    target = source_root / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    checksum_matches = not expected_md5 or (
        target.is_file() and md5sum(target) == expected_md5
    )
    if (
        target.is_file()
        and checksum_matches
        and archive_is_readable(target, relative_path)
    ):
        print(f"Verified cached RDKit external source: {relative_path}")
        continue

    partial = target.with_suffix(target.suffix + ".part")
    print(f"Downloading RDKit external source: {url}")
    try:
        urllib.request.urlretrieve(url, partial)
        actual_md5 = md5sum(partial)
        if expected_md5 and actual_md5 != expected_md5:
            raise RuntimeError(
                f"checksum mismatch for {relative_path}: "
                f"{actual_md5} != {expected_md5}"
            )
        if not archive_is_readable(partial, relative_path):
            raise RuntimeError(f"downloaded archive is unreadable: {relative_path}")
        os.replace(partial, target)
    finally:
        if partial.exists():
            partial.unlink()


def ensure_safe_members(destination: Path, members) -> None:
    destination = destination.resolve()
    for member in members:
        name = member.filename if hasattr(member, "filename") else member.name
        member_path = (destination / name).resolve()
        if member_path != destination and destination not in member_path.parents:
            raise RuntimeError(f"archive member escapes destination: {name}")
        if hasattr(member, "issym") and (member.issym() or member.islnk()):
            raise RuntimeError(f"archive contains an unsupported link: {name}")


def extract_zip(archive: Path, destination: Path) -> None:
    with zipfile.ZipFile(archive) as source:
        ensure_safe_members(destination, source.infolist())
        source.extractall(destination)


def extract_tar(archive: Path, destination: Path) -> None:
    with tarfile.open(archive) as source:
        members = source.getmembers()
        ensure_safe_members(destination, members)
        source.extractall(destination, members=members)


coordgen_root = source_root / "External" / "CoordGen"
maeparser = coordgen_root / "maeparser"
if not (maeparser / "MaeParser.hpp").is_file():
    extract_tar(coordgen_root / "maeparser-v1.3.1.tar.gz", coordgen_root)
    shutil.copytree(
        coordgen_root / "maeparser-1.3.1", maeparser, dirs_exist_ok=True
    )
    config = maeparser / "MaeParserConfig.hpp"
    marker = "// appended by CMake patchCoordGenMaeExportHeaders\n"
    if marker not in config.read_text(encoding="utf-8"):
        with config.open("a", encoding="utf-8") as output:
            output.write(
                marker
                + "#if !defined(RDKIT_DYN_LINK) || defined(SWIG)\n"
                + "#ifdef EXPORT_MAEPARSER\n"
                + "#undef EXPORT_MAEPARSER\n"
                + "#endif\n"
                + "#define EXPORT_MAEPARSER\n"
                + "#endif\n"
                + "#ifndef SWIG\n"
                + "#ifdef _MSC_VER\n"
                + "#pragma warning(disable:4251)\n"
                + "#pragma warning(disable:4275)\n"
                + "#endif\n"
                + "#endif\n"
            )

coordgen = coordgen_root / "coordgen"
if not (coordgen / "sketcherMinimizer.h").is_file():
    extract_tar(coordgen_root / "coordgenlibs-3.0.2.tar.gz", coordgen_root)
    shutil.copytree(
        coordgen_root / "coordgenlibs-3.0.2", coordgen, dirs_exist_ok=True
    )

inchi_root = source_root / "External" / "INCHI-API"
inchi_source = inchi_root / "src" / "INCHI_BASE" / "src" / "ichican2.c"
if not inchi_source.is_file():
    extract_zip(inchi_root / "INCHI-1-SRC.zip", inchi_root)
    shutil.copytree(inchi_root / "INCHI-1-SRC", inchi_root / "src", dirs_exist_ok=True)

avalon_root = source_root / "External" / "AvalonTools"
avalon_source = (
    avalon_root
    / "ava-formake-AvalonToolkit_2.0.5-pre.3"
    / "src"
    / "main"
    / "C"
    / "common"
    / "reaccsio.c"
)
if not avalon_source.is_file():
    extract_tar(
        avalon_root / "AvalonToolkit_2.0.5-pre.3.tar.gz", avalon_root
    )

freesasa_root = source_root / "External" / "FreeSASA"
freesasa_source_root = freesasa_root / "freesasa-2.0.3"
if not (freesasa_source_root / "src" / "freesasa.h").is_file():
    extract_tar(freesasa_root / "master.tar.gz", freesasa_root)
shutil.copy2(
    freesasa_root / "freesasa2.c",
    freesasa_source_root / "src" / "freesasa2.c",
)

required_sources = (
    inchi_source,
    avalon_source,
    freesasa_source_root / "src" / "freesasa.h",
    freesasa_source_root / "src" / "freesasa2.c",
    maeparser / "MaeParser.hpp",
    coordgen / "sketcherMinimizer.h",
)
for required_source in required_sources:
    if not required_source.is_file():
        raise RuntimeError(f"external source staging failed: {required_source}")
PY
}

manual_external_source_instructions() {
  cat >&2 <<EOF
Unable to obtain all RDKit third-party source archives automatically.

Download the files on a machine with network access, then place them at exactly
these paths under the RDKit source. The builder and CMake validate the archives
when the build resumes.

  maeparser-v1.3.1.tar.gz
    https://github.com/schrodinger/maeparser/archive/v1.3.1.tar.gz
    $SOURCE_DIR/External/CoordGen/maeparser-v1.3.1.tar.gz

  coordgenlibs-3.0.2.tar.gz
    https://github.com/schrodinger/coordgenlibs/archive/v3.0.2.tar.gz
    $SOURCE_DIR/External/CoordGen/coordgenlibs-3.0.2.tar.gz

  INCHI-1-SRC.zip
    https://rdkit.org/downloads/INCHI-1-SRC.zip
    $SOURCE_DIR/External/INCHI-API/INCHI-1-SRC.zip

  AvalonToolkit_2.0.5-pre.3.tar.gz
    https://github.com/rdkit/ava-formake/archive/refs/tags/AvalonToolkit_2.0.5-pre.3.tar.gz
    $SOURCE_DIR/External/AvalonTools/AvalonToolkit_2.0.5-pre.3.tar.gz

  freesasa-2.0.3.tar.gz (retain the destination name master.tar.gz)
    https://github.com/mittinatten/freesasa/releases/download/2.0.3/freesasa-2.0.3.tar.gz
    $SOURCE_DIR/External/FreeSASA/master.tar.gz

Replace any partial archives, then rerun this same build command. The same
build directory is reused, so configuration and compilation resume without
recreating the environment. No system curl package is required.
EOF
}

GENERATOR_ARGS=()
if [[ -f "$BUILD_DIR/CMakeCache.txt" ]] && (( ! FRESH )); then
  GENERATOR="$(sed -n 's/^CMAKE_GENERATOR:INTERNAL=//p' \
    "$BUILD_DIR/CMakeCache.txt")"
  if [[ -z "$GENERATOR" ]]; then
    echo "Cannot determine the generator in $BUILD_DIR/CMakeCache.txt" >&2
    exit 2
  fi
  echo "Reusing CMake generator from the existing build: $GENERATOR"
elif command -v ninja >/dev/null 2>&1; then
  GENERATOR="Ninja"
  GENERATOR_ARGS=(-G "$GENERATOR")
else
  GENERATOR="Unix Makefiles"
  GENERATOR_ARGS=(-G "$GENERATOR")
fi

case "$GENERATOR" in
  Ninja)
    BUILD_DRIVER="$(command -v ninja || true)"
    if [[ -z "$BUILD_DRIVER" ]]; then
      echo "The selected Ninja generator requires ninja on PATH." >&2
      exit 2
    fi
    ;;
  "Unix Makefiles")
    BUILD_DRIVER="$(command -v make || true)"
    if [[ -z "$BUILD_DRIVER" ]]; then
      echo "The Unix Makefiles generator requires GNU Make on the host." >&2
      exit 2
    fi
    ;;
  *)
    echo "Unsupported CMake generator in the build directory: $GENERATOR" >&2
    echo "Use --fresh to select Ninja or Unix Makefiles automatically." >&2
    exit 2
    ;;
esac

echo "CMake generator: $GENERATOR"
echo "Build driver: $(readlink -f "$BUILD_DRIVER")"

CMAKE_ARGS=(
  -S "$SOURCE_DIR"
  -B "$BUILD_DIR"
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_C_COMPILER="$CC_BIN"
  -DCMAKE_CXX_COMPILER="$CXX_BIN"
  -DCMAKE_PREFIX_PATH="$CONDA_PREFIX"
  -DPy_ENABLE_SHARED=1
  -DPython3_EXECUTABLE="$PYTHON_BIN"
  -DBOOST_ROOT="$CONDA_PREFIX"
  -DCatch2_DIR="$CATCH2_DIR"
  -DRDK_BUILD_PYTHON_WRAPPERS=ON
  -DRDK_INSTALL_STATIC_LIBS=OFF
  -DRDK_BUILD_CPP_TESTS=ON
  -DRDK_BUILD_CAIRO_SUPPORT=ON
  -DRDK_BUILD_INCHI_SUPPORT=ON
  -DRDK_BUILD_AVALON_SUPPORT=ON
  -DRDK_BUILD_FREESASA_SUPPORT=ON
  -DRDK_BUILD_XYZ2MOL_SUPPORT=ON
)

if [[ "$INSTALL_MODE" == "conda" ]]; then
  CMAKE_ARGS+=(
    -DRDK_INSTALL_INTREE=OFF
    -DRDK_INSTALL_PYTHON_TESTS=ON
    -DCMAKE_INSTALL_PREFIX="$CONDA_PREFIX"
  )
else
  CMAKE_ARGS+=(
    -DRDK_INSTALL_INTREE=ON
  )
fi

CMAKE_ARGS+=("${EXTRA_CMAKE_ARGS[@]}")

configure_rdkit() {
  local fresh="$1"
  if ((fresh)); then
    cmake --fresh -G "$GENERATOR" "${CMAKE_ARGS[@]}"
  else
    cmake "${GENERATOR_ARGS[@]}" "${CMAKE_ARGS[@]}"
  fi
}

# Prefer upstream RDKit's normal CMake fetch. If configuration fails, or if
# FindInchi silently downgrades InChI support, retry once after staging the
# required archives with active-environment Python.
NEED_EXTERNAL_RETRY=0
if ! configure_rdkit "$FRESH"; then
  echo "Initial CMake configuration failed; preparing the external-source fallback." >&2
  NEED_EXTERNAL_RETRY=1
elif [[ ! -f "$SOURCE_DIR/Code/RDGeneral/RDConfig.h" ]] ||
     ! grep -q '^#define RDK_BUILD_INCHI_SUPPORT' \
       "$SOURCE_DIR/Code/RDGeneral/RDConfig.h"; then
  echo "CMake could not enable InChI; preparing the external-source fallback." >&2
  NEED_EXTERNAL_RETRY=1
fi

if ((NEED_EXTERNAL_RETRY)); then
  if ! stage_external_sources; then
    manual_external_source_instructions
    exit 1
  fi
  echo "Retrying CMake after staging RDKit external archives." >&2
  configure_rdkit 1
fi

require_enabled_option() {
  local option="$1"
  local value
  value="$(sed -n "s/^${option}:BOOL=//p" "$BUILD_DIR/CMakeCache.txt" | tail -n 1)"
  if [[ "$value" != "ON" ]]; then
    echo "CMake did not enable the required option $option (value: ${value:-missing})." >&2
    exit 2
  fi
}

for option in \
  RDK_BUILD_CAIRO_SUPPORT \
  RDK_BUILD_INCHI_SUPPORT \
  RDK_BUILD_AVALON_SUPPORT \
  RDK_BUILD_FREESASA_SUPPORT \
  RDK_BUILD_XYZ2MOL_SUPPORT; do
  require_enabled_option "$option"
done

# FindInchi.cmake can turn the normal variable off without replacing its cache
# entry when neither a system library nor usable source is available. The
# generated configuration header detects that otherwise-silent downgrade.
RDKIT_CONFIG_HEADER="$SOURCE_DIR/Code/RDGeneral/RDConfig.h"
if [[ ! -f "$RDKIT_CONFIG_HEADER" ]] ||
   ! grep -q '^#define RDK_BUILD_INCHI_SUPPORT' "$RDKIT_CONFIG_HEADER"; then
  cat >&2 <<EOF
CMake requested InChI support but did not configure it successfully.
Stage INCHI-1-SRC.zip as documented above, then rerun with --fresh.
EOF
  exit 2
fi

CONFIGURED_CATCH2_DIR="$(sed -n 's/^Catch2_DIR:[^=]*=//p' \
  "$BUILD_DIR/CMakeCache.txt" | tail -n 1)"
if [[ -z "$CONFIGURED_CATCH2_DIR" ]]; then
  echo "CMake did not record the selected Catch2 package directory." >&2
  exit 2
fi
CONFIGURED_CATCH2_DIR="$(readlink -f "$CONFIGURED_CATCH2_DIR")"
case "$CONFIGURED_CATCH2_DIR" in
  "$CONDA_PREFIX_REAL"/*) ;;
  *)
    cat >&2 <<EOF
CMake selected Catch2 outside the active Conda environment:
  $CONFIGURED_CATCH2_DIR
Rerun with --fresh after installing catch2=3.4.0 in $CONDA_PREFIX.
EOF
    exit 2
    ;;
esac

cmake --build "$BUILD_DIR" --parallel "$JOBS"
cmake --install "$BUILD_DIR"

export RDBASE="$SOURCE_DIR"

if [[ "$INSTALL_MODE" == "conda" ]]; then
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
else
  export PYTHONPATH="$RDBASE${PYTHONPATH:+:$PYTHONPATH}"
  export LD_LIBRARY_PATH="$RDBASE/lib:$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

verify_supported_features() {
  "$PYTHON_BIN" - <<'PY'
from rdkit import Chem
from rdkit.Avalon import pyAvalonTools
from rdkit.Chem import inchi, rdDetermineBonds, rdFreeSASA
from rdkit.Chem.Draw import rdMolDraw2D

mol = Chem.MolFromSmiles("CCO")
assert mol is not None
assert inchi.INCHI_AVAILABLE
assert inchi.MolToInchi(mol).startswith("InChI=1S/")
assert pyAvalonTools.GetAvalonFP(mol, 512) is not None
assert rdFreeSASA is not None
assert hasattr(rdDetermineBonds, "DetermineBonds")
assert hasattr(rdMolDraw2D, "MolDraw2DCairo")
print("Verified RDKit features: Cairo, InChI, Avalon, FreeSASA, XYZ2Mol")
PY
}

if [[ "$INSTALL_MODE" == "conda" ]]; then
  (
    unset RDBASE PYTHONPATH LD_LIBRARY_PATH
    verify_supported_features
  )
else
  verify_supported_features
fi

if ((RUN_CTEST)); then
  ctest --test-dir "$BUILD_DIR" --output-on-failure --parallel "$JOBS"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEST_ARGS=(--rdkit-only)
if [[ "$INSTALL_MODE" == "conda" ]]; then
  TEST_ARGS+=(--expect-prefix "$CONDA_PREFIX")
  env -u RDBASE -u PYTHONPATH -u LD_LIBRARY_PATH \
    "$PYTHON_BIN" "$SCRIPT_DIR/test_environment.py" "${TEST_ARGS[@]}"
else
  TEST_ARGS+=(--expect-prefix "$SOURCE_DIR")
  "$PYTHON_BIN" "$SCRIPT_DIR/test_environment.py" "${TEST_ARGS[@]}"
fi

echo "RDKit build and tests completed: $BUILD_DIR"
if [[ "$INSTALL_MODE" == "intree" ]]; then
  echo
  echo "A later shell must reactivate the Conda environment and run:"
  printf 'export RDBASE=%q\n' "$SOURCE_DIR"
  echo 'export PYTHONPATH="$RDBASE${PYTHONPATH:+:$PYTHONPATH}"'
  echo 'export LD_LIBRARY_PATH="$RDBASE/lib:$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"'
fi
