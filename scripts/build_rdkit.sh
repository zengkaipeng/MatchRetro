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
  --jobs N                     Parallel build/test jobs (default: nproc).
  --fresh                      Reconfigure with CMake's --fresh option.
  --skip-ctest                 Skip the upstream CTest suite.
  -h, --help                   Show this help.
EOF
}

SOURCE_DIR=""
INSTALL_MODE="conda"
BUILD_DIR=""
JOBS="$(nproc 2>/dev/null || echo 1)"
FRESH=0
RUN_CTEST=1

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
NUMPY_INCLUDE="$($PYTHON_BIN -c 'import numpy; print(numpy.get_include())')"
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

echo "CMake: $(readlink -f "$CMAKE_BIN")"
echo "C compiler: $(readlink -f "$CC_BIN")"
echo "C++ compiler: $(readlink -f "$CXX_BIN")"
echo "Python: $PYTHON_BIN"

# The official source archive does not vendor the CoordGen sources. This is a
# fallback for a failed upstream CMake download, not the normal first path.
# It deliberately uses the active Python environment rather than host curl.
stage_coordgen_sources() {
  "$PYTHON_BIN" - "$SOURCE_DIR" <<'PY'
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

source_root = Path(sys.argv[1])
destination = source_root / "External" / "CoordGen"
destination.mkdir(parents=True, exist_ok=True)
archives = (
    (
        "maeparser-v1.3.1.tar.gz",
        "https://github.com/schrodinger/maeparser/archive/v1.3.1.tar.gz",
        "cfa40e29366f4b413e4ec15f959ee139",
    ),
    (
        "coordgenlibs-3.0.2.tar.gz",
        "https://github.com/schrodinger/coordgenlibs/archive/v3.0.2.tar.gz",
        "bc9dabbbb2b99ae426f3a1bf16c4d3cc",
    ),
)


def md5sum(path):
    digest = hashlib.md5()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


for filename, url, expected_md5 in archives:
    target = destination / filename
    if target.is_file() and md5sum(target) == expected_md5:
        print(f"Verified cached RDKit external source: {filename}")
        continue

    partial = target.with_suffix(target.suffix + ".part")
    print(f"Downloading RDKit external source: {url}")
    try:
        urllib.request.urlretrieve(url, partial)
        actual_md5 = md5sum(partial)
        if actual_md5 != expected_md5:
            raise RuntimeError(
                f"checksum mismatch for {filename}: "
                f"{actual_md5} != {expected_md5}"
            )
        os.replace(partial, target)
    finally:
        if partial.exists():
            partial.unlink()
PY
}

manual_coordgen_instructions() {
  cat >&2 <<EOF
Unable to obtain the CoordGen source archives automatically.

Download these official files on a machine with GitHub access, verify their
MD5 values, then place them at exactly these paths under the RDKit source:

  maeparser-v1.3.1.tar.gz
    https://github.com/schrodinger/maeparser/archive/v1.3.1.tar.gz
    MD5: cfa40e29366f4b413e4ec15f959ee139
    $SOURCE_DIR/External/CoordGen/maeparser-v1.3.1.tar.gz

  coordgenlibs-3.0.2.tar.gz
    https://github.com/schrodinger/coordgenlibs/archive/v3.0.2.tar.gz
    MD5: bc9dabbbb2b99ae426f3a1bf16c4d3cc
    $SOURCE_DIR/External/CoordGen/coordgenlibs-3.0.2.tar.gz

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
  -DPYTHON_NUMPY_INCLUDE_PATH="$NUMPY_INCLUDE"
  -DBOOST_ROOT="$CONDA_PREFIX"
  -DRDK_BUILD_PYTHON_WRAPPERS=ON
  -DRDK_INSTALL_STATIC_LIBS=OFF
  -DRDK_BUILD_CPP_TESTS=ON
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

configure_rdkit() {
  local fresh="$1"
  if ((fresh)); then
    cmake --fresh -G "$GENERATOR" "${CMAKE_ARGS[@]}"
  else
    cmake "${GENERATOR_ARGS[@]}" "${CMAKE_ARGS[@]}"
  fi
}

# Prefer upstream RDKit's normal CMake fetch. If it fails, retry once after
# staging the two authenticated CoordGen archives with active-environment
# Python; the final fallback gives the user exact manual staging instructions.
if ! configure_rdkit "$FRESH"; then
  echo "Initial CMake configuration failed; trying the Python CoordGen fallback." >&2
  if ! stage_coordgen_sources; then
    manual_coordgen_instructions
    exit 1
  fi
  echo "Retrying CMake after staging CoordGen archives." >&2
  configure_rdkit 1
fi

cmake --build "$BUILD_DIR" --parallel "$JOBS"

export RDBASE="$SOURCE_DIR"

if [[ "$INSTALL_MODE" == "conda" ]]; then
  cmake --install "$BUILD_DIR"
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
else
  export PYTHONPATH="$RDBASE${PYTHONPATH:+:$PYTHONPATH}"
  export LD_LIBRARY_PATH="$RDBASE/lib:$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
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
