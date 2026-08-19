#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Create the MatchRetro environment, install Python/CUDA dependencies in stages,
install the selected RDKit profile, and run environment tests.

Usage:
  setup_environment.sh [options]

Options:
  -n, --env-name NAME          Named Conda environment (default: matchretro).
  -p, --env-prefix PATH        Path-based environment instead of a name.
  --work-dir PATH              Download/build root (default: REPO/.build).
  --rdkit-source PATH          Reuse an already prepared RDKit source tree.
  --rdkit-profile PROFILE      official for checkpoint-only inference; modified
                               for aligned-label construction and training
                               (default: modified).
  --install-mode conda|intree  RDKit install mode (default: conda).
  --pyg-extensions MODE        never or always (default: always).
  --jobs N                     Parallel CMake build and CTest jobs (default: 8).
  --allow-cpu                  Skip the default CUDA-device smoke-test gate.
  -h, --help                   Show this help.

Environment selectors are mutually exclusive. Examples:
  setup_environment.sh -n matchretro-inference --rdkit-profile official
  setup_environment.sh -p /data/envs/matchretro-training --rdkit-profile modified
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
ENV_NAME="matchretro"
ENV_PREFIX=""
ENV_NAME_SET=0
ENV_PREFIX_SET=0
WORK_DIR="$REPO_ROOT/.build"
RDKIT_SOURCE=""
RDKIT_PROFILE="modified"
INSTALL_MODE="conda"
PYG_EXTENSIONS="always"
JOBS=8
ALLOW_CPU=0
RDKIT_TAG="Release_2024_09"
RDKIT_OVERLAY="$REPO_ROOT/rdkit_modified_code.zip"
RDKIT_OVERLAY_SHA256="74dfd79fe0d3bd8aaf9e2462993e729e535169cdb198ea491b72af164f264ccd"

while (($#)); do
  case "$1" in
    -n|--env-name)
      ENV_NAME="${2:?missing value for --env-name}"
      ENV_NAME_SET=1
      shift 2
      ;;
    -p|--env-prefix)
      ENV_PREFIX="${2:?missing value for --env-prefix}"
      ENV_PREFIX_SET=1
      shift 2
      ;;
    --work-dir)
      WORK_DIR="${2:?missing value for --work-dir}"
      shift 2
      ;;
    --rdkit-source)
      RDKIT_SOURCE="${2:?missing value for --rdkit-source}"
      shift 2
      ;;
    --rdkit-profile)
      RDKIT_PROFILE="${2:?missing value for --rdkit-profile}"
      shift 2
      ;;
    --install-mode)
      INSTALL_MODE="${2:?missing value for --install-mode}"
      shift 2
      ;;
    --pyg-extensions)
      PYG_EXTENSIONS="${2:?missing value for --pyg-extensions}"
      shift 2
      ;;
    --jobs)
      JOBS="${2:?missing value for --jobs}"
      shift 2
      ;;
    --allow-cpu)
      ALLOW_CPU=1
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

if ((ENV_NAME_SET && ENV_PREFIX_SET)); then
  echo "Use either --env-name or --env-prefix, not both." >&2
  exit 2
fi
if [[ "$INSTALL_MODE" != "conda" && "$INSTALL_MODE" != "intree" ]]; then
  echo "--install-mode must be 'conda' or 'intree'" >&2
  exit 2
fi
if [[ "$RDKIT_PROFILE" != "modified" && "$RDKIT_PROFILE" != "official" ]]; then
  echo "--rdkit-profile must be 'modified' or 'official'" >&2
  exit 2
fi
if [[ "$RDKIT_PROFILE" == "official" && -n "$RDKIT_SOURCE" ]]; then
  echo "--rdkit-source applies only to the modified RDKit profile" >&2
  exit 2
fi
if [[ "$PYG_EXTENSIONS" != "always" && "$PYG_EXTENSIONS" != "never" ]]; then
  echo "--pyg-extensions must be always or never" >&2
  exit 2
fi
if ! [[ "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
  echo "--jobs must be a positive integer" >&2
  exit 2
fi
if [[ "$RDKIT_PROFILE" == "modified" && ! -f "$RDKIT_OVERLAY" ]]; then
  echo "Missing RDKit overlay: $RDKIT_OVERLAY" >&2
  exit 2
fi

CONDA_EXE="${CONDA_EXE:-$(command -v conda || true)}"
if [[ -z "$CONDA_EXE" ]]; then
  echo "Conda is required." >&2
  exit 2
fi
CONDA_BASE="$($CONDA_EXE info --base)"
source "$CONDA_BASE/etc/profile.d/conda.sh"

mkdir -p "$WORK_DIR" "$WORK_DIR/.cache/tmp" "$WORK_DIR/.cache/pip" \
  "$WORK_DIR/.cache/conda_pkgs"
WORK_DIR="$(cd "$WORK_DIR" && pwd)"
export TMPDIR="$WORK_DIR/.cache/tmp"
export PIP_CACHE_DIR="$WORK_DIR/.cache/pip"
export CONDA_PKGS_DIRS="$WORK_DIR/.cache/conda_pkgs"

if [[ -n "$ENV_PREFIX" ]]; then
  ENV_PREFIX="$(mkdir -p "$(dirname "$ENV_PREFIX")" && cd "$(dirname "$ENV_PREFIX")" && pwd)/$(basename "$ENV_PREFIX")"
  ENV_SELECTOR=(--prefix "$ENV_PREFIX")
  ACTIVATE_TARGET="$ENV_PREFIX"
else
  ENV_SELECTOR=(--name "$ENV_NAME")
  ACTIVATE_TARGET="$ENV_NAME"
fi

conda_run() {
  "$CONDA_EXE" run --no-capture-output "${ENV_SELECTOR[@]}" "$@"
}

RDKIT_COMPILER_REQUIREMENTS=(
  gxx_linux-64=12.4.0
  catch2=3.4.0
)

RDKIT_LIBRARY_REQUIREMENTS=(
  cmake=3.31.2
  boost=1.82.0
  boost-cpp=1.82.0
  py-boost=1.82.0
  eigen=3.4.0
  cairo=1.16.0
  pillow=11.1.0
  pkg-config=0.29.2
  pytest=8.3.4
)

# NumPy is intentionally pinned once in this shared numerical list rather than
# duplicated in RDKIT_LIBRARY_REQUIREMENTS. Both RDKit profiles therefore keep
# the exact numpy=1.24.3 contract, and numerical_runtime_matches verifies it.
NUMERICAL_RUNTIME_REQUIREMENTS=(
  numpy=1.24.3
  scipy=1.10.1
  mkl=2021.4.0
  mkl-service=2.4.0
  mkl_fft=1.3.1
  mkl_random=1.2.2
  intel-openmp=2021.4.0
  numba
)

# PyTorch 2.3 requires the Intel JIT notification symbols supplied by the
# numerical runtime in the working Linux export. Newer MKL/OpenMP solves can
# remove those symbols and make `import torch` fail with iJIT_NotifyEvent.
reconcile_numerical_runtime() {
  "$CONDA_EXE" install --yes "${ENV_SELECTOR[@]}" \
    -c main \
    "${NUMERICAL_RUNTIME_REQUIREMENTS[@]}"
}

numerical_runtime_matches() {
  conda_run python - <<'PY'
import json
import os
import sys
from pathlib import Path

expected = {
    "numpy": "1.24.3",
    "scipy": "1.10.1",
    "mkl": "2021.4.0",
    "mkl-service": "2.4.0",
    "mkl_fft": "1.3.1",
    "mkl_random": "1.2.2",
    "intel-openmp": "2021.4.0",
}
metadata_dir = Path(os.environ["CONDA_PREFIX"]) / "conda-meta"
installed = {}
for path in metadata_dir.glob("*.json"):
    with path.open(encoding="utf-8") as source:
        record = json.load(source)
    installed[record["name"]] = record["version"]

mismatches = {
    name: (installed.get(name), version)
    for name, version in expected.items()
    if installed.get(name) != version
}
if "numba" not in installed:
    mismatches["numba"] = (None, "a solver-compatible version")
if mismatches:
    for name, (actual, wanted) in mismatches.items():
        print(f"Numerical runtime mismatch: {name}={actual!r}, expected {wanted}")
    raise SystemExit(1)
print("Numerical runtime pins: PASS")
PY
}

if conda_run python -c "import sys; print(sys.executable)" >/dev/null 2>&1; then
  echo "Using existing Conda environment: $ACTIVATE_TARGET"
else
  "$CONDA_EXE" create --yes "${ENV_SELECTOR[@]}" \
    -c defaults python=3.10.16
fi

conda_run python --version
conda_run python -m pip --version

if [[ "$RDKIT_PROFILE" == "official" ]]; then
  # Establish RDKit's validated numerical dependencies before installing the
  # upstream package. Conda then reuses them instead of replacing them later.
  reconcile_numerical_runtime
  "$CONDA_EXE" install --yes "${ENV_SELECTOR[@]}" \
    conda-forge::rdkit=2024.09.2
fi

if [[ "$RDKIT_PROFILE" == "modified" ]]; then
  # Install the compiler/C++ test prerequisites separately from the Python
  # bootstrap, following their evidenced channel. The remaining source-build
  # libraries are installed after PyTorch/PyG so their numerical pins cannot
  # be overwritten before the final RDKit compilation.
  # Git, Make, Curl, and Unzip are not Conda environment dependencies. Ninja
  # is optional: a new build uses it when present and otherwise uses host Make.
  "$CONDA_EXE" install --yes "${ENV_SELECTOR[@]}" \
    -c conda-forge \
    "${RDKIT_COMPILER_REQUIREMENTS[@]}"
fi

# Keep the known-compatible CUDA stack in its own transaction.
"$CONDA_EXE" install --yes "${ENV_SELECTOR[@]}" \
  pytorch=2.3.0 torchvision=0.18.0 torchaudio=2.3.0 pytorch-cuda=12.1 \
  -c pytorch -c nvidia

# PyG is installed separately so its Torch/CUDA build can be inspected.
"$CONDA_EXE" install --yes "${ENV_SELECTOR[@]}" pyg=2.6.1 \
  -c pyg

# OGB is the sole direct project dependency evidenced from conda-forge.
"$CONDA_EXE" install --yes "${ENV_SELECTOR[@]}" ogb=1.3.6 \
  -c conda-forge

# For the modified profile, install the CMake/Python build libraries together
# with the validated numerical stack after the model packages. Numba is left
# unversioned so Conda can select a release compatible with Python and NumPy.
if [[ "$RDKIT_PROFILE" == "modified" ]]; then
  "$CONDA_EXE" install --yes "${ENV_SELECTOR[@]}" \
    -c main \
    "${RDKIT_LIBRARY_REQUIREMENTS[@]}" \
    "${NUMERICAL_RUNTIME_REQUIREMENTS[@]}"
elif ! numerical_runtime_matches; then
  # PyTorch, PyG, or OGB may legally update already installed numerical
  # dependencies. Reconcile only when the metadata shows real drift.
  reconcile_numerical_runtime
fi

# Install the remaining direct runtime dependencies one at a time from their
# evidenced main channel. Keeping these solves independent avoids an
# unnecessarily large mixed-channel search after the PyTorch/PyG transactions.
for requirement in pandas=2.2.3 tqdm=4.67.1; do
  "$CONDA_EXE" install --yes "${ENV_SELECTOR[@]}" "$requirement" \
    -c main
done

# Confirm the numerical pins once more after the direct dependency installs,
# avoiding a redundant Conda transaction when the expected versions remain.
if ! numerical_runtime_matches; then
  reconcile_numerical_runtime
fi

PYTHON_TEST_ARGS=(--python-only --repo-root "$REPO_ROOT")
if (( ! ALLOW_CPU )); then
  PYTHON_TEST_ARGS+=(--require-cuda)
fi
conda_run python "$SCRIPT_DIR/test_environment.py" "${PYTHON_TEST_ARGS[@]}"

# The conda-forge GCC activation hook reads SYS_SYSROOT before assigning it.
# Do not let this script's nounset mode turn that otherwise harmless read into
# a setup failure; restore nounset immediately after activation.
set +u
conda activate "$ACTIVATE_TARGET"
set -u

if [[ "$RDKIT_PROFILE" == "modified" ]]; then
  if [[ -z "$RDKIT_SOURCE" ]]; then
    RDKIT_ARCHIVE="$WORK_DIR/$RDKIT_TAG.zip"
    RDKIT_SOURCE="$WORK_DIR/rdkit-$RDKIT_TAG"
    if [[ ! -d "$RDKIT_SOURCE" ]]; then
      RDKIT_URL="https://github.com/rdkit/rdkit/archive/refs/tags/$RDKIT_TAG.zip"
      python - "$RDKIT_URL" "$RDKIT_ARCHIVE" "$WORK_DIR" <<'PY'
import os
import sys
import urllib.request
import zipfile

url, archive, destination = sys.argv[1:]
partial = f"{archive}.part"
print(f"Downloading {url}")
urllib.request.urlretrieve(url, partial)
os.replace(partial, archive)
print(f"Extracting {archive}")
with zipfile.ZipFile(archive) as source:
    source.extractall(destination)
PY
    fi
  fi
  RDKIT_SOURCE="$(cd "$RDKIT_SOURCE" && pwd)"

  python - "$RDKIT_OVERLAY" "$RDKIT_OVERLAY_SHA256" "$RDKIT_SOURCE" <<'PY'
import hashlib
import sys
import zipfile

archive, expected_sha256, destination = sys.argv[1:]
digest = hashlib.sha256()
with open(archive, "rb") as source:
    for block in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(block)
actual_sha256 = digest.hexdigest()
if actual_sha256 != expected_sha256:
    raise SystemExit(
        f"RDKit overlay checksum mismatch: {actual_sha256} != {expected_sha256}"
    )
print(f"Verified RDKit overlay: {actual_sha256}")
with zipfile.ZipFile(archive) as source:
    source.extractall(destination)
PY

  "$SCRIPT_DIR/build_rdkit.sh" \
    --source "$RDKIT_SOURCE" \
    --install-mode "$INSTALL_MODE" \
    --jobs "$JOBS"

  # build_rdkit.sh runs in a child process. Re-establish the development-style
  # in-tree activation in this shell before the complete environment checks.
  if [[ "$INSTALL_MODE" == "intree" ]]; then
    export RDBASE="$RDKIT_SOURCE"
    export PYTHONPATH="$RDBASE${PYTHONPATH:+:$PYTHONPATH}"
    export LD_LIBRARY_PATH="$RDBASE/lib:$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
fi

run_full_test() {
  if ((ALLOW_CPU)); then
    MATCHRETRO_ALLOW_CPU=1 MATCHRETRO_RDKIT_PROFILE="$RDKIT_PROFILE" \
      "$SCRIPT_DIR/test_environment.sh"
    return
  fi
  MATCHRETRO_RDKIT_PROFILE="$RDKIT_PROFILE" \
    "$SCRIPT_DIR/test_environment.sh"
}

run_full_test

# The core environment is validated before the recommended binary PyG
# extensions are added. Conda's pyg=2.6.1 package does not supply these five
# modules in the tested Torch 2.3.0/CUDA 12.1 solve.
PYG_MODULES=(pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv)
MISSING_PYG_MODULES="$(python -c \
  'import importlib.util; names=["pyg_lib","torch_scatter","torch_sparse","torch_cluster","torch_spline_conv"]; print(" ".join(n for n in names if importlib.util.find_spec(n) is None))')"

if [[ "$PYG_EXTENSIONS" == "always" ]]; then
  echo "Installing recommended PyG acceleration modules: ${MISSING_PYG_MODULES:-all}"
  python -m pip install \
    pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
    -f https://data.pyg.org/whl/torch-2.3.0+cu121.html
  MISSING_PYG_MODULES="$(python -c \
    'import importlib.util; names=["pyg_lib","torch_scatter","torch_sparse","torch_cluster","torch_spline_conv"]; print(" ".join(n for n in names if importlib.util.find_spec(n) is None))')"
  if [[ -n "$MISSING_PYG_MODULES" ]]; then
    echo "PyG extension installation did not provide: $MISSING_PYG_MODULES" >&2
    exit 1
  fi
  run_full_test
elif [[ -n "$MISSING_PYG_MODULES" ]]; then
  echo "PyG acceleration modules skipped by request: $MISSING_PYG_MODULES"
else
  echo "All PyG acceleration modules were already installed."
fi

echo "MatchRetro $RDKIT_PROFILE environment setup completed: $CONDA_PREFIX"
