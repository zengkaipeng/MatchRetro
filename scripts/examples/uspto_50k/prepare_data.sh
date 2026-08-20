#!/usr/bin/env bash
set -euo pipefail

# Build the USPTO-50K augmented SMILES corpora and tokenizer from canonicalized
# CSV files. Activate the documented Conda environment before running.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${ROOT_DIR}"

DATA_ROOT="${DATA_ROOT:-data/uspto-50k}"
PROCESSED_ROOT="${PROCESSED_ROOT:-processed_data/uspto-50k}"
N_AUG="${N_AUG:-20}"
N_PROC="${N_PROC:-4}"
SEED="${SEED:-2026}"
MAX_RING_NUMBER="${MAX_RING_NUMBER:-10}"

mkdir -p "${PROCESSED_ROOT}"

augmented_paths=()
for split in train val test; do
    input_csv="${DATA_ROOT}/canonicalized_raw_${split}.csv"
    output_json="${PROCESSED_ROOT}/cano_${split}_${N_AUG}x.json"
    if [[ ! -f "${input_csv}" ]]; then
        echo "[ERROR] Required file not found: ${input_csv}" >&2
        exit 1
    fi

    echo "[INFO] Building ${split} augmentation corpus"
    python -m data_processing.make_multi_random_smiles_dataset \
        --data_path "${input_csv}" \
        --output_path "${output_json}" \
        --n_aug "${N_AUG}" \
        --n_proc "${N_PROC}" \
        --seed "${SEED}"
    augmented_paths+=("${output_json}")
done

python -m data_processing.generate_tokens \
    --input_json "${augmented_paths[@]}" \
    --output_json "${PROCESSED_ROOT}/50k_tokens.json" \
    --max_ring_number "${MAX_RING_NUMBER}"

echo "[INFO] Prepared USPTO-50K data under ${PROCESSED_ROOT}."
