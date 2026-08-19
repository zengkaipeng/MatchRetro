#!/usr/bin/env bash
set -euo pipefail

# Portable single-device USPTO-50K MatchRetro beam-inference example. Activate
# the documented Conda environment before running this script. Set NUM_CLASS=0
# for the class-unknown variant or NUM_CLASS=11 for the class-known variant.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${ROOT_DIR}"

SEED="${SEED:-2026}"
INFERENCE_SEED="${INFERENCE_SEED:-2023}"
NUM_CLASS="${NUM_CLASS:-0}"

case "${NUM_CLASS}" in
    0)
        VARIANT_NAME="uspto_50k_class_unknown"
        ;;
    11)
        VARIANT_NAME="uspto_50k_class_known"
        ;;
    *)
        echo "[ERROR] USPTO-50K NUM_CLASS must be 0 (unknown) or 11 (known)" >&2
        exit 2
        ;;
esac

DATA_ROOT="${DATA_ROOT:-data/uspto-50k}"
MODEL_ARCH_PATH="${MODEL_ARCH_PATH:-configs/model_arch/uspto_50k.json}"
CHECKPOINT="${CHECKPOINT:-log/${VARIANT_NAME}/stage2/gat/seed_${SEED}/model.pth}"
TOKEN_CKPT="${TOKEN_CKPT:-log/${VARIANT_NAME}/stage2/gat/seed_${SEED}/token.pkl}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results/${VARIANT_NAME}/inference}"
DEVICE="${DEVICE:-0}"
NUM_WORKERS="${NUM_WORKERS:-4}"

for required_file in \
    "${MODEL_ARCH_PATH}" \
    "${DATA_ROOT}/canonicalized_raw_test.csv" \
    "${CHECKPOINT}" \
    "${TOKEN_CKPT}"; do
    if [[ ! -f "${required_file}" ]]; then
        echo "[ERROR] Required file not found: ${required_file}" >&2
        echo "[INFO] Set DATA_ROOT, CHECKPOINT, TOKEN_CKPT, or MODEL_ARCH_PATH." >&2
        exit 1
    fi
done

COMMON_ARGS=(
    --model_type matchretro
    --data_path "${DATA_ROOT}/canonicalized_raw_test.csv"
    --checkpoint "${CHECKPOINT}"
    --model_arch_path "${MODEL_ARCH_PATH}"
    --token_ckpt "${TOKEN_CKPT}"
    --num_class "${NUM_CLASS}"
    --device "${DEVICE}"
    --seed "${INFERENCE_SEED}"
    --num_workers "${NUM_WORKERS}"
    --max_len "${MAX_LEN:-500}"
    --beam_size "${BEAM_SIZE:-20}"
    --beam_token "${BEAM_TOKEN:-10}"
    --beam_match "${BEAM_MATCH:-3}"
)

echo "[INFO] Canonical beam inference (aug_time=1)"
python -m inference.beam_dataset \
    "${COMMON_ARGS[@]}" \
    --bs "${CANONICAL_BS:-256}" \
    --aug_time 1 \
    --output_dir "${OUTPUT_ROOT}/aug1_sm20_bt10_ma3"

echo "[INFO] 20-view test-time augmentation (aug_time=20)"
python -m inference.beam_dataset \
    "${COMMON_ARGS[@]}" \
    --bs "${TTA_BS:-8}" \
    --aug_time 20 \
    --score_alpha "${SCORE_ALPHA:-0.1}" \
    --output_dir "${OUTPUT_ROOT}/aug20_sm20_bt10_ma3_ensemble"

echo "[INFO] Completed canonical and 20-view inference under ${OUTPUT_ROOT}."
