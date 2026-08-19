#!/usr/bin/env bash
set -euo pipefail

# Portable single-node USPTO-50K MatchRetro example. Activate the documented
# Conda environment before running this script. Set NUM_CLASS=0 for the
# class-unknown variant or NUM_CLASS=11 for the class-known variant.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${ROOT_DIR}"

NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SEED="${SEED:-2026}"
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
PROCESSED_ROOT="${PROCESSED_ROOT:-processed_data/uspto-50k}"
TRAIN_DATA_PATH="${TRAIN_DATA_PATH:-${DATA_ROOT}/canonicalized_raw_train.csv}"
VALID_DATA_PATH="${VALID_DATA_PATH:-${PROCESSED_ROOT}/cano_val_20x.json}"
TOKEN_PATH="${TOKEN_PATH:-${PROCESSED_ROOT}/50k_tokens.json}"

MODEL_ARCH_PATH="${MODEL_ARCH_PATH:-configs/model_arch/uspto_50k.json}"
EMA_CONFIG="${EMA_CONFIG:-configs/ema/uspto_50k.json}"

STAGE1_BASE_LOG="${STAGE1_BASE_LOG:-log/${VARIANT_NAME}/stage1}"
STAGE1_LOG_NAME="${STAGE1_LOG_NAME:-seed_${SEED}}"
STAGE2_BASE_LOG="${STAGE2_BASE_LOG:-log/${VARIANT_NAME}/stage2}"
STAGE2_LOG_NAME="${STAGE2_LOG_NAME:-seed_${SEED}}"

if [[ ! "${NPROC_PER_NODE}" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] NPROC_PER_NODE must be a positive integer" >&2
    exit 2
fi

for required_file in \
    "${MODEL_ARCH_PATH}" \
    "${EMA_CONFIG}" \
    "${TRAIN_DATA_PATH}" \
    "${VALID_DATA_PATH}" \
    "${TOKEN_PATH}" \
    "${DATA_ROOT}/canonicalized_raw_train.csv" \
    "${DATA_ROOT}/canonicalized_raw_val.csv" \
    "${DATA_ROOT}/canonicalized_raw_test.csv"; do
    if [[ ! -f "${required_file}" ]]; then
        echo "[ERROR] Required file not found: ${required_file}" >&2
        echo "[INFO] Set DATA_ROOT, PROCESSED_ROOT, or the individual *_PATH variables." >&2
        exit 1
    fi
done

SILENCE_FLAG=()
if [[ "${SILENCE:-0}" == "1" ]]; then
    SILENCE_FLAG=(--silence)
fi

STAGE1_CHECKPOINT="${STAGE1_BASE_LOG}/gat/${STAGE1_LOG_NAME}/model.pth"
STAGE1_TOKEN_CKPT="${STAGE1_BASE_LOG}/gat/${STAGE1_LOG_NAME}/token.pkl"

echo "[INFO] Stage I: graph-to-SMILES reconstruction (seed=${SEED})"
torchrun \
    --standalone \
    --nproc-per-node "${NPROC_PER_NODE}" \
    --module training.matchretro.stage1_ddp \
    --train_data_path "${TRAIN_DATA_PATH}" \
    --valid_data_path "${VALID_DATA_PATH}" \
    --model_arch_path "${MODEL_ARCH_PATH}" \
    --seed "${SEED}" \
    --bs "${STAGE1_BS:-128}" \
    --epoch "${STAGE1_EPOCHS:-200}" \
    --early_stop "${STAGE1_EARLY_STOP:-10}" \
    --lr "${STAGE1_LR:-0.0002}" \
    --weight_match "${STAGE1_WEIGHT_MATCH:-1.0}" \
    --num_class "${NUM_CLASS}" \
    --base_log "${STAGE1_BASE_LOG}" \
    --token_path "${TOKEN_PATH}" \
    --lrgamma "${STAGE1_LRGAMMA:-0.992}" \
    --warmup "${STAGE1_WARMUP:-10}" \
    --grad_accum_steps "${STAGE1_GRAD_ACCUM_STEPS:-1}" \
    --num_workers "${NUM_WORKERS}" \
    --log_name "${STAGE1_LOG_NAME}" \
    "${SILENCE_FLAG[@]}"

for stage1_file in "${STAGE1_CHECKPOINT}" "${STAGE1_TOKEN_CKPT}"; do
    if [[ ! -f "${stage1_file}" ]]; then
        echo "[ERROR] Stage I completed without required output: ${stage1_file}" >&2
        exit 1
    fi
done

echo "[INFO] Stage II: retrosynthesis training (seed=${SEED})"
torchrun \
    --standalone \
    --nproc-per-node "${NPROC_PER_NODE}" \
    --module training.matchretro.stage2_ddp \
    --data_path "${DATA_ROOT}" \
    --model_arch_path "${MODEL_ARCH_PATH}" \
    --num_class "${NUM_CLASS}" \
    --seed "${SEED}" \
    --bs "${STAGE2_BS:-128}" \
    --epoch "${STAGE2_EPOCHS:-300}" \
    --early_stop "${STAGE2_EARLY_STOP:-20}" \
    --lr "${STAGE2_LR:-0.0002}" \
    --smiles_aug_prob "${STAGE2_SMILES_AUG_PROB:-1.0}" \
    --cls_weight "${STAGE2_CLS_WEIGHT:-1.0}" \
    --match_weight "${STAGE2_MATCH_WEIGHT:-1.0}" \
    --base_log "${STAGE2_BASE_LOG}" \
    --checkpoint "${STAGE1_CHECKPOINT}" \
    --token_ckpt "${STAGE1_TOKEN_CKPT}" \
    --lrgamma "${STAGE2_LRGAMMA:-0.992}" \
    --warmup "${STAGE2_WARMUP:-10}" \
    --grad_accum_steps "${STAGE2_GRAD_ACCUM_STEPS:-1}" \
    --kill_protect "${STAGE2_KILL_PROTECT:-10}" \
    --num_workers "${NUM_WORKERS}" \
    --log_name "${STAGE2_LOG_NAME}" \
    --use_ema \
    --ema_config "${EMA_CONFIG}" \
    "${SILENCE_FLAG[@]}"

STAGE2_CHECKPOINT="${STAGE2_BASE_LOG}/gat/${STAGE2_LOG_NAME}/model.pth"
STAGE2_TOKEN_CKPT="${STAGE2_BASE_LOG}/gat/${STAGE2_LOG_NAME}/token.pkl"
for stage2_file in "${STAGE2_CHECKPOINT}" "${STAGE2_TOKEN_CKPT}"; do
    if [[ ! -f "${stage2_file}" ]]; then
        echo "[ERROR] Stage II completed without required output: ${stage2_file}" >&2
        exit 1
    fi
done

echo "[INFO] Completed Stage I and Stage II with the shared seed ${SEED}."
echo "[INFO] Stage II checkpoint: ${STAGE2_CHECKPOINT}"
