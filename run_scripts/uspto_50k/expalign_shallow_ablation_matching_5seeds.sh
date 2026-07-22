#!/usr/bin/env bash

if ! command -v conda >/dev/null 2>&1; then
    source ~/.bashrc
fi
conda activate rdkit_c++
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

# The project uses a self-built RDKit fork. Keep it ahead of the conda copy
# for both Python imports and the compiled libraries loaded by RDKit.
DEFAULT_RDBASE="/inspire/hdd/global_user/cengkaipeng-240108120060/public_project_origin/cengkaipeng-240108120060/works/pkgs/rdkit-modified_py39"
export RDBASE="${RDBASE:-${DEFAULT_RDBASE}}"
export PYTHONPATH="${RDBASE}${PYTHONPATH:+:${PYTHONPATH}}"
export LD_LIBRARY_PATH="${RDBASE}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

RDBASE_REAL="$(python -c 'import os; print(os.path.realpath(os.environ["RDBASE"]))')"
RDKIT_IMPORT_PATH="$(python -c 'import os, rdkit; print(os.path.realpath(rdkit.__file__))')"
case "${RDKIT_IMPORT_PATH}" in
    "${RDBASE_REAL}"/*)
        echo "[INFO] Using modified RDKit: ${RDKIT_IMPORT_PATH}"
        ;;
    *)
        echo "[ERROR] rdkit was imported from ${RDKIT_IMPORT_PATH}, not ${RDBASE_REAL}" >&2
        exit 1
        ;;
esac

SCILENCE_FLAG=""
for arg in "$@"; do
    case "${arg}" in
        --scilence)
            SCILENCE_FLAG="--scilence"
            ;;
        *)
            echo "[ERROR] Unsupported argument: ${arg}" >&2
            echo "[INFO] Usage: bash -i run_scripts/uspto_50k/expalign_shallow_ablation_matching_5seeds.sh [--scilence]" >&2
            exit 1
            ;;
    esac
done

NNODES="${PET_NNODES:-1}"
NODE_RANK="${PET_NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-12345}"

if [[ -n "${PET_NPROC_PER_NODE:-}" ]]; then
    NPROC_PER_NODE="${PET_NPROC_PER_NODE}"
elif [[ -n "${NPROC_PER_NODE:-}" ]]; then
    NPROC_PER_NODE="${NPROC_PER_NODE}"
elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a CUDA_DEVICES <<< "${CUDA_VISIBLE_DEVICES}"
    NPROC_PER_NODE="${#CUDA_DEVICES[@]}"
else
    NPROC_PER_NODE=8
fi

echo "[INFO] Launch config: nnodes=${NNODES} node_rank=${NODE_RANK} nproc_per_node=${NPROC_PER_NODE} master=${MASTER_ADDR}:${MASTER_PORT}"

MODEL_ARCH="${MODEL_ARCH:-../expalign/configs/gat_512_wocls_localpe.json}"
TRAIN_DATA_PATH="${TRAIN_DATA_PATH:-../../../public_project_origin/cengkaipeng-240108120060/works/retro/data/uspto_50k/canonicalized_raw_train.csv}"
VALID_DATA_PATH="${VALID_DATA_PATH:-../expalign/processed_data/uspto-50k/cano_val_20x.json}"
DATA_PATH="${DATA_PATH:-../../../public_project_origin/cengkaipeng-240108120060/works/retro/data/uspto_50k/}"
TOKEN_PATH="${TOKEN_PATH:-../expalign/processed_data/uspto-50k/50k_tokens.json}"
EMA_CONFIG="${EMA_CONFIG:-ema_config/uspto_50k.json}"
BASE_LOG="${BASE_LOG:-log_ablation/matching}"
STAGE1_LOG_NAME="${STAGE1_LOG_NAME:-tvx_512_wocls_stage1}"
SEEDS=(2026 2027 2028 2029 2030)

for required_file in \
    "${MODEL_ARCH}" \
    "${TRAIN_DATA_PATH}" \
    "${VALID_DATA_PATH}" \
    "${TOKEN_PATH}" \
    "${EMA_CONFIG}"; do
    if [[ ! -f "${required_file}" ]]; then
        echo "[ERROR] Required file not found: ${required_file}" >&2
        exit 1
    fi
done

if [[ ! -d "${DATA_PATH}" ]]; then
    echo "[ERROR] Dataset directory not found: ${DATA_PATH}" >&2
    exit 1
fi

STAGE1_CHECKPOINT="${BASE_LOG}/gat/${STAGE1_LOG_NAME}/model.pth"
STAGE1_TOKEN="${BASE_LOG}/gat/${STAGE1_LOG_NAME}/token.pkl"

CMD_STAGE1=(
    torchrun
    --nnodes "${NNODES}"
    --node_rank "${NODE_RANK}"
    --nproc_per_node "${NPROC_PER_NODE}"
    --master_addr "${MASTER_ADDR}"
    --master_port "${MASTER_PORT}"
    train_ae_expalign_ddp.py
    --train_data_path "${TRAIN_DATA_PATH}"
    --valid_data_path "${VALID_DATA_PATH}"
    --model_arch_path "${MODEL_ARCH}"
    --seed 2026
    --bs 128
    --epoch 200
    --early_stop 10
    --lr 0.0002
    --weight_match 1.0
    --base_log "${BASE_LOG}"
    --token_path "${TOKEN_PATH}"
    --checkpoint ""
    --token_ckpt ""
    --lrgamma 0.992
    --warmup 10
    --num_workers 4
    --port "${MASTER_PORT}"
    --log_name "${STAGE1_LOG_NAME}"
    --match_as_aux_loss
)

if [[ -n "${SCILENCE_FLAG}" ]]; then
    CMD_STAGE1+=("${SCILENCE_FLAG}")
fi

echo "[INFO] Stage I: ExpAlign matching-as-auxiliary pretraining"
"${CMD_STAGE1[@]}"

for required_output in "${STAGE1_CHECKPOINT}" "${STAGE1_TOKEN}"; do
    if [[ ! -f "${required_output}" ]]; then
        echo "[ERROR] Stage-I output not found: ${required_output}" >&2
        exit 1
    fi
done

for seed in "${SEEDS[@]}"; do
    LOG_NAME="tvx_512_wocls_match_aux_seed_${seed}"
    echo "[INFO] Stage II: seed=${seed} output=${BASE_LOG}/gat/${LOG_NAME}"

    CMD_STAGE2=(
        torchrun
        --nnodes "${NNODES}"
        --node_rank "${NODE_RANK}"
        --nproc_per_node "${NPROC_PER_NODE}"
        --master_addr "${MASTER_ADDR}"
        --master_port "${MASTER_PORT}"
        train_stageII_expalign_ddp.py
        --data_path "${DATA_PATH}"
        --model_arch_path "${MODEL_ARCH}"
        --seed "${seed}"
        --bs 128
        --epoch 300
        --early_stop 20
        --lr 0.0002
        --smiles_aug_prob 1.0
        --cls_weight 1.0
        --match_weight 1.0
        --base_log "${BASE_LOG}"
        --checkpoint "${STAGE1_CHECKPOINT}"
        --token_ckpt "${STAGE1_TOKEN}"
        --lrgamma 0.992
        --warmup 10
        --num_workers 4
        --port "${MASTER_PORT}"
        --log_name "${LOG_NAME}"
        --use_ema
        --ema_config "${EMA_CONFIG}"
        --match_as_aux_loss
    )

    if [[ -n "${SCILENCE_FLAG}" ]]; then
        CMD_STAGE2+=("${SCILENCE_FLAG}")
    fi

    "${CMD_STAGE2[@]}"
done

echo "[INFO] Completed matching-as-auxiliary Stage-II runs for seeds: ${SEEDS[*]}"
