#!/usr/bin/env bash

if ! command -v conda >/dev/null 2>&1; then
    source ~/.bashrc
fi
conda activate rdkit_c++
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

export RDBASE=../../../public_project_origin/cengkaipeng-240108120060/works/pkgs/rdkit-modified_py39
export PYTHONPATH="${RDBASE}${PYTHONPATH:+:${PYTHONPATH}}"
export LD_LIBRARY_PATH="${RDBASE}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

MODEL_ARCH="../expalign_iso/configs/gat_896_wocls_localpe_large.json"
LOG_NAME="h14_d896_e8d10_do005_bs32"
STAGE2_LOG_NAME="${LOG_NAME}_ema"

SCILENCE_FLAG=""
for arg in "$@"; do
    case "${arg}" in
        --scilence)
            SCILENCE_FLAG="--scilence"
            ;;
        *)
            echo "[ERROR] Unsupported argument: ${arg}" >&2
            echo "[INFO] Usage: bash -i run_scripts/uspto_full/expalign_uspto_full_h14_ema_bs32.sh [--scilence]" >&2
            exit 1
            ;;
    esac
done

NNODES="${PET_NNODES:-1}"
NODE_RANK="${PET_NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-23456}"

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

CMD_STAGE1=(
    torchrun
    --nnodes "${NNODES}"
    --node_rank "${NODE_RANK}"
    --nproc_per_node "${NPROC_PER_NODE}"
    --master_addr "${MASTER_ADDR}"
    --master_port "${MASTER_PORT}"
    train_ae_expalign_ddp.py
    --train_data_path "../../../dataset/uspto-full/canonicalized_raw_train.csv"
    --valid_data_path "../../../dataset/uspto-full/val_5x.json"
    --model_arch_path "${MODEL_ARCH}"
    --seed 2026
    --bs 32
    --epoch 200
    --early_stop 10
    --lr 5e-05
    --weight_match 1.0
    --base_log "log_ae_uspto_full"
    --token_path "../../../dataset/uspto-full/uspto-full-tokens-iso.json"
    --checkpoint ""
    --token_ckpt ""
    --lrgamma 0.992
    --warmup 10
    --grad_accum_steps 1
    --kill_protect 10
    --num_workers 8
    --port "${MASTER_PORT}"
    --log_name "${LOG_NAME}"
)

CMD_STAGE2=(
    torchrun
    --nnodes "${NNODES}"
    --node_rank "${NODE_RANK}"
    --nproc_per_node "${NPROC_PER_NODE}"
    --master_addr "${MASTER_ADDR}"
    --master_port "${MASTER_PORT}"
    train_stageII_expalign_ddp.py
    --data_path "../../../dataset/uspto-full-clean/"
    --model_arch_path "${MODEL_ARCH}"
    --seed 2026
    --bs 32
    --epoch 300
    --early_stop 15
    --lr 5e-05
    --smiles_aug_prob 1.0
    --cls_weight 1.0
    --match_weight 1.0
    --base_log "log_expalign_uspto_full/"
    --checkpoint "log_ae_uspto_full/gat/${LOG_NAME}/model.pth"
    --token_ckpt "log_ae_uspto_full/gat/${LOG_NAME}/token.pkl"
    --lrgamma 0.994
    --warmup 10
    --grad_accum_steps 1
    --kill_protect 20
    --num_workers 4
    --port "${MASTER_PORT}"
    --log_name "${STAGE2_LOG_NAME}"
    --use_ema
    --ema_config "ema_config/uspto_full.json"
)

if [[ -n "${SCILENCE_FLAG}" ]]; then
    CMD_STAGE1+=("${SCILENCE_FLAG}")
    CMD_STAGE2+=("${SCILENCE_FLAG}")
fi

echo "[INFO] Stage 1: ExpAlign pretraining"
"${CMD_STAGE1[@]}"

echo "[INFO] Stage 2: ExpAlign training (EMA)"
"${CMD_STAGE2[@]}"
