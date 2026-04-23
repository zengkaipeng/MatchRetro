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

SCILENCE_FLAG=""
for arg in "$@"; do
    case "${arg}" in
        --scilence)
            SCILENCE_FLAG="--scilence"
            ;;
        *)
            echo "[ERROR] Unsupported argument: ${arg}" >&2
            echo "[INFO] Usage: bash -i run_scripts/uspto_50k/expalign_shallow_cls_reuse_stage1.sh [--scilence]" >&2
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

MODEL_ARCH_STAGE1="../expalign/configs/gat_512_wocls_localpe.json"
MODEL_ARCH_STAGE2="../expalign/configs/gat_512_cls_localpe.json"
LOG_NAME_STAGE1="512_stage1_cls11"
LOG_NAME_STAGE2="512_cls_from_stage1_cls11"

CMD_STAGE1=(
    torchrun
    --nnodes "${NNODES}"
    --node_rank "${NODE_RANK}"
    --nproc_per_node "${NPROC_PER_NODE}"
    --master_addr "${MASTER_ADDR}"
    --master_port "${MASTER_PORT}"
    train_ae_expalign_ddp.py
    --train_data_path "../../../public_project_origin/cengkaipeng-240108120060/works/retro/data/uspto_50k/canonicalized_raw_train.csv"
    --valid_data_path "../expalign/processed_data/uspto-50k/cano_val_20x.json"
    --model_arch_path "${MODEL_ARCH_STAGE1}"
    --seed 2026
    --bs 128
    --epoch 200
    --early_stop 10
    --lr 0.0002
    --weight_match 1.0
    --base_log "log_ae_expalign"
    --token_path "../expalign/processed_data/uspto-50k/50k_tokens.json"
    --checkpoint ""
    --token_ckpt ""
    --num_class 11
    --lrgamma 0.992
    --warmup 10
    --num_workers 4
    --port "${MASTER_PORT}"
    --log_name "${LOG_NAME_STAGE1}"
)

CMD_STAGE2=(
    torchrun
    --nnodes "${NNODES}"
    --node_rank "${NODE_RANK}"
    --nproc_per_node "${NPROC_PER_NODE}"
    --master_addr "${MASTER_ADDR}"
    --master_port "${MASTER_PORT}"
    train_stageII_expalign_ddp.py
    --data_path "../../../public_project_origin/cengkaipeng-240108120060/works/retro/data/uspto_50k/"
    --model_arch_path "${MODEL_ARCH_STAGE2}"
    --seed 2026
    --bs 128
    --epoch 300
    --early_stop 20
    --lr 0.0002
    --smiles_aug_prob 1.0
    --cls_weight 1.0
    --match_weight 1.0
    --base_log "log_expalign/"
    --checkpoint "log_ae_expalign/gat/${LOG_NAME_STAGE1}/model.pth"
    --token_ckpt "log_ae_expalign/gat/${LOG_NAME_STAGE1}/token.pkl"
    --lrgamma 0.992
    --warmup 10
    --num_workers 4
    --port "${MASTER_PORT}"
    --log_name "${LOG_NAME_STAGE2}"
    --use_ema
    --ema_config "ema_config/uspto_50k.json"
)

if [[ -n "${SCILENCE_FLAG}" ]]; then
    CMD_STAGE1+=("${SCILENCE_FLAG}")
    CMD_STAGE2+=("${SCILENCE_FLAG}")
fi

echo "[INFO] Stage 1: ExpAlign pretraining with cls-aware tokenizer"
"${CMD_STAGE1[@]}"

echo "[INFO] Stage 2: ExpAlign training with cls-aware Stage I checkpoint"
"${CMD_STAGE2[@]}"
