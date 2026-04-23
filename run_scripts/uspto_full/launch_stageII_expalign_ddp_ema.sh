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
            echo "[INFO] Usage: bash -i run_scripts/uspto_full/launch_stageII_expalign_ddp_ema.sh [--scilence]" >&2
            exit 1
            ;;
    esac
done

NNODES="${PET_NNODES:-1}"
NODE_RANK="${PET_NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-11353}"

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

CMD=(
    torchrun
    --nnodes "${NNODES}"
    --node_rank "${NODE_RANK}"
    --nproc_per_node "${NPROC_PER_NODE}"
    --master_addr "${MASTER_ADDR}"
    --master_port "${MASTER_PORT}"
    train_stageII_expalign_ddp.py
    --data_path "../../../dataset/uspto-full-clean/"
    --model_arch_path "../expalign_iso/configs/gat_768_wocls_localpe_large.json"
    --seed 2026
    --bs 32
    --epoch 300
    --early_stop 15
    --lr 0.0001
    --smiles_aug_prob 1.0
    --cls_weight 1.0
    --match_weight 1.0
    --base_log "log_expalign_uspto_full/"
    --checkpoint "../expalign_iso/log_ae_uspto_full/gat/base/model.pth"
    --token_ckpt "../expalign_iso/log_ae_uspto_full/gat/base/token.pkl"
    --lrgamma 0.992
    --warmup 10
    --grad_accum_steps 4
    --kill_protect 20
    --num_workers 4
    --port "${MASTER_PORT}"
    --log_name "base_lr1e-4_ema"
    --use_ema
    --ema_config "ema_config/uspto_full.json"
)

if [[ -n "${SCILENCE_FLAG}" ]]; then
    CMD+=("${SCILENCE_FLAG}")
fi

"${CMD[@]}"
