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

MODEL_ARCH="../expalign/configs/gat_512_deeper_wocls_localpe.json"
LOG_NAME="512_deeper_reproduce"

echo "[INFO] Stage 1: UAlign pretraining"
python train_ae_ualign.py \
    --train_data_path "../../../public_project_origin/cengkaipeng-240108120060/works/retro/data/uspto_50k/canonicalized_raw_train.csv" \
    --valid_data_path "../expalign/processed_data/uspto-50k/cano_val_20x.json" \
    --seed 2026 \
    --bs 512 \
    --epoch 200 \
    --early_stop 10 \
    --device 0 \
    --lr 0.0002 \
    --base_log "log_ae_ualign" \
    --model_arch_path "${MODEL_ARCH}" \
    --token_path "../expalign/processed_data/uspto-50k/50k_tokens.json" \
    --checkpoint "" \
    --token_ckpt "" \
    --lrgamma 0.985 \
    --warmup 10 \
    --num_worker 6 \
    --log_name "${LOG_NAME}"

echo "[INFO] Stage 2: UAlign training"
python train_stageII_ualign.py \
    --data_path "../../../public_project_origin/cengkaipeng-240108120060/works/retro/data/uspto_50k/" \
    --model_arch_path "${MODEL_ARCH}" \
    --seed 2026 \
    --bs 512 \
    --epoch 300 \
    --early_stop 20 \
    --device 0 \
    --lr 0.0002 \
    --smiles_aug_prob 1.0 \
    --base_log "log_ualign/" \
    --token_path "" \
    --checkpoint "log_ae_ualign/gat/512_deeper_reproduce/mod.pth" \
    --token_ckpt "log_ae_ualign/gat/512_deeper_reproduce/token.pkl" \
    --lrgamma 0.99 \
    --warmup 10 \
    --num_worker 6 \
    --log_name "${LOG_NAME}"
