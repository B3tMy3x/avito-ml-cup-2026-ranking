#!/usr/bin/env bash
# Full from-scratch reproduction pipeline for flagship single model:
#   v3_sota384_pt256_pair_kd_s0_ft
#
# Expected runtime on 4-chip TPU v5e (or multi-GPU JAX host) + 32+ GB host RAM:
#   1. Data flattening & base feature caches: ~45 min CPU
#   2. Contrastive Next-Item Pretraining (pretrain_next_item.py): ~25 min TPU
#   3. Base V3 teacher models + V3 KD teacher dump: ~3-4 hours TPU
#   4. Target model training (train_v3.py): ~90 min TPU
#   5. 5-fold agedM Val-FT (finetune_val_v3.py): ~10 min TPU
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/outputs}"
AGED_CACHE="${DATA_ROOT}/hv/feature_cache_M"

export PYTHONPATH="${REPO_ROOT}/best_model/src:${PYTHONPATH:-}"
export AVITO_PATHS="${AVITO_PATHS:-${REPO_ROOT}/best_model/configs/paths.toml}"
export DATA_ROOT

mkdir -p "${OUT_DIR}"

echo "=== Step 1: Flatten competition parquets ==="
python -u "${REPO_ROOT}/best_model/src/scripts/01_flatten.py" --splits train val test --threads 12

echo "=== Step 2: Build base, semantic, rich, pair, and agedM features ==="
python -u "${REPO_ROOT}/best_model/src/scripts/02_build_features.py" \
  counts covisitation context exposure exploration --threads 12
python -u "${REPO_ROOT}/best_model/src/scripts/04_build_sem_features.py"
python -u "${REPO_ROOT}/best_model/src/scripts/05_build_rich_features.py" \
  --data-root "${DATA_ROOT}" --aged-cache "${AGED_CACHE}"
python -u "${REPO_ROOT}/best_model/src/scripts/06_build_pair_features.py" \
  --data-root "${DATA_ROOT}" --aged-cache "${AGED_CACHE}" --splits train val val_agedM test

echo "=== Step 3: Self-Supervised Contrastive Next-Item Pretraining (450M+ events) ==="
python -u -m jax_hv.pretrain_next_item \
  --name pretrain_ni_384_4L \
  --data-root "${DATA_ROOT}" \
  --out-dir "${OUT_DIR}" \
  --d-model 384 --n-layers 4 --seq-len 128 --batch-size 256 --steps 20000

echo "=== Step 4: Train base V3 models & dump V3 KD teacher ==="
python -u -m jax_hv.train_v3 \
  --name v3_sota384_pt256_pair_reg_s1 \
  --model-toml "${REPO_ROOT}/blend/configs/recipes/model_v3_sota384_pt_pair.toml" \
  --pretrain-ckpt "${OUT_DIR}/pretrain_ni_384_4L_ckpt.pkl" \
  --data-root "${DATA_ROOT}" --aged-cache "${AGED_CACHE}" --out-dir "${OUT_DIR}" \
  --seed 1 --epochs 10 --scroll-alpha 0.35 --ndcg-w 0.10

python -u -m jax_hv.train_v3 \
  --name v3_sota384_bigru_pair_reg_s0 \
  --model-toml "${REPO_ROOT}/blend/configs/recipes/model_v3_sota384_bigru_pair.toml" \
  --data-root "${DATA_ROOT}" --aged-cache "${AGED_CACHE}" --out-dir "${OUT_DIR}" \
  --seed 0 --epochs 10 --scroll-alpha 0.35 --ndcg-w 0.10

python -u -m jax_hv.train_v3 \
  --name v3_sota384_pt256_pf_reg_s0 \
  --model-toml "${REPO_ROOT}/blend/configs/recipes/model_v3_sota384_pt_pf.toml" \
  --pretrain-ckpt "${OUT_DIR}/pretrain_ni_384_4L_ckpt.pkl" \
  --data-root "${DATA_ROOT}" --aged-cache "${AGED_CACHE}" --out-dir "${OUT_DIR}" \
  --seed 0 --epochs 10 --scroll-alpha 0.35 --ndcg-w 0.10

python -u -m jax_hv.dump_v3_teacher \
  --data-root "${DATA_ROOT}" --aged-cache "${AGED_CACHE}" \
  --out-prefix "${OUT_DIR}/v3_kd2_teacher" --calib-raw \
  --spec "${REPO_ROOT}/best_model/configs/model_v3_sota384_pt_pair.toml:${OUT_DIR}/v3_sota384_pt256_pair_reg_s1_ckpt.pkl:0.40" \
  --spec "${REPO_ROOT}/blend/configs/recipes/model_v3_sota384_bigru_pair.toml:${OUT_DIR}/v3_sota384_bigru_pair_reg_s0_ckpt.pkl:0.30" \
  --spec "${REPO_ROOT}/blend/configs/recipes/model_v3_sota384_pt_pf.toml:${OUT_DIR}/v3_sota384_pt256_pf_reg_s0_ckpt.pkl:0.30"

echo "=== Step 5: Train flagship V3 model (v3_sota384_pt256_pair_kd_s0) ==="
python -u -m jax_hv.train_v3 \
  --name v3_sota384_pt256_pair_kd_s0 \
  --model-toml "${REPO_ROOT}/best_model/configs/model_v3_sota384_pt_pair.toml" \
  --pretrain-ckpt "${OUT_DIR}/pretrain_ni_384_4L_ckpt.pkl" \
  --teacher "${OUT_DIR}/v3_kd2_teacher_train.npy" \
  --teacher-weight 0.50 --teacher-temp 1.0 \
  --data-root "${DATA_ROOT}" --aged-cache "${AGED_CACHE}" --out-dir "${OUT_DIR}" \
  --seed 0 --epochs 10 --scroll-alpha 0.35 --ndcg-w 0.10

echo "=== Step 6: 5-fold user-OOF agedM Val Fine-Tuning (v3_sota384_pt256_pair_kd_s0_ft) ==="
python -u -m jax_hv.finetune_val_v3 \
  --ckpt "${OUT_DIR}/v3_sota384_pt256_pair_kd_s0_ckpt.pkl" \
  --model-toml "${REPO_ROOT}/best_model/configs/model_v3_sota384_pt_pair.toml" \
  --name v3_sota384_pt256_pair_kd_s0_ft \
  --data-root "${DATA_ROOT}" --aged-cache "${AGED_CACHE}" --out-dir "${OUT_DIR}" \
  --epochs 3 --seeds 3 --lr 2.5e-5 --head-mult 8.0
