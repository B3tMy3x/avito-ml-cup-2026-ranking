#!/usr/bin/env bash
# Full L1 training orchestrator for all V3, V3.5, GBDT, and lk4_v3/lk4_v4 models in Sub #88 & #89.
# Requires prepared feature caches under DATA_ROOT (see best_model/scripts/reproduce_from_scratch.sh).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data}"
AGED_CACHE="${DATA_ROOT}/hv/feature_cache_M"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/outputs/l1}"
RECIPES="${REPO_ROOT}/blend/configs/recipes"

export PYTHONPATH="${REPO_ROOT}/best_model/src:${REPO_ROOT}/blend/src/l1_models:${PYTHONPATH:-}"
mkdir -p "${OUT_DIR}"

echo "=== 1. Pretraining & Pair-TVT Feature Cache ==="
python -u -m jax_hv.pretrain_next_item \
  --name pretrain_ni_384_4L --data-root "${DATA_ROOT}" --out-dir "${OUT_DIR}"

python -u "${REPO_ROOT}/blend/src/l1_models/build_pair_tvt.py" \
  --data-root "${DATA_ROOT}" --aged-cache "${AGED_CACHE}"

PT_CKPT="${OUT_DIR}/pretrain_ni_384_4L_ckpt.pkl"

echo "=== 2. Base V3 Models (Round 1) ==="
python -u -m jax_hv.train_v3 --name v3_sota384_pt_causaltf_s0 \
  --model-toml "${RECIPES}/model_v3_sota384.toml" --pretrain-ckpt "${PT_CKPT}" \
  --data-root "${DATA_ROOT}" --aged-cache "${AGED_CACHE}" --out-dir "${OUT_DIR}" --seed 0 --epochs 10 --scroll-alpha 0.35 --ndcg-w 0.10

python -u -m jax_hv.train_v3 --name v3_sota384_pt_pair_s0 \
  --model-toml "${RECIPES}/model_v3_sota384_pt_pair.toml" --pretrain-ckpt "${PT_CKPT}" \
  --data-root "${DATA_ROOT}" --aged-cache "${AGED_CACHE}" --out-dir "${OUT_DIR}" --seed 0 --epochs 10 --scroll-alpha 0.35 --ndcg-w 0.10

python -u -m jax_hv.train_v3 --name v3_sota384_pt256_pair_reg_s1 \
  --model-toml "${RECIPES}/model_v3_sota384_pt_pair.toml" --pretrain-ckpt "${PT_CKPT}" \
  --data-root "${DATA_ROOT}" --aged-cache "${AGED_CACHE}" --out-dir "${OUT_DIR}" --seed 1 --epochs 10 --scroll-alpha 0.35 --ndcg-w 0.10

python -u -m jax_hv.train_v3 --name v3_sota384_bigru_s0 \
  --model-toml "${RECIPES}/model_v3_sota384_bigru.toml" \
  --data-root "${DATA_ROOT}" --aged-cache "${AGED_CACHE}" --out-dir "${OUT_DIR}" --seed 0 --epochs 10 --scroll-alpha 0.35 --ndcg-w 0.10

python -u -m jax_hv.train_v3 --name v3_sota384_bigru_pair_reg_s0 \
  --model-toml "${RECIPES}/model_v3_sota384_bigru_pair.toml" \
  --data-root "${DATA_ROOT}" --aged-cache "${AGED_CACHE}" --out-dir "${OUT_DIR}" --seed 0 --epochs 10 --scroll-alpha 0.35 --ndcg-w 0.10

python -u -m jax_hv.train_v3 --name v3_sota384_pt256_pf_reg_s0 \
  --model-toml "${RECIPES}/model_v3_sota384_pt_pf.toml" --pretrain-ckpt "${PT_CKPT}" \
  --data-root "${DATA_ROOT}" --aged-cache "${AGED_CACHE}" --out-dir "${OUT_DIR}" --seed 0 --epochs 10 --scroll-alpha 0.35 --ndcg-w 0.10

python -u -m jax_hv.train_v3 --name v3_sota256_pt256_pair_s0 \
  --model-toml "${RECIPES}/model_v3_sota256_pt_pair.toml" --pretrain-ckpt "${PT_CKPT}" \
  --data-root "${DATA_ROOT}" --aged-cache "${AGED_CACHE}" --out-dir "${OUT_DIR}" --seed 0 --epochs 10 --scroll-alpha 0.35 --ndcg-w 0.10

echo "=== 3. V3 Teacher Dump + KD Students + 5-Fold FT ==="
python -u -m jax_hv.dump_v3_teacher \
  --data-root "${DATA_ROOT}" --aged-cache "${AGED_CACHE}" --out-prefix "${OUT_DIR}/v3_kd2_teacher" --calib-raw \
  --spec "${RECIPES}/model_v3_sota384_pt_pair.toml:${OUT_DIR}/v3_sota384_pt256_pair_reg_s1_ckpt.pkl:0.40" \
  --spec "${RECIPES}/model_v3_sota384_bigru_pair.toml:${OUT_DIR}/v3_sota384_bigru_pair_reg_s0_ckpt.pkl:0.30" \
  --spec "${RECIPES}/model_v3_sota384_pt_pf.toml:${OUT_DIR}/v3_sota384_pt256_pf_reg_s0_ckpt.pkl:0.30"

for PAIR in \
  "v3_sota384_pt256_pair_kd_s0:${RECIPES}/model_v3_sota384_pt_pair.toml:${PT_CKPT}" \
  "v3_sota384_bigru_pair_kd_s0:${RECIPES}/model_v3_sota384_bigru_pair.toml:" \
  "v3_sota384_pt256_pf_kd_s0:${RECIPES}/model_v3_sota384_pt_pf.toml:${PT_CKPT}"
do
  IFS=":" read -r NM TOML PT <<< "${PAIR}"
  PT_ARG=()
  [ -n "${PT}" ] && PT_ARG=(--pretrain-ckpt "${PT}")
  python -u -m jax_hv.train_v3 --name "${NM}" --model-toml "${TOML}" "${PT_ARG[@]}" \
    --teacher "${OUT_DIR}/v3_kd2_teacher_train.npy" --teacher-weight 0.50 \
    --data-root "${DATA_ROOT}" --aged-cache "${AGED_CACHE}" --out-dir "${OUT_DIR}" --seed 0 --epochs 10 --scroll-alpha 0.35 --ndcg-w 0.10
done

python -u -m jax_hv.finetune_val_v3 \
  --ckpt "${OUT_DIR}/v3_sota384_pt256_pair_kd_s0_ckpt.pkl" \
  --model-toml "${RECIPES}/model_v3_sota384_pt_pair.toml" \
  --name v3_sota384_pt256_pair_kd_s0_ft \
  --data-root "${DATA_ROOT}" --aged-cache "${AGED_CACHE}" --out-dir "${OUT_DIR}"

echo "=== 4. V3.5 Models (Pair-TVT + True Pop-Free) + 5-Fold FT ==="
for PAIR in \
  "v35_pt256_pair_tvt_kd2_s0:${RECIPES}/model_v35_pt_pair_tvt.toml:${PT_CKPT}" \
  "v35_bigru384_pair_tvt_kd2_s0:${RECIPES}/model_v35_bigru_pair_tvt.toml:" \
  "v35_true_pf384_kd2_s0:${RECIPES}/model_v35_true_pf_notvt.toml:${PT_CKPT}"
do
  IFS=":" read -r NM TOML PT <<< "${PAIR}"
  PT_ARG=()
  [ -n "${PT}" ] && PT_ARG=(--pretrain-ckpt "${PT}")
  python -u -m jax_hv.train_v3 --name "${NM}" --model-toml "${TOML}" "${PT_ARG[@]}" \
    --teacher "${OUT_DIR}/v3_kd2_teacher_train.npy" --teacher-weight 0.50 \
    --data-root "${DATA_ROOT}" --aged-cache "${AGED_CACHE}" --out-dir "${OUT_DIR}" --seed 0 --epochs 10 --scroll-alpha 0.35 --ndcg-w 0.10
done

for PAIR in \
  "v35_bigru384_pair_tvt_kd2_s0_ft:${OUT_DIR}/v35_bigru384_pair_tvt_kd2_s0_ckpt.pkl:${RECIPES}/model_v35_bigru_pair_tvt.toml" \
  "v35_true_pf384_kd2_s0_ft:${OUT_DIR}/v35_true_pf384_kd2_s0_ckpt.pkl:${RECIPES}/model_v35_true_pf_notvt.toml"
do
  IFS=":" read -r NM CKPT TOML <<< "${PAIR}"
  python -u -m jax_hv.finetune_val_v3 --ckpt "${CKPT}" --model-toml "${TOML}" --name "${NM}" \
    --data-root "${DATA_ROOT}" --aged-cache "${AGED_CACHE}" --out-dir "${OUT_DIR}"
done

echo "=== 5. GBDT Models & Leak Models (lk4_v3_kd2, lk4_v4_v35) ==="
python -u "${REPO_ROOT}/blend/src/l1_models/train_gbdt_v35.py" \
  --name gbdt_v35_expl --data-root "${DATA_ROOT}" --out-dir "${OUT_DIR}" --trees 1400

python -u "${REPO_ROOT}/blend/src/l1_models/lk4_v3.py" \
  --name lk4_v3_kd2 --data-root "${DATA_ROOT}" --out-dir "${OUT_DIR}" \
  --train-scores "${OUT_DIR}/v3_kd2_teacher_train.npy" \
  --val-scores "${OUT_DIR}/v3_kd2_teacher_val.npy" \
  --val-aged-scores "${OUT_DIR}/v3_kd2_teacher_val_agedM.npy" \
  --test-scores "${OUT_DIR}/v3_kd2_teacher_test.npy"
