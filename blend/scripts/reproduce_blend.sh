#!/usr/bin/env bash
# Reproduce Final Submissions #88 and #89 from bundled L1 artifacts.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/outputs/final}"
EXTRA_ARGS=("$@")

if [ ${#EXTRA_ARGS[@]} -eq 0 ]; then
  EXTRA_ARGS=(--skip-future-hist-fix)
fi

python -u "${REPO_ROOT}/blend/src/l2_stacker/build_final_pair.py" \
  --artifacts-dir "${REPO_ROOT}/blend/artifacts" \
  --config "${REPO_ROOT}/blend/configs/final_pair_config.json" \
  --sink-set "${REPO_ROOT}/blend/configs/sink_set_x87.json" \
  --out-dir "${OUT_DIR}" \
  "${EXTRA_ARGS[@]}"

python -u "${REPO_ROOT}/blend/src/l2_stacker/verify_submissions.py" \
  --pred88 "${OUT_DIR}/88_final_hybrid_pfbin_fhfix.parquet" \
  --pred89 "${OUT_DIR}/89_final_privhedge_pmdcg_fhfix.parquet"
