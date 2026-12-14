# Competition Ensemble (`blend/`): Sub #88 & Sub #89

**English** | [Русский](README.ru.md)

This directory contains the convex L2 stacking pipeline, L1 training scripts for the V3/V3.5 neural, GBDT, and trajectory/witness models, full column lineage, and precomputed L1 matrices required to reproduce both final Private LB submissions.

---

## Final Submission Pair

| Submission | Composition | Public LB | 5-Fold Val OOF | E30 | L70 | M>=50 | L70 Leak R² |
|---|---|---:|---:|---:|---:|---:|---:|
| **`88_final_hybrid_pfbin_fhfix.parquet`** | 243-col float64 L-BFGS-B listwise softmax (`HybridAnchor`, `λ=0.03`) + `postprocess_fhfix` | **0.40286233** | 0.408999 | 0.417896 | 0.405183 | 0.327288 | 0.0643 |
| **`89_final_privhedge_pmdcg_fhfix.parquet`** | Sub #88 (`deb=-0.15 * max(lk4_v3 - 0.70, 0)`) blended via `pm_dcg(T=2.5, w=0.25)` with 12-col Pop-Free stack + `LKS=0.05` + `postprocess_fhfix` | **0.40285430** | 0.408863 | 0.417750 | 0.405052 | 0.327284 | 0.0384 |

### Design Rationale

- **Sub #88 (Max-Score)** maximizes strict 5-fold user-OOF NDCG by regularizing toward a balanced `HybridAnchor` prior (`0.50` historical base + `0.50` across our top modern models: `v35_bigru384_pair_tvt_kd2_s0_ft`, `v35_pt256_pair_tvt_kd2_s0`, `v3_sota384_pt256_pair_kd_s0_ft`, `ods16`). All V3/V3.5 neural columns enter on temporally aged validation (`_val_agedM.npy`, train cutoff `<= 17.09`) to prevent overweighting train-stale popularity features.
- **Sub #89 (Private-Hedge)** trades `0.00014` val OOF to cut late-period leak dependence (`L70 Leak R²`: `0.0643 -> 0.0384`) by combining a debiased Sub #88 base with a 12-column Pop-Free L2 stack (`0% x87`, `0% OFF0`, `λ=0.01`) in probability + DCG-rank space (`pm_dcg`, `T=2.5`, `w=0.25`) and mild leak-projection subtraction (`LKS=0.05`).
- **Deterministic Post-Processing (`postprocess_fhfix.py`)** fixes a val-vs-test asymmetry on multi-feed users and shifted-history anonymous pairs (`uid == 0`), modifying 721 of 2,904,806 test rows (`+200` Tier-1 future-history hit, `+150` Tier-2 hit, `-100` duplicate candidate demotion, `-5` cross-split skipped re-show demotion).

---

## Directory Layout

- `configs/final_pair_config.json` — Exact hyperparameters and ordered model rosters for Sub #88 and Sub #89.
- `configs/sink_set_x87.json` — Ordered list of 205 historical L1 columns (`x87`).
- `configs/recipes/*.toml` — All 9 V3/V3.5 neural recipes.
- `configs/manifest_sha256.json` — SHA256 checksums for all bundled artifacts and reference submissions.
- `src/l2_stacker/build_final_pair.py` — Exact float64 L-BFGS-B stacker and submission generator.
- `src/l2_stacker/postprocess_fhfix.py` — Same-user and shifted-history post-processor (supports both `--flat-dir` and direct `--competition-dir`).
- `src/l2_stacker/verify_submissions.py` — Schema, uniqueness, and score-parity verifier.
- `src/l1_models/` — L1 training code (`build_pair_tvt.py`, `train_gbdt_v35.py`, `train_gbdt_v1.py`, `lk4_v3.py`, `lk4_v4.py`).
- `artifacts/` — Precomputed L1 matrices (`4.3 GiB`) for fast CPU reproduction.
- `LINEAGE.md` — Complete inventory of all 243 Sub #88 columns and 12 Pop-Free columns.

---

## Reproduction

```bash
# Reproduce pre-fhfix L2 predictions and verify schema/OOF (~2 min on CPU)
bash blend/scripts/reproduce_blend.sh

# Full reproduction including postprocess_fhfix from raw competition parquets
bash blend/scripts/reproduce_blend.sh --competition-dir /path/to/avito/competition

# Full reproduction from pre-flattened arrays
bash blend/scripts/reproduce_blend.sh --flat-dir /path/to/hv/flat
```
