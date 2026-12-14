# Model Lineage & Component Inventory (`Sub #88` & `Sub #89`)

This document inventories every input signal in our two final submissions:
- **Sub #88 (`88_final_hybrid_pfbin_fhfix`)**: 243-column float64 listwise softmax L2 stack (`HybridAnchor` prior, `λ = 0.03`) + same-user/shifted-history `future_hist_fix`.
- **Sub #89 (`89_final_privhedge_pmdcg_fhfix`)**: `Sub #88` base with `lk4_v3` debias (`-0.15 * max(lk4_v3 - 0.70, 0)`) blended via `pm_dcg(T=2.5, w=0.25)` with `UltraPF` (12-column Pop-Free L2 stack, zero `x87` and zero `OFF0`, `λ = 0.01`), followed by mild leak-projection subtraction (`LKS = 0.05`) and `future_hist_fix`.

---

## 1. V3 / V3.5 / GBDT / Leak L1 Fleet (Full Code Included in Repo)

### A. Sub #88 Roster (18 Flat Models + `ods16`)

All neural models below use temporally aged val (`_val_agedM.npy`, train cutoff `<= 17.09`) to match test staleness; `lk4_v3_kd2` and GBDTs use `_val.npy` (or agedM where indicated).

| # | Model Stem | Family / Recipe | Val NDCG (Used Split) | L2 Weight (#88) | Code Entrypoint |
|---:|---|---|---:|---:|---|
| 1 | `v35_bigru384_pair_tvt_kd2_s0_ft` | V3.5 BiGRU-384 + Pair-TVT + KD2 + 5-fold FT | 0.40038 (`agedM`) | **+0.16815** | `train_v3.py` -> `finetune_val_v3.py` |
| 2 | `v35_pt256_pair_tvt_kd2_s0` | V3.5 Pretrained CausalTF-384 + Pair-TVT + KD2 | 0.39846 (`agedM`) | **+0.14371** | `train_v3.py` (`model_v35_pt_pair_tvt.toml`) |
| 3 | `v3_sota384_pt256_pair_kd_s0_ft` | **Flagship (`best_model/`)**: Pretrained V3 + Pair + KD + FT | **0.40083** (`agedM`) | **+0.14269** | `train_v3.py` -> `finetune_val_v3.py` |
| 4 | `ods16` | Teammate L1/L2 ensemble (`teammate/ods16_*.parquet`) | 0.40116 (`parq`) | **+0.12048** | External teammate output |
| 5 | `v3_sota384_pt256_pf_kd_s0` | V3 Pretrained CausalTF-384 Pop-Free + KD | 0.39640 (`agedM`) | +0.05373 | `train_v3.py` (`model_v3_sota384_pt_pf.toml`) |
| 6 | `v3_sota384_pt_pair_s0` | V3 Pretrained CausalTF-384 + Pair (train-only) | 0.39594 (`agedM`) | +0.03815 | `train_v3.py` (`model_v3_sota384_pt_pair.toml`) |
| 7 | `v3_sota256_pt256_pair_s0` | V3 Pretrained CausalTF-256 + Pair | 0.39285 (`agedM`) | -0.03675 | `train_v3.py` (`model_v3_sota256_pt_pair.toml`) |
| 8 | `v35_bigru384_pair_tvt_kd2_s0` | V3.5 BiGRU-384 + Pair-TVT + KD2 (pre-FT) | 0.39682 (`agedM`) | +0.03523 | `train_v3.py` (`model_v35_bigru_pair_tvt.toml`) |
| 9 | `v3_sota384_pt_causaltf_s0` | V3 Pretrained CausalTF-384 (base views) | 0.39423 (`agedM`) | +0.02645 | `train_v3.py` (`model_v3_sota384.toml`) |
| 10 | `v3_sota384_bigru_s0` | V3 BiGRU-384 (base views) | 0.39291 (`agedM`) | -0.02478 | `train_v3.py` (`model_v3_sota384_bigru.toml`) |
| 11 | `gbdt_expl_bin_v3_lgb` | LightGBM Binary Exploration GBDT (V3) | 0.37535 (`fresh`) | -0.02461 | `train_gbdt_v1.py` |
| 12 | `gbdt_rich_v1_cb` | CatBoost YetiRank Rich GBDT | 0.37697 (`fresh`) | -0.02282 | `train_gbdt_v1.py` |
| 13 | `lk4_v3_kd2` | Future-trajectory + witness + plateau leak GBDT | 0.24629 (`fresh`) | -0.02003 | `lk4_v3.py` |
| 14 | `v3_sota384_pt256_pair_reg_s1` | V3 Pretrained CausalTF-384 + Pair (seed 1) | 0.38871 (`agedM`) | -0.01462 | `train_v3.py` (`model_v3_sota384_pt_pair.toml`) |
| 15 | `v3_sota384_pt256_pair_kd_s0` | Pre-FT version of #3 (`best_model/`) | 0.39937 (`agedM`) | +0.00771 | `train_v3.py` (`model_v3_sota384_pt_pair.toml`) |
| 16 | `gbdt_xendcg_v2_lgb` | LightGBM `rank_xendcg` Rich GBDT | 0.37465 (`fresh`) | -0.00730 | `train_gbdt_v1.py` |
| 17 | `v3_sota384_bigru_pair_kd_s0` | V3 BiGRU-384 + Pair + KD | 0.39722 (`agedM`) | -0.00653 | `train_v3.py` (`model_v3_sota384_bigru_pair.toml`) |
| 18 | `gbdt_v35_expl_pf_bin` | Pop-Free V3.5 LightGBM Binary Exploration GBDT | 0.37383 (`agedM`) | +0.00587 | `train_gbdt_v35.py` |
| 19 | `v3_sota384_pt256_pf_reg_s0` | V3 Pretrained CausalTF-384 Pop-Free (teacher src) | 0.39181 (`agedM`) | -0.00036 | `train_v3.py` (`model_v3_sota384_pt_pf.toml`) |

### B. Additional Models Used in Sub #89 `UltraPF` (Component B, 25% `pm_dcg` Weight)

`UltraPF` is a 12-column Pop-Free L2 stack (`λ = 0.01`, `OFF0 = 0`, zero `x87` columns):

| Column | Val NDCG | UltraPF L2 Weight | Notes |
|---|---:|---:|---|
| `teammate` (`teammate_val.parquet`) | 0.40201 | **+0.35073** | Teammate OOF (`oof_fixed_selection.parquet`) |
| `v35_bigru384_pair_tvt_kd2_s0_ft` | 0.40038 | +0.17655 | Shared with #88 |
| `v35_pt256_pair_tvt_kd2_s0` | 0.39846 | +0.14878 | Shared with #88 |
| `v35_bigru384_pair_tvt_kd2_s0` | 0.39682 | +0.12227 | Shared with #88 |
| `v3_sota384_pt256_pf_kd_s0` | 0.39640 | +0.09090 | Shared with #88 |
| `v35_true_pf384_kd2_s0_ft` | 0.39388 | +0.07723 | True Pop-Free V3.5 (`model_v35_true_pf_notvt.toml`) + FT |
| `lk4_v4_v35` | 0.27384 | +0.07702 | Paired-null leak model (`lk4_v4.py`) |
| `ods16` | 0.40116 | +0.07046 | Shared with #88 |
| `v35_true_pf384_kd2_s0` | 0.39388 | +0.05042 | True Pop-Free V3.5 (pre-FT) |
| `gbdt_v35_expl_pf_bin` | 0.37383 | -0.04287 | Shared with #88 |
| `gbdt_v35_expl_pf_xendcg` | 0.37152 | +0.03463 | Pop-Free V3.5 LightGBM `rank_xendcg` (`train_gbdt_v35.py`) |
| `v3_sota384_pt256_pf_reg_s0` | 0.39181 | -0.02330 | Shared with #88 |

---

## 2. Base 19 + 3 Frozen Raw + 205 `x87` Legacy Columns (`artifacts/base_19_and_raw3/` & `artifacts/x87_205/`)

These 227 columns form the historical L1 foundation (precomputed in `XF0_{val,test}.npy`, `OFF0_{val,test}.npy`, and `XC_x87_{val,test}.npy`):

- **19 Free Base Columns (`XF0`)**:
  - `our` (`w=+0.270` in #88), `f12` (`w=+0.161`), `h4s12` (`w=+0.172`), `f13`, `h3stk` (`w=+0.044`), `h3s1`, `h3s2` (`w=+0.039`), `h3psh` (`w=-0.046`), `h4_v2a`, `h4_v2b`, `h4_v2h`, `h4_v2k`, `h4_netk`, `h4_base`, `h4_v3a`, `h4_netc`, `h4_gb1`, `zoo_o_stk`, `zoo_o_h`.
  - Anchor prior: `A0 = 1/3` on `(our, f12, h4s12)`, scaled by `0.50` in `HybridAnchor` (`0.50 * A0 + 0.50 * TopModern`).
- **3 Frozen Raw Leak/Novelty Columns (`OFF0`)**:
  - `lk4`, `wit`, `new` frozen at their `mega_w_0.03.npy` coefficients (`OFF0 = X_raw @ w_frozen`).
- **205 `x87` Columns (`configs/sink_set_x87.json`)**:
  - 106 `handoff_l1_*` GBT (XGBoost/CatBoost) and Neural (`nn*`) models.
  - 1 `handoff4_check_net` model.
  - 24 `bake_a3_*` (HSTU transformer variants).
  - 37 `bake_din_*` / `bake_e6_*` / `bake_expo_*` / `bake_x_ep6` / `bake_y_*` (DIN + multi-task position head).
  - 9 `bake_res_b0_*` (Multi-Task DIN + DCN-v2 research models).
  - 12 `mp_*` (`m1a/b/cut`, `m2c/cf`, `m3h`, `m4x`, `m5`, `d5` distill).
  - 15 early `v3_*` / `hv*` models (`v3_v3f*`, `v3_hvc192*`, `v3_hvpl192s0` with `w=+0.076`, `v3_hvpf192s0` with `w=+0.059`).
  - 1 `tmx_m087` teammate column.

---

## 3. Post-Processing (`postprocess_fhfix.py`)

Applied identically to both Sub #88 and Sub #89 on test:
1. **Duplicate-candidate demotion (`-100.0`)**: same `user_id > 0` (or matched `uid == 0` 3-gram pair) seeing the same `item_id` in `>= 2` candidate feeds (applied before Tier 1/2 boosts).
2. **Same-user & shifted-history `uid == 0` future-history hit boosts**:
   - Tier 1 (`+200.0`): candidate appears in a later feed's new history with `event_source == 1`.
   - Tier 2 (`+150.0`): candidate appears in a later feed's new history with `event_source != 1` and not `(event_type == 1, event_source == 2)`-only.
3. **Cross-split `val (y=0) -> test` re-shown demotion (`-5.0`)**: items skipped on validation by the same user and re-shown on test (when not boosted).
