# Avito ML Cup 2026 — Personalized Feed Ranking

**English** | [Русский](README.ru.md)

Reproducible solution repository and artifacts for **Avito ML Cup 2026** (listwise feed ranking evaluated by full-feed binary NDCG).

The core technical contribution of this repository is a single, end-to-end neural feed ranker (`best_model/`, 21.7M parameters in JAX) designed specifically for **temporal stability across the train-to-private horizon**. On its own — without any multi-model blending — it achieves **0.40083** on temporally aged validation (`AgedM`) (`0.40160` fresh validation), matching full multi-family ensembles while remaining a clean, deployable single-model architecture. The `blend/` directory contains the reproducible convex L2 stacking pipeline and post-processing behind our two final Private LB submissions.

---

## Core Finding: Solving Temporal Staleness (Zero-Drift Ranking Over Time)

A central challenge of this competition is severe temporal shift between splits: `train` covers 06–19.09, `val` is +3–5 days later (22–24.09), and `test` is +7–10 days later (26–29.09, with Private LB representing the latest 70% of feeds). Between `val` and `test`, the median age of warm items doubles (`110 h -> 225 h`) and the cold-item share jumps from `34.6%` to `46.2%`. Standard models that rely on fresh item-popularity statistics suffer sharp temporal decay (up to `-0.0047` NDCG over just 3 days) and overfit to fresh validation counts.

We diagnosed and neutralized temporal degradation across four layers of the system:
1. **Temporally Aged Validation (`AgedM`)**: built a temporally aged feature cache (`feature_cache_M`, train cutoff `<= 17.09`) that reproduces the exact test-time staleness distribution, and moved all model selection, early stopping, and L2 stacking strictly onto `AgedM`.
2. **Time-Invariant Representations & Features**:
   - **450M-event self-supervised contrastive next-item pretraining** learns pure behavioral and content representations independent of transient item-ID popularity.
   - **Multi-scale semantic cluster transition lifts (`K=256`, `K=1024`)** generalize to 100% of cold items with zero temporal decay.
   - **Causal 2-day-lag 2-hop collaborative graph (`pr_*`)** and **transductive fresh 2-hop graph (`pair_tvt`)** close the cold-item gap with zero aging drop.
3. **Staleness-Aware Regularization (`pop_dropout`)**: randomly drops stale popularity and count channels (`p = 0.20–0.35`) during training so the network dynamically falls back to content, semantic, and sequential signals as items age.
4. **AgedM Calibration & Pop-Free Hedging**: 5-fold user-OOF fine-tuning strictly on `AgedM` (keeping `v3_sota384_pt256_pair_kd_s0_ft` at `0.40083` agedM / `0.39692` L70), complemented by truly Pop-Free neural/GBDT models (`v35_true_pf384_kd2_s0`: **0.00000** fresh-to-agedM drop, `0.39388 -> 0.39388`).

---

## Key Results

### 1. Primary Single Model Progression (`best_model/`)

All validation metrics are full-feed binary NDCG on the 14,423 validation feeds (`team_val` scored mask; `L70` = latest 70% of feeds, `M>=50` = long feeds with at least 50 candidates).

| Stage | Model | Val Fresh | Val AgedM (All) | AgedM E30 | AgedM L70 | AgedM M>=50 |
|---|---|---:|---:|---:|---:|---:|
| Tabular GBDT baseline | `gbdt_expl_bin_v3_lgb` | 0.37535 | — | — | — | — |
| Base V3 Neural (CausalTF-384 + Next-Item Pretrain) | `v3_sota384_pt_causaltf_s0` | 0.39539 | 0.39423 | 0.40295 | 0.39049 | — |
| + 2-Hop Causal Collaborative Graph (`pr_*`) | `v3_sota384_pt_pair_s0` | 0.39735 | 0.39594 | 0.40123 | 0.39367 | — |
| + V3 Knowledge Distillation (train-only) | `v3_sota384_pt256_pair_kd_s0` | **0.40160** | 0.39937 | 0.40774 | 0.39578 | 0.31906 |
| **+ 5-Fold User-OOF AgedM Fine-Tuning (Primary)** | **`v3_sota384_pt256_pair_kd_s0_ft`** | — | **0.40083** | **0.40993** | **0.39692** | **0.32157** |

### 2. Reproducible Final Ensemble (`blend/`)

Our final submissions combine the V3/V3.5 neural fleet (Pretrained CausalTF, BiGRU, Pop-Free), diverse GBDTs (LightGBM binary/xendcg, CatBoost YetiRank), trajectory/witness residual models (`lk4_v3`, `lk4_v4`), historical L1 families (DIN, HSTU, Multi-Task DCN-v2, XGBoost/CatBoost), and teammate models inside a strictly convex float64 listwise softmax L2 stacker (`L-BFGS-B`), followed by deterministic same-user post-processing (`postprocess_fhfix.py`):

| Submission | File | Public LB | 5-Fold Val OOF | E30 | L70 | M>=50 | L70 Leak R² |
|---|---|---:|---:|---:|---:|---:|---:|
| **Sub #88 (Max-Score)** | `88_final_hybrid_pfbin_fhfix.parquet` | **0.40286233** | 0.408999 | 0.417896 | 0.405183 | 0.327288 | 0.0643 |
| **Sub #89 (Private-Hedge)** | `89_final_privhedge_pmdcg_fhfix.parquet` | **0.40285430** | 0.408863 | 0.417750 | 0.405052 | 0.327284 | 0.0384 |

---

## Repository Structure

```text
submission_repo/
├── Makefile                     # Verification and test targets
├── pyproject.toml
├── requirements.txt
├── tests/
│   └── test_pipeline.py         # Unit tests for metrics, post-processing, and configs
├── best_model/                  # Standalone primary neural ranker (21.7M params, JAX)
│   ├── README.md / README.ru.md
│   ├── configs/
│   ├── src/
│   ├── scripts/
│   └── artifacts/               # Saved checkpoint (.pkl) and val/test predictions (.npy)
└── blend/                       # Reproducible L2 stacker (#88 & #89), L1 trainers, lineage
    ├── README.md / README.ru.md
    ├── LINEAGE.md
    ├── configs/
    ├── src/
    ├── scripts/
    └── artifacts/               # Precomputed L1 matrices for exact reproduction
```

---

## Quickstart

Install dependencies (`Python >= 3.11`):

```bash
pip install -r requirements.txt
pip install huggingface_hub
```

Download checkpoints and precomputed L1 artifacts from Hugging Face ([`betmyex/avito-ml-cup-2026-ranking`](https://huggingface.co/betmyex/avito-ml-cup-2026-ranking)) directly into the repository layout (`best_model/artifacts/` and `blend/artifacts/`):

```bash
make download-artifacts
```

Run static checks, unit tests, and primary single-model verification (~5s on CPU):

```bash
make check
make verify-single
```

Reproduce both final submissions from bundled L1 artifacts (~2 min on CPU):

```bash
# Exact L2 reproduction and OOF verification
make reproduce-blend

# Full bit-exact reproduction including same-user post-processing
python blend/src/l2_stacker/build_final_pair.py \
  --artifacts-dir blend/artifacts \
  --out-dir outputs/final \
  --competition-dir /path/to/avito/competition
```

For full training instructions, see [`best_model/README.md`](best_model/README.md) and [`blend/README.md`](blend/README.md).
