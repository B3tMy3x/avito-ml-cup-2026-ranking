# Primary Single Model: V3 Pretrained Listwise Feed Ranker

**English** | [Русский](README.ru.md)

Model identifier: `v3_sota384_pt256_pair_kd_s0_ft` (`21.70M` parameters, pure JAX, BF16 compute / FP32 heads).

This directory contains the complete, self-contained pipeline for our flagship single model — from raw competition parquet flattening and causal feature construction to 450M-event contrastive pretraining, ranker training, 5-fold aged-validation calibration, and standalone checkpoint inference.

---

## Why This Model Stands on Its Own

In production ranking systems, maintaining a 200+ model ensemble is rarely practical. Our design goal was to push a single unified neural architecture as close as possible to the information-theoretic ceiling of the dataset:

- **0.40083** temporally aged validation OOF (`AgedM`) (`E30 = 0.40993`, `L70 = 0.39692`, `M>=50 = 0.32157`).
- **0.40160** fresh validation NDCG pre-FT (`0.39937` agedM, zero validation labels used).
- **Minimal temporal degradation**: built to withstand the train-to-private staleness shift (where warm-item median age doubles from `110 h` on val to `225 h` on test and cold-item share rises from `34.6%` to `46.2%`) via 2-day-lag graph features, semantic cluster lifts, `pop_dropout`, and strict `AgedM` calibration.
- Selected as one of the four `TopModern` pillars of the L2 stack (`w = +0.14269` in Sub #88).

### Empirical Progression (Single-Model Ablation)

| Variant | Key Addition | Val Fresh | Val AgedM (All) | AgedM L70 |
|---|---|---:|---:|---:|
| `gbdt_expl_bin_v3_lgb` | Strongest single L1 GBDT (LightGBM binary) | 0.37535 | — | — |
| `v3_sota384_pt_causaltf_s0` | Pretrained CausalTF-384 + TabR + PLR + DCN-v2 + Set TF | 0.39539 | 0.39423 | 0.39049 |
| `v3_sota384_pt_pair_s0` | + 28 causal 2-hop collaborative graph features (`pr_*`) | 0.39735 | 0.39594 | 0.39367 |
| `v3_sota384_pt256_pair_kd_s0` | + V3 teacher distillation (train-only) | **0.40160** | 0.39937 | 0.39578 |
| **`v3_sota384_pt256_pair_kd_s0_ft`** | **+ 5-fold user-OOF agedM fine-tuning** | — | **0.40083** | **0.39692** |

Sister V3.5 models trained with the same codebase (`blend/configs/recipes/`):
- `v35_bigru384_pair_tvt_kd2_s0_ft`: BiGRU-384 + transductive `pair_tvt`, `0.40038` agedM all (`0.39712` L70), highest single-model L2 weight (`+0.16815` in Sub #88, `+0.17655` in Sub #89 UltraPF).
- `v35_pt256_pair_tvt_kd2_s0`: Pretrained CausalTF-384 + `pair_tvt` (train-only, no val-FT), `0.39959` fresh / `0.39846` agedM, weight `+0.14371` in Sub #88 (checkpoint archived in `blend/artifacts/jax_v3_v35/`).

---

## Architecture (`src/jax_hv/model_v3.py`)

```text
User History (up to K=256 events)                  Feed Candidates (M items, 82 views -> 201 dense)
  ├── Item Emb (128d) + Category + EventType         ├── Item Emb (128d) + Category + Missing-Emb Token
  ├── EventSource + Recency Embedding                ├── Periodic Linear-ReLU (PLR) on core continuous feats
  └── 4-Layer Causal History Transformer             ├── 2-Layer DCN-v2 + Dense MLP + Wide Linear Skip
      (SwiGLU, d=384, 8 heads, 32 rel-dist buckets)  └── Domain Conditioning (train / eval / FT)
           │                    │                                      │
           │                    ├────► Next-Item Alignment Head ───────┤
           │                    │      dot(q_next(h0), k_item(cand))   │
           │                    │                                      ▼
           ├────► TabR Top-16 History Retrieval ───────────────► Candidate Fusion (d=384)
           │      (event-type/source/recency value agg)                │
           │                                                           ▼
           └────► Multi-Dim Cand x Hist Cross-Attention ──────► 4x Listwise Set Transformer Blocks
                  [cos, same_cat, cos*same_cat, recency,         (10-ch Cand x Cand Pairwise Attention Bias:
                   valid_emb] + per-head (et, es) bias            ccos, ndup, scat, df1..5, d_cos_u, d_best_h)
                                                                       │
                                                                       ▼
                                                        Dual FP32 Scoring Heads
                                                (relevance logit + train-only position head)
```

### Core Technical Components

1. **450M-Event Self-Supervised Contrastive Next-Item Pretraining (`pretrain_next_item.py`)**:
   - Trained across all user histories (latest train snapshot + earliest val/test snapshot per user, strictly zero target leakage).
   - Joint objective: Global In-Batch InfoNCE (`1.0`) + Hard Within-Category InfoNCE (`0.5`, forcing fine-grained intra-category discrimination) + Next-Category CE (`0.15`) + Next-Event-Type CE (`0.05`).
   - Transfers both the 4-layer Causal History Transformer backbone and the `q_next` / `k_item` projection heads directly into `model_v3.py`.

2. **Causal Feature Architecture (`configs/model_v3_sota384_pt_pair.toml`, 82 views -> 201 dense)**:
   - Leave-user-out item interaction counts (`it_hist_*`) and sequential co-visitation (`seq_cv_*`).
   - Multi-scale spherical k-means semantic cluster transition lifts (`K=256`, `K=1024`, 5-fold user OOF on train) — 100% cold-item coverage with zero temporal decay.
   - 20 within-feed and history-neighborhood geometric context features (`ctx_*`).
   - 17 causal item-funnel conversion ratios, position-debiased residual item CTR, and warm user profiles (`fn_*`, `idctr_*`, `up_*`).
   - 28 strictly causal 2-hop collaborative graph features (`pr_*`) built with a 2-day lag matching test staleness and own-user zeroing.

3. **Debiasing & Staleness Control (`train_v3.py`, `stage2_shuffled.py`)**:
   - Production train feeds carry severe position bias whereas val/test feeds are uniformly randomized. We combine a dual position head (`pos_w: 0.4 -> 0.05`), a frozen unconfounded scroll curve `log theta(pos)` estimated from exploration feeds (`scroll_alpha = 0.35`), and a hybrid Listwise Softmax CE + Smooth ApproxNDCG loss (`ndcg_w = 0.10`).
   - Random `pop_dropout = 0.20` drops stale popularity/graph channels during training so the network learns to rely on content and semantic signals when items go cold.

4. **Leak-Free 5-Fold AgedM Calibration (`finetune_val_v3.py`)**:
   - Fine-tunes strictly on temporally aged validation features (`feature_cache_M`, train cutoff `<= 17.09`) using the exact 5-fold user hash split of the L2 stacker, initializing `domain[2] = domain[0]` with low backbone LR (`2.5e-5`), `8x` head/wide LR, and 3-seed EMA bagging per fold.

---

## Bundled Artifacts (`best_model/artifacts/`)

- `v3_sota384_pt256_pair_kd_s0_ckpt.pkl` (83 MiB) — Pre-FT checkpoint (`params`, `dense_mean`, `dense_std`, `cfg`).
- `v3_sota384_pt256_pair_kd_s0_{val,val_agedM,test}.npy` — Pre-FT predictions.
- `v3_sota384_pt256_pair_kd_s0_ft_{val_agedM,test}.npy` — Final 5-fold OOF agedM and test predictions.

---

## Verification & Reproduction

```bash
# Verify bundled predictions, NDCG metrics, and checkpoint integrity (~3s on CPU)
python best_model/scripts/verify_predictions.py

# Run standalone inference from the bundled checkpoint (requires JAX + prepared data/)
PYTHONPATH=best_model/src python best_model/src/jax_hv/infer_single.py \
  --ckpt best_model/artifacts/v3_sota384_pt256_pair_kd_s0_ckpt.pkl \
  --model-toml best_model/configs/model_v3_sota384_pt_pair.toml \
  --data-root ./data --aged-cache ./data/hv/feature_cache_M

# Full from-scratch reproduction (flattening -> features -> pretrain -> train -> 5-fold FT)
bash best_model/scripts/reproduce_from_scratch.sh
```
