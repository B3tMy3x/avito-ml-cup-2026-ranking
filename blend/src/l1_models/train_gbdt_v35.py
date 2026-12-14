"""V3.5 L1 Train-Only Diverse GBDT Trainer (96-Core TPU Host CPU, <= 25 GB RAM, ~15-20 min).

Empirically grounded in all historical Avito GBDT ablations (`handoff/ABLATIONS.md` + `runs/jax_raw/`):
  - Binary Logloss (`binary`, early-stopped on exact `val_agedM` NDCG, predicted in raw log-odds)
    consistently beat `lambdarank` (+0.0009 to +0.0017) and `xendcg` (+0.0007) on `train` exploration feeds,
    and powered ALL top-weighted `handoff_l1_gbt*` + `gbdt_expl_bin_v3_lgb` models in L2!
  - `xendcg` beat `lambdarank` and survived L70 pruning (`gbdt_xendcg_v2_lgb`), while `lambdarank`
    (`gbdt_rich_v1_lgb`) was weakest on `M>=50` (-0.0019) and dropped from L2.
  - Within-feed relative features (`_z`, `_rk`, `_dm = x - feed_max`), exact `f1`/`f2` group features
    (`f1_gs_share`, `f2_nuniq_share`), feed-centroid cosine (`cos_fcent`), and V3.5 transductive
    fresh 2-hop graph (`pr_tvt_*`, zero aging!) are the strongest tabular signals.

Trains TWO complementary pure-L1 models in one fast low-RAM pass (strictly NO `val` label leakage, NO `pos`):
  (1) `<name>_bin`:       Full V3.5 LightGBM `binary` (raw log-odds), early-stopped on `val_agedM` NDCG.
  (2) `<name>_pf_xendcg`: Pop-Free V3.5 LightGBM `rank_xendcg` (drops all train-stale `it_hist`/`seq_cv`/
                          `xp_imp`/`fn`/`idctr`/`pr_h*`/`pr_c*`, keeping 100% staleness-proof content +
                          `pr_tvt_*` + `sem` + `ctx` + `up` -> ~0.0000 aging drop for Private LB!).
  (3) Optional `<name>_cb` (`--run-catboost`): CatBoost `YetiRank` (historically #1 solo GBDT, 0.3770).

Evaluates on BOTH `val_fresh` and `val_agedM` (`feature_cache_M`), dumps flat-order
`*_val.npy`, `*_val_agedM.npy`, `*_test.npy`, and uploads to `--gcs-out`.

Example TPU-2 production command (~15-18 min, ~18 GB peak RAM):
    python -u factory/hv/train_gbdt_v35.py \\
        --name gbdt_v35_expl \\
        --data-root ./data \\
        --out-dir ./outputs \\
        --gcs-out  \\
        --max-train-rows 10000000 --threads 96 --trees 1400

Example local Mac smoke-test command:
    uv run -q --no-project --with numpy --with polars --with lightgbm --with numba \\
        python factory/hv/train_gbdt_v35.py \\
        --name smoke_gbdt_v35 --smoke-test --allow-missing-emb \\
        --flat-dir ./data/hv/flat \\
        --cache-dir ./data/hv/feature_cache \\
        --aged-cache-dir ./data/hv/feature_cache_M \\
        --out-dir /tmp/gbdt_v35_smoke --trees 10 --threads 4
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from numba import njit, prange

T0 = time.time()

# ---------------------------------------------------------------------------
# Feature catalog (matching V3.5 `model_v35_pt_pair_tvt.toml` & `true_pf_tvt.toml`)
# ---------------------------------------------------------------------------

# Staleness-proof cache columns (kept in BOTH Full and Pop-Free models)
POP_FREE_CACHE_COLS = [
    # Multi-scale semantic cluster transition lifts (5-fold user OOF on train)
    "sem1024_mean", "sem1024_max", "sem1024_prior",
    "sem256_mean", "sem256_max", "sem256_prior",
    # Content-only within-feed & history neighborhood context
    "ctx_nd_hcent", "ctx_nd_knn_f1", "ctx_nd_knn_h", "ctx_nd_knn_h_dev",
    "ctx_nd_knn_u", "ctx_nd_knn_u_dev", "ctx_nd_max", "ctx_nd_top5h", "ctx_nd_top5u", "ctx_nd_ucent",
    "ctx_hn_top1w", "ctx_hn_rrw", "ctx_hn_bestrk", "ctx_hn_margin", "ctx_hn_soft05", "ctx_hn_e1_rrw",
    "ctx_hs_mutual", "ctx_hs_k128", "ctx_hs_e1", "ctx_hs_t10",
    # Causal warm user click profile
    "up_log_feeds", "up_cat_click_rate", "up_f1_pref", "up_f4_pref", "up_f5_pref",
    # 14 Transductive Fresh 2-Hop Collaborative Graph features (0.0000 aging drop!)
    "pr_tvt_hHaff", "pr_tvt_hHpeak", "pr_tvt_hHcnt", "pr_tvt_hHsq", "pr_tvt_hHdeg", "pr_tvt_hHsum", "pr_tvt_hHcntn",
    "pr_tvt_cHaff", "pr_tvt_cHpeak", "pr_tvt_cHcnt", "pr_tvt_cHsq", "pr_tvt_cHdeg", "pr_tvt_cHsum", "pr_tvt_cHcntn",
]

# Train-aged / popularity-bearing cache columns (Full model ONLY; dropped in Pop-Free!)
STALE_CACHE_COLS = [
    "seq_cv_invd20", "seq_cv_pop", "seq_cv_norm",
    "it_hist_all_luo", "it_hist_et1_luo", "it_hist_et2_luo", "it_hist_et3_luo", "it_hist_et4_luo",
    "xp_imp_c50", "xp_cat_excess", "it_hist_to_imp",
    # Rich V3 item funnel & causal position-debiased item CTR
    "fn_et5_10", "fn_src1", "fn_src_other",
    "fn_ratio_et2", "fn_ratio_et3", "fn_ratio_et4", "fn_ratio_et5_10", "fn_ratio_src1",
    "idctr_log_ex", "idctr_rate", "idctr_resid", "idctr_recency",
    # Stale 2-hop collaborative graph (core moments)
    "pr_hHaff", "pr_hHpeak", "pr_hHcnt", "pr_hHdeg",
    "pr_hCaff", "pr_hCpeak", "pr_hCcnt", "pr_hCdeg",
    "pr_cHaff", "pr_cHpeak", "pr_cHcnt", "pr_cHdeg",
    "pr_cCaff", "pr_cCpeak", "pr_cCcnt", "pr_cCdeg",
]

LOG1P_CACHE_COLS = {
    "seq_cv_invd20", "seq_cv_pop", "seq_cv_norm",
    "it_hist_all_luo", "it_hist_et1_luo", "it_hist_et2_luo", "it_hist_et3_luo", "it_hist_et4_luo",
    "xp_imp_c50",
}

STALE_PREFIXES = (
    "it_hist_", "seq_cv_", "xp_", "fn_", "idctr_", "pr_h", "pr_c",
)

# Columns getting within-feed (z-score, percentile rank, diff-from-feed-max)
RANK_COLS_PF = [
    "f1", "f2", "f3", "f4", "f5",
    "cos_user", "best_hcos", "soft_hcos", "cos_fcent", "log_cat_cnt",
    "sem1024_mean", "sem256_mean", "up_cat_click_rate",
    "pr_tvt_hHaff", "pr_tvt_cHaff", "pr_tvt_cHdeg",
]

RANK_COLS_STALE = [
    "xp_cat_excess", "it_hist_to_imp", "seq_cv_invd20", "it_hist_all_luo",
    "idctr_rate", "idctr_resid", "pr_hHaff", "pr_hCaff", "pr_cHaff", "pr_cCaff",
]


def say(msg: str) -> None:
    print(f"[gbdt_v35 {(time.time() - T0) / 60:5.1f}m] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Fast Numba Exact Pessimistic NDCG + Feature Kernels
# ---------------------------------------------------------------------------

@njit(parallel=True)
def ndcg_feeds_numba(scores: np.ndarray, targets: np.ndarray, offsets: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Exact feed-level NDCG with pessimistic tie-breaking (y=0 before y=1 on exact ties)."""
    nf = len(sizes)
    out = np.empty(nf, dtype=np.float64)
    for fi in prange(nf):
        lo = offsets[fi]
        m = sizes[fi]
        npos = 0
        for j in range(m):
            if targets[lo + j] > 0.5:
                npos += 1
        if npos == 0:
            out[fi] = 1.0
            continue
        idcg = 0.0
        for k in range(npos):
            idcg += 1.0 / np.log2(float(k) + 2.0)
        # Exact pessimistic tie-breaking: rank by (-score, +target)
        # Using float64 keys with tiny tie epsilon well below float32 precision
        keys = np.empty(m, dtype=np.float64)
        for j in range(m):
            keys[j] = -float(scores[lo + j]) + 1e-12 * float(targets[lo + j])
        order = np.argsort(keys)
        dcg = 0.0
        for k in range(m):
            if targets[lo + order[k]] > 0.5:
                dcg += 1.0 / np.log2(float(k) + 2.0)
        out[fi] = dcg / idcg
    return out


def eval_slices(tag: str, scores: np.ndarray, y: np.ndarray, offsets: np.ndarray, sizes: np.ndarray, ts: np.ndarray) -> dict[str, float]:
    nd = ndcg_feeds_numba(scores.astype(np.float32), y.astype(np.float32), offsets, sizes)
    has_pos = np.add.reduceat(y.astype(np.int32), offsets) > 0
    q30 = np.quantile(ts, 0.30)
    e30 = has_pos & (ts <= q30)
    l70 = has_pos & (ts > q30)
    m_ge50 = has_pos & (sizes >= 50)
    m_lt50 = has_pos & (sizes < 50)
    l70_ge50 = l70 & (sizes >= 50)
    res = dict(
        all=float(nd[has_pos].mean()),
        all_14k=float(nd.mean()),
        e30=float(nd[e30].mean()),
        l70=float(nd[l70].mean()),
        m_ge50=float(nd[m_ge50].mean()),
        m_lt50=float(nd[m_lt50].mean()),
        l70_ge50=float(nd[l70_ge50].mean()),
    )
    say(
        f"{tag:<32} | all={res['all']:.5f} (14k={res['all_14k']:.5f}) | "
        f"E30={res['e30']:.5f} | L70={res['l70']:.5f} | "
        f"M>=50={res['m_ge50']:.5f} | M<50={res['m_lt50']:.5f} | L70_M>=50={res['l70_ge50']:.5f}"
    )
    return res


@njit(parallel=True)
def _compute_feed_emb_and_group_feats(
    feed_ids: np.ndarray,
    cand_off: np.ndarray, cand_m: np.ndarray,
    hist_off: np.ndarray, hist_h: np.ndarray,
    out_off: np.ndarray,
    cand_f1: np.ndarray, cand_f2: np.ndarray,
    cand_eidx: np.ndarray, hist_eidx: np.ndarray,
    cand_cat: np.ndarray, hist_cat: np.ndarray,
    hist_et: np.ndarray,
    user_emb: np.ndarray,
    item_table: np.ndarray,
    has_emb_table: bool,
) -> np.ndarray:
    """Compute 29 dense embedding, history, feed-centroid & exact f1/f2 group features in parallel."""
    n_tot = int(out_off[-1] + cand_m[feed_ids[-1]]) if len(feed_ids) > 0 else 0
    out = np.zeros((n_tot, 29), dtype=np.float32)

    for fi in prange(len(feed_ids)):
        f = feed_ids[fi]
        clo = cand_off[f]
        m = cand_m[f]
        hlo = hist_off[f]
        h = min(hist_h[f], 128)
        olo = out_off[fi]
        inv_m = 1.0 / max(float(m), 1.0)

        # Normalise user embedding
        u = np.zeros(128, dtype=np.float32)
        if has_emb_table:
            un = 0.0
            for d in range(128):
                v = float(user_emb[f, d])
                u[d] = v
                un += v * v
            un = max(np.sqrt(un), 1e-3)
            for d in range(128):
                u[d] /= un

        # Normalise up to 64 newest valid history embeddings
        nh = min(h, 64) if has_emb_table else 0
        H_mat = np.zeros((nh, 128), dtype=np.float32)
        H_ok = np.zeros(nh, dtype=np.bool_)
        for t in range(nh):
            ei = hist_eidx[hlo + t]
            if ei >= 0 and ei < item_table.shape[0]:
                hn = 0.0
                for d in range(128):
                    v = float(item_table[ei, d])
                    H_mat[t, d] = v
                    hn += v * v
                if hn > 1e-6:
                    inv = 1.0 / np.sqrt(hn)
                    for d in range(128):
                        H_mat[t, d] *= inv
                    H_ok[t] = True

        # Pass 1: candidate unit embeddings, feed centroid, and per-candidate cos_u / best_h
        C_unit = np.zeros((m, 128), dtype=np.float32)
        C_ok = np.zeros(m, dtype=np.bool_)
        f_cent = np.zeros(128, dtype=np.float32)
        cos_u_arr = np.zeros(m, dtype=np.float32)
        best_arr = np.full(m, -1.5, dtype=np.float32)
        f1_arr = np.empty(m, dtype=np.float32)
        f2_arr = np.empty(m, dtype=np.float32)
        cat_arr = np.empty(m, dtype=np.int32)

        for j in range(m):
            c_idx = clo + j
            cat = int(cand_cat[c_idx])
            cat_arr[j] = cat
            f1_arr[j] = cand_f1[c_idx]
            f2_arr[j] = cand_f2[c_idx]

            # History category counts
            cat_cnt = 0
            cat_e1 = 0
            newest_cat = 256
            for t in range(h):
                if int(hist_cat[hlo + t]) == cat:
                    cat_cnt += 1
                    if hist_et[hlo + t] == 1:
                        cat_e1 += 1
                    if newest_cat == 256:
                        newest_cat = t

            cos_u = 0.0
            norm_c = 0.0
            no_emb = 1.0
            best = -1.5
            best8 = -1.5
            best_e1 = -1.5
            best_e2 = -1.5
            best_cat = -1.5
            top1 = -1.5
            top2 = -1.5
            top3 = -1.5
            sum_c = 0.0
            cnt_c = 0
            lse_sum = 0.0
            cos_newest = 0.0
            got_newest = False
            best_slot = 64

            if has_emb_table:
                ei = cand_eidx[c_idx]
                if ei >= 0 and ei < item_table.shape[0]:
                    cn = 0.0
                    for d in range(128):
                        v = float(item_table[ei, d])
                        C_unit[j, d] = v
                        cn += v * v
                    if cn > 1e-6:
                        C_ok[j] = True
                        no_emb = 0.0
                        norm_c = np.log1p(np.sqrt(cn))
                        inv = 1.0 / np.sqrt(cn)
                        dot = 0.0
                        for d in range(128):
                            cv = C_unit[j, d] * inv
                            C_unit[j, d] = cv
                            f_cent[d] += cv
                            dot += cv * u[d]
                        cos_u = dot

                        for t in range(nh):
                            if not H_ok[t]:
                                continue
                            cs = 0.0
                            for d in range(128):
                                cs += C_unit[j, d] * H_mat[t, d]
                            if not got_newest:
                                cos_newest = cs
                                got_newest = True
                            if cs > best:
                                best = cs
                                best_slot = t
                            if cs > top1:
                                top3 = top2; top2 = top1; top1 = cs
                            elif cs > top2:
                                top3 = top2; top2 = cs
                            elif cs > top3:
                                top3 = cs
                            if t < 8 and cs > best8:
                                best8 = cs
                            et_t = hist_et[hlo + t]
                            if et_t == 1 and cs > best_e1:
                                best_e1 = cs
                            elif et_t == 2 and cs > best_e2:
                                best_e2 = cs
                            if int(hist_cat[hlo + t]) == cat and cs > best_cat:
                                best_cat = cs
                            sum_c += cs
                            cnt_c += 1
                            lse_sum += np.exp(5.0 * cs)

            soft_max = (np.log(lse_sum / max(cnt_c, 1)) / 5.0) if cnt_c > 0 else -1.5
            mean_c = (sum_c / cnt_c) if cnt_c > 0 else 0.0
            top3_mean = (top1 + top2 + top3) / 3.0 if cnt_c >= 3 else (best if cnt_c > 0 else -1.5)
            sharp = (best - top3_mean) if cnt_c > 0 else 0.0
            ri = (soft_max - cos_newest) if got_newest else 0.0

            cos_u_arr[j] = cos_u
            best_arr[j] = best

            r = olo + j
            out[r, 0] = cos_u
            out[r, 1] = norm_c
            out[r, 2] = no_emb
            out[r, 3] = best
            out[r, 4] = best8
            out[r, 5] = best_e1
            out[r, 6] = best_e2
            out[r, 7] = best_cat
            out[r, 8] = mean_c
            out[r, 9] = soft_max
            out[r, 10] = top3_mean
            out[r, 11] = sharp
            out[r, 12] = ri
            out[r, 13] = 1.0 / (1.0 + best_slot) if cnt_c > 0 else 0.0
            out[r, 14] = np.log1p(float(cat_cnt))
            out[r, 15] = float(cat_cnt) / max(float(h), 1.0)
            out[r, 16] = np.log1p(float(cat_e1))
            out[r, 17] = (1.0 / (1.0 + newest_cat)) if newest_cat < 256 else 0.0

        # Normalise feed centroid
        fc_n = 0.0
        for d in range(128):
            fc_n += f_cent[d] * f_cent[d]
        if fc_n > 1e-8:
            inv_fc = 1.0 / np.sqrt(fc_n)
            for d in range(128):
                f_cent[d] *= inv_fc

        # Count unique f1 and f2 groups in feed (fast O(m^2) for typical m~100)
        f1_nuniq = 0
        f2_nuniq = 0
        for j in range(m):
            dup1 = False
            dup2 = False
            v1 = f1_arr[j]
            v2 = f2_arr[j]
            for k in range(j):
                if abs(f1_arr[k] - v1) < 1e-6:
                    dup1 = True
                if abs(f2_arr[k] - v2) < 1e-6:
                    dup2 = True
            if not dup1:
                f1_nuniq += 1
            if not dup2:
                f2_nuniq += 1
        f1_nuniq_sh = float(f1_nuniq) * inv_m
        f2_nuniq_sh = float(f2_nuniq) * inv_m

        # Pass 2: cos_fcent, cos_ccent, feed_cat_share, exact f1/f2 groups, within-cat diffs
        c_cent = np.empty(128, dtype=np.float32)
        for j in range(m):
            r = olo + j
            cat = cat_arr[j]
            v1 = f1_arr[j]
            v2 = f2_arr[j]

            # Feed centroid cosine
            cos_fc = 0.0
            if C_ok[j] and fc_n > 1e-8:
                for d in range(128):
                    cos_fc += C_unit[j, d] * f_cent[d]

            # Same-cat aggregates + within-category centroid + exact f1/f2 group shares
            n_cat = 0
            sum_f1_cat = 0.0
            sum_bh_cat = 0.0
            n_f1 = 0
            n_f2 = 0
            sum_cu_f2 = 0.0
            sum_bh_f2 = 0.0
            if C_ok[j]:
                for d in range(128):
                    c_cent[d] = 0.0

            for k in range(m):
                if cat_arr[k] == cat:
                    n_cat += 1
                    sum_f1_cat += f1_arr[k]
                    sum_bh_cat += best_arr[k]
                    if C_ok[j] and C_ok[k]:
                        for d in range(128):
                            c_cent[d] += C_unit[k, d]
                if abs(f1_arr[k] - v1) < 1e-6:
                    n_f1 += 1
                if abs(f2_arr[k] - v2) < 1e-6:
                    n_f2 += 1
                    sum_cu_f2 += cos_u_arr[k]
                    sum_bh_f2 += best_arr[k]

            cos_cc = 0.0
            if C_ok[j]:
                cc_n = 0.0
                for d in range(128):
                    cc_n += c_cent[d] * c_cent[d]
                if cc_n > 1e-8:
                    inv_cc = 1.0 / np.sqrt(cc_n)
                    for d in range(128):
                        cos_cc += C_unit[j, d] * (c_cent[d] * inv_cc)

            out[r, 18] = cos_fc
            out[r, 19] = cos_cc
            out[r, 20] = float(n_cat) * inv_m
            out[r, 21] = float(n_f1) * inv_m
            out[r, 22] = f1_nuniq_sh
            out[r, 23] = float(n_f2) * inv_m
            out[r, 24] = f2_nuniq_sh
            out[r, 25] = (cos_u_arr[j] - sum_cu_f2 / max(n_f2, 1)) if v2 > 1e-6 else 0.0
            out[r, 26] = (best_arr[j] - sum_bh_f2 / max(n_f2, 1)) if v2 > 1e-6 else 0.0
            out[r, 27] = v1 - sum_f1_cat / max(n_cat, 1)
            out[r, 28] = best_arr[j] - sum_bh_cat / max(n_cat, 1)

    return out


@njit(parallel=True)
def _add_feed_rel_feats(X: np.ndarray, col_indices: np.ndarray, out_off: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Compute within-feed (z-score, percentile rank, diff-from-feed-max) for selected columns."""
    n_rows = X.shape[0]
    n_c = len(col_indices)
    Z = np.empty((n_rows, 3 * n_c), dtype=np.float32)
    for fi in prange(len(sizes)):
        lo = out_off[fi]
        m = sizes[fi]
        hi = lo + m
        denom_r = max(float(m - 1), 1.0)
        for ci in range(n_c):
            col = col_indices[ci]
            s = 0.0
            mx = -1e30
            for i in range(lo, hi):
                xi = X[i, col]
                s += xi
                if xi > mx:
                    mx = xi
            mu = s / m
            v = 0.0
            for i in range(lo, hi):
                d = X[i, col] - mu
                v += d * d
            sd = np.sqrt(v / m) + 1e-4
            base = 3 * ci
            for i in range(lo, hi):
                xi = X[i, col]
                Z[i, base] = (xi - mu) / sd
                below = 0
                eq = -1
                for j in range(lo, hi):
                    xj = X[j, col]
                    if xj < xi:
                        below += 1
                    elif xj == xi:
                        eq += 1
                Z[i, base + 1] = (below + 0.5 * eq) / denom_r
                Z[i, base + 2] = xi - mx
    return Z


# ---------------------------------------------------------------------------
# Feature Matrix Builder
# ---------------------------------------------------------------------------

def build_feature_matrix(
    split: str,
    flat_dir: Path,
    cache_dir: Path,
    fallback_cache_dir: Path | None,
    raw_dir: Path,
    feed_ids: np.ndarray,
    teacher_path: str | None = None,
    allow_missing_emb: bool = False,
) -> tuple[np.ndarray, list[str], np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]:
    """Build float32 feature matrix for `split` on `feed_ids`."""
    fd = flat_dir / split
    cd = cache_dir / split
    fb = (fallback_cache_dir / split) if fallback_cache_dir is not None else None
    ed = raw_dir / split / "item_embeddings"

    feeds = pl.read_parquet(fd / "feeds.parquet")
    cand_off = feeds["cand_off"].to_numpy().astype(np.int64)
    cand_m = feeds["M"].to_numpy().astype(np.int64)
    hist_off = feeds["hist_off"].to_numpy().astype(np.int64)
    hist_h = feeds["H"].to_numpy().astype(np.int64)
    uid = feeds["user_id"].to_numpy().astype(np.int64)
    ts = feeds["timestamp"].to_numpy().astype(np.int64)

    sel_m = cand_m[feed_ids]
    sel_ts = ts[feed_ids]
    out_off = np.r_[0, np.cumsum(sel_m)[:-1]].astype(np.int64)
    n_rows = int(sel_m.sum())

    # Flat row indices for selected feeds
    is_full = (len(feed_ids) == len(cand_m)) and bool(np.all(feed_ids == np.arange(len(cand_m))))
    if is_full:
        rows = None
    else:
        rows = np.empty(n_rows, dtype=np.int64)
        cur = 0
        for f, m in zip(feed_ids, sel_m):
            c0 = cand_off[f]
            rows[cur:cur + m] = np.arange(c0, c0 + m, dtype=np.int64)
            cur += m

    def load_cand(name: str) -> np.ndarray:
        mm = np.load(fd / f"{name}.npy", mmap_mode="r")
        arr = np.asarray(mm) if rows is None else mm[rows]
        return arr.astype(np.float32, copy=False)

    f1 = load_cand("cand_f1")
    f2 = load_cand("cand_f2")
    f3 = load_cand("cand_f3")
    f4 = load_cand("cand_f4")
    f5 = load_cand("cand_f5")
    cand_cat_full = np.load(fd / "cand_category_id.npy", mmap_mode="r")
    f_cat = (np.asarray(cand_cat_full) if rows is None else cand_cat_full[rows]).astype(np.float32)

    ang = ((sel_ts + 3 * 3600) % 86400).astype(np.float64) * (2.0 * math.pi / 86400.0)
    f_hsin = np.repeat(np.sin(ang).astype(np.float32), sel_m)
    f_hcos = np.repeat(np.cos(ang).astype(np.float32), sel_m)
    f_logm = np.repeat(np.log(sel_m.astype(np.float32)), sel_m)
    f_logh = np.repeat(np.log1p(hist_h[feed_ids].astype(np.float32)), sel_m)
    f_anon = np.repeat((uid[feed_ids] == 0).astype(np.float32), sel_m)
    f1_x_f5 = f1 * f5
    f3_x_f5 = f3 * f5

    # Item embedding table (strictly memmapped — 0 GB extra RAM!)
    if (ed / "data.meta").exists():
        meta = json.loads((ed / "data.meta").read_text())
        item_table = np.memmap(
            ed / "data.memmap", dtype=meta["dtype"], mode="r",
            shape=tuple(meta["shape"]), order=meta["order"],
        )
        has_emb = True
    else:
        if not allow_missing_emb:
            raise FileNotFoundError(
                f"Missing item_embeddings at {ed}. Pass --allow-missing-emb ONLY for local smoke tests."
            )
        say(f"WARNING: Missing item_embeddings at {ed}; using dummy zero table (--allow-missing-emb)")
        item_table = np.zeros((1, 128), dtype=np.int8)
        has_emb = False

    emb_grp = _compute_feed_emb_and_group_feats(
        feed_ids.astype(np.int64), cand_off, cand_m, hist_off, hist_h, out_off,
        np.load(fd / "cand_f1.npy", mmap_mode="r"),
        np.load(fd / "cand_f2.npy", mmap_mode="r"),
        np.load(fd / "cand_emb_idx.npy", mmap_mode="r"),
        np.load(fd / "hist_emb_idx.npy", mmap_mode="r"),
        cand_cat_full,
        np.load(fd / "hist_category_id.npy", mmap_mode="r"),
        np.load(fd / "hist_event_type.npy", mmap_mode="r"),
        np.load(fd / "user_emb.npy", mmap_mode="r"),
        item_table,
        has_emb,
    )

    emb_grp_names = [
        "cos_user", "norm_c", "no_emb", "best_hcos", "best8_hcos",
        "best_e1_hcos", "best_e2_hcos", "best_cat_hcos", "mean_hcos",
        "soft_hcos", "top3_hcos", "sharp_hcos", "return_intent", "best_slot_rec",
        "log_cat_cnt", "cat_share", "log_cat_e1", "newest_cat_rec",
        "cos_fcent", "cos_ccent", "feed_cat_share",
        "f1_gs_share", "f1_nuniq_share", "f2_gs_share", "f2_nuniq_share",
        "f2_cu_diff", "f2_bh_diff", "cat_f1_diff", "cat_bh_diff",
    ]

    # Pre-computed cache features (with agedM -> fresh fallback)
    all_cache_cols = POP_FREE_CACHE_COLS + STALE_CACHE_COLS
    cache_arrs = []
    cache_names = []
    for col in all_cache_cols:
        p = cd / f"{col}.npy"
        if not p.exists() and fb is not None:
            p = fb / f"{col}.npy"
        if not p.exists():
            continue
        mm = np.load(p, mmap_mode="r")
        arr = (np.asarray(mm) if rows is None else mm[rows]).astype(np.float32, copy=False)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if col in LOG1P_CACHE_COLS:
            arr = np.log1p(np.maximum(arr, 0.0))
        else:
            np.clip(arr, -10.0, 10.0, out=arr)
        cache_arrs.append(arr)
        cache_names.append(col)

    names = [
        "f1", "f2", "f3", "f4", "f5", "cat",
        "hour_sin", "hour_cos", "log_m", "log_h", "is_anon", "f1_x_f5", "f3_x_f5",
        *emb_grp_names,
        *cache_names,
    ]
    parts = [
        f1, f2, f3, f4, f5, f_cat,
        f_hsin, f_hcos, f_logm, f_logh, f_anon, f1_x_f5, f3_x_f5,
        *[emb_grp[:, j] for j in range(emb_grp.shape[1])],
        *cache_arrs,
    ]

    if teacher_path:
        t_mm = np.load(teacher_path, mmap_mode="r")
        t_arr = (np.asarray(t_mm) if rows is None else t_mm[rows]).astype(np.float32, copy=False)
        t_arr = np.nan_to_num(t_arr, nan=0.0, posinf=0.0, neginf=0.0)
        parts.append(t_arr)
        names.append("teacher_score")

    # Pre-allocate final matrix directly to avoid doubling peak RAM during hstack!
    rank_col_names = [c for c in (RANK_COLS_PF + RANK_COLS_STALE) if c in names]
    if "teacher_score" in names:
        rank_col_names.append("teacher_score")
    rcols = np.array([names.index(c) for c in rank_col_names], dtype=np.int64)

    n_base = len(parts)
    n_rel = 3 * len(rcols)
    X = np.empty((n_rows, n_base + n_rel), dtype=np.float32)
    for j, arr in enumerate(parts):
        X[:, j] = arr
    del parts, cache_arrs, emb_grp

    Z = _add_feed_rel_feats(X[:, :n_base], rcols, out_off, sel_m)
    X[:, n_base:] = Z
    del Z
    for c in rank_col_names:
        names.extend([f"{c}_z", f"{c}_rk", f"{c}_dm"])

    y = None
    if (fd / "cand_target.npy").exists():
        ymm = np.load(fd / "cand_target.npy", mmap_mode="r")
        y = (np.asarray(ymm) if rows is None else ymm[rows]).astype(np.float32, copy=False)

    return X, names, y, sel_m, out_off, sel_ts


def is_pop_free_col(name: str) -> bool:
    """True iff column carries zero train-stale item popularity / exposure / CTR / stale-pair stats."""
    base = name
    for suf in ("_z", "_rk", "_dm"):
        if base.endswith(suf):
            base = base[:-len(suf)]
            break
    return not base.startswith(STALE_PREFIXES)


def select_train_feeds(
    flat_dir: Path,
    expl_path: Path,
    max_train_rows: int,
    min_m: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Select exploration feeds (`p_random > 0.5 & M >= min_m & has_click`) up to `max_train_rows`.

    Prioritises high-purity exploration feeds (`p_random > 0.7`), then fills remaining budget
    uniformly across `(0.5, 0.7]` to preserve full temporal coverage and stay <= 25 GB RAM.
    Returns (selected_feed_ids_sorted, feed_weights).
    """
    tr_df = pl.read_parquet(flat_dir / "train/feeds.parquet")
    tr_m = tr_df["M"].to_numpy().astype(np.int64)
    tr_off = tr_df["cand_off"].to_numpy().astype(np.int64)
    tr_y = np.load(flat_dir / "train/cand_target.npy", mmap_mode="r")
    has_click = np.add.reduceat(tr_y.astype(np.int32), tr_off) > 0

    pr = np.nan_to_num(np.load(expl_path)["p_random"].astype(np.float32), nan=0.0)
    ok = (pr > 0.5) & (tr_m >= min_m) & has_click
    rng = np.random.default_rng(seed)

    hi_ids = np.flatnonzero(ok & (pr > 0.7))
    lo_ids = np.flatnonzero(ok & (pr <= 0.7))
    rng.shuffle(hi_ids)
    rng.shuffle(lo_ids)
    ordered = np.concatenate([hi_ids, lo_ids])

    if max_train_rows > 0 and len(ordered) > 0:
        csum = np.cumsum(tr_m[ordered])
        cut = int(np.searchsorted(csum, max_train_rows, side="right"))
        cut = max(1, min(cut, len(ordered)))
        sel = np.sort(ordered[:cut])
    else:
        sel = np.sort(ordered)

    # Mildly upweight pure shuffled feeds (p_random > 0.7 -> 1.5x) & M>=50 feeds (1.25x for Private LB!)
    fw = np.where(pr[sel] > 0.7, 1.5, 1.0).astype(np.float32)
    fw *= np.where(tr_m[sel] >= 50, 1.25, 1.0).astype(np.float32)
    say(
        f"Selected {len(sel):,} exploration train feeds ({int(tr_m[sel].sum()):,} rows, "
        f"p_random>0.7: {int((pr[sel] > 0.7).sum()):,}, M>=50: {int((tr_m[sel] >= 50).sum()):,})"
    )
    return sel, fw


def make_lgb_ndcg_feval(y_va: np.ndarray, off_va: np.ndarray, m_va: np.ndarray):
    has_pos = np.add.reduceat(y_va.astype(np.int32), off_va) > 0

    def _feval(preds: np.ndarray, _dataset: lgb.Dataset):
        nd = ndcg_feeds_numba(preds.astype(np.float64, copy=False), y_va, off_va, m_va)
        return "ndcg_agedM", float(nd[has_pos].mean()), True

    return _feval


def train_one_lgb(
    tag: str,
    objective: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    m_tr: np.ndarray,
    w_tr_row: np.ndarray,
    X_va_aged: np.ndarray,
    y_va: np.ndarray,
    m_va: np.ndarray,
    off_va: np.ndarray,
    feat_names: list[str],
    trees: int,
    lr: float,
    threads: int,
    seed: int,
    num_leaves: int = 95,
    max_depth: int = 8,
    min_data_in_leaf: int = 800,
) -> lgb.Booster:
    say(f"Training {tag} (obj={objective}, X_tr={X_tr.shape}, trees={trees}, leaves={num_leaves}, threads={threads})...")
    t_start = time.time()
    is_rank = objective != "binary"
    ds_tr = lgb.Dataset(
        X_tr, label=y_tr,
        group=(m_tr if is_rank else None),
        weight=w_tr_row,
        feature_name=feat_names,
        free_raw_data=True,
    )
    ds_va = lgb.Dataset(
        X_va_aged, label=y_va,
        group=(m_va if is_rank else None),
        feature_name=feat_names,
        reference=ds_tr,
        free_raw_data=False,
    )
    params = dict(
        objective=objective,
        metric="None",
        learning_rate=lr,
        num_leaves=num_leaves,
        max_depth=max_depth,
        min_data_in_leaf=min(min_data_in_leaf, max(20, len(y_tr) // 200)),
        feature_fraction=0.65,
        bagging_fraction=0.80,
        bagging_freq=1,
        lambda_l2=15.0,
        lambda_l1=1.0,
        max_bin=127,
        num_threads=threads,
        verbose=-1,
        seed=seed,
        force_col_wise=True,
    )
    model = lgb.train(
        params,
        ds_tr,
        num_boost_round=trees,
        valid_sets=[ds_va],
        valid_names=["val_agedM"],
        feval=make_lgb_ndcg_feval(y_va, off_va, m_va),
        callbacks=[
            lgb.log_evaluation(50),
            lgb.early_stopping(150, first_metric_only=True, verbose=True),
        ],
    )
    imp = model.feature_importance("gain")
    tot = max(float(imp.sum()), 1e-9)
    top15 = ", ".join(f"{feat_names[i]}={imp[i] / tot:.3f}" for i in np.argsort(-imp)[:15])
    say(f"{tag} DONE in {(time.time() - t_start) / 60:.1f}m | best_iter={model.best_iteration} | Top-15 gain: {top15}")
    del ds_tr, ds_va
    gc.collect()
    return model


def main() -> None:
    ap = argparse.ArgumentParser(description="V3.5 L1 Train-Only Diverse GBDT Trainer")
    ap.add_argument("--name", required=True, help="Output model prefix (e.g. gbdt_v35_expl)")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--flat-dir", default="", help="Override <data-root>/hv/flat")
    ap.add_argument("--cache-dir", default="", help="Override <data-root>/hv/feature_cache")
    ap.add_argument("--aged-cache-dir", default="", help="Override <data-root>/hv/feature_cache_M")
    ap.add_argument("--raw-dir", default="", help="Override <data-root>/avito/competition")
    ap.add_argument("--expl-path", default="", help="Override <data-root>/hv/exploration/train_prandom.npz")
    ap.add_argument("--out-dir", default="./outputs")
    ap.add_argument("--gcs-out", default="")
    ap.add_argument("--models", default="bin,pf_xendcg", help="Comma-separated: bin,pf_xendcg,pf_bin,xendcg")
    ap.add_argument("--run-catboost", action="store_true", help="Also train Full V3.5 CatBoost YetiRank if installed")
    ap.add_argument("--max-train-rows", type=int, default=10_000_000)
    ap.add_argument("--min-m", type=int, default=15)
    ap.add_argument("--threads", type=int, default=96)
    ap.add_argument("--trees", type=int, default=1400)
    ap.add_argument("--lr", type=float, default=0.045)
    ap.add_argument("--num-leaves", type=int, default=95)
    ap.add_argument("--max-depth", type=int, default=8)
    ap.add_argument("--min-data-in-leaf", type=int, default=800)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--teacher-train", default="")
    ap.add_argument("--teacher-val", default="")
    ap.add_argument("--teacher-val-aged", default="")
    ap.add_argument("--teacher-test", default="")
    ap.add_argument("--allow-missing-emb", action="store_true", help="Allow missing item_embeddings (smoke test only)")
    ap.add_argument("--smoke-test", action="store_true", help="Use tiny slice of val as mock train/val/test for local verification")
    args = ap.parse_args()

    root = Path(args.data_root)
    flat_dir = Path(args.flat_dir) if args.flat_dir else (root / "hv/flat")
    cache_dir = Path(args.cache_dir) if args.cache_dir else (root / "hv/feature_cache")
    aged_cache_dir = Path(args.aged_cache_dir) if args.aged_cache_dir else (root / "hv/feature_cache_M")
    raw_dir = Path(args.raw_dir) if args.raw_dir else (root / "avito/competition")
    expl_path = Path(args.expl_path) if args.expl_path else (root / "hv/exploration/train_prandom.npz")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Select train & val feed IDs
    if args.smoke_test:
        say("SMOKE-TEST MODE: using tiny val slices (first 400 feeds train, next 200 val, 100 test)")
        val_df = pl.read_parquet(flat_dir / "val/feeds.parquet")
        val_y_all = np.load(flat_dir / "val/cand_target.npy", mmap_mode="r")
        val_off_all = val_df["cand_off"].to_numpy().astype(np.int64)
        has_pos = np.add.reduceat(val_y_all.astype(np.int32), val_off_all) > 0
        pos_fids = np.flatnonzero(has_pos)
        tr_split = "val"
        tr_sel = pos_fids[:400]
        tr_fw = np.ones(len(tr_sel), dtype=np.float32)
        val_ids = pos_fids[400:600]
        test_split = "test" if (flat_dir / "test/feeds.parquet").exists() else "val"
        test_ids = np.arange(100, dtype=np.int64)
    else:
        tr_split = "train"
        tr_sel, tr_fw = select_train_feeds(flat_dir, expl_path, args.max_train_rows, args.min_m, seed=args.seed)
        val_df = pl.read_parquet(flat_dir / "val/feeds.parquet")
        val_ids = np.arange(len(val_df), dtype=np.int64)
        test_split = "test"
        test_df = pl.read_parquet(flat_dir / "test/feeds.parquet")
        test_ids = np.arange(len(test_df), dtype=np.int64)

    # 2. Build train, val_agedM, and val_fresh matrices
    say(f"Building train matrix ({tr_split}, {len(tr_sel):,} feeds)...")
    X_tr, feat_names, y_tr, m_tr, _, _ = build_feature_matrix(
        tr_split, flat_dir, cache_dir, None, raw_dir, tr_sel,
        teacher_path=(args.teacher_train or None),
        allow_missing_emb=args.allow_missing_emb,
    )
    assert y_tr is not None
    w_tr_row = np.repeat(tr_fw, m_tr).astype(np.float32)
    pf_idx = np.array([i for i, nm in enumerate(feat_names) if is_pop_free_col(nm)], dtype=np.int64)
    pf_names = [feat_names[i] for i in pf_idx]
    say(f"X_tr={X_tr.shape} ({X_tr.nbytes / 1e9:.2f} GB) | Full={len(feat_names)} cols, Pop-Free={len(pf_names)} cols")

    say(f"Building val_agedM matrix ({len(val_ids):,} feeds)...")
    X_va_aged, va_aged_names, y_va, m_va, off_va, ts_va = build_feature_matrix(
        "val", flat_dir, aged_cache_dir, cache_dir, raw_dir, val_ids,
        teacher_path=(args.teacher_val_aged or args.teacher_val or None),
        allow_missing_emb=args.allow_missing_emb,
    )
    assert va_aged_names == feat_names, f"Feature mismatch train vs val_agedM: {set(feat_names) ^ set(va_aged_names)}"

    say(f"Building val_fresh matrix ({len(val_ids):,} feeds)...")
    X_va_fresh, va_fresh_names, _, _, _, _ = build_feature_matrix(
        "val", flat_dir, cache_dir, None, raw_dir, val_ids,
        teacher_path=(args.teacher_val or None),
        allow_missing_emb=args.allow_missing_emb,
    )
    assert va_fresh_names == feat_names, f"Feature mismatch train vs val_fresh: {set(feat_names) ^ set(va_fresh_names)}"

    # 3. Train requested LightGBM models
    requested = [m.strip() for m in args.models.split(",") if m.strip()]
    trained_lgb: list[tuple[str, lgb.Booster, np.ndarray | None]] = []
    summary: dict[str, dict] = {}
    saved_files: list[str] = []

    for idx_m, mkey in enumerate(requested):
        if mkey == "bin":
            obj, use_pf, subtag = "binary", False, "bin"
        elif mkey == "pf_xendcg":
            obj, use_pf, subtag = "rank_xendcg", True, "pf_xendcg"
        elif mkey == "pf_bin":
            obj, use_pf, subtag = "binary", True, "pf_bin"
        elif mkey == "xendcg":
            obj, use_pf, subtag = "rank_xendcg", False, "xendcg"
        else:
            raise ValueError(f"Unknown model key in --models: {mkey}")

        col_sel = pf_idx if use_pf else None
        cur_names = pf_names if use_pf else feat_names
        Xtr_cur = np.ascontiguousarray(X_tr[:, col_sel]) if use_pf else X_tr
        Xva_a_cur = np.ascontiguousarray(X_va_aged[:, col_sel]) if use_pf else X_va_aged
        Xva_f_cur = np.ascontiguousarray(X_va_fresh[:, col_sel]) if use_pf else X_va_fresh

        full_name = f"{args.name}_{subtag}"
        booster = train_one_lgb(
            tag=full_name,
            objective=obj,
            X_tr=Xtr_cur, y_tr=y_tr, m_tr=m_tr, w_tr_row=w_tr_row,
            X_va_aged=Xva_a_cur, y_va=y_va, m_va=m_va, off_va=off_va,
            feat_names=cur_names,
            trees=args.trees, lr=args.lr, threads=args.threads,
            seed=args.seed + 101 * idx_m,
            num_leaves=args.num_leaves, max_depth=args.max_depth,
            min_data_in_leaf=args.min_data_in_leaf,
        )
        # Predict raw_score=True (unbounded log-odds for binary, raw rank score for xendcg)
        p_aged = booster.predict(Xva_a_cur, num_iteration=booster.best_iteration, raw_score=True).astype(np.float32)
        p_fresh = booster.predict(Xva_f_cur, num_iteration=booster.best_iteration, raw_score=True).astype(np.float32)
        assert np.isfinite(p_aged).all() and np.isfinite(p_fresh).all()

        r_f = eval_slices(f"{full_name} [val_fresh]", p_fresh, y_va, off_va, m_va, ts_va)
        r_a = eval_slices(f"{full_name} [val_agedM]", p_aged, y_va, off_va, m_va, ts_va)
        say(f"  {full_name} aging_drop (fresh - agedM) = {r_f['all'] - r_a['all']:+.5f} | L70 drop = {r_f['l70'] - r_a['l70']:+.5f}")

        p_f_path = out_dir / f"{full_name}_val.npy"
        p_a_path = out_dir / f"{full_name}_val_agedM.npy"
        np.save(p_f_path, p_fresh)
        np.save(p_a_path, p_aged)
        booster.save_model(str(out_dir / f"{full_name}.txt"))
        saved_files.extend([str(p_f_path), str(p_a_path)])
        summary[full_name] = dict(best_iter=int(booster.best_iteration), fresh=r_f, agedM=r_a, n_cols=len(cur_names))
        trained_lgb.append((full_name, booster, col_sel))

        if use_pf:
            del Xtr_cur, Xva_a_cur, Xva_f_cur
            gc.collect()

    # 4. Optional CatBoost YetiRank (only if requested AND installed)
    cb_model = None
    if args.run_catboost:
        try:
            from catboost import CatBoostRanker, Pool
            say(f"Training optional CatBoost YetiRank ({args.name}_cb, {args.threads} threads)...")
            gid_tr = np.repeat(np.arange(len(m_tr), dtype=np.int32), m_tr)
            gid_va = np.repeat(np.arange(len(m_va), dtype=np.int32), m_va)
            p_tr = Pool(X_tr, label=y_tr, group_id=gid_tr, group_weight=w_tr_row)
            p_va = Pool(X_va_aged, label=y_va, group_id=gid_va)
            cb_model = CatBoostRanker(
                loss_function="YetiRank",
                iterations=args.trees,
                learning_rate=0.06,
                depth=7,
                l2_leaf_reg=10.0,
                border_count=128,
                metric_period=25,
                used_ram_limit="32gb",
                random_seed=args.seed + 777,
                thread_count=args.threads,
                verbose=100,
                allow_writing_files=False,
            )
            cb_model.fit(p_tr, eval_set=p_va, early_stopping_rounds=125)
            cb_a = cb_model.predict(X_va_aged).astype(np.float32)
            cb_f = cb_model.predict(X_va_fresh).astype(np.float32)
            assert np.isfinite(cb_a).all() and np.isfinite(cb_f).all()
            cb_name = f"{args.name}_cb"
            r_f = eval_slices(f"{cb_name} [val_fresh]", cb_f, y_va, off_va, m_va, ts_va)
            r_a = eval_slices(f"{cb_name} [val_agedM]", cb_a, y_va, off_va, m_va, ts_va)
            say(f"  {cb_name} aging_drop (fresh - agedM) = {r_f['all'] - r_a['all']:+.5f} | L70 drop = {r_f['l70'] - r_a['l70']:+.5f}")
            p_f_path = out_dir / f"{cb_name}_val.npy"
            p_a_path = out_dir / f"{cb_name}_val_agedM.npy"
            np.save(p_f_path, cb_f)
            np.save(p_a_path, cb_a)
            cb_model.save_model(str(out_dir / f"{cb_name}.cbm"))
            saved_files.extend([str(p_f_path), str(p_a_path)])
            summary[cb_name] = dict(fresh=r_f, agedM=r_a, n_cols=len(feat_names))
            del p_tr, p_va, gid_tr, gid_va
        except ImportError:
            say("WARNING: catboost not installed; skipping --run-catboost.")

    # Free training & val matrices BEFORE building test matrix to keep peak RAM <= 22 GB!
    del X_tr, y_tr, w_tr_row, X_va_aged, X_va_fresh
    gc.collect()

    # 5. Predict test in flat order
    say(f"Building test matrix ({test_split}, {len(test_ids):,} feeds)...")
    X_te, te_names, _, _, _, _ = build_feature_matrix(
        test_split, flat_dir, cache_dir, None, raw_dir, test_ids,
        teacher_path=(args.teacher_test or None),
        allow_missing_emb=args.allow_missing_emb,
    )
    assert te_names == feat_names, f"Feature mismatch train vs test: {set(feat_names) ^ set(te_names)}"
    say(f"X_te={X_te.shape} ({X_te.nbytes / 1e9:.2f} GB)")

    for full_name, booster, col_sel in trained_lgb:
        Xte_cur = np.ascontiguousarray(X_te[:, col_sel]) if col_sel is not None else X_te
        p_te = booster.predict(Xte_cur, num_iteration=booster.best_iteration, raw_score=True).astype(np.float32)
        assert np.isfinite(p_te).all() and len(p_te) == X_te.shape[0]
        p_t_path = out_dir / f"{full_name}_test.npy"
        np.save(p_t_path, p_te)
        saved_files.append(str(p_t_path))
        say(f"Saved {p_t_path} (shape={p_te.shape}, mean={p_te.mean():+.4f}, std={p_te.std():.4f})")
        if col_sel is not None:
            del Xte_cur

    if cb_model is not None:
        cb_name = f"{args.name}_cb"
        p_te = cb_model.predict(X_te).astype(np.float32)
        p_t_path = out_dir / f"{cb_name}_test.npy"
        np.save(p_t_path, p_te)
        saved_files.append(str(p_t_path))
        say(f"Saved {p_t_path} (shape={p_te.shape}, mean={p_te.mean():+.4f}, std={p_te.std():.4f})")

    # Save JSON summary
    sum_path = out_dir / f"{args.name}_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2))
    say(f"Summary saved to {sum_path}")

    # 6. Upload to GCS (skipped in --smoke-test)
    if args.gcs_out and not args.smoke_test:
        dst = args.gcs_out.rstrip("/") + "/"
        say(f"Uploading {len(saved_files)} prediction arrays to {dst}...")
        subprocess.run(["gcloud", "storage", "cp", *saved_files, dst], check=True)
        say("GCS upload complete!")

    say("ALL DONE!")


if __name__ == "__main__":
    main()
