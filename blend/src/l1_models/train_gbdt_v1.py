"""112-Core Full-Feature GBDT (LightGBM LambdaRank + CatBoost YetiRank) on TPU host CPU.

Supports two modes:
  1. Standalone rich GBDT (no teacher): trains on ~25M train rows (ALL exploration feeds + stratified sample)
     using ~68 high-signal dense + semantic + context + exposure + user-history similarity features.
  2. Teacher-residual / stacked GBDT (--teacher-train/val/test): adds strong OOF neural teacher logit,
     within-feed z-score & percentile rank, and optionally uses it as init_score / base feature!
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from numba import njit, prange

T0 = time.time()

CACHE_COLS = [
    "seq_cv_invd20", "seq_cv_pop", "seq_cv_norm",
    "it_hist_all_luo", "it_hist_et1_luo", "it_hist_et2_luo", "it_hist_et3_luo", "it_hist_et4_luo",
    "xp_imp_c50", "xp_cat_excess", "it_hist_to_imp",
    "sem1024_mean", "sem1024_max", "sem1024_prior",
    "sem256_mean", "sem256_max", "sem256_prior",
    "ctx_nd_hcent", "ctx_nd_knn_f1", "ctx_nd_knn_h", "ctx_nd_knn_h_dev",
    "ctx_nd_knn_u", "ctx_nd_knn_u_dev", "ctx_nd_max", "ctx_nd_top5h", "ctx_nd_top5u", "ctx_nd_ucent",
    "ctx_hn_top1w", "ctx_hn_rrw", "ctx_hn_bestrk", "ctx_hn_margin", "ctx_hn_soft05", "ctx_hn_e1_rrw",
    "ctx_hs_mutual", "ctx_hs_k128", "ctx_hs_e1", "ctx_hs_t10",
]

RANK_COLS = [
    "f1", "f2", "f3", "f4", "f5",
    "cos_user", "best_hcos", "soft_hcos", "log_cat_cnt",
    "sem1024_mean", "sem256_mean", "xp_cat_excess", "it_hist_to_imp", "seq_cv_invd20", "it_hist_all_luo",
]


def say(msg: str) -> None:
    print(f"[gbdt {(time.time() - T0) / 60:5.1f}m] {msg}", flush=True)


def ndcg_np(scores: np.ndarray, targets: np.ndarray, offsets: np.ndarray, sizes: np.ndarray) -> float:
    total = 0.0
    for off, m in zip(offsets, sizes):
        s = scores[off:off + m].astype(np.float64)
        y = targets[off:off + m].astype(np.float64)
        order = np.lexsort((y, -s))
        ranked = y[order]
        ideal = np.sort(y)[::-1]
        disc = 1.0 / np.log2(np.arange(m) + 2.0)
        denom = float(ideal @ disc)
        total += float(ranked @ disc) / denom if denom > 0 else 1.0
    return total / len(sizes)


@njit(parallel=True)
def _compute_feed_emb_feats(
    feed_ids: np.ndarray,
    cand_off: np.ndarray, cand_m: np.ndarray,
    hist_off: np.ndarray, hist_h: np.ndarray,
    out_off: np.ndarray,
    cand_eidx: np.ndarray, hist_eidx: np.ndarray,
    cand_cat: np.ndarray, hist_cat: np.ndarray,
    hist_et: np.ndarray,
    user_emb: np.ndarray, item_table: np.ndarray,
) -> np.ndarray:
    """Compute 14 high-signal user/history/category features for selected feeds in parallel (112 cores!)."""
    n_tot = int(out_off[-1] + cand_m[feed_ids[-1]]) if len(feed_ids) > 0 else 0
    out = np.zeros((n_tot, 14), dtype=np.float32)

    for fi in prange(len(feed_ids)):
        f = feed_ids[fi]
        clo = cand_off[f]
        m = cand_m[f]
        hlo = hist_off[f]
        h = min(hist_h[f], 128)
        olo = out_off[fi]

        # Normalise user embedding
        u = np.empty(128, dtype=np.float32)
        un = 0.0
        for d in range(128):
            v = float(user_emb[f, d])
            u[d] = v
            un += v * v
        un = max(np.sqrt(un), 1e-3)
        for d in range(128):
            u[d] /= un

        # Normalise up to 64 newest valid history embeddings
        nh = min(h, 64)
        H_mat = np.zeros((nh, 128), dtype=np.float32)
        H_ok = np.zeros(nh, dtype=np.bool_)
        for t in range(nh):
            ei = hist_eidx[hlo + t]
            if ei >= 0:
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

        # Category counts in history
        for j in range(m):
            c_idx = clo + j
            cat = cand_cat[c_idx]
            cat_cnt = 0
            cat_e1 = 0
            newest_cat = 256
            for t in range(h):
                if hist_cat[hlo + t] == cat:
                    cat_cnt += 1
                    if hist_et[hlo + t] == 1:
                        cat_e1 += 1
                    if newest_cat == 256:
                        newest_cat = t

            ei = cand_eidx[c_idx]
            cos_u = 0.0
            norm_c = 0.0
            no_emb = 1.0
            best = -1.5
            best8 = -1.5
            best_e1 = -1.5
            best_cat = -1.5
            sum_c = 0.0
            cnt_c = 0
            lse_sum = 0.0
            cos_newest = 0.0
            got_newest = False
            best_slot = 64

            if ei >= 0:
                c = np.empty(128, dtype=np.float32)
                cn = 0.0
                for d in range(128):
                    v = float(item_table[ei, d])
                    c[d] = v
                    cn += v * v
                if cn > 1e-6:
                    no_emb = 0.0
                    norm_c = np.log1p(np.sqrt(cn))
                    inv = 1.0 / np.sqrt(cn)
                    dot = 0.0
                    for d in range(128):
                        c[d] *= inv
                        dot += c[d] * u[d]
                    cos_u = dot

                    # Cosine vs newest 64 history items
                    for t in range(nh):
                        if not H_ok[t]:
                            continue
                        cs = 0.0
                        for d in range(128):
                            cs += c[d] * H_mat[t, d]
                        if not got_newest:
                            cos_newest = cs
                            got_newest = True
                        if cs > best:
                            best = cs
                            best_slot = t
                        if t < 8 and cs > best8:
                            best8 = cs
                        if hist_et[hlo + t] == 1 and cs > best_e1:
                            best_e1 = cs
                        if hist_cat[hlo + t] == cat and cs > best_cat:
                            best_cat = cs
                        sum_c += cs
                        cnt_c += 1
                        lse_sum += np.exp(5.0 * cs)

            soft_max = (np.log(lse_sum / max(cnt_c, 1)) / 5.0) if cnt_c > 0 else -1.5
            mean_c = (sum_c / cnt_c) if cnt_c > 0 else 0.0
            ri = (soft_max - cos_newest) if got_newest else 0.0

            r = olo + j
            out[r, 0] = cos_u
            out[r, 1] = norm_c
            out[r, 2] = no_emb
            out[r, 3] = best
            out[r, 4] = best8
            out[r, 5] = best_e1
            out[r, 6] = best_cat
            out[r, 7] = mean_c
            out[r, 8] = soft_max
            out[r, 9] = ri
            out[r, 10] = 1.0 / (1.0 + best_slot) if cnt_c > 0 else 0.0
            out[r, 11] = np.log1p(float(cat_cnt))
            out[r, 12] = np.log1p(float(cat_e1))
            out[r, 13] = (1.0 / (1.0 + newest_cat)) if newest_cat < 256 else 0.0
    return out


@njit(parallel=True)
def _add_feed_z_and_rank(X: np.ndarray, col_indices: np.ndarray, out_off: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Compute within-feed z-score and percentile rank for selected columns."""
    n_rows = X.shape[0]
    n_c = len(col_indices)
    Z = np.empty((n_rows, 2 * n_c), dtype=np.float32)
    for fi in prange(len(sizes)):
        lo = out_off[fi]
        m = sizes[fi]
        hi = lo + m
        denom_r = max(float(m - 1), 1.0)
        for ci in range(n_c):
            col = col_indices[ci]
            s = 0.0
            for i in range(lo, hi):
                s += X[i, col]
            mu = s / m
            v = 0.0
            for i in range(lo, hi):
                d = X[i, col] - mu
                v += d * d
            sd = np.sqrt(v / m) + 1e-4
            for i in range(lo, hi):
                xi = X[i, col]
                Z[i, 2 * ci] = (xi - mu) / sd
                below = 0
                eq = -1
                for j in range(lo, hi):
                    xj = X[j, col]
                    if xj < xi:
                        below += 1
                    elif xj == xi:
                        eq += 1
                Z[i, 2 * ci + 1] = (below + 0.5 * eq) / denom_r
    return Z


def build_feature_matrix(
    split: str, root: Path, feed_ids: np.ndarray, teacher_path: str | None = None
) -> tuple[np.ndarray, list[str], np.ndarray | None, np.ndarray, np.ndarray, np.ndarray | None]:
    fd = root / "hv/flat" / split
    cd = root / "hv/feature_cache" / split
    ed = root / "avito/competition" / split / "item_embeddings"

    feeds = pl.read_parquet(fd / "feeds.parquet")
    cand_off = feeds["cand_off"].to_numpy().astype(np.int64)
    cand_m = feeds["M"].to_numpy().astype(np.int64)
    hist_off = feeds["hist_off"].to_numpy().astype(np.int64)
    hist_h = feeds["H"].to_numpy().astype(np.int64)
    uid = feeds["user_id"].to_numpy().astype(np.int64)

    sel_m = cand_m[feed_ids]
    out_off = np.r_[0, np.cumsum(sel_m)[:-1]].astype(np.int64)
    n_rows = int(sel_m.sum())

    # Flat row indices for selected feeds
    rows = np.empty(n_rows, dtype=np.int64)
    cur = 0
    for f, m in zip(feed_ids, sel_m):
        c0 = cand_off[f]
        rows[cur:cur + m] = np.arange(c0, c0 + m, dtype=np.int64)
        cur += m

    # Base numeric + feed context
    f_cols = [np.load(fd / f"cand_f{k}.npy", mmap_mode="r")[rows].astype(np.float32) for k in range(1, 6)]
    cand_cat = np.load(fd / "cand_category_id.npy", mmap_mode="r")
    f_cat = cand_cat[rows].astype(np.float32)
    f_logm = np.repeat(np.log(sel_m.astype(np.float32)), sel_m)
    f_logh = np.repeat(np.log1p(hist_h[feed_ids].astype(np.float32)), sel_m)
    f_anon = np.repeat((uid[feed_ids] == 0).astype(np.float32), sel_m)

    # Embedding & history features (14 cols)
    meta = json.loads((ed / "data.meta").read_text())
    item_table = np.memmap(ed / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]), order=meta["order"])
    emb_f = _compute_feed_emb_feats(
        feed_ids.astype(np.int64), cand_off, cand_m, hist_off, hist_h, out_off,
        np.load(fd / "cand_emb_idx.npy", mmap_mode="r"),
        np.load(fd / "hist_emb_idx.npy", mmap_mode="r"),
        cand_cat,
        np.load(fd / "hist_category_id.npy", mmap_mode="r"),
        np.load(fd / "hist_event_type.npy", mmap_mode="r"),
        np.load(fd / "user_emb.npy", mmap_mode="r"),
        item_table,
    )

    # Pre-computed cache features
    cache_arrs = []
    cache_names = []
    for col in CACHE_COLS:
        p = cd / f"{col}.npy"
        if p.exists():
            arr = np.load(p, mmap_mode="r")[rows].astype(np.float32)
            cache_arrs.append(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0))
            cache_names.append(col)

    names = ["f1", "f2", "f3", "f4", "f5", "cat", "log_m", "log_h", "is_anon",
             "cos_user", "norm_c", "no_emb", "best_hcos", "best8_hcos", "best_e1_hcos", "best_cat_hcos",
             "mean_hcos", "soft_hcos", "return_intent", "best_slot_rec", "log_cat_cnt", "log_cat_e1", "newest_cat_rec",
             *cache_names]
    parts = [*f_cols, f_cat, f_logm, f_logh, f_anon, *[emb_f[:, j] for j in range(14)], *cache_arrs]

    teacher_arr = None
    if teacher_path:
        teacher_arr = np.load(teacher_path, mmap_mode="r")[rows].astype(np.float32)
        parts.append(teacher_arr)
        names.append("teacher_score")

    X_base = np.column_stack(parts).astype(np.float32)

    # Add within-feed z-score and rank for key columns (+ teacher if present)
    rcols = [names.index(c) for c in RANK_COLS if c in names]
    if "teacher_score" in names:
        rcols.append(names.index("teacher_score"))
    Z = _add_feed_z_and_rank(X_base, np.array(rcols, dtype=np.int64), out_off, sel_m)
    for idx in rcols:
        names.extend([f"{names[idx]}_z", f"{names[idx]}_rk"])
    X = np.hstack([X_base, Z]).astype(np.float32)

    y = np.load(fd / "cand_target.npy", mmap_mode="r")[rows].astype(np.float32) if (fd / "cand_target.npy").exists() else None
    return X, names, y, sel_m, out_off, teacher_arr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--out-dir", default="./outputs")
    ap.add_argument("--gcs-out", default="")
    ap.add_argument("--n-train-feeds", type=int, default=260_000)
    ap.add_argument("--threads", type=int, default=96)
    ap.add_argument("--trees", type=int, default=1400)
    ap.add_argument("--objective", default="xendcg", choices=["xendcg", "lambdarank", "binary"])
    ap.add_argument("--lr", type=float, default=0.035)
    ap.add_argument("--teacher-train", default="")
    ap.add_argument("--teacher-val", default="")
    ap.add_argument("--teacher-test", default="")
    ap.add_argument("--run-catboost", action="store_true")
    args = ap.parse_args()

    root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Select training feeds: ALL exploration-like feeds (p_random > 0.5) + stratified sample of prod feeds!
    tr_feeds_df = pl.read_parquet(root / "hv/flat/train/feeds.parquet")
    n_tr = len(tr_feeds_df)
    tr_y = np.load(root / "hv/flat/train/cand_target.npy", mmap_mode="r")
    tr_m = tr_feeds_df["M"].to_numpy().astype(np.int64)
    tr_off = tr_feeds_df["cand_off"].to_numpy().astype(np.int64)
    has_click = np.add.reduceat(tr_y.astype(np.int32), tr_off) > 0

    expl = np.nan_to_num(np.load(root / "hv/exploration/train_prandom.npz")["p_random"].astype(np.float32), nan=0.0)
    expl[tr_m < 50] = 0.0

    rng = np.random.default_rng(42)
    expl_ids = np.flatnonzero((expl > 0.5) & has_click)
    prod_ids = np.flatnonzero((expl <= 0.5) & has_click)
    n_prod = max(0, args.n_train_feeds - len(expl_ids))
    sel_prod = rng.choice(prod_ids, min(n_prod, len(prod_ids)), replace=False)
    tr_sel = np.sort(np.concatenate([expl_ids, sel_prod]))
    # Upweight exploration feeds 3x to match val/test random-order distribution!
    tr_feed_w = np.where(expl[tr_sel] > 0.5, 3.0, 1.0).astype(np.float32)
    say(f"Selected {len(tr_sel):,} train feeds ({len(expl_ids):,} exploration + {len(sel_prod):,} prod)")

    say("Building train matrix...")
    X_tr, feat_names, y_tr, m_tr, _, t_tr = build_feature_matrix("train", root, tr_sel, args.teacher_train or None)
    say(f"X_tr={X_tr.shape} ({X_tr.nbytes / 1e9:.2f} GB)")

    val_df = pl.read_parquet(root / "hv/flat/val/feeds.parquet")
    val_ids = np.arange(len(val_df), dtype=np.int64)
    X_va, _, y_va, m_va, off_va, t_va = build_feature_matrix("val", root, val_ids, args.teacher_val or None)
    say(f"X_va={X_va.shape}")

    # LightGBM Ranker / Binary
    say(f"Training LightGBM ({args.objective}, {args.trees} trees, {args.threads} threads)...")
    if args.objective == "binary":
        ds_tr = lgb.Dataset(X_tr, label=y_tr, weight=np.repeat(tr_feed_w, m_tr),
                            feature_name=feat_names, free_raw_data=False)
        ds_va = lgb.Dataset(X_va, label=y_va, feature_name=feat_names, reference=ds_tr, free_raw_data=False)
        lgb_params = dict(
            objective="binary",
            metric="auc",
            learning_rate=args.lr,
            num_leaves=127,
            min_data_in_leaf=1500,
            feature_fraction=0.65,
            bagging_fraction=0.8,
            bagging_freq=1,
            lambda_l2=20.0,
            max_bin=127,
            num_threads=args.threads,
            verbose=-1,
            seed=42,
        )
    else:
        ds_tr = lgb.Dataset(X_tr, label=y_tr, group=m_tr, weight=np.repeat(tr_feed_w, m_tr),
                            feature_name=feat_names, free_raw_data=False)
        ds_va = lgb.Dataset(X_va, label=y_va, group=m_va, feature_name=feat_names, reference=ds_tr, free_raw_data=False)
        lgb_params = dict(
            objective=args.objective,
            metric="ndcg",
            ndcg_eval_at=[10, 50, 100],
            learning_rate=args.lr,
            num_leaves=127,
            min_data_in_leaf=1500,
            feature_fraction=0.65,
            bagging_fraction=0.8,
            bagging_freq=1,
            lambda_l2=20.0,
            max_bin=127,
            num_threads=args.threads,
            verbose=-1,
            seed=42,
        )
        if args.objective == "lambdarank":
            lgb_params["lambdarank_truncation_level"] = 50
    model = lgb.train(
        lgb_params, ds_tr, num_boost_round=args.trees,
        valid_sets=[ds_va],
        callbacks=[lgb.log_evaluation(100), lgb.early_stopping(150, verbose=True)],
    )
    va_pred = model.predict(X_va, num_iteration=model.best_iteration).astype(np.float32)
    vnd = ndcg_np(va_pred, y_va, off_va, m_va)
    say(f"LightGBM BEST iter={model.best_iteration} | val_ndcg (all 14423) = {vnd:.5f}")
    imp = model.feature_importance("gain")
    say("Top-15 gain: " + ", ".join(f"{feat_names[i]}={imp[i]/imp.sum():.3f}" for i in np.argsort(-imp)[:15]))

    np.save(out_dir / f"{args.name}_lgb_val.npy", va_pred)
    model.save_model(str(out_dir / f"{args.name}_lgb.txt"))

    test_df = pl.read_parquet(root / "hv/flat/test/feeds.parquet")
    test_ids = np.arange(len(test_df), dtype=np.int64)
    X_te, _, _, _, _, _ = build_feature_matrix("test", root, test_ids, args.teacher_test or None)
    te_pred = model.predict(X_te, num_iteration=model.best_iteration).astype(np.float32)
    np.save(out_dir / f"{args.name}_lgb_test.npy", te_pred)
    say(f"Saved {args.name}_lgb_{{val,test}}.npy")

    if args.run_catboost:
        from catboost import CatBoostRanker, Pool
        say(f"Training CatBoost YetiRank on {args.threads} cores...")
        gid_tr = np.repeat(np.arange(len(m_tr), dtype=np.int32), m_tr)
        gid_va = np.repeat(np.arange(len(m_va), dtype=np.int32), m_va)
        p_tr = Pool(X_tr, label=y_tr, group_id=gid_tr, group_weight=np.repeat(tr_feed_w, m_tr))
        p_va = Pool(X_va, label=y_va, group_id=gid_va)
        cb = CatBoostRanker(
            loss_function="YetiRank",
            iterations=1500,
            learning_rate=0.06,
            depth=7,
            l2_leaf_reg=10.0,
            random_seed=42,
            thread_count=args.threads,
            verbose=100,
        )
        cb.fit(p_tr, eval_set=p_va, early_stopping_rounds=120)
        cb_va = cb.predict(X_va).astype(np.float32)
        cb_vnd = ndcg_np(cb_va, y_va, off_va, m_va)
        say(f"CatBoost YetiRank val_ndcg (all 14423) = {cb_vnd:.5f}")
        np.save(out_dir / f"{args.name}_cb_val.npy", cb_va)
        cb_te = cb.predict(X_te).astype(np.float32)
        np.save(out_dir / f"{args.name}_cb_test.npy", cb_te)
        cb.save_model(str(out_dir / f"{args.name}_cb.cbm"))
        say(f"Saved {args.name}_cb_{{val,test}}.npy")

    if args.gcs_out:
        files = [str(out_dir / f"{args.name}_lgb_val.npy"), str(out_dir / f"{args.name}_lgb_test.npy")]
        if args.run_catboost:
            files += [str(out_dir / f"{args.name}_cb_val.npy"), str(out_dir / f"{args.name}_cb_test.npy")]
        subprocess.run(["gcloud", "storage", "cp", *files, args.gcs_out.rstrip("/") + "/"], check=False)
        say(f"Uploaded GBDT predictions to {args.gcs_out}")


if __name__ == "__main__":
    main()
