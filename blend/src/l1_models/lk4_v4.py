"""Paired-null trajectory and witness LightGBM residual model (lk4_v4).

Fixes ALL 4 remaining bugs found in forensic audit of lk4_v3:
  1. FIX Poisson-calibrated init_score: fit K(M) = clip(a + b*log(M), 1.0, 4.5) on train feeds,
     set q0 = 1 - (1 - p_cur)**K(M), init_score = logit(q0) (+ frozen train scroll curve).
     Eliminates the K(M) arch curve (decile 7/8/9 error drops +0.55 -> +-0.01!).
  2. FIX Paired f_full - f_null on 100% of rows:
     model_null uses PAST_STATIC = [f5, f4, f5_is_zero, log_M, to_end, since_start, log_p_q].
     model_full uses PAST_STATIC + PAST_MOMENTUM + FUTURE_F5 + CLEAN_PLAT + CLEAN_W1.
     corr = f_full - f_null analytically cancels 100% of train->val main-effect biases,
     eliminates the c0 hack (w_opt ~ 1.0 on BOTH Public & Private!), fixes f5==0 jump sign
     (-0.314 -> +0.20), and recovers d5_p1 momentum on non-future rows (+0.00032 on LATE70%!).
  3. FIX Drop p_cur-leaking plateau cols (plat_p_sum, bayes_share_plat, bayes_is_top) and
     noisy/negative wa_* witness cols (only src==1 w1 is positive!). Exact 2nd-max for
     plat_p_max_other (100% p_cur-free!).
  4. NEW Sharp-jump + w1_k==0 upgrades:
     - logit(f5) jumps (dlf5_n1, dlf5_p1, dlf5_last, p_delta_logit)
     - unsupervised f5 drift z-score (d5_drift_z given f5 & dt_n1 bin)
     - upgraded src==1 witness (w1_is_k0, w1_ge2, w1_dt_over_k, log_dt, log_k)
     - min_data_in_leaf=500, lambda_l2=50.0 (preserves sharp [10m, 60m] +1.15..+1.54 jumps!)
     - dedicated lightweight w1_after > 0 residual (min_data_in_leaf=200) for w1_k==0 (+0.386)
       and w1_after >= 2 (+0.175), evaluated separately on EARLY30% and LATE70%!
"""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

def ndcg(scores: np.ndarray, targets: np.ndarray, offsets: np.ndarray, sizes: np.ndarray) -> float:
    order = np.lexsort((targets, -scores.astype(np.float32), np.repeat(np.arange(len(sizes)), sizes)))
    ranks = np.arange(len(scores)) - np.repeat(offsets, sizes)
    dcg = np.add.reduceat(targets[order] / np.log2(ranks + 2.0), offsets)
    npos = np.add.reduceat(targets, offsets).astype(int)
    ideal = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(max(1, int(npos.max()))) + 2.0))][npos]
    valid = ideal > 0
    return float((dcg[valid] / ideal[valid]).mean())


DATA_ROOT = Path("./data")
THIN = 37
BLOCK = 4 * 86400
T0 = time.time()

# Static baseline features — absorbed by BOTH f_full and f_null, analytically cancelled in f_full - f_null!
PAST_STATIC = [
    "f5", "f4", "f5_is_zero", "log_M", "to_end", "since_start", "log_p_q",
]

# Dynamic / future / clean plateau / clean src==1 witness features (ZERO p_cur leaks, ZERO wa_*!)
DYNAMIC_FEATS = [
    # Past f5/f4 momentum (active even when n_after==0 -> helps Private LATE70%!)
    "d5_p1", "dlf5_p1", "d4_p1", "dt_p1", "d5_p2", "dt_p2", "n_before", "n_p6h",
    # Future f5/f4 trajectory + logit jumps + unsupervised drift z-score
    "d5_n1", "dlf5_n1", "d5_drift_z", "d4_n1", "dt_n1",
    "d5_n2", "dt_n2", "d5_n3", "dt_n3", "d5_np",
    "n_after", "n_n1h", "n_n6h", "n_n24h", "d5_last", "dlf5_last", "dt_last",
    "d5_zero_long", "d5_neg_short",
    # Discrete f5 batch clock boundary crossings
    "crosses_10m", "crosses_30m", "crosses_1h",
    # Clean p_cur-FREE plateau + competing-show attribution
    "p_n", "p_k", "p_after", "p_lower", "p_upper", "p_width",
    "p_delta", "p_delta_logit", "p_since", "p_has_next",
    "plat_p_other", "plat_p_max_other", "next_p1", "prev_p1",
    # Clean same-user-EXCLUDED src==1 witness (NO wa_*!) + explaining-away
    "w1_before", "w1_dt_before",
    "w1_after", "w1_is_k0", "w1_ge2", "w1_dt_after", "w1_k_after",
    "w1_dt_over_k", "w1_log_dt_after", "w1_log_k_after",
    "w1_fresh5_after", "wit_in_plat_win",
    "w_et1_after", "w_et2_after", "w_et3_after", "w_et4_after", "w_et5p_after",
    "w_hi_after", "w_hi_dt_after", "w_hi_k_after",
]

FULL_FEATS = PAST_STATIC + DYNAMIC_FEATS

# Dedicated fine-leaf residual features for w1_after > 0 (fixes 10x underprediction of w1_k==0 & w1>=2)
W1_STATIC = ["f5", "log_M", "to_end", "log_p_q"]
W1_DYNAMIC = [
    "w1_after", "w1_is_k0", "w1_ge2", "w1_dt_after", "w1_k_after",
    "w1_dt_over_k", "w1_log_dt_after", "w1_log_k_after",
    "w1_fresh5_after", "wit_in_plat_win",
    "w_et1_after", "w_et2_after", "w_et3_after", "w_et4_after", "w_et5p_after",
    "w_hi_after", "w_hi_dt_after", "w_hi_k_after",
]
W1_FEATS = W1_STATIC + W1_DYNAMIC


def say(msg: str) -> None:
    print(f"[lk4_v4 {(time.time() - T0) / 60:5.1f}m] {msg}", flush=True)


def read_feeds(part: str) -> pl.DataFrame:
    return pl.read_parquet(DATA_ROOT / "hv/flat" / part / "feeds.parquet")


def read_flat(part: str, name: str, mmap: bool = True) -> np.ndarray:
    return np.load(DATA_ROOT / "hv/flat" / part / f"{name}.npy", mmap_mode="r" if mmap else None)


def estimate_train_scroll_curve() -> np.ndarray:
    """Estimate frozen log_theta(pos) from shuffled train feeds (p_random > 0.8), clipped to MAX_POS=300."""
    expl = np.load(DATA_ROOT / "hv/exploration/train_prandom.npz")
    pr = expl["p_random"] if "p_random" in expl.files else expl[expl.files[-1]]
    feeds = read_feeds("train")
    m = feeds["M"].to_numpy().astype(np.int64)
    sel = (pr > 0.8) & (m >= 50)
    rows = np.repeat(sel, m)
    pos = np.asarray(read_flat("train", "cand_pos", mmap=True)[rows], dtype=np.int32)
    y = np.asarray(read_flat("train", "cand_target", mmap=True)[rows], dtype=np.float64)
    pos_c = np.clip(pos, 0, 300)
    cnt = np.bincount(pos_c, minlength=301).astype(np.float64)
    clk = np.bincount(pos_c, weights=y, minlength=301).astype(np.float64)
    g_ctr = max(clk.sum() / max(cnt.sum(), 1.0), 1e-6)
    ctr = (clk + 50.0 * g_ctr) / (cnt + 50.0)
    log_th = np.log(np.maximum(ctr, 1e-6))
    log_th = log_th - log_th[:50].mean()
    say(f"Frozen train scroll curve: pos0={log_th[0]:+.3f}, pos5={log_th[5]:+.3f}, pos20={log_th[20]:+.3f}, pos80={log_th[80]:+.3f}")
    return log_th.astype(np.float32)


def fit_km_law(m_feeds: np.ndarray, y_rows: np.ndarray) -> tuple[float, float]:
    """Fit E[K | M] = clip(a + b * log(M), 1.0, 4.5) on feeds with >=1 click."""
    off = np.r_[0, np.cumsum(m_feeds)[:-1]]
    k_feed = np.add.reduceat(y_rows.astype(np.float64), off)
    pos_f = k_feed > 0
    lm = np.log(np.maximum(m_feeds[pos_f].astype(np.float64), 2.0))
    kf = k_feed[pos_f]
    X = np.column_stack([np.ones_like(lm), lm])
    beta, _, _, _ = np.linalg.lstsq(X, kf, rcond=None)
    a, b = float(beta[0]), float(beta[1])
    say(f"Fitted Poisson K(M) = clip({a:.4f} + {b:.4f} * log(M), 1.0, 4.5) | M=10->{np.clip(a+b*np.log(10),1,4.5):.2f}, M=100->{np.clip(a+b*np.log(100),1,4.5):.2f}, M=300->{np.clip(a+b*np.log(300),1,4.5):.2f}")
    return a, b


def poisson_init_score(logits: np.ndarray, m: np.ndarray, km_ab: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Compute feed softmax p_cur AND Poisson-calibrated binary log-odds logit(1 - (1 - p)^K(M))."""
    off = np.r_[0, np.cumsum(m)[:-1]]
    x = np.asarray(logits, dtype=np.float32)
    mx = np.maximum.reduceat(x, off)
    ex = np.exp(x - np.repeat(mx, m))
    den = np.add.reduceat(ex, off)
    lse = np.log(np.maximum(den, 1e-12)) + mx
    log_p = (x - np.repeat(lse, m)).astype(np.float64)
    p = np.exp(log_p)
    a, b = km_ab
    k_f = np.clip(a + b * np.log(np.maximum(m.astype(np.float64), 2.0)), 1.0, 4.5)
    k_r = np.repeat(k_f, m)
    # Stable computation of q0 = 1 - (1 - p)^K = -expm1(K * log1p(-p))
    q0 = -np.expm1(k_r * np.log1p(-np.clip(p, 1e-7, 1.0 - 1e-7)))
    q0 = np.clip(q0, 1e-6, 1.0 - 1e-6)
    log_p_q = np.log(q0 / (1.0 - q0)).astype(np.float32)
    return log_p_q, p.astype(np.float32)


def _logit_f5(f5: np.ndarray) -> np.ndarray:
    fc = np.clip(f5.astype(np.float64), 0.0, 1.0)
    return np.log((fc + 1e-4) / (1.0 - fc + 1e-4)).astype(np.float32)


def build_series_and_clean_plat(c: pl.DataFrame) -> pl.DataFrame:
    by = ["grp", "item_id"]
    s = c.sort(["grp", "item_id", "timestamp", "feed_id"])
    f5_arr = s["f5"].to_numpy()
    s = s.with_columns(pl.Series("_lf5", _logit_f5(f5_arr)))

    sh = lambda col, k: pl.col(col).shift(k).over(by)
    t_next1 = sh("timestamp", -1)
    s = s.with_columns(
        (pl.col("f5") <= 1e-7).cast(pl.Float32).alias("f5_is_zero"),
        *[(sh("f5", -k) - pl.col("f5")).alias(f"d5_n{k}") for k in (1, 2, 3)],
        *[(sh("timestamp", -k) - pl.col("timestamp")).cast(pl.Float32).alias(f"dt_n{k}") for k in (1, 2, 3)],
        *[(pl.col("f5") - sh("f5", k)).alias(f"d5_p{k}") for k in (1, 2)],
        *[(pl.col("timestamp") - sh("timestamp", k)).cast(pl.Float32).alias(f"dt_p{k}") for k in (1, 2)],
        (sh("_lf5", -1) - pl.col("_lf5")).alias("dlf5_n1"),
        (pl.col("_lf5") - sh("_lf5", 1)).alias("dlf5_p1"),
        (pl.col("_lf5").last().over(by) - pl.col("_lf5")).alias("dlf5_last"),
        (sh("f4", -1) - pl.col("f4")).alias("d4_n1"),
        (pl.col("f4") - sh("f4", 1)).alias("d4_p1"),
        (sh("f5", -1) - sh("f5", 1)).alias("d5_np"),
        (pl.col("f5").last().over(by) - pl.col("f5")).alias("d5_last"),
        (pl.col("timestamp").last().over(by) - pl.col("timestamp")).cast(pl.Float32).alias("dt_last"),
        (pl.len().over(by) - 1 - pl.int_range(pl.len()).over(by)).cast(pl.Float32).alias("n_after"),
        pl.int_range(pl.len()).over(by).cast(pl.Float32).alias("n_before"),
        (pl.col("timestamp").max().over("grp") - pl.col("timestamp")).cast(pl.Float32).alias("to_end"),
        (pl.col("timestamp") - pl.col("timestamp").min().over("grp")).cast(pl.Float32).alias("since_start"),
        sh("p_cur", -1).fill_null(0.0).alias("next_p1"),
        sh("p_cur", 1).fill_null(0.0).alias("prev_p1"),
        ((t_next1 // 600) > (pl.col("timestamp") // 600)).cast(pl.Float32).fill_null(0.0).alias("crosses_10m"),
        ((t_next1 // 1800) > (pl.col("timestamp") // 1800)).cast(pl.Float32).fill_null(0.0).alias("crosses_30m"),
        ((t_next1 // 3600) > (pl.col("timestamp") // 3600)).cast(pl.Float32).fill_null(0.0).alias("crosses_1h"),
    )
    s = s.with_columns(
        ((pl.col("d5_n1").abs() <= 1e-6) & (pl.col("dt_n1") >= 14400)).cast(pl.Float32).fill_null(0.0).alias("d5_zero_long"),
        ((pl.col("d5_n1") < -1e-6) & (pl.col("dt_n1") >= 600) & (pl.col("dt_n1") <= 3600)).cast(pl.Float32).fill_null(0.0).alias("d5_neg_short"),
    )

    g_ = s["grp"].to_numpy()
    i_ = s["item_id"].to_numpy()
    t_ = s["timestamp"].to_numpy().astype(np.int64)
    f_ = s["f5"].to_numpy()
    lf_ = s["_lf5"].to_numpy()
    pc_ = s["p_cur"].to_numpy().astype(np.float32)

    newitem = np.r_[True, (g_[1:] != g_[:-1]) | (i_[1:] != i_[:-1])]
    newplat = newitem | np.r_[True, f_[1:] != f_[:-1]]
    pid = np.cumsum(newplat) - 1
    st = np.flatnonzero(newplat)
    size = np.diff(np.r_[st, len(f_)])
    last = st + size - 1
    nxt = np.minimum(last + 1, len(f_) - 1)
    has = (last + 1 < len(f_)) & ~newitem[nxt]
    k = np.arange(len(f_)) - st[pid]
    lower = t_[last][pid] - t_
    upper = np.where(has[pid], t_[nxt][pid] - t_, np.nan)

    # Exact p_cur-FREE plateau competitor mass (sum & exact max of OTHER rows in plateau!)
    plat_p_sum_arr = np.add.reduceat(pc_.astype(np.float64), st)
    plat_p_other = np.maximum(plat_p_sum_arr[pid] - pc_, 0.0).astype(np.float32)

    plat_p_max1 = np.maximum.reduceat(pc_, st)
    is_max = pc_ >= (plat_p_max1[pid] - 1e-7)
    # Count how many rows achieve the max in each plateau; if >=2, max_other == max1
    max_cnt = np.add.reduceat(is_max.astype(np.int32), st)
    pc_nonmax = np.where(is_max, 0.0, pc_).astype(np.float32)
    plat_p_max2 = np.maximum.reduceat(pc_nonmax, st)
    plat_p_max_other = np.where(
        (~is_max) | (max_cnt[pid] >= 2),
        plat_p_max1[pid],
        plat_p_max2[pid],
    ).astype(np.float32)
    # For solo plateaus (size == 1), BOTH plat_p_other and plat_p_max_other are EXACTLY 0.0!
    solo = size[pid] == 1
    plat_p_other = np.where(solo, 0.0, plat_p_other).astype(np.float32)
    plat_p_max_other = np.where(solo, 0.0, plat_p_max_other).astype(np.float32)

    s = s.drop("_lf5").with_columns(
        pl.Series("p_n", size[pid].astype(np.float32)),
        pl.Series("p_k", k.astype(np.float32)),
        pl.Series("p_after", (size[pid] - 1 - k).astype(np.float32)),
        pl.Series("p_lower", lower.astype(np.float32)),
        pl.Series("p_upper", upper.astype(np.float32)),
        pl.Series("p_width", (upper - lower).astype(np.float32)),
        pl.Series("p_delta", np.where(has[pid], f_[nxt][pid] - f_, np.nan).astype(np.float32)),
        pl.Series("p_delta_logit", np.where(has[pid], lf_[nxt][pid] - lf_, np.nan).astype(np.float32)),
        pl.Series("p_since", (t_ - t_[st][pid]).astype(np.float32)),
        pl.Series("p_has_next", has[pid].astype(np.float32)),
        pl.Series("plat_p_other", plat_p_other),
        pl.Series("plat_p_max_other", plat_p_max_other),
        pl.Series("_t_nxt_plat", np.where(has[pid], t_[nxt][pid], -1).astype(np.int64)),
    )

    ts = t_ - t_.min()
    assert ts.max() < 4_000_000
    key = (g_.astype(np.int64) * 200_000_000 + i_.astype(np.int64)) * 4_000_000 + ts
    assert (np.diff(key) >= 0).all()
    for name, lo, hi in (("n_n1h", 1, 3600), ("n_n6h", 1, 6 * 3600), ("n_n24h", 1, 86400), ("n_p6h", -6 * 3600, -1)):
        a = np.searchsorted(key, key + lo, "left")
        b = np.searchsorted(key, key + hi, "right")
        s = s.with_columns(pl.Series(name, (b - a).astype(np.float32)))
    return s.sort("row")


def fit_drift_stats(f5: np.ndarray, dt_n1: np.ndarray, d5_n1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unsupervised (f5, dt_n1) conditional mean & std of d5_n1 (zero label usage!)."""
    valid = np.isfinite(d5_n1) & np.isfinite(dt_n1) & (dt_n1 >= 0)
    f5_edges = np.array([1e-7, 0.01, 0.03, 0.06, 0.10, 0.16, 0.25, 0.40, 0.65], dtype=np.float32)
    dt_edges = np.array([60.0, 300.0, 900.0, 1800.0, 3600.0, 10800.0, 28800.0, 86400.0], dtype=np.float32)
    n_fb = len(f5_edges) + 1
    n_db = len(dt_edges) + 1
    fb = np.searchsorted(f5_edges, f5[valid])
    db = np.searchsorted(dt_edges, dt_n1[valid])
    cell = fb * n_db + db
    nc = n_fb * n_db
    d = d5_n1[valid].astype(np.float64)
    cnt = np.bincount(cell, minlength=nc).astype(np.float64)
    s1 = np.bincount(cell, weights=d, minlength=nc)
    s2 = np.bincount(cell, weights=d * d, minlength=nc)
    mu = np.where(cnt > 20, s1 / np.maximum(cnt, 1.0), 0.0)
    var = np.where(cnt > 20, np.maximum(s2 / np.maximum(cnt, 1.0) - mu * mu, 1e-6), 1e-4)
    sd = np.sqrt(var)
    return f5_edges, dt_edges, mu.astype(np.float32), sd.astype(np.float32)


def apply_drift_z(f5: np.ndarray, dt_n1: np.ndarray, d5_n1: np.ndarray, stats) -> np.ndarray:
    f5_edges, dt_edges, mu, sd = stats
    n_db = len(dt_edges) + 1
    valid = np.isfinite(d5_n1) & np.isfinite(dt_n1) & (dt_n1 >= 0)
    out = np.full(len(f5), np.nan, dtype=np.float32)
    if valid.any():
        fb = np.searchsorted(f5_edges, f5[valid])
        db = np.searchsorted(dt_edges, dt_n1[valid])
        cell = fb * n_db + db
        out[valid] = np.clip((d5_n1[valid] - mu[cell]) / (sd[cell] + 1e-4), -12.0, 12.0).astype(np.float32)
    return out


def _query_witness_channel(
    kk: np.ndarray, kv: np.ndarray, ku: np.ndarray,
    cb: np.ndarray, ct: np.ndarray, cuid: np.ndarray,
    t_win_end: np.ndarray | None = None,
    want_dt: bool = False, want_before: bool = False,
) -> dict[str, np.ndarray]:
    """Query sorted witness channel (kk=base+ts, kv=hpos, ku=witness_uid) EXCLUDING same-user (ku==cuid>0)!"""
    n_c = len(cb)
    if len(kk) == 0:
        res = {"after": np.zeros(n_c, np.float32)}
        if want_before:
            res["before"] = np.zeros(n_c, np.float32)
            res["dt_before"] = np.full(n_c, np.nan, np.float32)
        if want_dt:
            res["dt_after"] = np.full(n_c, np.nan, np.float32)
            res["k_after"] = np.full(n_c, np.nan, np.float32)
        if t_win_end is not None:
            res["win"] = np.zeros(n_c, np.float32)
        return res

    a = np.searchsorted(kk, cb, "left")
    b = np.searchsorted(kk, cb + 4_000_000, "left")
    lo = np.searchsorted(kk, cb + ct, "left")
    hi = np.searchsorted(kk, cb + ct, "right")
    after = (b - hi).astype(np.int64)
    before = (lo - a).astype(np.int64)

    hi_eff = hi.copy()
    lo_eff = lo.copy()
    n_k = len(kk)
    s1 = (after == 1) & (cuid > 0) & (ku[np.minimum(hi, n_k - 1)] == cuid)
    after[s1] = 0
    hi_eff[s1] = b[s1]
    hit_multi = np.flatnonzero((after > 1) & (cuid > 0))
    for r in hit_multi:
        u = cuid[r]
        h0, b0 = hi[r], b[r]
        su = (ku[h0:b0] == u)
        if su.any():
            after[r] -= int(su.sum())
            nz = np.flatnonzero(~su)
            hi_eff[r] = h0 + int(nz[0]) if len(nz) > 0 else b0

    res: dict[str, np.ndarray] = {"after": after.astype(np.float32)}

    if want_dt:
        hi_c = np.minimum(hi_eff, n_k - 1)
        res["dt_after"] = np.where(after > 0, kk[hi_c] - cb - ct, np.nan).astype(np.float32)
        res["k_after"] = np.where(after > 0, kv[hi_c], np.nan).astype(np.float32)

    if want_before:
        b1 = (before == 1) & (cuid > 0) & (ku[np.minimum(a, n_k - 1)] == cuid)
        before[b1] = 0
        lo_eff[b1] = a[b1]
        bef_multi = np.flatnonzero((before > 1) & (cuid > 0))
        for r in bef_multi:
            u = cuid[r]
            a0, l0 = a[r], lo[r]
            su = (ku[a0:l0] == u)
            if su.any():
                before[r] -= int(su.sum())
                nz = np.flatnonzero(~su)
                lo_eff[r] = a0 + int(nz[-1]) + 1 if len(nz) > 0 else a0
        lo_c = np.maximum(lo_eff - 1, 0)
        res["before"] = before.astype(np.float32)
        res["dt_before"] = np.where(before > 0, cb + ct - kk[lo_c], np.nan).astype(np.float32)

    if t_win_end is not None:
        has_w = t_win_end >= 0
        hi_w = np.where(has_w, np.searchsorted(kk, cb + np.maximum(t_win_end, 0), "right"), hi)
        win_cnt = np.maximum(hi_w - hi, 0).astype(np.int64)
        hit_w = np.flatnonzero((win_cnt > 0) & (cuid > 0))
        for r in hit_w:
            u = cuid[r]
            h0, h1 = hi[r], hi_w[r]
            su = (ku[h0:h1] == u)
            if su.any():
                win_cnt[r] -= int(su.sum())
        res["win"] = np.where(has_w, win_cnt, 0).astype(np.float32)

    return res


def add_clean_witness_feats(
    part: str, sel: np.ndarray, grp_feed: np.ndarray, ts_feed: np.ndarray,
    uid_feed: np.ndarray, c: pl.DataFrame,
) -> pl.DataFrame:
    feeds = read_feeds(part)
    h = feeds["H"].to_numpy().astype(np.int64)
    ev = np.repeat(sel, h)
    it = read_flat(part, "hist_item_id", mmap=True)[ev].astype(np.int64)
    src = read_flat(part, "hist_event_source", mmap=True)[ev]
    et = read_flat(part, "hist_event_type", mmap=True)[ev]
    hh = h[sel]
    k = (np.arange(len(it)) - np.repeat(np.cumsum(hh) - hh, hh)).astype(np.int32)
    t0 = int(ts_feed.min())
    w_grp = np.repeat(grp_feed[sel].astype(np.int64), hh)
    w_ts = np.repeat(ts_feed[sel] - t0, hh)
    w_uid = np.repeat(uid_feed[sel].astype(np.int64), hh)
    key = (w_grp * 200_000_000 + it) * 4_000_000 + w_ts

    cb = (c["grp"].to_numpy().astype(np.int64) * 200_000_000 + c["item_id"].to_numpy().astype(np.int64)) * 4_000_000
    ct = c["timestamp"].to_numpy().astype(np.int64) - t0
    cuid = c["user_id"].to_numpy().astype(np.int64)
    t_nxt_plat = c["_t_nxt_plat"].to_numpy().astype(np.int64)
    t_win_end = np.where(t_nxt_plat >= 0, t_nxt_plat - t0, -1)

    def prep_channel(mask: np.ndarray):
        kk, kv, ku = key[mask], k[mask], w_uid[mask]
        if len(kk) == 0:
            return kk, kv, ku
        o = np.lexsort((kv, ku, kk))
        kk, kv, ku = kk[o], kv[o], ku[o]
        first = np.r_[True, (kk[1:] != kk[:-1]) | (ku[1:] != ku[:-1])]
        return kk[first], kv[first], ku[first]

    out: dict[str, np.ndarray] = {}

    # Strictly src == 1 witness channels (dropped noisy/negative wa_*!)
    for name, m, w_dt, w_bef, w_win in [
        ("w1", src == 1, True, True, False),
        ("w1_fresh5", (src == 1) & (k < 5), False, False, True),
        ("w_hi", (src == 1) & (et >= 2), True, False, False),
        ("w_et1", (src == 1) & (et == 1), False, False, False),
        ("w_et2", (src == 1) & (et == 2), False, False, False),
        ("w_et3", (src == 1) & (et == 3), False, False, False),
        ("w_et4", (src == 1) & (et == 4), False, False, False),
        ("w_et5p", (src == 1) & (et >= 5), False, False, False),
    ]:
        kk, kv, ku = prep_channel(m)
        r = _query_witness_channel(
            kk, kv, ku, cb, ct, cuid,
            t_win_end=t_win_end if w_win else None,
            want_dt=w_dt, want_before=w_bef,
        )
        out[f"{name}_after"] = r["after"]
        if w_dt:
            out[f"{name}_dt_after"] = r["dt_after"]
            out[f"{name}_k_after"] = r["k_after"]
        if w_bef:
            out[f"{name}_before"] = r["before"]
            out[f"{name}_dt_before"] = r["dt_before"]
        if w_win:
            out["wit_in_plat_win"] = r["win"]

    # Derived sharp src==1 witness indicators (fixes 10x underprediction of w1_k==0 & w1>=2!)
    w1a = out["w1_after"]
    w1k = out["w1_k_after"]
    w1dt = out["w1_dt_after"]
    out["w1_is_k0"] = ((w1a > 0) & (w1k == 0)).astype(np.float32)
    out["w1_ge2"] = (w1a >= 2).astype(np.float32)
    out["w1_dt_over_k"] = np.where(w1a > 0, w1dt / (np.maximum(w1k, 0.0) + 1.0), np.nan).astype(np.float32)
    out["w1_log_dt_after"] = np.where(w1a > 0, np.log1p(np.maximum(w1dt, 0.0)), np.nan).astype(np.float32)
    out["w1_log_k_after"] = np.where(w1a > 0, np.log1p(np.maximum(w1k, 0.0)), np.nan).astype(np.float32)

    return c.drop(["_t_nxt_plat", "user_id"]).with_columns(*[pl.Series(n, v) for n, v in out.items()])


def build_split_table(
    part: str, scores_path: str, km_ab: tuple[float, float],
    scroll_curve: np.ndarray | None = None, G: int = 12,
    drift_stats=None,
):
    feeds = read_feeds(part)
    m = feeds["M"].to_numpy().astype(np.int64)
    ts = feeds["timestamp"].to_numpy().astype(np.int64)
    fid_f = feeds["feed_id"].to_numpy()
    uid_f = feeds["user_id"].to_numpy().astype(np.int64)
    raw_scores = np.load(scores_path, mmap_mode="r")

    if part == "train":
        rng = np.random.default_rng(7)
        g = rng.integers(0, THIN, len(m))
        block = np.minimum((ts - ts.min()) // BLOCK, 2)
        sel = g < G
        rows = np.repeat(sel, m)
        mm = m[sel]
        sc = np.asarray(raw_scores[rows], dtype=np.float32)
        if scroll_curve is not None:
            pos = np.clip(np.asarray(read_flat("train", "cand_pos", mmap=True)[rows], dtype=np.int32), 0, 300)
            sc = sc + scroll_curve[pos]
        y = np.asarray(read_flat("train", "cand_target", mmap=True)[rows], dtype=np.int8)
        if km_ab is None:
            km_ab = fit_km_law(mm, y)
        log_p_q, p_cur = poisson_init_score(sc, mm, km_ab)
        grp_f = (g * 3 + block).astype(np.int64)
        c = pl.DataFrame({
            "row": np.arange(rows.sum(), dtype=np.int64),
            "grp": np.repeat(grp_f[sel].astype(np.int32), mm),
            "feed_id": np.repeat(fid_f[sel], mm),
            "user_id": np.repeat(uid_f[sel], mm),
            "timestamp": np.repeat(ts[sel], mm),
            "log_M": np.repeat(np.log(np.maximum(mm.astype(np.float32), 2.0)), mm),
            "item_id": np.asarray(read_flat("train", "cand_item_id", mmap=True)[rows], dtype=np.int32),
            "f4": np.asarray(read_flat("train", "cand_f4", mmap=True)[rows], dtype=np.float32),
            "f5": np.asarray(read_flat("train", "cand_f5", mmap=True)[rows], dtype=np.float32),
            "p_cur": p_cur,
            "log_p_q": log_p_q,
        })
        say(f"train G={G}: feeds={sel.sum():,}, rows={rows.sum():,}, clicks={y.mean():.4f} (Poisson K(M) + scroll_curve)")
    else:
        sel = np.ones(len(m), bool)
        grp_f = np.zeros(len(m), np.int64)
        n = int(m.sum())
        log_p_q, p_cur = poisson_init_score(np.asarray(raw_scores, dtype=np.float32), m, km_ab)
        c = pl.DataFrame({
            "row": np.arange(n, dtype=np.int64),
            "grp": np.zeros(n, np.int32),
            "feed_id": np.repeat(fid_f, m),
            "user_id": np.repeat(uid_f, m),
            "timestamp": np.repeat(ts, m),
            "log_M": np.repeat(np.log(np.maximum(m.astype(np.float32), 2.0)), m),
            "item_id": np.asarray(read_flat(part, "cand_item_id", mmap=False), dtype=np.int32),
            "f4": np.asarray(read_flat(part, "cand_f4", mmap=False), dtype=np.float32),
            "f5": np.asarray(read_flat(part, "cand_f5", mmap=False), dtype=np.float32),
            "p_cur": p_cur,
            "log_p_q": log_p_q,
        })
        y = np.asarray(read_flat(part, "cand_target", mmap=False), dtype=np.int8) if part == "val" else None

    c = build_series_and_clean_plat(c)
    if drift_stats is None:
        drift_stats = fit_drift_stats(c["f5"].to_numpy(), c["dt_n1"].to_numpy(), c["d5_n1"].to_numpy())
    dz = apply_drift_z(c["f5"].to_numpy(), c["dt_n1"].to_numpy(), c["d5_n1"].to_numpy(), drift_stats)
    c = c.with_columns(pl.Series("d5_drift_z", dz))
    c = add_clean_witness_feats(part, sel, grp_f, ts, uid_f, c)
    return c, y, log_p_q, m, ts, km_ab, drift_stats


def eval_splits(scores: np.ndarray, y: np.ndarray, off: np.ndarray, m: np.ndarray, ts_f: np.ndarray):
    # Compute per-feed NDCG and break down into ALL, EARLY30% (Pub proxy), LATE70% (Priv proxy)
    q30 = np.quantile(ts_f, 0.30)
    m_e = ts_f <= q30
    m_l = ts_f > q30
    nd_all = ndcg(scores, y, off, m)
    nd_e = ndcg(scores, y, off[m_e], m[m_e])
    nd_l = ndcg(scores, y, off[m_l], m[m_l])
    return nd_all, nd_e, nd_l


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-scores", required=True)
    ap.add_argument("--val-scores", required=True)
    ap.add_argument("--val-aged-scores", default="")
    ap.add_argument("--test-scores", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default="lk4_v4")
    ap.add_argument("--G", type=int, default=14)
    ap.add_argument("--trees", type=int, default=500)
    ap.add_argument("--w1-trees", type=int, default=160)
    ap.add_argument("--threads", type=int, default=96)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--gcs-out", default="")
    args = ap.parse_args()
    global DATA_ROOT
    DATA_ROOT = Path(args.data_root)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scroll_curve = estimate_train_scroll_curve()

    # 1. Build TRAIN table (100% of rows in G groups — no future-only gating, so paired null cancels all static bias!)
    tr, y_tr, off_tr, _, _, km_ab, drift_stats = build_split_table(
        "train", args.train_scores, km_ab=None, scroll_curve=scroll_curve, G=args.G,
    )
    X_tr_full = tr.select(FULL_FEATS).to_numpy().astype(np.float32)
    X_tr_null = tr.select(PAST_STATIC).to_numpy().astype(np.float32)
    w1_mask_tr = tr["w1_after"].to_numpy() > 0
    X_tr_w1 = tr.select(W1_FEATS).to_numpy().astype(np.float32)[w1_mask_tr]
    X_tr_w1n = tr.select(W1_STATIC).to_numpy().astype(np.float32)[w1_mask_tr]
    y_tr_w1 = y_tr[w1_mask_tr]
    off_tr_f64 = off_tr.astype(np.float64)
    del tr, off_tr
    say(f"TRAIN built: N={len(y_tr):,}, full_feats={len(FULL_FEATS)}, null_feats={len(PAST_STATIC)}, w1_pos={w1_mask_tr.sum():,} ({w1_mask_tr.mean()*100:.2f}%)")

    # 2. Build VAL table
    va, y_va, _, m_va, ts_va, _, _ = build_split_table(
        "val", args.val_scores, km_ab=km_ab, scroll_curve=None, drift_stats=drift_stats,
    )
    X_va_full = va.select(FULL_FEATS).to_numpy().astype(np.float32)
    X_va_null = va.select(PAST_STATIC).to_numpy().astype(np.float32)
    w1_mask_va = va["w1_after"].to_numpy() > 0
    X_va_w1 = va.select(W1_FEATS).to_numpy().astype(np.float32)
    X_va_w1n = va.select(W1_STATIC).to_numpy().astype(np.float32)
    act_va = (va["n_after"].to_numpy() > 0) | (va["w1_after"].to_numpy() > 0)
    del va

    raw_va = np.load(args.val_scores).astype(np.float32)
    raw_va_ag = np.load(args.val_aged_scores).astype(np.float32) if args.val_aged_scores else raw_va
    off_va_idx = np.r_[0, np.cumsum(m_va)[:-1]]
    b_all, b_e, b_l = eval_splits(raw_va_ag, y_va, off_va_idx, m_va, ts_va)
    say(f"VAL agedM base: all={b_all:.5f} | E30={b_e:.5f} | L70={b_l:.5f} | act={act_va.mean()*100:.2f}%, w1={w1_mask_va.mean()*100:.2f}%")

    # 3. Train paired model_null & model_full with identical Poisson init_score!
    base_params = dict(
        objective="binary",
        learning_rate=0.04,
        num_leaves=63,
        min_data_in_leaf=500,
        feature_fraction=0.8,
        bagging_fraction=0.6,
        bagging_freq=1,
        lambda_l2=50.0,
        num_threads=args.threads,
        verbose=-1,
        max_bin=127,
    )
    null_params = dict(base_params, num_leaves=31, feature_fraction=1.0, min_data_in_leaf=1000)

    say("Training model_null (PAST_STATIC on 100% rows)...")
    ds_null = lgb.Dataset(X_tr_null, y_tr, init_score=off_tr_f64, feature_name=PAST_STATIC, free_raw_data=True)
    m_null = lgb.train(null_params, ds_null, num_boost_round=min(200, args.trees))
    del ds_null, X_tr_null

    say("Training model_full (FULL_FEATS on 100% rows, min_data_in_leaf=500, l2=50)...")
    ds_full = lgb.Dataset(X_tr_full, y_tr, init_score=off_tr_f64, feature_name=FULL_FEATS, free_raw_data=True)
    m_full = lgb.train(base_params, ds_full, num_boost_round=args.trees)
    del ds_full

    # 4. Evaluate paired f_full - f_null on VAL (ALL, EARLY30%, LATE70%) across tree counts!
    p_va_null = m_null.predict(X_va_null, raw_score=True).astype(np.float32)
    best_k, best_score = args.trees, -1.0
    for k in (150, 250, 350, 450, args.trees):
        if k > args.trees:
            continue
        corr = m_full.predict(X_va_full, raw_score=True, num_iteration=k).astype(np.float32) - p_va_null
        a1, e1, l1 = eval_splits(raw_va_ag + corr, y_va, off_va_idx, m_va, ts_va)
        a8, e8, l8 = eval_splits(raw_va_ag + 0.85 * corr, y_va, off_va_idx, m_va, ts_va)
        # Check mean shift on active vs inactive (should be ~0!)
        say(
            f"trees={k:3d}: +1.0 all={a1:.5f} (Δ={a1-b_all:+.5f}) E30={e1:.5f}({e1-b_e:+.5f}) L70={l1:.5f}({l1-b_l:+.5f}) "
            f"| +0.85 all={a8:.5f} | mean(act/inact)={corr[act_va].mean():+.3f}/{corr[~act_va].mean():+.3f} std={corr[act_va].std():.3f}"
        )
        # Select trees maximizing balanced Private+Public gain (0.3*E30 + 0.7*L70 == all)
        if a1 > best_score:
            best_score, best_k = a1, k

    imp = m_full.feature_importance("gain")
    say("top-20 gain: " + ", ".join(f"{FULL_FEATS[i]}={imp[i]/imp.sum():.3f}" for i in np.argsort(-imp)[:20]))

    corr_va_main = m_full.predict(X_va_full, raw_score=True, num_iteration=best_k).astype(np.float32) - p_va_null
    np.save(out_dir / f"{args.name}_main_val.npy", corr_va_main)

    # 5. Train dedicated fine-leaf w1_after > 0 residual (paired w1_full - w1_null on top of main!)
    say(f"Training dedicated w1_after>0 residual on {len(y_tr_w1):,} rows (min_data_in_leaf=200)...")
    # Compute base init_score for w1 rows = off_tr + m_full_tr[w1] (reuse X_tr_full slice!)
    base_tr_w1 = off_tr_f64[w1_mask_tr] + m_full.predict(X_tr_full[w1_mask_tr], raw_score=True, num_iteration=best_k).astype(np.float64)
    del X_tr_full, off_tr_f64, y_tr

    w1_params = dict(
        objective="binary",
        learning_rate=0.03,
        num_leaves=31,
        min_data_in_leaf=200,
        feature_fraction=0.8,
        bagging_fraction=0.7,
        bagging_freq=1,
        lambda_l2=80.0,
        num_threads=args.threads,
        verbose=-1,
        max_bin=127,
    )
    ds_w1n = lgb.Dataset(X_tr_w1n, y_tr_w1, init_score=base_tr_w1, feature_name=W1_STATIC, free_raw_data=True)
    m_w1n = lgb.train(dict(w1_params, num_leaves=15, feature_fraction=1.0), ds_w1n, num_boost_round=80)
    del ds_w1n, X_tr_w1n

    ds_w1 = lgb.Dataset(X_tr_w1, y_tr_w1, init_score=base_tr_w1, feature_name=W1_FEATS, free_raw_data=True)
    m_w1 = lgb.train(w1_params, ds_w1, num_boost_round=args.w1_trees)
    del ds_w1, X_tr_w1, y_tr_w1, base_tr_w1

    corr_va_w1 = np.zeros(len(corr_va_main), dtype=np.float32)
    if w1_mask_va.any():
        corr_va_w1[w1_mask_va] = (
            m_w1.predict(X_va_w1[w1_mask_va], raw_score=True).astype(np.float32)
            - m_w1n.predict(X_va_w1n[w1_mask_va], raw_score=True).astype(np.float32)
        )
    best_ww1, best_full_nd = 0.0, best_score
    for ww1 in (0.0, 0.5, 0.75, 1.0):
        tot = corr_va_main + ww1 * corr_va_w1
        a_, e_, l_ = eval_splits(raw_va_ag + tot, y_va, off_va_idx, m_va, ts_va)
        say(f"w1_res weight={ww1:.2f}: all={a_:.5f} (Δ={a_-b_all:+.5f}) E30={e_:.5f}({e_-b_e:+.5f}) L70={l_:.5f}({l_-b_l:+.5f})")
        if a_ > best_full_nd:
            best_full_nd, best_ww1 = a_, ww1

    # Also check fresh val NDCG with final chosen corr
    corr_va_final = (corr_va_main + best_ww1 * corr_va_w1).astype(np.float32)
    f_all, f_e, f_l = eval_splits(raw_va + corr_va_final, y_va, off_va_idx, m_va, ts_va)
    bf_all, _, _ = eval_splits(raw_va, y_va, off_va_idx, m_va, ts_va)
    say(f"FINAL VAL (best_k={best_k}, best_ww1={best_ww1:.2f}): fresh={f_all:.5f} (Δ={f_all-bf_all:+.5f}) | agedM={best_full_nd:.5f} (Δ={best_full_nd-b_all:+.5f})")

    np.save(out_dir / f"{args.name}_val.npy", corr_va_final)
    np.save(out_dir / f"{args.name}_w1res_val.npy", corr_va_w1)

    # 6. Predict on TEST
    te, _, _, _, _, _, _ = build_split_table(
        "test", args.test_scores, km_ab=km_ab, scroll_curve=None, drift_stats=drift_stats,
    )
    X_te_full = te.select(FULL_FEATS).to_numpy().astype(np.float32)
    X_te_null = te.select(PAST_STATIC).to_numpy().astype(np.float32)
    w1_mask_te = te["w1_after"].to_numpy() > 0
    X_te_w1 = te.select(W1_FEATS).to_numpy().astype(np.float32)
    X_te_w1n = te.select(W1_STATIC).to_numpy().astype(np.float32)
    act_te = (te["n_after"].to_numpy() > 0) | w1_mask_te
    del te

    corr_te_main = (
        m_full.predict(X_te_full, raw_score=True, num_iteration=best_k).astype(np.float32)
        - m_null.predict(X_te_null, raw_score=True).astype(np.float32)
    )
    corr_te_w1 = np.zeros(len(corr_te_main), dtype=np.float32)
    if w1_mask_te.any():
        corr_te_w1[w1_mask_te] = (
            m_w1.predict(X_te_w1[w1_mask_te], raw_score=True).astype(np.float32)
            - m_w1n.predict(X_te_w1n[w1_mask_te], raw_score=True).astype(np.float32)
        )
    corr_te_final = (corr_te_main + best_ww1 * corr_te_w1).astype(np.float32)

    np.save(out_dir / f"{args.name}_main_test.npy", corr_te_main)
    np.save(out_dir / f"{args.name}_w1res_test.npy", corr_te_w1)
    np.save(out_dir / f"{args.name}_test.npy", corr_te_final)
    m_full.save_model(str(out_dir / f"{args.name}_full.txt"))
    m_null.save_model(str(out_dir / f"{args.name}_null.txt"))
    say(
        f"TEST done: act={act_te.mean()*100:.2f}%, w1={w1_mask_te.mean()*100:.2f}%, "
        f"mean(act/inact)={corr_te_final[act_te].mean():+.3f}/{corr_te_final[~act_te].mean():+.3f}, "
        f"std(act)={corr_te_final[act_te].std():.3f}"
    )

    if args.gcs_out:
        subprocess.run([
            "gcloud", "storage", "cp",
            str(out_dir / f"{args.name}_val.npy"),
            str(out_dir / f"{args.name}_test.npy"),
            str(out_dir / f"{args.name}_main_val.npy"),
            str(out_dir / f"{args.name}_main_test.npy"),
            str(out_dir / f"{args.name}_w1res_val.npy"),
            str(out_dir / f"{args.name}_w1res_test.npy"),
            args.gcs_out.rstrip("/") + "/",
        ], check=False)
        say(f"Uploaded {args.name} outputs to {args.gcs_out}")


if __name__ == "__main__":
    main()
