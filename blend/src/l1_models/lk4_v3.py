"""Trajectory, plateau, and cross-user witness LightGBM residual model (lk4_v3).

Fixes ALL 5 bugs found in lk4_v2 + adds 4 new leak physics channels:
  1. FIX: Excludes same-user (ub == user_id when user_id > 0) from ALL witness counts/dt/k!
  2. FIX: Removes f1, d1_*, log_p, p_cur from FEATS (zero neural recalibration / prod-bias leakage!).
  3. FIX: Uses calibrated raw logits (preserving per-feed confidence) + adds frozen scroll curve
     log_theta(pos) to TRAIN init_score ONLY (unconfounded LLR on prod-ordered train!).
  4. FIX: Trains & predicts strictly on future-signal rows (n_after > 0 | wa_after > 0); outputs
     EXACT 0.0 on untouched rows (zero noise on 70% non-leak rows!).
  5. NEW: Witness split by event_type (et=1, 2, 3, 4, 5+ & high-intent et>=2), cross-feed witness
     explaining-away inside plateau window (t_cur, t_next], and discrete f5 clock-boundary crossings
     (10m, 30m, 1h) + Joint Multi-Feed Bayesian Attribution on f5 plateaus!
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

# STRICTLY leak / trajectory / plateau / Bayesian-attribution / witness / clock features!
# NO f1, d1_*, log_p, p_cur (so LightGBM cannot recalibrate the neural ranker on non-leak rows!)
FEATS = [
    # Current f5/f4 state
    "f5", "f4", "f5_is_zero",
    # Past f5/f4 trajectory
    "d5_p1", "d4_p1", "dt_p1", "d5_p2", "dt_p2", "n_before", "n_p6h", "since_start",
    # Future f5/f4 trajectory
    "d5_n1", "d4_n1", "dt_n1", "d5_n2", "dt_n2", "d5_n3", "dt_n3", "d5_np",
    "n_after", "n_n1h", "n_n6h", "n_n24h", "to_end", "d5_last", "dt_last",
    "d5_zero_long", "d5_neg_short",
    # Discrete f5 batch clock boundary crossings
    "crosses_10m", "crosses_30m", "crosses_1h",
    # f5 plateau + Joint Multi-Feed Bayesian Attribution (using calibrated p_cur of competing shows!)
    "p_n", "p_k", "p_after", "p_lower", "p_upper", "p_width", "p_delta", "p_since", "p_has_next",
    "plat_p_sum", "plat_p_other", "plat_p_max_other", "bayes_share_plat", "bayes_is_top",
    "next_p1", "prev_p1",
    # Same-user-EXCLUDED rich witness features (overall + event_type breakdown + explaining-away)
    "w1_before", "wa_before", "w1_dt_before",
    "w1_after", "wa_after", "w1_dt_after", "w1_k_after", "wa_dt_after", "wa_k_after",
    "w1_fresh5_after", "wit_in_plat_win",
    "w_et1_after", "w_et2_after", "w_et3_after", "w_et4_after", "w_et5p_after",
    "w_hi_after", "w_hi_dt_after", "w_hi_k_after",
]


def say(msg: str) -> None:
    print(f"[lk4_v3 {(time.time() - T0) / 60:5.1f}m] {msg}", flush=True)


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
    # Smooth with prior toward overall mean
    g_ctr = max(clk.sum() / max(cnt.sum(), 1.0), 1e-6)
    ctr = (clk + 50.0 * g_ctr) / (cnt + 50.0)
    # Normalize relative to mean log(ctr) over pos 0..50
    log_th = np.log(np.maximum(ctr, 1e-6))
    log_th = log_th - log_th[:50].mean()
    say(f"Frozen train scroll curve: pos0={log_th[0]:+.3f}, pos5={log_th[5]:+.3f}, pos20={log_th[20]:+.3f}, pos80={log_th[80]:+.3f}")
    return log_th.astype(np.float32)


def log_softmax_feeds(logits: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    off = np.r_[0, np.cumsum(m)[:-1]]
    x = np.asarray(logits, dtype=np.float32)
    mx = np.maximum.reduceat(x, off)
    ex = np.exp(x - np.repeat(mx, m))
    den = np.add.reduceat(ex, off)
    lse = np.log(np.maximum(den, 1e-12)) + mx
    log_p = (x - np.repeat(lse, m)).astype(np.float32)
    p = np.exp(log_p).astype(np.float32)
    return log_p, p


def build_series_and_bayes(c: pl.DataFrame) -> pl.DataFrame:
    by = ["grp", "item_id"]
    s = c.sort(["grp", "item_id", "timestamp", "feed_id"])
    sh = lambda col, k: pl.col(col).shift(k).over(by)
    t_next1 = sh("timestamp", -1)
    s = s.with_columns(
        (pl.col("f5") <= 1e-7).cast(pl.Float32).alias("f5_is_zero"),
        *[(sh("f5", -k) - pl.col("f5")).alias(f"d5_n{k}") for k in (1, 2, 3)],
        *[(sh("timestamp", -k) - pl.col("timestamp")).cast(pl.Float32).alias(f"dt_n{k}") for k in (1, 2, 3)],
        *[(pl.col("f5") - sh("f5", k)).alias(f"d5_p{k}") for k in (1, 2)],
        *[(pl.col("timestamp") - sh("timestamp", k)).cast(pl.Float32).alias(f"dt_p{k}") for k in (1, 2)],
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

    plat_p_sum_arr = np.add.reduceat(pc_.astype(np.float64), st).astype(np.float32)
    plat_p_max_arr = np.maximum.reduceat(pc_, st)
    plat_p_sum = plat_p_sum_arr[pid]
    plat_p_other = np.maximum(plat_p_sum - pc_, 0.0).astype(np.float32)
    plat_p_max = plat_p_max_arr[pid]
    plat_p_max_other = np.where(pc_ < plat_p_max - 1e-7, plat_p_max, np.maximum(plat_p_other, 0.0)).astype(np.float32)
    bayes_share = (pc_ / (plat_p_sum + 0.02)).astype(np.float32)
    bayes_is_top = (pc_ >= plat_p_max - 1e-7).astype(np.float32)

    s = s.with_columns(
        pl.Series("p_n", size[pid].astype(np.float32)),
        pl.Series("p_k", k.astype(np.float32)),
        pl.Series("p_after", (size[pid] - 1 - k).astype(np.float32)),
        pl.Series("p_lower", lower.astype(np.float32)),
        pl.Series("p_upper", upper.astype(np.float32)),
        pl.Series("p_width", (upper - lower).astype(np.float32)),
        pl.Series("p_delta", np.where(has[pid], f_[nxt][pid] - f_, np.nan).astype(np.float32)),
        pl.Series("p_since", (t_ - t_[st][pid]).astype(np.float32)),
        pl.Series("p_has_next", has[pid].astype(np.float32)),
        pl.Series("plat_p_sum", plat_p_sum),
        pl.Series("plat_p_other", plat_p_other),
        pl.Series("plat_p_max_other", plat_p_max_other),
        pl.Series("bayes_share_plat", bayes_share),
        pl.Series("bayes_is_top", bayes_is_top),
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

    # Exact same-user exclusion for rows with after > 0 (vectorized fast path for 1-hit + exact scan for >1-hit)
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
        # Count other-user fresh witnesses strictly inside (t_cur, t_win_end] (explaining-away!)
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


def add_witness_feats(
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
        # Deduplicate per (grp, item, ts, uid) keeping freshest hpos kv
        o = np.lexsort((kv, ku, kk))
        kk, kv, ku = kk[o], kv[o], ku[o]
        first = np.r_[True, (kk[1:] != kk[:-1]) | (ku[1:] != ku[:-1])]
        return kk[first], kv[first], ku[first]

    out: dict[str, np.ndarray] = {}

    # Main channels: w1 (src==1), wa (all), w1_fresh5 (src==1 & k<5, also used for explaining-away!)
    for name, m, w_dt, w_bef, w_win in [
        ("w1", src == 1, True, True, False),
        ("wa", np.ones(len(src), bool), True, True, False),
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
            if name == "w1":
                out["w1_dt_before"] = r["dt_before"]
        if w_win:
            out["wit_in_plat_win"] = r["win"]

    return c.drop(["_t_nxt_plat", "user_id"]).with_columns(*[pl.Series(n, v) for n, v in out.items()])


def build_split_table(
    part: str, scores_path: str, scroll_curve: np.ndarray | None = None, G: int = 18,
) -> tuple[pl.DataFrame, np.ndarray | None, np.ndarray, np.ndarray]:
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
        log_p, p_cur = log_softmax_feeds(sc, mm)
        grp_f = (g * 3 + block).astype(np.int64)
        c = pl.DataFrame({
            "row": np.arange(rows.sum(), dtype=np.int64),
            "grp": np.repeat(grp_f[sel].astype(np.int32), mm),
            "feed_id": np.repeat(fid_f[sel], mm),
            "user_id": np.repeat(uid_f[sel], mm),
            "timestamp": np.repeat(ts[sel], mm),
            "item_id": np.asarray(read_flat("train", "cand_item_id", mmap=True)[rows], dtype=np.int32),
            "f4": np.asarray(read_flat("train", "cand_f4", mmap=True)[rows], dtype=np.float32),
            "f5": np.asarray(read_flat("train", "cand_f5", mmap=True)[rows], dtype=np.float32),
            "p_cur": p_cur,
        })
        y = np.asarray(read_flat("train", "cand_target", mmap=True)[rows], dtype=np.int8)
        say(f"train G={G}: feeds={sel.sum():,}, rows={rows.sum():,}, clicks={y.mean():.4f} (with frozen scroll_curve={scroll_curve is not None})")
    else:
        sel = np.ones(len(m), bool)
        grp_f = np.zeros(len(m), np.int64)
        n = int(m.sum())
        log_p, p_cur = log_softmax_feeds(np.asarray(raw_scores, dtype=np.float32), m)
        c = pl.DataFrame({
            "row": np.arange(n, dtype=np.int64),
            "grp": np.zeros(n, np.int32),
            "feed_id": np.repeat(fid_f, m),
            "user_id": np.repeat(uid_f, m),
            "timestamp": np.repeat(ts, m),
            "item_id": np.asarray(read_flat(part, "cand_item_id", mmap=False), dtype=np.int32),
            "f4": np.asarray(read_flat(part, "cand_f4", mmap=False), dtype=np.float32),
            "f5": np.asarray(read_flat(part, "cand_f5", mmap=False), dtype=np.float32),
            "p_cur": p_cur,
        })
        y = np.asarray(read_flat(part, "cand_target", mmap=False), dtype=np.int8) if part == "val" else None

    c = build_series_and_bayes(c)
    c = add_witness_feats(part, sel, grp_f, ts, uid_f, c)
    return c, y, log_p, m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-scores", required=True)
    ap.add_argument("--val-scores", required=True)
    ap.add_argument("--val-aged-scores", default="")
    ap.add_argument("--test-scores", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default="lk4_v3")
    ap.add_argument("--G", type=int, default=18)
    ap.add_argument("--trees", type=int, default=500)
    ap.add_argument("--threads", type=int, default=96)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--gcs-out", default="")
    args = ap.parse_args()
    global DATA_ROOT
    DATA_ROOT = Path(args.data_root)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scroll_curve = estimate_train_scroll_curve()

    tr, y_tr, off_tr, _ = build_split_table("train", args.train_scores, scroll_curve=scroll_curve, G=args.G)
    has_fut_tr = ((tr["n_after"].to_numpy() > 0) | (tr["wa_after"].to_numpy() > 0))
    X_tr = tr.select(FEATS).to_numpy().astype(np.float32)[has_fut_tr]
    y_tr_f = y_tr[has_fut_tr]
    off_tr_f = off_tr[has_fut_tr].astype(np.float64)
    del tr, y_tr, off_tr
    say(f"TRAIN future-gated rows: {len(y_tr_f):,} ({has_fut_tr.mean()*100:.2f}% of G={args.G}), clicks={y_tr_f.mean():.4f}")

    va, y_va, _, m_va = build_split_table("val", args.val_scores, scroll_curve=None)
    has_fut_va = ((va["n_after"].to_numpy() > 0) | (va["wa_after"].to_numpy() > 0))
    X_va = va.select(FEATS).to_numpy().astype(np.float32)
    del va
    raw_va = np.load(args.val_scores).astype(np.float32)
    raw_va_ag = np.load(args.val_aged_scores).astype(np.float32) if args.val_aged_scores else raw_va
    off_va_idx = np.r_[0, np.cumsum(m_va)[:-1]]
    say(f"VAL base NDCG: fresh={ndcg(raw_va, y_va, off_va_idx, m_va):.5f} | agedM={ndcg(raw_va_ag, y_va, off_va_idx, m_va):.5f} | has_fut={has_fut_va.mean()*100:.2f}%")

    ds = lgb.Dataset(X_tr, y_tr_f, init_score=off_tr_f, feature_name=FEATS, free_raw_data=False)
    params = dict(
        objective="binary",
        learning_rate=0.04,
        num_leaves=63,
        min_data_in_leaf=2000,
        feature_fraction=0.8,
        bagging_fraction=0.6,
        bagging_freq=1,
        lambda_l2=25.0,
        num_threads=args.threads,
        verbose=-1,
        max_bin=127,
    )
    model = lgb.train(params, ds, num_boost_round=args.trees)

    best_k, best_nd = args.trees, -1.0
    for k in (100, 200, 300, 400, args.trees):
        if k > args.trees:
            continue
        corr = np.zeros(len(X_va), dtype=np.float32)
        corr[has_fut_va] = model.predict(X_va[has_fut_va], raw_score=True, num_iteration=k).astype(np.float32)
        nd_f = ndcg(raw_va + corr, y_va, off_va_idx, m_va)
        nd_a = ndcg(raw_va_ag + corr, y_va, off_va_idx, m_va)
        nd_a08 = ndcg(raw_va_ag + 0.8 * corr, y_va, off_va_idx, m_va)
        say(f"trees={k:3d}: val fresh+1.0={nd_f:.5f} | agedM+1.0={nd_a:.5f} (+0.8={nd_a08:.5f}) | active_std={corr[has_fut_va].std():.3f}")
        if nd_a > best_nd:
            best_nd, best_k = nd_a, k

    imp = model.feature_importance("gain")
    say("top-18 gain: " + ", ".join(f"{FEATS[i]}={imp[i]/imp.sum():.3f}" for i in np.argsort(-imp)[:18]))

    corr_va = np.zeros(len(X_va), dtype=np.float32)
    corr_va[has_fut_va] = model.predict(X_va[has_fut_va], raw_score=True, num_iteration=best_k).astype(np.float32)
    np.save(out_dir / f"{args.name}_val.npy", corr_va)

    te, _, _, _ = build_split_table("test", args.test_scores, scroll_curve=None)
    has_fut_te = ((te["n_after"].to_numpy() > 0) | (te["wa_after"].to_numpy() > 0))
    X_te = te.select(FEATS).to_numpy().astype(np.float32)
    del te
    corr_te = np.zeros(len(X_te), dtype=np.float32)
    corr_te[has_fut_te] = model.predict(X_te[has_fut_te], raw_score=True, num_iteration=best_k).astype(np.float32)
    np.save(out_dir / f"{args.name}_test.npy", corr_te)
    model.save_model(str(out_dir / f"{args.name}.txt"))
    say(f"TEST has_fut={has_fut_te.mean()*100:.2f}%, active_std={corr_te[has_fut_te].std():.3f}, best_k={best_k}")

    if args.gcs_out:
        subprocess.run([
            "gcloud", "storage", "cp",
            str(out_dir / f"{args.name}_val.npy"),
            str(out_dir / f"{args.name}_test.npy"),
            args.gcs_out.rstrip("/") + "/",
        ], check=False)
        say(f"Uploaded {args.name}_{{val,test}}.npy to {args.gcs_out}")


if __name__ == "__main__":
    main()
