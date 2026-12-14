"""Build 17 causal item-funnel, position-debiased item CTR, and warm-user profile features.

Built directly from flat/{train,val,test} arrays on TPU host RAM (~3-4 min total for all 247M train + val + test + agedM):
  Group A (8 cols, LUO item funnel + conversion ratios from ALL 10 event_types & event_sources):
    fn_et5_10, fn_src1, fn_src_other, fn_ratio_et2, fn_ratio_et3, fn_ratio_et4, fn_ratio_et5_10, fn_ratio_src1
  Group B (4 cols, strictly-causal position-debiased Item Residual CTR from 247M train rows):
    idctr_log_ex, idctr_rate, idctr_resid, idctr_recency
  Group C (5 cols, strictly-causal warm user_id click preference profile from past train feeds):
    up_log_feeds, up_cat_click_rate, up_f1_pref, up_f4_pref, up_f5_pref

All 17 features are saved as float32 .npy in <cache>/<split>/<name>.npy AND <aged_cache>/val/<name>.npy
(where aged val M cuts train at <= 17.09 to match test's exact 7-11 day horizon!).
"""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
import polars as pl

N_CATEGORIES = 54
MAX_POS = 300


def say(msg: str, t0: float) -> None:
    print(f"[rich_v3 {(time.time() - t0) / 60:5.1f}m] {msg}", flush=True)


def moscow_day(ts: np.ndarray) -> np.ndarray:
    return ((ts.astype(np.int64) + 3 * 3600) // 86400).astype(np.int32)


def estimate_scroll_weights(flat_dir: Path, expl_path: Path) -> np.ndarray:
    """Unconfounded examination weight theta(pos) normalized so mean=1, estimated from shuffled train feeds."""
    feeds = pl.read_parquet(flat_dir / "train/feeds.parquet")
    M = feeds["M"].to_numpy()
    off = feeds["cand_off"].to_numpy()
    pr = np.nan_to_num(np.load(expl_path)["p_random"].astype(np.float32), nan=0.0)
    fids = np.flatnonzero((pr > 0.8) & (M >= 50))[:60000]
    pos = np.load(flat_dir / "train/cand_pos.npy", mmap_mode="r")
    tgt = np.load(flat_dir / "train/cand_target.npy", mmap_mode="r")
    pn = np.zeros(MAX_POS + 1, np.float64)
    pc = np.zeros(MAX_POS + 1, np.float64)
    for f in fids:
        o, m = int(off[f]), int(M[f])
        p = np.clip(pos[o:o + m], 0, MAX_POS)
        y = tgt[o:o + m]
        np.add.at(pn, p, 1.0)
        np.add.at(pc, p, y)
    base = pc.sum() / max(pn.sum(), 1.0)
    theta = (pc + 200.0 * base) / (pn + 200.0) / base
    k = np.ones(7) / 7.0
    sm = np.convolve(np.pad(theta, 3, mode="edge"), k, mode="valid")
    theta[15:] = sm[15:]
    return theta.astype(np.float32)


def build_funnel_features(flat_dir: Path, cache_dir: Path, aged_dir: Path, t0: float) -> None:
    """Group A: Full 10-event-type & event_source LUO item counts + scale-invariant conversion ratios."""
    say("Building Group A (10-event-type + event_source LUO funnel & conversion ratios)...", t0)
    # Find max item_id across all splits
    max_id = 0
    for sp in ("train", "val", "test"):
        mx = int(np.load(flat_dir / sp / "cand_item_id.npy", mmap_mode="r").max())
        mxh = int(np.load(flat_dir / sp / "hist_item_id.npy", mmap_mode="r").max())
        max_id = max(max_id, mx, mxh)
    n_items = max_id + 1
    say(f"  n_items = {n_items:,}", t0)

    # Global counts over all splits (fresh) AND train<=17.09+val (agedM)
    # 7 channels: all, et2, et3, et4, et5_10, src1, src_other
    CH_NAMES = ["all", "et2", "et3", "et4", "et5_10", "src1", "src_other"]
    g_fresh = {c: np.zeros(n_items, np.int32) for c in CH_NAMES}
    g_aged = {c: np.zeros(n_items, np.int32) for c in CH_NAMES}

    # Multi-feed users across splits for LUO subtraction
    u_parts = [pl.read_parquet(flat_dir / sp / "feeds.parquet", columns=["user_id"]) for sp in ("train", "val", "test")]
    mf_users = (pl.concat(u_parts).filter(pl.col("user_id") > 0)
                .group_by("user_id").len().filter(pl.col("len") >= 2)["user_id"].to_numpy())
    mf_set = np.zeros(int(max(mf_users.max(), 1)) + 1, dtype=bool)
    mf_set[mf_users] = True
    lat_parts = []

    # Find train day cutoff for agedM (last train day - 2 = 17.09)
    tr_feeds = pl.read_parquet(flat_dir / "train/feeds.parquet")
    tr_days = moscow_day(tr_feeds["timestamp"].to_numpy())
    aged_cut_day = int(tr_days.max()) - 2  # <= 17.09 (matches feature_cache_M!)
    say(f"  agedM train day cutoff <= {aged_cut_day} (max train day = {int(tr_days.max())})", t0)

    for sp in ("train", "val", "test"):
        feeds = pl.read_parquet(flat_dir / sp / "feeds.parquet")
        f_uid = feeds["user_id"].to_numpy()
        f_ts = feeds["timestamp"].to_numpy()
        f_day = moscow_day(f_ts)
        hf = np.load(flat_dir / sp / "hist_fidx.npy")
        hi = np.load(flat_dir / sp / "hist_item_id.npy")
        het = np.load(flat_dir / sp / "hist_event_type.npy")
        hes = np.load(flat_dir / sp / "hist_event_source.npy")

        def acc(target_dict, mask=None):
            it = hi if mask is None else hi[mask]
            et = het if mask is None else het[mask]
            es = hes if mask is None else hes[mask]
            target_dict["all"] += np.bincount(it, minlength=n_items).astype(np.int32)
            target_dict["et2"] += np.bincount(it[et == 2], minlength=n_items).astype(np.int32)
            target_dict["et3"] += np.bincount(it[et == 3], minlength=n_items).astype(np.int32)
            target_dict["et4"] += np.bincount(it[et == 4], minlength=n_items).astype(np.int32)
            target_dict["et5_10"] += np.bincount(it[et >= 5], minlength=n_items).astype(np.int32)
            target_dict["src1"] += np.bincount(it[es == 1], minlength=n_items).astype(np.int32)
            target_dict["src_other"] += np.bincount(it[es != 1], minlength=n_items).astype(np.int32)

        acc(g_fresh, None)
        if sp == "train":
            acc(g_aged, f_day[hf] <= aged_cut_day)
        elif sp == "val":
            acc(g_aged, None)

        owner = f_uid[hf]
        keep = (owner > 0) & (owner < len(mf_set)) & mf_set[np.minimum(owner, len(mf_set) - 1)]
        lat_parts.append(pl.DataFrame({
            "user": owner[keep].astype(np.int32),
            "item": hi[keep].astype(np.int32),
            "th": f_ts[hf[keep]].astype(np.int64),
            "et": het[keep].astype(np.int8),
            "es": hes[keep].astype(np.int8),
            "in_aged": np.full(int(keep.sum()), sp != "test", dtype=bool)
                       & (np.ones(int(keep.sum()), dtype=bool) if sp != "train" else (f_day[hf[keep]] <= aged_cut_day)),
        }))

    later_df = pl.concat(lat_parts)
    del lat_parts

    def write_split(sp: str, out_dir: Path, g_tbl: dict[str, np.ndarray], aged_only: bool = False):
        out_dir.mkdir(parents=True, exist_ok=True)
        feeds = pl.read_parquet(flat_dir / sp / "feeds.parquet")
        f_uid = feeds["user_id"].to_numpy()
        f_ts = feeds["timestamp"].to_numpy()
        cf = np.load(flat_dir / sp / "cand_fidx.npy")
        ci = np.load(flat_dir / sp / "cand_item_id.npy")
        owner = f_uid[cf]
        rows = np.flatnonzero((owner > 0) & (owner < len(mf_set)) & mf_set[np.minimum(owner, len(mf_set) - 1)])

        cdf = pl.DataFrame({
            "row": rows.astype(np.int64),
            "user": owner[rows].astype(np.int32),
            "item": ci[rows].astype(np.int32),
            "tc": f_ts[cf[rows]].astype(np.int64),
        })
        ldf = later_df.filter(pl.col("in_aged")) if aged_only else later_df
        j = (cdf.lazy().join(ldf.lazy(), on=["user", "item"], how="inner")
             .filter(pl.col("th") > pl.col("tc"))
             .group_by("row")
             .agg([
                 pl.len().alias("all"),
                 (pl.col("et") == 2).sum().alias("et2"),
                 (pl.col("et") == 3).sum().alias("et3"),
                 (pl.col("et") == 4).sum().alias("et4"),
                 (pl.col("et") >= 5).sum().alias("et5_10"),
                 (pl.col("es") == 1).sum().alias("src1"),
                 (pl.col("es") != 1).sum().alias("src_other"),
             ]).collect())
        j_rows = j["row"].to_numpy()

        cnts = {}
        for c in CH_NAMES:
            arr = g_tbl[c][ci].astype(np.float32)
            if len(j_rows) > 0:
                arr[j_rows] = np.maximum(arr[j_rows] - j[c].to_numpy().astype(np.float32), 0.0)
            cnts[c] = arr

        denom = cnts["all"] + 5.0
        feats = {
            "fn_et5_10": np.log1p(cnts["et5_10"]).astype(np.float32),
            "fn_src1": np.log1p(cnts["src1"]).astype(np.float32),
            "fn_src_other": np.log1p(cnts["src_other"]).astype(np.float32),
            "fn_ratio_et2": ((cnts["et2"] + 0.5) / denom).astype(np.float32),
            "fn_ratio_et3": ((cnts["et3"] + 0.5) / denom).astype(np.float32),
            "fn_ratio_et4": ((cnts["et4"] + 0.5) / denom).astype(np.float32),
            "fn_ratio_et5_10": ((cnts["et5_10"] + 0.25) / denom).astype(np.float32),
            "fn_ratio_src1": ((cnts["src1"] + 0.5) / denom).astype(np.float32),
        }
        for k, v in feats.items():
            np.save(out_dir / f"{k}.npy", v)
        say(f"  Wrote Group A ({len(feats)} cols) -> {out_dir} (n={len(ci):,})", t0)

    for sp in ("train", "val", "test"):
        write_split(sp, cache_dir / sp, g_fresh, aged_only=False)
    write_split("val", aged_dir / "val", g_aged, aged_only=True)


def build_debiased_item_ctr_and_user_profile(flat_dir: Path, cache_dir: Path, aged_dir: Path,
                                             theta: np.ndarray, t0: float) -> None:
    """Group B (4 cols: causal position-debiased item CTR) & Group C (5 cols: causal warm user click profile)."""
    say("Building Group B (causal position-debiased item CTR) & Group C (warm user click profile)...", t0)
    tr_feeds = pl.read_parquet(flat_dir / "train/feeds.parquet")
    tr_uid = tr_feeds["user_id"].to_numpy().astype(np.int64)
    tr_day = moscow_day(tr_feeds["timestamp"].to_numpy())
    unique_days = np.sort(np.unique(tr_day))
    aged_cut_day = int(unique_days.max()) - 2  # <= 17.09

    cf = np.load(flat_dir / "train/cand_fidx.npy")
    ci = np.load(flat_dir / "train/cand_item_id.npy")
    cc = np.load(flat_dir / "train/cand_category_id.npy")
    cp = np.load(flat_dir / "train/cand_pos.npy")
    cy = np.load(flat_dir / "train/cand_target.npy").astype(np.float32)
    cf1 = np.load(flat_dir / "train/cand_f1.npy").astype(np.float32)
    cf4 = np.load(flat_dir / "train/cand_f4.npy").astype(np.float32)
    cf5 = np.load(flat_dir / "train/cand_f5.npy").astype(np.float32)

    max_item = max(
        int(ci.max()),
        int(np.load(flat_dir / "val/cand_item_id.npy", mmap_mode="r").max()),
        int(np.load(flat_dir / "test/cand_item_id.npy", mmap_mode="r").max()),
    )
    max_user = max(
        int(tr_uid.max()),
        int(pl.read_parquet(flat_dir / "val/feeds.parquet", columns=["user_id"])["user_id"].max()),
        int(pl.read_parquet(flat_dir / "test/feeds.parquet", columns=["user_id"])["user_id"].max()),
    )
    n_items = max_item + 1
    n_users = max_user + 1

    # Cumulative item stats (updated strictly AFTER scoring each day d!)
    it_ex = np.zeros(n_items, np.float32)
    it_clk = np.zeros(n_items, np.float32)
    it_last_day = np.full(n_items, -1, np.int32)
    cat_ex = np.full(N_CATEGORIES, 100.0, np.float64)
    cat_clk = np.full(N_CATEGORIES, 2.0, np.float64)

    # Cumulative user stats (user_id > 0)
    u_feeds = np.zeros(n_users, np.int32)
    u_clks = np.zeros(n_users, np.float32)
    u_f1_sum = np.zeros(n_users, np.float32)
    u_f4_sum = np.zeros(n_users, np.float32)
    u_f5_sum = np.zeros(n_users, np.float32)
    # Compact user×category click count via dict/hash? Better: flat array for top-level or polars join!
    # Wait: n_users ~ 1.8M * 54 * 1 byte = 97 MB uint8!! Fits trivially in RAM!!
    u_cat_clk = np.zeros((n_users, N_CATEGORIES), np.uint8)

    n_tr = len(ci)
    out_tr = {k: np.zeros(n_tr, np.float32) for k in (
        "idctr_log_ex", "idctr_rate", "idctr_resid", "idctr_recency",
        "up_log_feeds", "up_cat_click_rate", "up_f1_pref", "up_f4_pref", "up_f5_pref",
    )}

    # Group train rows by day via contiguous feed bounds (feeds are sorted by timestamp!)
    c_off = tr_feeds["cand_off"].to_numpy()
    M_tr = tr_feeds["M"].to_numpy()
    f_days = tr_day
    # Save agedM snapshot right after aged_cut_day
    snap_aged = None

    def score_rows(items, cats, f1s, f4s, f5s, uids, cur_day,
                   i_ex, i_clk, i_last, c_base, uf, uc, uf1, uf4, uf5, ucc):
        ex = i_ex[items]
        ck = i_clk[items]
        cb = c_base[cats]
        prior = 15.0
        rate = (ck + prior * cb) / (ex + prior)
        resid = np.log(np.maximum(rate, 1e-5) / np.maximum(cb, 1e-5))
        ld = i_last[items]
        rec = np.where(ld >= 0, np.clip(cur_day - ld, 0, 20), 20).astype(np.float32) / 20.0

        # User profile (zero for anonymous user_id == 0)
        u_ok = uids > 0
        u_safe = np.where(u_ok, uids, 0)
        nf = np.where(u_ok, uf[u_safe], 0).astype(np.float32)
        nc = np.where(u_ok, uc[u_safe], 0.0).astype(np.float32)
        has_u = nc > 0.5
        cat_c = np.where(u_ok, ucc[u_safe, cats], 0).astype(np.float32)
        # Empirical Bayes user category click share
        up_cat = np.where(has_u, (cat_c + 0.1) / (nc + 2.0), 0.0)
        m_f1 = np.where(has_u, uf1[u_safe] / np.maximum(nc, 1.0), f1s)
        m_f4 = np.where(has_u, uf4[u_safe] / np.maximum(nc, 1.0), f4s)
        m_f5 = np.where(has_u, uf5[u_safe] / np.maximum(nc, 1.0), f5s)
        # Shrink preference diff by confidence nc / (nc + 2)
        conf = np.where(has_u, nc / (nc + 2.0), 0.0)
        return {
            "idctr_log_ex": np.log1p(ex).astype(np.float32),
            "idctr_rate": rate.astype(np.float32),
            "idctr_resid": np.clip(resid, -3.0, 3.0).astype(np.float32),
            "idctr_recency": rec.astype(np.float32),
            "up_log_feeds": np.log1p(nf).astype(np.float32),
            "up_cat_click_rate": up_cat.astype(np.float32),
            "up_f1_pref": (conf * (f1s - m_f1)).astype(np.float32),
            "up_f4_pref": (conf * (f4s - m_f4)).astype(np.float32),
            "up_f5_pref": (conf * (f5s - m_f5)).astype(np.float32),
        }

    for d in unique_days:
        fids_d = np.flatnonzero(f_days == d)
        if len(fids_d) == 0:
            continue
        r0 = int(c_off[fids_d[0]])
        r1 = int(c_off[fids_d[-1]] + M_tr[fids_d[-1]])
        # Verify feeds of day d are contiguous (timestamp sorted -> yes!)
        items_d = ci[r0:r1]
        cats_d = cc[r0:r1]
        uids_d = tr_uid[cf[r0:r1]]
        c_base = (cat_clk / cat_ex).astype(np.float32)

        res = score_rows(items_d, cats_d, cf1[r0:r1], cf4[r0:r1], cf5[r0:r1], uids_d, int(d),
                         it_ex, it_clk, it_last_day, c_base, u_feeds, u_clks, u_f1_sum, u_f4_sum, u_f5_sum, u_cat_clk)
        for k, v in res.items():
            out_tr[k][r0:r1] = v

        # Now accumulate day d into cumulative stats!
        th_d = theta[np.clip(cp[r0:r1], 0, MAX_POS)]
        y_d = cy[r0:r1]
        np.add.at(it_ex, items_d, th_d)
        np.add.at(it_clk, items_d, y_d)
        it_last_day[items_d] = int(d)
        np.add.at(cat_ex, cats_d, th_d)
        np.add.at(cat_clk, cats_d, y_d)

        # User accumulation (known users only)
        u_d = tr_uid[fids_d]
        u_d_pos = u_d[u_d > 0]
        np.add.at(u_feeds, u_d_pos, 1)
        pos_mask = (y_d > 0.5) & (uids_d > 0)
        if pos_mask.any():
            pu = uids_d[pos_mask]
            pc = cats_d[pos_mask]
            np.add.at(u_clks, pu, 1.0)
            np.add.at(u_f1_sum, pu, cf1[r0:r1][pos_mask])
            np.add.at(u_f4_sum, pu, cf4[r0:r1][pos_mask])
            np.add.at(u_f5_sum, pu, cf5[r0:r1][pos_mask])
            # Saturating uint8 add for user x category
            cur_v = u_cat_clk[pu, pc].astype(np.int32)
            u_cat_clk[pu, pc] = np.minimum(cur_v + 1, 255).astype(np.uint8)

        if int(d) == aged_cut_day:
            snap_aged = (it_ex.copy(), it_clk.copy(), it_last_day.copy(), (cat_clk / cat_ex).astype(np.float32))
            say(f"  Captured agedM snapshot after day {d}", t0)

    # Write train
    (cache_dir / "train").mkdir(parents=True, exist_ok=True)
    for k, v in out_tr.items():
        np.save(cache_dir / "train" / f"{k}.npy", v)
    say(f"  Wrote Group B+C ({len(out_tr)} cols) -> {cache_dir / 'train'}", t0)
    del out_tr

    # Write fresh val, test, and agedM val
    c_base_full = (cat_clk / cat_ex).astype(np.float32)
    for sp, out_dir, use_snap in [
        ("val", cache_dir / "val", False),
        ("test", cache_dir / "test", False),
        ("val", aged_dir / "val", True),
    ]:
        out_dir.mkdir(parents=True, exist_ok=True)
        feeds = pl.read_parquet(flat_dir / sp / "feeds.parquet")
        f_uid = feeds["user_id"].to_numpy().astype(np.int64)
        f_day = moscow_day(feeds["timestamp"].to_numpy())
        cf_s = np.load(flat_dir / sp / "cand_fidx.npy")
        ci_s = np.load(flat_dir / sp / "cand_item_id.npy")
        cc_s = np.load(flat_dir / sp / "cand_category_id.npy")
        f1_s = np.load(flat_dir / sp / "cand_f1.npy").astype(np.float32)
        f4_s = np.load(flat_dir / sp / "cand_f4.npy").astype(np.float32)
        f5_s = np.load(flat_dir / sp / "cand_f5.npy").astype(np.float32)
        uids_s = f_uid[cf_s]
        days_s = f_day[cf_s]
        i_ex, i_clk, i_ld, cb = snap_aged if (use_snap and snap_aged is not None) else (it_ex, it_clk, it_last_day, c_base_full)
        # Note: for agedM val, shift recency by +2 days so val's 5-7d lag matches test's 7-9d lag!
        eff_day = days_s + (2 if use_snap else 0)
        res = score_rows(ci_s, cc_s, f1_s, f4_s, f5_s, uids_s, eff_day,
                         i_ex, i_clk, i_ld, cb, u_feeds, u_clks, u_f1_sum, u_f4_sum, u_f5_sum, u_cat_clk)
        for k, v in res.items():
            np.save(out_dir / f"{k}.npy", v)
        say(f"  Wrote Group B+C ({len(res)} cols) -> {out_dir} (n={len(ci_s):,}, aged={use_snap})", t0)


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--gcs-out", default="")
    args = ap.parse_args()

    root = Path(args.data_root)
    flat_dir = root / "hv/flat"
    cache_dir = root / "hv/feature_cache"
    aged_dir = root / "hv/feature_cache_M"
    expl_path = root / "hv/exploration/train_prandom.npz"

    theta = estimate_scroll_weights(flat_dir, expl_path)
    say(f"Scroll weights theta: pos0={theta[0]:.3f} pos5={theta[5]:.3f} pos20={theta[20]:.3f} pos80={theta[80]:.3f}", t0)
    build_funnel_features(flat_dir, cache_dir, aged_dir, t0)
    build_debiased_item_ctr_and_user_profile(flat_dir, cache_dir, aged_dir, theta, t0)

    if args.gcs_out:
        cols = [
            "fn_et5_10", "fn_src1", "fn_src_other", "fn_ratio_et2", "fn_ratio_et3", "fn_ratio_et4",
            "fn_ratio_et5_10", "fn_ratio_src1",
            "idctr_log_ex", "idctr_rate", "idctr_resid", "idctr_recency",
            "up_log_feeds", "up_cat_click_rate", "up_f1_pref", "up_f4_pref", "up_f5_pref",
        ]
        for sp in ("train", "val", "test"):
            files = [str(cache_dir / sp / f"{c}.npy") for c in cols]
            subprocess.run(["gcloud", "storage", "cp", *files, f"{args.gcs_out}/{sp}/"], check=False)
        files_m = [str(aged_dir / "val" / f"{c}.npy") for c in cols]
        subprocess.run(["gcloud", "storage", "cp", *files_m, f"{args.gcs_out}/val_agedM/"], check=False)
        say(f"Uploaded all 17 rich_v3 features to {args.gcs_out}", t0)
    say("ALL DONE!", t0)


if __name__ == "__main__":
    main()
