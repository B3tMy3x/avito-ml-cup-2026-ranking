"""Build fresh and temporally aged (F/S/M/A) popularity and co-visitation caches for val and test.

Variants (folder = feature cache of that variant; ctx_* are shared symlinks):
  F  fresh (full train + val + test snapshots): counts over history snapshots of train + val + test minus later snapshots of the same user;
     covis index = train sources (latest feed per user + all user-0 feeds) + val/test snapshots strictly earlier
  S  aged, "shifted": train cut at 14.09 (ts < 15.09 00:00 MSK), future test snapshots dropped
     counts = train<=14.09 + val, minus later val snapshots of the same user; covis = train<=14.09 sources + earlier val
  M  as S with train cut at 17.09 inclusive (train 06-14 + 17.09); flat source split trM
  A  aged, strict (as eda/v3_table.py mode T): train <= 14.09 only, no val/test snapshots in counts or covis
xp_imp_c50 (exposure) is the fresh one (all train impressions) in every variant; xp_imp_c50 with train<=14.09 is
written as xp_imp_c50_aged for an optional extra.

    AVITO_PATHS=paths_mac.toml python aged_build.py counts|covis [variants]
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from avito_ranker.threads import limit_threads

limit_threads(3, openblas_threads=1)
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from avito_ranker.data.flatten import read_feeds, read_flat  # noqa: E402
from avito_ranker.features import covisitation as cv  # noqa: E402
from avito_ranker.features.item_counts import count_name  # noqa: E402
from avito_ranker.features.store import set_threads  # noqa: E402

set_threads(3)
D = Path(os.environ.get("AVITO_HV_DIR", "./data/hv"))
TR = D / "tr"
CUT_DAY = 20710
EV = (0, 1, 2, 3, 4)
T0 = time.time()


def out_dir(v):
    return D / ("feature_cache" if v == "F" else f"feature_cache_{v}")


def save(v, split, name, x):
    p = out_dir(v) / split
    p.mkdir(parents=True, exist_ok=True)
    x = np.ascontiguousarray(x, np.float32)
    assert x.shape == (len(read_flat(split, "cand_fidx")),), (split, name, x.shape)
    np.save(p / f"{name}.npy", x)


def link_context(v):
    if v == "F":
        return
    for split in ("val",):
        src = out_dir("F") / split
        dst = out_dir(v) / split
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.glob("ctx_*.npy"):
            if not (dst / f.name).exists():
                os.symlink(f, dst / f.name)
        for f in ("xp_imp_c50.npy",):
            if (src / f).exists() and not (dst / f).exists():
                os.symlink(src / f, dst / f)


def log(m):
    print(f"[{time.time() - T0:5.0f} s] {m}", flush=True)


def split_hist_counts(split, U):
    """[|U|, 5] occurrences in this split's history snapshots (all events, types 1..4)."""
    it = read_flat(split, "hist_item_id", mmap=False)
    et = read_flat(split, "hist_event_type", mmap=False)
    p = np.minimum(np.searchsorted(U, it), len(U) - 1)
    ok = U[p] == it
    out = np.zeros((len(U), 5), np.int64)
    out[:, 0] = np.bincount(p[ok], minlength=len(U))
    for e in (1, 2, 3, 4):
        s = ok & (et == e)
        out[:, e] = np.bincount(p[s], minlength=len(U))
    return out


def later_same_user(split, snap_splits):
    """Rows of `split` and, per event type, occurrences in later snapshots of the same user among `snap_splits`."""
    parts = []
    for s in snap_splits:
        fe = read_feeds(s)
        hf = read_flat(s, "hist_fidx", mmap=False)
        own = fe["user_id"].to_numpy()[hf]
        k = own != 0
        parts.append(pl.DataFrame({"user": own[k].astype(np.int32), "item": read_flat(s, "hist_item_id", mmap=False)[k],
                                   "th": fe["timestamp"].to_numpy()[hf][k].astype(np.int64),
                                   "et": read_flat(s, "hist_event_type", mmap=False)[k]}))
    hist = pl.concat(parts)
    fe = read_feeds(split)
    cf = read_flat(split, "cand_fidx", mmap=False)
    own = fe["user_id"].to_numpy()[cf]
    rows = np.flatnonzero(own != 0)
    cand = pl.DataFrame({"row": rows, "user": own[rows].astype(np.int32), "item": read_flat(split, "cand_item_id", mmap=False)[rows],
                         "tc": fe["timestamp"].to_numpy()[cf][rows].astype(np.int64)})
    j = (cand.lazy().join(hist.lazy(), on=["user", "item"], how="inner").filter(pl.col("th") > pl.col("tc"))
         .group_by("row").agg([pl.len().alias("n0")] + [(pl.col("et") == e).sum().alias(f"n{e}") for e in (1, 2, 3, 4)]).collect())
    return j["row"].to_numpy(), {e: j[f"n{e}"].to_numpy() for e in EV}


def counts(variants):
    U = np.load(TR / "U.npy")
    days = np.load(TR / "days.npy")
    hd = np.load(TR / "hist_day.npy")  # [|U|, days, 5]
    tr_all = hd.sum(1).astype(np.int64)
    tr_cut = hd[:, days <= CUT_DAY].sum(1).astype(np.int64)
    hd_m = hd[:, days <= 20713].sum(1).astype(np.int64)
    del hd
    sh = {s: split_hist_counts(s, U) for s in ("val", "test")}
    imp = np.load(TR / "imp_day.npy")
    xp_all, xp_cut = imp.sum(1), imp[:, days <= CUT_DAY].sum(1)
    log("tables done")
    plan = {"F": (tr_all + sh["val"] + sh["test"], ("val", "test")), "S": (tr_cut + sh["val"], ("val",)), "M": (hd_m + sh["val"], ("val",)), "A": (tr_cut, ())}
    targets = {"F": ("val", "test")}
    for v in variants:
        glob, snaps = plan[v]
        for split in targets.get(v, ("val",)):
            items = read_flat(split, "cand_item_id", mmap=False)
            p = np.searchsorted(U, items)
            assert np.array_equal(U[p], items)
            tot = glob[p].astype(np.float32)
            if snaps:
                rows, later = later_same_user(split, snaps)
                for e in EV:
                    tot[rows, e] -= later[e]
            assert (tot >= 0).all()
            for e in EV:
                save(v, split, count_name(e), tot[:, e])
            if v == "F":
                save(v, split, "xp_imp_c50", np.log1p(np.minimum(xp_all[p].astype(np.float32), 50.0)))
                save(v, split, "xp_imp_c50_aged", np.log1p(np.minimum(xp_cut[p].astype(np.float32), 50.0)))
            log(f"{v} {split}: counts saved, all>0 {(tot[:, 0] > 0).mean():.3f}")
        link_context(v)


def covis(variants):
    nval = len(read_feeds("val"))
    ntest = len(read_feeds("test"))
    plan = {
        "F": [("trF", np.arange(len(read_feeds("trF"))), False), ("val", np.arange(nval), True), ("test", np.arange(ntest), True)],
        "S": [("trA", np.arange(len(read_feeds("trA"))), False), ("val", np.arange(nval), True)],
        "M": [("trM", np.arange(len(read_feeds("trM"))), False), ("val", np.arange(nval), True)],
        "A": [("trA", np.arange(len(read_feeds("trA"))), False)],
    }
    for v in variants:
        index = cv.SequenceIndex(plan[v])
        log(f"{v}: index {len(index.items):,} occurrences, {len(index.lengths):,} sequences")
        for split in (("val", "test") if v == "F" else ("val",)):
            out = np.zeros((len(read_flat(split, "cand_fidx")), 3), np.float32)
            cv._query(index, split, np.arange(len(read_feeds(split))), out)
            for i, n in enumerate(cv.NAMES):
                save(v, split, n, out[:, i])
            log(f"{v} {split}: covis saved, pop>0 {(out[:, 1] > 0).mean():.3f}, invd>0 {(out[:, 0] > 0).mean():.3f}")
        del index
        link_context(v)


if __name__ == "__main__":
    globals()[sys.argv[1]](sys.argv[2:] or ["F", "S", "A"])
