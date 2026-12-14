"""Extract co-visitation source sequences from train feeds for fresh and aged cutoffs.

Matches covisitation.source_feeds(): per known user the latest train feed, plus every feed of user 0.
Writes fake flat splits ~/data/hvmac/flat/trF (all train) and trA (train days <= 14.09, i.e. ts < 15.09 00:00 MSK)
with feeds.parquet (fidx in (timestamp, feed_id) order of the full train, as theirs) and hist_item_id.npy, so
covisitation.SequenceIndex can read them like a split.
"""
import time
from pathlib import Path

import numpy as np
import polars as pl
from numpy.lib.format import open_memmap

C = Path(os.environ.get("AVITO_COMP_DIR", "./data/avito/competition")); FL = Path(os.environ.get("AVITO_FLAT_DIR", "./data/hv/flat")); O = Path(os.environ.get("AVITO_TR_DIR", "./data/hv/tr"))
import os
CUT_DAY = int(os.environ.get("CUT_DAY", 20710))  # 14.09 (Moscow day number); train has 42 feeds on 15.09 and none on 16.09
t0 = time.time()
meta = pl.read_parquet(O / "meta.parquet").sort(["timestamp", "feed_id"]).with_row_index("gfidx")
assert meta["feed_id"].n_unique() == len(meta)
sel = {}
VS = os.environ.get("VS", "trF,trA").split(",")
for v, sub in [(v, meta if v == "trF" else meta.filter(pl.col("day") <= CUT_DAY)) for v in VS]:
    latest = sub.filter(pl.col("user_id") != 0).sort(["user_id", "timestamp", "gfidx"]).group_by("user_id").agg(pl.col("gfidx").last())["gfidx"]
    keep = pl.concat([latest, sub.filter(pl.col("user_id") == 0)["gfidx"]]).sort()
    f = meta.filter(pl.col("gfidx").is_in(keep.implode())).sort("gfidx")
    H = f["H"].to_numpy().astype(np.int64)
    off = np.r_[0, np.cumsum(H)[:-1]].astype(np.int64)
    feeds = pl.DataFrame({"fidx": np.arange(len(f), dtype=np.int32), "feed_id": f["feed_id"], "timestamp": f["timestamp"],
                          "user_id": f["user_id"], "M": np.zeros(len(f), np.int32), "H": H.astype(np.int32),
                          "cand_off": np.zeros(len(f), np.int64), "hist_off": off})
    (FL / v).mkdir(parents=True, exist_ok=True)
    feeds.write_parquet(FL / v / "feeds.parquet")
    mm = open_memmap(FL / v / "hist_item_id.npy", mode="w+", dtype=np.int32, shape=(int(H.sum()),))
    sel[v] = (dict(zip(f["feed_id"].to_list(), range(len(f)))), off, H, mm)
    print(f"{v}: {len(f):,} source feeds, {H.sum():,} items", flush=True)
files = sorted((C / "train" / "impressions").glob("*.parquet"))
for i, fp in enumerate(files):
    t = pl.read_parquet(fp, columns=["feed_id", "history__item_id"])
    fids = t["feed_id"].to_list()
    for v, (pos, off, H, mm) in sel.items():
        rows = [(r, pos[x]) for r, x in enumerate(fids) if x in pos]
        if not rows:
            continue
        r = np.array([a for a, _ in rows]); q = np.array([b for _, b in rows])
        sub = t[r]["history__item_id"]
        vals = sub.explode().drop_nulls().to_numpy()
        lens = sub.list.len().to_numpy()
        assert np.array_equal(lens, H[q])
        dst = (np.repeat(off[q] - np.r_[0, np.cumsum(lens)[:-1]].astype(np.int64), lens) + np.arange(lens.sum())).astype(np.int64)
        mm[dst] = vals
    if i % 100 == 0:
        print(f"file {i}/{len(files)} {time.time() - t0:.0f} s", flush=True)
for v in sel:
    sel[v][3].flush()
print(f"done {time.time() - t0:.0f} s", flush=True)
