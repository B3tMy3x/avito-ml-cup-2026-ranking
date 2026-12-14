"""Flat-native builder for the 28 `pair` 2-hop collaborative graph features (`pr_*`) directly from hv/flat arrays!

Zero parquet parsing needed: reads directly from <data_root>/hv/flat/{train,val,test} (already in flat candidate order!).
Proven +0.0048 SOLO aged-val jump (ABLATIONS:644: 0.39301 -> 0.39777 at only 6 epochs!).

Causality (100% honest, zero leakage):
  - Graph H = item -> users whose latest SOURCE feed has item in history (user > 0)
  - Graph C = item -> users who clicked item in a SOURCE feed
  - Train day d: source feeds = train days < d - LAG (LAG=2, i.e. <= d-3; matches test lag!)
  - Val / Test (fresh): source feeds = all train feeds
  - Val (agedM -> feature_cache_M/val): source feeds = train days <= last_train_day - 2 (<= 17.09, matches test!)
  - Own user always zeroed in neighbor accumulator.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import polars as pl
from numpy.lib.format import open_memmap

NAMES = [
    "pr_hHaff", "pr_hHpeak", "pr_hHcnt", "pr_hHsq", "pr_hHdeg", "pr_hHsum", "pr_hHcntn",
    "pr_hCaff", "pr_hCpeak", "pr_hCcnt", "pr_hCsq", "pr_hCdeg", "pr_hCsum", "pr_hCcntn",
    "pr_cHaff", "pr_cHpeak", "pr_cHcnt", "pr_cHsq", "pr_cHdeg", "pr_cHsum", "pr_cHcntn",
    "pr_cCaff", "pr_cCpeak", "pr_cCcnt", "pr_cCsq", "pr_cCdeg", "pr_cCsum", "pr_cCcntn",
]
LAG = 2
T0 = time.time()


def log(m: str) -> None:
    print(f"[pair_flat {(time.time() - T0) / 60:5.1f}m] {m}", flush=True)


def day_of(ts: np.ndarray) -> np.ndarray:
    return ((ts.astype(np.int64) + 3 * 3600) // 86400).astype(np.int32)


def load_flat_split(flat_dir: Path, split: str) -> dict:
    fd = flat_dir / split
    feeds = pl.read_parquet(fd / "feeds.parquet")
    M = feeds["M"].to_numpy().astype(np.int64)
    H = feeds["H"].to_numpy().astype(np.int64)
    co = np.r_[0, np.cumsum(M)].astype(np.int64)
    ho = np.r_[0, np.cumsum(H)].astype(np.int64)
    cand = np.load(fd / "cand_item_id.npy")
    hist = np.load(fd / "hist_item_id.npy")
    tgt = np.load(fd / "cand_target.npy") if (fd / "cand_target.npy").exists() else None
    ts = feeds["timestamp"].to_numpy().astype(np.int64)
    d = dict(
        feed=feeds["feed_id"].to_numpy().astype(np.int64),
        user=feeds["user_id"].to_numpy().astype(np.int64),
        ts=ts,
        day=day_of(ts),
        cand=cand,
        co=co,
        hist=hist,
        ho=ho,
        tgt=tgt,
    )
    log(f"Loaded flat/{split}: {len(M):,} feeds, {len(cand):,} cands, {len(hist):,} hist")
    return d


def ragged(offset: np.ndarray, ids: np.ndarray):
    lengths = offset[ids + 1] - offset[ids]
    end = np.cumsum(lengths, dtype=np.int64)
    start = end - lengths
    total = int(end[-1]) if len(end) else 0
    return np.repeat(offset[ids] - start, lengths) + np.arange(total), lengths


def make_lut(maxid: int, Q: dict, feeds: np.ndarray):
    cp, _ = ragged(Q["co"], feeds)
    hp, _ = ragged(Q["ho"], feeds)
    vocab = np.unique(np.concatenate([Q["cand"][cp], Q["hist"][hp]]))
    vocab = vocab[vocab > 0]
    lut = np.full(maxid + 1, -1, np.int32)
    lut[vocab] = np.arange(len(vocab), dtype=np.int32)
    return lut, len(vocab)


def csr(item: np.ndarray, user: np.ndarray, n_items: int, n_users: int):
    packed = np.unique(item.astype(np.int64) * n_users + user)
    it = packed // n_users
    ptr = np.r_[0, np.cumsum(np.bincount(it, minlength=n_items))].astype(np.int64)
    return ptr, (packed % n_users).astype(np.int32)


def build_graph(S: dict, src: np.ndarray, lut: np.ndarray, V: int):
    m = src & (S["user"] > 0)
    if not m.any():
        return None
    key = (S["ts"].astype(np.uint64) << np.uint64(32)) | (S["feed"].astype(np.uint64) & np.uint64(0xFFFFFFFF))
    latest = np.zeros(int(S["user"].max()) + 1, np.uint64)
    np.maximum.at(latest, S["user"][m], key[m])
    sel = np.flatnonzero(m & (latest[S["user"]] == key))
    users = S["user"][sel]
    # Deduplicate if identical ts+feed
    _, u_first = np.unique(users, return_index=True)
    sel = sel[u_first]
    users = users[u_first]
    nu = len(sel)
    ulut = np.full(len(latest), -1, np.int32)
    ulut[users] = np.arange(nu, dtype=np.int32)

    hp, hl = ragged(S["ho"], sel)
    it = lut[S["hist"][hp]]
    own = np.repeat(np.arange(nu, dtype=np.int64), hl)
    ok = it >= 0
    ptr, idx = csr(it[ok], own[ok], V, nu)
    del hp, it, own, ok

    srcf = np.flatnonzero(m)
    cp, cl = ragged(S["co"], srcf)
    click = S["tgt"][cp] > 0
    owner = np.repeat(srcf, cl)[click]
    ci = lut[S["cand"][cp[click]]]
    cu = ulut[S["user"][owner]]
    ok = (ci >= 0) & (cu >= 0)
    cptr, cidx = csr(ci[ok], cu[ok], V, nu)
    return dict(ptr=ptr, idx=idx, cp=cptr, ci=cidx, ulut=ulut, nu=nu, deg=np.diff(ptr))


G: dict = {}


def work(args):
    (feeds,) = args
    g, Q, lut = G["g"], G["Q"], G["lut"]
    ptr, idx, cp, ci, ulut, nu, deg = (g[k] for k in ("ptr", "idx", "cp", "ci", "ulut", "nu", "deg"))
    co, ho = Q["co"], Q["ho"]
    look = np.zeros(nu, np.float32)
    nrow = int((co[feeds + 1] - co[feeds]).sum())
    out = np.zeros((nrow, 28), np.float32)
    row0 = 0
    for i in feeds:
        ch = lut[Q["cand"][co[i]:co[i + 1]]]
        nc = len(ch)
        chv = ch >= 0
        chs = np.where(chv, ch, 0)
        u = Q["user"][i]
        own = ulut[u] if 0 < u < len(ulut) else -1
        for sk in range(2):
            anc = ch if sk else lut[Q["hist"][ho[i]:ho[i + 1]]]
            hh, first = np.unique(anc, return_index=True)
            a = hh >= 0
            a[a] &= (deg[hh[a]] > 0) & (deg[hh[a]] <= 2500)
            hh, first = hh[a], first[a]
            if not len(hh):
                continue
            pos, lens = ragged(ptr, hh)
            idf = (np.log1p(2500.0 / (lens + 1.0)) / 3.0).astype(np.float32)
            sim = (idf if sk else np.exp(-first / 128.0) * idf).astype(np.float32)
            idu = idx[pos]
            np.add.at(look, idu, np.repeat(sim, lens))
            if own >= 0:
                look[own] = 0.0
            si = np.searchsorted(hh, chs)
            se = chv & (si < len(hh)) & (hh[np.minimum(si, len(hh) - 1)] == chs)
            sw = np.zeros(nc, np.float32)
            sw[se] = sim[si[se]]
            seen = None
            for tk in range(2):
                pp, ii = (ptr, idx) if tk == 0 else (cp, ci)
                vi = np.flatnonzero(chv)
                cpos, clv = ragged(pp, ch[vi])
                cl = np.zeros(nc, np.int64)
                cl[vi] = clv
                tu = ii[cpos]
                nb = look[tu]
                rows = np.repeat(vi, clv)
                packed = rows.astype(np.int64) * nu + tu
                if tk == 0:
                    seen = packed
                    rep = sw[rows]
                elif seen is not None and len(seen):
                    mm = np.searchsorted(seen, packed)
                    both = (mm < len(seen)) & (seen[np.minimum(mm, len(seen) - 1)] == packed)
                    rep = sw[rows] * both
                else:
                    rep = 0.0
                nb = np.maximum(nb - rep, 0.0)
                nb[nb < 1e-4] = 0.0
                peak = np.zeros(nc, np.float32)
                np.maximum.at(peak, rows, nb)
                tot = np.bincount(rows, weights=nb, minlength=nc)
                cnt = np.bincount(rows, weights=(nb > 0).astype(float), minlength=nc)
                sq = np.bincount(rows, weights=nb.astype(np.float64) ** 2, minlength=nc)
                s = (sk * 2 + tk) * 7
                f = out[row0:row0 + nc, s:s + 7]
                den = (1.0 + cl) ** 0.5
                f[:, 0] = np.log1p(tot / den)
                f[:, 1] = np.log1p(peak)
                f[:, 2] = np.log1p(cnt)
                f[:, 3] = np.log1p(sq / den)
                f[:, 4] = np.log1p(cl)
                f[:, 5] = np.log1p(tot)
                f[:, 6] = np.log1p(cnt / den)
            look[idu] = 0.0
        row0 += nc
    rows, _ = ragged(co, feeds)
    for j, n in enumerate(NAMES):
        mm = np.load(f"{G['dir']}/{n}.npy", mmap_mode="r+")
        mm[rows] = out[:, j]
        mm.flush()
        del mm
    return len(feeds)


def run_split_block(name: str, S: dict, Q: dict, src: np.ndarray, feeds: np.ndarray, outdir: Path, workers: int, maxid: int):
    lut, V = make_lut(maxid, Q, feeds)
    g = build_graph(S, src, lut, V)
    if g is None:
        log(f"{name}: no source feeds -> zeros")
        return
    log(f"{name}: graph {g['nu']:,} users, H nnz {len(g['idx']):,}, C nnz {len(g['ci']):,}, vocab {V:,}; {len(feeds):,} feeds")
    G.update(g=g, Q=Q, lut=lut, dir=str(outdir))
    chunks = [(feeds[k::workers * 4],) for k in range(workers * 4)]
    with mp.get_context("fork").Pool(workers) as pool:
        done = sum(pool.map(work, chunks, chunksize=1))
    log(f"{name}: done {done:,} feeds")
    G.clear()


def alloc(outdir: Path, n: int):
    outdir.mkdir(parents=True, exist_ok=True)
    for nm in NAMES:
        mm = open_memmap(str(outdir / f"{nm}.npy"), mode="w+", dtype=np.float32, shape=(n,))
        del mm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--gcs-out", default="")
    args = ap.parse_args()

    root = Path(args.data_root)
    flat_dir = root / "hv/flat"
    cache_dir = root / "hv/feature_cache"
    aged_dir = root / "hv/feature_cache_M"

    S = load_flat_split(flat_dir, "train")
    V = load_flat_split(flat_dir, "val")
    T = load_flat_split(flat_dir, "test")
    tdays = np.unique(S["day"], return_counts=True)
    last = int(tdays[0][tdays[1] > 1000].max())
    maxid = int(max(max(d["cand"].max(), d["hist"].max()) for d in (S, V, T)))
    log(f"last_train_day={last}, max_item_id={maxid:,}, workers={args.workers}")

    # 1. val (fresh) & test & val (agedM) first (super fast: ~20s total!)
    for tag, Q, outdir, cut in [
        ("val", V, cache_dir / "val", 10**9),
        ("test", T, cache_dir / "test", 10**9),
        ("val_agedM", V, aged_dir / "val", last - 1),  # <= last - 2 = 17.09 (matches agedM!)
    ]:
        alloc(outdir, len(Q["cand"]))
        run_split_block(tag, S, Q, S["day"] < cut, np.arange(len(Q["feed"])), outdir, args.workers, maxid)

    # 2. train (by Moscow day d, source days < d - LAG)
    alloc(cache_dir / "train", len(S["cand"]))
    for d in np.unique(S["day"]):
        feeds = np.flatnonzero(S["day"] == d)
        if len(feeds) == 0:
            continue
        run_split_block(f"train_d{d}", S, S, S["day"] < d - LAG, feeds, cache_dir / "train", args.workers, maxid)

    if args.gcs_out:
        for sp, od in [("val", cache_dir / "val"), ("test", cache_dir / "test"),
                       ("val_agedM", aged_dir / "val"), ("train", cache_dir / "train")]:
            files = [str(od / f"{nm}.npy") for nm in NAMES]
            subprocess.run(["gcloud", "storage", "cp", *files, f"{args.gcs_out}/{sp}/"], check=False)
        log(f"Uploaded all 28 pair features to {args.gcs_out}")
    log("ALL DONE!")


if __name__ == "__main__":
    main()
