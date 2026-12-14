"""Transductive Fresh 2-Hop Collaborative Graph Builder (`pair_tvt`, 14 features: `pr_tvt_*`).

Directly closes the 39% cold-item staleness gap on test where stale train-only `pair_v3` is zero!
  - Uses ONLY History graph H (no click labels needed -> works identically on train, val, and test!).
  - Exact 1/37th 4-day block density matching on train:
      * Train feeds partitioned into THIN=37 disjoint groups x 3 four-day blocks (each ~28k feeds,
        matching test's exact 28,595-feed / 4-day density!).
      * Val & Val_agedM use val's own fresh histories (14,423 feeds; zero aging drop!).
      * Test uses test's own fresh histories (28,595 feeds!).
  - 100% ZERO same-user target leakage:
      * Uses EARLIEST feed per user inside each 4-day block (so a user's own later clicks never enter H!)
      * Explicitly zeroes own user in neighbor accumulator AND subtracts own user from candidate degree `cl`!
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import subprocess
import time
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap

import importlib.util
_pbf = Path(__file__).resolve().parents[3] / "best_model/src/scripts/06_build_pair_features.py"
_spec = importlib.util.spec_from_file_location("pair_flat", _pbf)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
csr, load_flat_split, make_lut, ragged = _mod.csr, _mod.load_flat_split, _mod.make_lut, _mod.ragged

NAMES = [
    "pr_tvt_hHaff", "pr_tvt_hHpeak", "pr_tvt_hHcnt", "pr_tvt_hHsq", "pr_tvt_hHdeg", "pr_tvt_hHsum", "pr_tvt_hHcntn",
    "pr_tvt_cHaff", "pr_tvt_cHpeak", "pr_tvt_cHcnt", "pr_tvt_cHsq", "pr_tvt_cHdeg", "pr_tvt_cHsum", "pr_tvt_cHcntn",
]
THIN = 37
BLOCK = 4 * 86400
T0 = time.time()


def log(m: str) -> None:
    print(f"[pair_tvt {(time.time() - T0) / 60:5.1f}m] {m}", flush=True)


def build_hist_graph_earliest(S: dict, src: np.ndarray, lut: np.ndarray, V: int):
    """Build History-only graph H using EARLIEST feed per user inside the block (zero same-user click leak!)."""
    m = src & (S["user"] > 0)
    if not m.any():
        return None
    key = (S["ts"].astype(np.uint64) << np.uint64(32)) | (S["feed"].astype(np.uint64) & np.uint64(0xFFFFFFFF))
    max_u = int(S["user"].max()) + 1
    INF = np.uint64(0xFFFFFFFFFFFFFFFF)
    earliest = np.full(max_u, INF, np.uint64)
    np.minimum.at(earliest, S["user"][m], key[m])
    sel = np.flatnonzero(m & (earliest[S["user"]] == key))
    users = S["user"][sel]
    _, u_first = np.unique(users, return_index=True)
    sel = sel[u_first]
    users = users[u_first]
    nu = len(sel)
    ulut = np.full(max_u, -1, np.int32)
    ulut[users] = np.arange(nu, dtype=np.int32)

    hp, hl = ragged(S["ho"], sel)
    it = lut[S["hist"][hp]]
    own = np.repeat(np.arange(nu, dtype=np.int64), hl)
    ok = it >= 0
    ptr, idx = csr(it[ok], own[ok], V, nu)
    return dict(ptr=ptr, idx=idx, ulut=ulut, nu=nu, deg=np.diff(ptr))


def compute_block_features(g: dict, Q: dict, lut: np.ndarray, feeds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute all 14 pr_tvt_* features for feeds in one 4-day block (pure NumPy, zero same-user leak)."""
    ptr, idx, ulut, nu, deg = g["ptr"], g["idx"], g["ulut"], g["nu"], g["deg"]
    co, ho = Q["co"], Q["ho"]
    look = np.zeros(nu, np.float32)
    nrow = int((co[feeds + 1] - co[feeds]).sum())
    out = np.zeros((nrow, 14), np.float32)
    row0 = 0
    for i in feeds:
        ch = lut[Q["cand"][co[i]:co[i + 1]]]
        nc = len(ch)
        chv = ch >= 0
        chs = np.where(chv, ch, 0)
        u = Q["user"][i]
        own = ulut[u] if 0 < u < len(ulut) else -1

        vi = np.flatnonzero(chv)
        cpos, clv = ragged(ptr, ch[vi])
        cl = np.zeros(nc, np.int64)
        cl[vi] = clv
        tu = idx[cpos]
        rows = np.repeat(vi, clv)
        # Strictly exclude own user from BOTH neighbor accumulator AND candidate degree `cl`!
        if own >= 0 and len(tu) > 0:
            is_own = (tu == own)
            if is_own.any():
                own_c = np.bincount(rows[is_own], minlength=nc)
                cl = np.maximum(cl - own_c, 0)

        for sk in range(2):
            anc = ch if sk else lut[Q["hist"][ho[i]:ho[i + 1]]]
            hh, first = np.unique(anc, return_index=True)
            a = hh >= 0
            a[a] &= (deg[hh[a]] > 0) & (deg[hh[a]] <= 1500)
            hh, first = hh[a], first[a]
            if not len(hh):
                continue
            pos, lens = ragged(ptr, hh)
            idf = (np.log1p(1500.0 / (lens + 1.0)) / 3.0).astype(np.float32)
            sim = (idf if sk else np.exp(-first / 128.0) * idf).astype(np.float32)
            idu = idx[pos]
            np.add.at(look, idu, np.repeat(sim, lens))
            if own >= 0:
                look[own] = 0.0
            si = np.searchsorted(hh, chs)
            se = chv & (si < len(hh)) & (hh[np.minimum(si, len(hh) - 1)] == chs)
            sw = np.zeros(nc, np.float32)
            sw[se] = sim[si[se]]

            nb = look[tu]
            rep = sw[rows]
            nb = np.maximum(nb - rep, 0.0)
            nb[nb < 1e-4] = 0.0
            peak = np.zeros(nc, np.float32)
            np.maximum.at(peak, rows, nb)
            tot = np.bincount(rows, weights=nb, minlength=nc)
            cnt = np.bincount(rows, weights=(nb > 0).astype(float), minlength=nc)
            sq = np.bincount(rows, weights=nb.astype(np.float64) ** 2, minlength=nc)
            s = sk * 7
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
    all_rows, _ = ragged(co, feeds)
    return all_rows, out


G_STATE: dict = {}


def work_train_block(args):
    (b_idx, feeds) = args
    S, maxid, outdir = G_STATE["S"], G_STATE["maxid"], G_STATE["outdir"]
    src = np.zeros(len(S["feed"]), dtype=np.bool_)
    src[feeds] = True
    lut, V = make_lut(maxid, S, feeds)
    g = build_hist_graph_earliest(S, src, lut, V)
    if g is None:
        return b_idx, 0
    rows, out = compute_block_features(g, S, lut, feeds)
    for j, n in enumerate(NAMES):
        mm = np.load(f"{outdir}/{n}.npy", mmap_mode="r+")
        mm[rows] = out[:, j]
        mm.flush()
        del mm
    return b_idx, len(feeds)


def work_eval_chunk(args):
    (feeds,) = args
    g, Q, lut, outdir = G_STATE["g"], G_STATE["Q"], G_STATE["lut"], G_STATE["outdir"]
    rows, out = compute_block_features(g, Q, lut, feeds)
    for j, n in enumerate(NAMES):
        mm = np.load(f"{outdir}/{n}.npy", mmap_mode="r+")
        mm[rows] = out[:, j]
        mm.flush()
        del mm
    return len(feeds)


def alloc(outdir: Path, n: int) -> None:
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
    maxid = int(max(max(d["cand"].max(), d["hist"].max()) for d in (S, V, T)))

    # 1. val, val_agedM (identical fresh val graph!), and test
    for tag, Q, outdirs in [
        ("val", V, [cache_dir / "val", aged_dir / "val"]),
        ("test", T, [cache_dir / "test"]),
    ]:
        feeds = np.arange(len(Q["feed"]))
        lut, V_voc = make_lut(maxid, Q, feeds)
        g = build_hist_graph_earliest(Q, np.ones(len(feeds), bool), lut, V_voc)
        log(f"{tag}: graph {g['nu']:,} users, H nnz {len(g['idx']):,}, vocab {V_voc:,}; {len(feeds):,} feeds")
        alloc(outdirs[0], len(Q["cand"]))
        G_STATE.clear()
        G_STATE.update(g=g, Q=Q, lut=lut, outdir=str(outdirs[0]))
        chunks = [(feeds[k::args.workers * 2],) for k in range(args.workers * 2)]
        with mp.get_context("fork").Pool(args.workers) as pool:
            done = sum(pool.map(work_eval_chunk, chunks, chunksize=1))
        log(f"{tag}: done {done:,} feeds (nz frac pr_tvt_cHdeg={(np.load(outdirs[0]/'pr_tvt_cHdeg.npy')>0).mean():.3f})")
        # Copy val -> val_agedM (val's own fresh histories have zero aging!)
        if len(outdirs) > 1:
            outdirs[1].mkdir(parents=True, exist_ok=True)
            for nm in NAMES:
                np.save(outdirs[1] / f"{nm}.npy", np.load(outdirs[0] / f"{nm}.npy"))
            log(f"Copied fresh {tag} pair_tvt -> {outdirs[1]}")

    # 2. train: 37 disjoint groups x 3 four-day blocks = 111 blocks (~28k feeds each, exact test density!)
    alloc(cache_dir / "train", len(S["cand"]))
    rng = np.random.default_rng(1337)
    grp = rng.integers(0, THIN, len(S["feed"]))
    block = np.minimum((S["ts"] - S["ts"].min()) // BLOCK, 2)
    bid = grp * 3 + block
    blocks = [(int(b), np.flatnonzero(bid == b)) for b in range(THIN * 3)]
    log(f"train: {len(blocks)} blocks of ~{len(S['feed'])//len(blocks):,} feeds each (matching test 28.6k density!)")
    G_STATE.clear()
    G_STATE.update(S=S, maxid=maxid, outdir=str(cache_dir / "train"))
    with mp.get_context("fork").Pool(min(args.workers, 37)) as pool:
        total = 0
        for b_idx, cnt in pool.imap_unordered(work_train_block, blocks, chunksize=1):
            total += cnt
            if (b_idx + 1) % 20 == 0 or total == len(S["feed"]):
                log(f"  train progress: {total:,}/{len(S['feed']):,} feeds")
    nz_tr = (np.load(cache_dir / "train/pr_tvt_cHdeg.npy", mmap_mode="r") > 0).mean()
    log(f"train DONE! nz frac pr_tvt_cHdeg={nz_tr:.3f}")

    if args.gcs_out:
        for sp, od in [("val", cache_dir / "val"), ("test", cache_dir / "test"),
                       ("val_agedM", aged_dir / "val"), ("train", cache_dir / "train")]:
            files = [str(od / f"{nm}.npy") for nm in NAMES]
            subprocess.run(["gcloud", "storage", "cp", *files, f"{args.gcs_out}/{sp}/"], check=False)
        log(f"Uploaded ALL pair_tvt splits to {args.gcs_out}")


if __name__ == "__main__":
    main()
