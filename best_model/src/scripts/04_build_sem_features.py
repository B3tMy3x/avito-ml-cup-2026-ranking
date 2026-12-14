"""Pure-JAX + Numba multi-scale semantic cluster transition lifts (K=1024, K=256, 5-fold user OOF on train)
+ within-category exposure excess (xp_cat_excess) + behavioral interaction-to-exposure ratio (it_hist_to_imp).

Runs spherical k-means on TPU v5e (~5s) and Numba parallel count accumulation across all host CPU cores (~30s).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
from numba import njit, prange

T0 = time.time()


def say(msg: str) -> None:
    print(f"[sem_jax {(time.time() - T0) / 60:5.1f}m] {msg}", flush=True)


def read_emb_mm(raw_dir: Path, split: str) -> np.memmap:
    d = raw_dir / split / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    return np.memmap(d / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]), order=meta["order"])


def fit_spherical_kmeans_jax(emb_mm: np.memmap, k: int, n_sample: int = 300_000, n_iter: int = 20, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(emb_mm), min(len(emb_mm), n_sample), replace=False))
    x_np = np.asarray(emb_mm[idx], dtype=np.float32)
    norms = np.linalg.norm(x_np, axis=1)
    x_np = x_np[norms > 1e-3]
    x_np /= np.linalg.norm(x_np, axis=1, keepdims=True)
    centers = jnp.asarray(x_np[rng.choice(len(x_np), k, replace=False)], dtype=jnp.float32)
    x_dev = jnp.asarray(x_np, dtype=jnp.bfloat16)

    @jax.jit
    def step(c):
        c_bf = c.astype(jnp.bfloat16)
        # Process in chunks to keep HBM light
        cid = (x_dev @ c_bf.T).argmax(axis=1)
        acc = jnp.zeros_like(c).at[cid].add(x_dev.astype(jnp.float32))
        cn = jnp.linalg.norm(acc, axis=1, keepdims=True)
        return jnp.where(cn > 1e-6, acc / jnp.maximum(cn, 1e-6), c)

    for _ in range(n_iter):
        centers = step(centers)
    return np.asarray(centers, dtype=np.float32)


def assign_clusters_jax(emb_mm: np.memmap, centers_np: np.ndarray) -> np.ndarray:
    n = len(emb_mm)
    codes = np.full(n + 1, -1, dtype=np.int16)
    ct = jnp.asarray(centers_np.T, dtype=jnp.bfloat16)

    @jax.jit
    def assign_chunk(x_i8):
        x = x_i8.astype(jnp.float32)
        norms = jnp.linalg.norm(x, axis=1)
        xn = (x / jnp.maximum(norms[:, None], 1e-3)).astype(jnp.bfloat16)
        cid = (xn @ ct).argmax(axis=1)
        return jnp.where(norms > 1e-3, cid, -1).astype(jnp.int16)

    BS = 131072
    for lo in range(0, n, BS):
        hi = min(lo + BS, n)
        chunk = np.asarray(emb_mm[lo:hi])
        if len(chunk) < BS:
            pad = np.zeros((BS - len(chunk), 128), dtype=chunk.dtype)
            res = np.asarray(assign_chunk(jnp.asarray(np.vstack([chunk, pad]))))[:len(chunk)]
        else:
            res = np.asarray(assign_chunk(jnp.asarray(chunk)))
        codes[lo:hi] = res
    return codes


@njit
def _recent_unique(hist_codes: np.ndarray, lo: int, hi: int, max_u: int = 16, max_scan: int = 96) -> np.ndarray:
    out = np.empty(max_u, np.int16)
    n = 0
    lim = min(hi, lo + max_scan)
    for idx in range(lo, lim):
        c = hist_codes[idx]
        if c < 0:
            continue
        dup = False
        for j in range(n):
            if out[j] == c:
                dup = True
                break
        if not dup:
            out[n] = c
            n += 1
            if n == max_u:
                break
    return out[:n]


@njit
def _accum_fold(
    cand_off: np.ndarray, cand_m: np.ndarray, hist_off: np.ndarray, hist_h: np.ndarray,
    cand_code: np.ndarray, hist_code: np.ndarray, target: np.ndarray, pos: np.ndarray,
    folds: np.ndarray, k: int, n_folds: int,
):
    pos_cnt = np.zeros((n_folds, k, k), np.float32)
    ctrl_cnt = np.zeros((n_folds, k, k), np.float32)
    c_pos = np.zeros((n_folds, k), np.float32)
    c_ctrl = np.zeros((n_folds, k), np.float32)

    for f in range(len(cand_off)):
        clo = cand_off[f]
        chi = clo + cand_m[f]
        hlo = hist_off[f]
        hhi = hlo + hist_h[f]
        nclick = 0
        for i in range(clo, chi):
            if target[i] > 0:
                nclick += 1
        if nclick == 0:
            continue
        recent = _recent_unique(hist_code, hlo, hhi)
        nr = len(recent)
        fk = folds[f]
        for i in range(clo, chi):
            if target[i] <= 0:
                continue
            ci = cand_code[i]
            if ci < 0:
                continue
            b0 = b1 = b2 = b3 = 1000000
            o0 = o1 = o2 = o3 = -1
            pi = int(pos[i])
            for j in range(clo, chi):
                if target[j] > 0:
                    continue
                cj = cand_code[j]
                if cj < 0:
                    continue
                gap = abs(pi - int(pos[j]))
                if gap < b3:
                    if gap < b0:
                        b3, o3 = b2, o2; b2, o2 = b1, o1; b1, o1 = b0, o0; b0, o0 = gap, cj
                    elif gap < b1:
                        b3, o3 = b2, o2; b2, o2 = b1, o1; b1, o1 = gap, cj
                    elif gap < b2:
                        b3, o3 = b2, o2; b2, o2 = gap, cj
                    else:
                        b3, o3 = gap, cj
            n_ctrl = (1 if o0 >= 0 else 0) + (1 if o1 >= 0 else 0) + (1 if o2 >= 0 else 0) + (1 if o3 >= 0 else 0)
            if n_ctrl == 0:
                continue
            inv_nc = np.float32(1.0 / nclick)
            c_pos[fk, ci] += inv_nc
            w_ctrl = inv_nc / np.float32(n_ctrl)
            if o0 >= 0: c_ctrl[fk, o0] += w_ctrl
            if o1 >= 0: c_ctrl[fk, o1] += w_ctrl
            if o2 >= 0: c_ctrl[fk, o2] += w_ctrl
            if o3 >= 0: c_ctrl[fk, o3] += w_ctrl
            for t in range(nr):
                hc = recent[t]
                w = inv_nc / np.float32(np.sqrt(1.0 + t))
                pos_cnt[fk, hc, ci] += w
                wc = w / np.float32(n_ctrl)
                if o0 >= 0: ctrl_cnt[fk, hc, o0] += wc
                if o1 >= 0: ctrl_cnt[fk, hc, o1] += wc
                if o2 >= 0: ctrl_cnt[fk, hc, o2] += wc
                if o3 >= 0: ctrl_cnt[fk, hc, o3] += wc
    return pos_cnt, ctrl_cnt, c_pos, c_ctrl


@njit(parallel=True)
def _score_split_par(
    cand_off: np.ndarray, cand_m: np.ndarray, hist_off: np.ndarray, hist_h: np.ndarray,
    cand_code: np.ndarray, hist_code: np.ndarray,
    lifts: np.ndarray, priors: np.ndarray, folds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_cand = len(cand_code)
    out_mean = np.zeros(n_cand, np.float32)
    out_max = np.zeros(n_cand, np.float32)
    out_prior = np.zeros(n_cand, np.float32)
    for f in prange(len(cand_off)):
        clo = cand_off[f]
        chi = clo + cand_m[f]
        hlo = hist_off[f]
        hhi = hlo + hist_h[f]
        tab = folds[f] if folds[f] >= 0 else 0
        recent = _recent_unique(hist_code, hlo, hhi)
        nr = len(recent)
        for i in range(clo, chi):
            ci = cand_code[i]
            if ci < 0:
                continue
            out_prior[i] = priors[tab, ci]
            if nr == 0:
                continue
            s = np.float32(0.0)
            ws = np.float32(0.0)
            mx = np.float32(-1e9)
            for t in range(nr):
                v = lifts[tab, recent[t], ci]
                w = np.float32(1.0 / np.sqrt(1.0 + t))
                s += w * v
                ws += w
                if v > mx:
                    mx = v
            out_mean[i] = s / ws
            out_max[i] = mx
    return out_mean, out_max, out_prior


def _make_tables(pos_cnt, ctrl_cnt, c_pos, c_ctrl, alpha=20.0):
    base_rate = float(c_pos.sum() + 1.0) / float(c_ctrl.sum() + 1.0)
    prior = np.log((c_pos + alpha * base_rate) / (c_ctrl + alpha)).astype(np.float32)
    e_prior = np.exp(prior)[None, :]
    lift = (np.log((pos_cnt + alpha * e_prior) / (ctrl_cnt + alpha)) - prior[None, :]).astype(np.float32)
    return lift, prior


def main() -> None:
    root = Path(os.environ.get("DATA_ROOT", "./data"))
    flat_dir = root / "hv/flat"
    cache_dir = root / "hv/feature_cache"
    raw_dir = root / "avito/competition"

    tr_fd = pl.read_parquet(flat_dir / "train/feeds.parquet")
    tr_coff = tr_fd["cand_off"].to_numpy().astype(np.int64)
    tr_cm = tr_fd["M"].to_numpy().astype(np.int64)
    tr_hoff = tr_fd["hist_off"].to_numpy().astype(np.int64)
    tr_hh = tr_fd["H"].to_numpy().astype(np.int64)
    u = tr_fd["user_id"].to_numpy().astype(np.uint64)
    tr_folds = ((((u * np.uint64(2654435761)) % np.uint64(2**32)) >> np.uint64(7)).astype(np.int64) % 5).astype(np.int32)

    tr_cemb = np.load(flat_dir / "train/cand_emb_idx.npy").astype(np.int64)
    tr_hemb = np.load(flat_dir / "train/hist_emb_idx.npy").astype(np.int64)
    tr_y = np.load(flat_dir / "train/cand_target.npy")
    tr_pos = np.load(flat_dir / "train/cand_pos.npy")
    tr_mm = read_emb_mm(raw_dir, "train")

    splits_meta = {}
    for sp in ("val", "test"):
        fd = pl.read_parquet(flat_dir / sp / "feeds.parquet")
        splits_meta[sp] = (
            fd["cand_off"].to_numpy().astype(np.int64),
            fd["M"].to_numpy().astype(np.int64),
            fd["hist_off"].to_numpy().astype(np.int64),
            fd["H"].to_numpy().astype(np.int64),
            np.load(flat_dir / sp / "cand_emb_idx.npy").astype(np.int64),
            np.load(flat_dir / sp / "hist_emb_idx.npy").astype(np.int64),
            read_emb_mm(raw_dir, sp),
        )

    for k in (1024, 256):
        if (cache_dir / f"test/sem{k}_prior.npy").exists():
            say(f"K={k} already exists, skipping")
            continue
        say(f"Fitting spherical k-means K={k} on JAX...")
        centers = fit_spherical_kmeans_jax(tr_mm, k=k)
        tr_lut = assign_clusters_jax(tr_mm, centers)
        tr_cc = tr_lut[np.where(tr_cemb >= 0, tr_cemb, len(tr_mm))]
        tr_hc = tr_lut[np.where(tr_hemb >= 0, tr_hemb, len(tr_mm))]
        say(f"K={k}: accumulating 5-fold position-matched counts...")
        pf, cf, cpf, ccf = _accum_fold(tr_coff, tr_cm, tr_hoff, tr_hh, tr_cc, tr_hc, tr_y, tr_pos, tr_folds, k, 5)
        tp, tc, tcp, tcc = pf.sum(0), cf.sum(0), cpf.sum(0), ccf.sum(0)
        oof_l = np.empty((5, k, k), np.float32); oof_p = np.empty((5, k), np.float32)
        for fk in range(5):
            oof_l[fk], oof_p[fk] = _make_tables(tp - pf[fk], tc - cf[fk], tcp - cpf[fk], tcc - ccf[fk])
        fl, fp = _make_tables(tp, tc, tcp, tcc)

        say(f"K={k}: scoring train (5-fold OOF)...")
        m_tr, x_tr, p_tr = _score_split_par(tr_coff, tr_cm, tr_hoff, tr_hh, tr_cc, tr_hc, oof_l, oof_p, tr_folds)
        np.save(cache_dir / f"train/sem{k}_mean.npy", m_tr)
        np.save(cache_dir / f"train/sem{k}_max.npy", x_tr)
        np.save(cache_dir / f"train/sem{k}_prior.npy", p_tr)
        del tr_cc, tr_hc, m_tr, x_tr, p_tr

        for sp in ("val", "test"):
            coff, cm, hoff, hh, cemb, hemb, mm = splits_meta[sp]
            lut = assign_clusters_jax(mm, centers)
            cc = lut[np.where(cemb >= 0, cemb, len(mm))]
            hc = lut[np.where(hemb >= 0, hemb, len(mm))]
            nf = np.full(len(coff), -1, dtype=np.int32)
            ms, xs, ps = _score_split_par(coff, cm, hoff, hh, cc, hc, fl[None], fp[None], nf)
            np.save(cache_dir / f"{sp}/sem{k}_mean.npy", ms)
            np.save(cache_dir / f"{sp}/sem{k}_max.npy", xs)
            np.save(cache_dir / f"{sp}/sem{k}_prior.npy", ps)
            say(f"K={k} {sp}: mean_std={ms.std():.4f} max_std={xs.std():.4f} prior_std={ps.std():.4f}")

    # Exposure excess within category + interaction-to-exposure ratio
    say("Building xp_cat_excess and it_hist_to_imp...")
    tr_cat = np.load(flat_dir / "train/cand_category_id.npy").astype(np.int64)
    tr_xp = np.log1p(np.maximum(np.nan_to_num(np.load(cache_dir / "train/xp_imp_c50.npy").astype(np.float32), nan=0.0), 0.0))
    n_cat = int(tr_cat.max()) + 1
    cat_mean = (np.bincount(tr_cat, weights=tr_xp.astype(np.float64), minlength=n_cat)
                / np.maximum(np.bincount(tr_cat, minlength=n_cat), 1.0)).astype(np.float32)
    del tr_cat, tr_xp
    for sp in ("train", "val", "test"):
        cat = np.load(flat_dir / f"{sp}/cand_category_id.npy").astype(np.int64)
        xp = np.log1p(np.maximum(np.nan_to_num(np.load(cache_dir / f"{sp}/xp_imp_c50.npy").astype(np.float32), nan=0.0), 0.0))
        ih = np.log1p(np.maximum(np.nan_to_num(np.load(cache_dir / f"{sp}/it_hist_all_luo.npy").astype(np.float32), nan=0.0), 0.0))
        np.save(cache_dir / f"{sp}/xp_cat_excess.npy", (xp - cat_mean[np.minimum(cat, n_cat - 1)]).astype(np.float32))
        np.save(cache_dir / f"{sp}/it_hist_to_imp.npy", (ih - xp).astype(np.float32))
        say(f"{sp}: saved xp_cat_excess & it_hist_to_imp")
    say("ALL DONE!")


if __name__ == "__main__":
    main()
