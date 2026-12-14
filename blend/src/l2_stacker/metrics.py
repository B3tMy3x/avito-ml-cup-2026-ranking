"""Ranking metrics, per-feed normalization, prob-space blending, and leak diagnostics."""
from __future__ import annotations

import numpy as np


def z_feed(x: np.ndarray, inv: np.ndarray, nf: int, cnt: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = np.where(np.isfinite(x), x, np.nanmean(x))
    m = np.bincount(inv, x, nf) / cnt
    d = x - m[inv]
    sd = np.maximum(np.sqrt(np.bincount(inv, d * d, nf) / cnt), 1e-9)
    return (d / sd[inv]).astype(np.float32)


def softmax_feed(s: np.ndarray, inv: np.ndarray, nf: int, T: float = 1.0) -> np.ndarray:
    st = np.asarray(s, dtype=np.float64) * float(T)
    mx = np.full(nf, -1e30, dtype=np.float64)
    np.maximum.at(mx, inv, st)
    e = np.exp(st - mx[inv])
    return e / np.bincount(inv, e, nf)[inv]


def blend_probmix(
    s1: np.ndarray, s2: np.ndarray, inv: np.ndarray, nf: int, cnt: np.ndarray,
    w2: float = 0.15, temp: float = 2.5,
) -> np.ndarray:
    z1 = z_feed(s1, inv, nf, cnt).astype(np.float64)
    if w2 <= 0.0:
        return z1
    z2 = z_feed(s2, inv, nf, cnt).astype(np.float64)
    p1 = softmax_feed(z1, inv, nf, T=temp)
    p2 = softmax_feed(z2, inv, nf, T=temp)
    return np.log(np.maximum((1.0 - w2) * p1 + w2 * p2, 1e-15))


def _feed_int_rank(s: np.ndarray, inv: np.ndarray, st: np.ndarray) -> np.ndarray:
    o = np.lexsort((-s, inv))
    r = np.empty(len(s), dtype=np.float64)
    r[o] = np.arange(len(s)) - st[inv[o]]
    return r


def blend_rrf_dcg(
    s1: np.ndarray, s2: np.ndarray, inv: np.ndarray, nf: int, cnt: np.ndarray,
    w2: float = 0.25, mode: str = "pm_dcg", temp: float = 2.5, k_rrf: float = 5.0,
) -> np.ndarray:
    """50% z(ProbMix(T)) + 50% z(DCG-Rank) blender (or pure RRF)."""
    st = np.r_[0, np.cumsum(cnt)[:-1]]
    r1 = _feed_int_rank(s1, inv, st)
    r2 = _feed_int_rank(s2, inv, st)
    if mode == "rrf":
        return (1.0 - w2) / (r1 + k_rrf) + w2 / (r2 + k_rrf)
    dcg = (1.0 - w2) / np.log2(r1 + 2.0) + w2 / np.log2(r2 + 2.0)
    pm = blend_probmix(s1, s2, inv, nf, cnt, w2=w2, temp=temp)
    return 0.5 * z_feed(pm, inv, nf, cnt) + 0.5 * z_feed(dcg, inv, nf, cnt)


def apply_leak_subtraction(
    scores: np.ndarray, llr: np.ndarray, d80: np.ndarray, lk4: np.ndarray, wit: np.ndarray,
    inv: np.ndarray, nf: int, cnt: np.ndarray, lks: float = 0.05,
) -> np.ndarray:
    if lks <= 0.0:
        return scores
    LK = np.column_stack([0.5 * llr + 0.5 * d80, lk4, wit]).astype(np.float64)
    dm = lambda x: x - (np.bincount(inv, x, nf) / cnt)[inv]
    Lc = np.column_stack([dm(LK[:, j]) for j in range(3)])
    b = np.linalg.lstsq(Lc, dm(scores), rcond=None)[0]
    return scores - lks * (Lc @ b)


def leak_r2_on_mask(
    inv_all: np.ndarray, scores: np.ndarray, llr: np.ndarray, d80: np.ndarray,
    lk4: np.ndarray, wit: np.ndarray, feed_mask: np.ndarray,
) -> float:
    rm = feed_mask[inv_all]
    inv = np.unique(inv_all[rm], return_inverse=True)[1]
    nf = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=nf).astype(np.float64)
    dm = lambda x: x - (np.bincount(inv, x, nf) / cnt)[inv]
    LK = np.column_stack([0.5 * llr[rm] + 0.5 * d80[rm], lk4[rm], wit[rm]]).astype(np.float64)
    Lc = np.column_stack([dm(LK[:, j]) for j in range(3)])
    yc = dm(scores[rm].astype(np.float64))
    b = np.linalg.lstsq(Lc, yc, rcond=None)[0]
    pred = Lc @ b
    return float(np.var(pred) / max(np.var(yc), 1e-12))


def ndcg_feeds(
    scores: np.ndarray, y: np.ndarray, inv: np.ndarray, nf: int, st: np.ndarray, ideal: np.ndarray,
) -> np.ndarray:
    s = np.where(np.isfinite(scores), scores, -1e9).astype(np.float32)
    o = np.lexsort((y, -s, inv))
    return np.bincount(inv[o], y[o] / np.log2(np.arange(len(s)) - st[inv[o]] + 2), nf) / ideal
