"""Fast 4-chip TPU V3-384d Super-Teacher Dumper (for Wave-3 Pure-Neural KD & lk4_v2).

Evaluates a weighted blend of trained ModelV3 checkpoints on train (247M rows),
val (fresh), val (agedM), and test, standardizing each model's logits per feed
to unit std (scaled by --logit-scale, default 1.0) so architectures with different
logit temperatures blend cleanly, then saves float32 .npy arrays + uploads to GCS.

Usage:
    python -u factory/jax_hv/dump_v3_teacher.py \
        --out-prefix ./outputs/v3_super_teacher \
        --gcs-out  \
        --spec blend/configs/recipes/model_v3_sota384_pt_pair.toml:./outputs/v3_sota384_pt256_pair_reg_s1_ckpt.pkl:0.40 \
        --spec blend/configs/recipes/model_v3_sota384_bigru_pair.toml:./outputs/v3_sota384_bigru_pair_reg_s0_ckpt.pkl:0.30 \
        --spec blend/configs/recipes/model_v3_sota384_pt_pf.toml:./outputs/v3_sota384_pt256_pf_reg_s0_ckpt.pkl:0.30
"""
from __future__ import annotations

import argparse
import concurrent.futures
import pickle

from jax_hv.ckpt_io import load_v3_checkpoint
import subprocess
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jax_hv.dense import compute_dense_features
from jax_hv.model_v3 import ModelV3Config, forward_v3
from jax_hv.pretrain_next_item import PretrainConfig  # noqa: F401
from jax_hv.train import (
    HostSplit,
    K_BUCKETS,
    M_BUCKETS,
    _prep_units,
    load_view_from_toml,
    ndcg_np,
    shard_batch,
)


def say(msg: str, t0: float) -> None:
    print(f"[dump_teacher {(time.time() - t0) / 60:5.1f}m] {msg}", flush=True)


def center_per_feed(scores: np.ndarray, offsets: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Subtract per-feed mean (preserving true per-feed sharpness/confidence!)."""
    s = scores.astype(np.float64, copy=False)
    mean_f = np.add.reduceat(s, offsets) / np.maximum(sizes, 1)
    return (s - np.repeat(mean_f, sizes)).astype(np.float32)


def fit_ce_scale(scores: np.ndarray, targets: np.ndarray, offsets: np.ndarray, sizes: np.ndarray) -> tuple[float, float]:
    """Find scalar alpha > 0 minimizing feed-averaged listwise softmax cross-entropy."""
    s = scores.astype(np.float64, copy=False)
    y = targets.astype(np.float64, copy=False)
    pos_f = np.add.reduceat(y, offsets)
    valid = pos_f > 0
    y_norm = y / np.maximum(np.repeat(pos_f, sizes), 1.0)

    def ce(alpha: float) -> float:
        x = alpha * s
        mx = np.maximum.reduceat(x, offsets)
        ex = np.exp(x - np.repeat(mx, sizes))
        lse = np.log(np.maximum(np.add.reduceat(ex, offsets), 1e-12)) + mx
        lp = x - np.repeat(lse, sizes)
        pf = -np.add.reduceat(y_norm * lp, offsets)
        return float(pf[valid].mean())

    # Coarse log-grid then golden-section refinement
    grid = np.geomspace(0.05, 3.0, 28)
    vals = [ce(float(a)) for a in grid]
    best_i = int(np.argmin(vals))
    lo = float(grid[max(0, best_i - 1)])
    hi = float(grid[min(len(grid) - 1, best_i + 1)])
    phi = (5.0 ** 0.5 - 1.0) / 2.0
    for _ in range(18):
        m1 = hi - phi * (hi - lo)
        m2 = lo + phi * (hi - lo)
        if ce(m1) < ce(m2):
            hi = m2
        else:
            lo = m1
    best_a = 0.5 * (lo + hi)
    return best_a, ce(best_a)


def zscore_per_feed(scores: np.ndarray, offsets: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Standardize scores within each feed to mean 0, std 1 (float32)."""
    s = scores.astype(np.float64, copy=False)
    sum_f = np.add.reduceat(s, offsets)
    mean_f = sum_f / np.maximum(sizes, 1)
    diff = s - np.repeat(mean_f, sizes)
    var_f = np.add.reduceat(diff * diff, offsets) / np.maximum(sizes, 1)
    std_f = np.sqrt(np.maximum(var_f, 1e-8))
    return (diff / np.repeat(std_f, sizes)).astype(np.float32)


def predict_split_fast(
    split: HostSplit,
    params_rep: dict[str, Any],
    stats_rep: tuple[jax.Array, jax.Array],
    cfg: ModelV3Config,
    raw_idx: tuple[int, ...],
    ranked_idx: tuple[int, ...],
    extra_v2: bool,
    n_devices: int,
    t0: float,
    label: str,
    extra_v35: bool = False,
) -> np.ndarray:
    def _eval_step(params, stats, batch):
        b = _prep_units(batch)
        dense_raw, cos = compute_dense_features(b, raw_idx, ranked_idx, extra_v2, extra_v35)
        scores, _ = forward_v3(params, stats, b, dense_raw, cos, cfg, rng=None, train=False, inference_domain=1)
        return scores

    p_eval = jax.pmap(_eval_step, axis_name="data")
    scores_out = np.zeros(split.n_candidates, dtype=np.float32)

    fids_all = np.arange(split.n_feeds)
    fs = split.feed_sizes
    hl = split.hist_lengths
    max_m_seen = int(fs.max()) if len(fs) > 0 else 64

    jobs: list[tuple[np.ndarray, int, int, int]] = []
    m_prev = 0
    for m_max, m_pad, b_tot in M_BUCKETS:
        b_tot = max(n_devices, (b_tot // n_devices) * n_devices)
        if m_max >= 10**8:
            m_pad = max(m_pad, ((max_m_seen + 15) // 16) * 16)
        m_sel = (fs > m_prev) & (fs <= m_max)
        m_prev = m_max
        k_prev = -1
        for k_pad in K_BUCKETS:
            k_sel = m_sel & (hl > k_prev) & (hl <= k_pad) if k_pad < 256 else m_sel & (hl > k_prev)
            k_prev = k_pad
            bucket = fids_all[k_sel]
            for i in range(0, len(bucket), b_tot):
                real_chunk = bucket[i:i + b_tot]
                n_real = len(real_chunk)
                chunk = real_chunk if n_real == b_tot else np.concatenate([real_chunk, np.repeat(real_chunk[-1:], b_tot - n_real)])
                jobs.append((chunk, n_real, m_pad, k_pad))

    def prep(idx: int):
        chunk, n_real, mp, kp = jobs[idx]
        return shard_batch(split.gather_batch(chunk, mp, kp, with_targets=False), n_devices)

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=10)
    prefetch = {i: pool.submit(prep, i) for i in range(min(12, len(jobs)))}
    t_start = time.time()
    for i, (chunk, n_real, mp, kp) in enumerate(jobs):
        if i + 12 < len(jobs):
            prefetch[i + 12] = pool.submit(prep, i + 12)
        sb = prefetch.pop(i).result()
        preds = np.asarray(p_eval(params_rep, stats_rep, sb)).reshape(len(chunk), mp)
        for r in range(n_real):
            fid = chunk[r]
            off = split.cand_offsets[fid]
            m = split.feed_sizes[fid]
            scores_out[off:off + m] = preds[r, :m]
        if (i + 1) % 2000 == 0 or (i + 1) == len(jobs):
            dt = max(time.time() - t_start, 1e-3)
            say(f"  {label}: {i+1}/{len(jobs)} batches ({(i+1)/dt:.1f} batch/s)", t0)
    pool.shutdown()
    return scores_out


def main() -> None:
    t0 = time.time()
    cache_xla = Path.home() / "jax_compile_cache"
    cache_xla.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(cache_xla))

    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", action="append", required=True, help="toml_path:ckpt_path:weight")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--aged-cache", default="./data/hv/feature_cache_M")
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--gcs-out", default="")
    ap.add_argument("--logit-scale", type=float, default=1.0,
                    help="Scale applied to final teacher logits (default 1.0)")
    ap.add_argument("--calib-raw", action="store_true",
                    help="Calibrate each model with val_agedM CE-optimal global scalar (preserves per-feed confidence!)")
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    n_devices = jax.local_device_count()
    root = Path(args.data_root)
    flat_dir = root / "hv/flat"
    cache_dir = root / "hv/feature_cache"
    raw_dir = root / "avito/competition"
    aged_dir = Path(args.aged_cache)

    specs = []
    for s in args.spec:
        toml_p, ckpt_p, w_s = s.split(":")
        specs.append((Path(toml_p), Path(ckpt_p), float(w_s)))
    w_sum = sum(w for _, _, w in specs)
    specs = [(t, c, w / w_sum) for t, c, w in specs]
    say(f"Dumping V3 Super-Teacher from {len(specs)} models (logit_scale={args.logit_scale})", t0)

    blend: dict[str, np.ndarray] = {}
    meta: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {}

    for idx, (toml_p, ckpt_p, weight) in enumerate(specs):
        say(f"[{idx+1}/{len(specs)}] {ckpt_p.name} (w={weight:.3f})", t0)
        m_tab, view_cols = load_view_from_toml(toml_p)
        extra_v2 = bool(m_tab.get("extra_dense_v2", True))
        extra_v35 = bool(m_tab.get("extra_dense_v35", False))
        raw_idx = tuple(i for i, c in enumerate(view_cols) if c.keep_raw)
        ranked_idx = tuple(i for i, c in enumerate(view_cols) if c.rank_and_z)

        ck = load_v3_checkpoint(ckpt_p)
        cfg: ModelV3Config = ck["cfg"]
        params_rep = jax.device_put_replicated(
            jax.tree_util.tree_map(jnp.asarray, ck["params"]), jax.local_devices()
        )
        stats_rep = jax.device_put_replicated(
            (jnp.asarray(ck["dense_mean"]), jnp.asarray(ck["dense_std"])), jax.local_devices()
        )

        splits_to_run = [("val_agedM", aged_dir)] if aged_dir.exists() else []
        splits_to_run.extend([("val", cache_dir), ("test", cache_dir)])
        if not args.skip_train:
            splits_to_run.append(("train", cache_dir))

        model_alpha = 1.0
        for sp_key, cdir in splits_to_run:
            sp_name = "val" if sp_key == "val_agedM" else sp_key
            sp = HostSplit(sp_name, flat_dir, cdir, raw_dir, view_cols)
            raw_s = predict_split_fast(sp, params_rep, stats_rep, cfg, raw_idx, ranked_idx, extra_v2, n_devices, t0, f"{ckpt_p.stem}/{sp_key}", extra_v35=extra_v35)
            if sp_key in ("val", "val_agedM"):
                nd = ndcg_np(raw_s, sp.cand_target, sp.cand_offsets, sp.feed_sizes)
                if args.calib_raw and sp_key == "val_agedM":
                    model_alpha, ce_opt = fit_ce_scale(raw_s, sp.cand_target, sp.cand_offsets, sp.feed_sizes)
                    say(f"  {ckpt_p.stem} {sp_key} NDCG = {nd:.5f} (raw std={raw_s.std():.3f}, calib_alpha={model_alpha:.4f}, CE={ce_opt:.5f})", t0)
                else:
                    say(f"  {ckpt_p.stem} {sp_key} NDCG = {nd:.5f} (raw std={raw_s.std():.3f})", t0)
            elif sp_key == "train":
                rng = np.random.default_rng(42)
                sub = np.sort(rng.choice(sp.n_feeds, min(20000, sp.n_feeds), replace=False))
                offs = sp.cand_offsets[sub]; szs = sp.feed_sizes[sub]
                rows = np.concatenate([np.arange(o, o + m, dtype=np.int64) for o, m in zip(offs, szs)])
                lo = np.r_[0, np.cumsum(szs)[:-1]].astype(np.int64)
                nd_tr = ndcg_np(raw_s[rows], sp.cand_target[rows], lo, szs)
                say(f"  {ckpt_p.stem} train(20k) NDCG = {nd_tr:.5f} (raw std={raw_s.std():.3f})", t0)

            if args.calib_raw:
                z = (center_per_feed(raw_s, sp.cand_offsets, sp.feed_sizes) * model_alpha).astype(np.float32)
            else:
                z = zscore_per_feed(raw_s, sp.cand_offsets, sp.feed_sizes)
            if sp_key not in blend:
                blend[sp_key] = (weight * z).astype(np.float32)
                meta[sp_key] = (sp.cand_offsets.copy(), sp.feed_sizes.copy(),
                                sp.cand_target.copy() if sp_key in ("val", "val_agedM") else None)
            else:
                blend[sp_key] += (weight * z).astype(np.float32)
            del sp, raw_s, z

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    final_beta = 1.0
    if args.calib_raw and "val_agedM" in blend:
        offs, szs, tgt = meta["val_agedM"]
        final_beta, ce_bl = fit_ce_scale(blend["val_agedM"], tgt, offs, szs)
        say(f"FINAL BLEND CALIBRATION on val_agedM: beta={final_beta:.4f}, CE={ce_bl:.5f}", t0)

    saved_files = []
    for sp_key, arr in blend.items():
        offs, szs, tgt = meta[sp_key]
        if args.calib_raw:
            arr_out = (arr * (final_beta * args.logit_scale)).astype(np.float32)
        else:
            arr_out = (zscore_per_feed(arr, offs, szs) * args.logit_scale).astype(np.float32)
        if tgt is not None:
            nd = ndcg_np(arr_out, tgt, offs, szs)
            say(f"SUPER-TEACHER BLEND {sp_key} NDCG = {nd:.5f} (std={arr_out.std():.3f})", t0)
        p = Path(f"{out_prefix}_{sp_key}.npy")
        np.save(p, arr_out)
        saved_files.append(str(p))
        say(f"Saved {p} ({p.stat().st_size / 1e6:.1f} MB)", t0)

    if args.gcs_out:
        subprocess.run(["gcloud", "storage", "cp", *saved_files, args.gcs_out.rstrip("/") + "/"], check=False)
        say(f"Uploaded {len(saved_files)} files to {args.gcs_out}", t0)


if __name__ == "__main__":
    main()
