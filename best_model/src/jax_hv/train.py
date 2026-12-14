"""Pure-JAX Multi-Chip TPU v5e Trainer (`jax.pmap` across all local TPU chips).

Key performance features for TPU v5e:
  - Static 6-bucket batch planner: M_pad in {64, 128, 304}, K_pad in {64, 256} -> ONLY 6 XLA graphs!
  - Multi-threaded NumPy host prefetcher (16 threads on the 112-vCPU TPU host!) overlapping data gather
    with TPU MXU compute.
  - Native JAX Muon + AdamW + WSD + 2% exploration batches in cooldown + Weight-EMA.
  - Built-in 5-fold user-OOF training (--fold / --n-folds), train OOF dump (--dump-train-oof),
    KD distillation (--teacher / --teacher-weight), and automatic GCS backup (--gcs-out).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import pickle
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import polars as pl

from jax_hv.dense import N_BASE_DENSE, N_V2_DENSE, compute_dense_features
from jax_hv.model import ModelConfig, exam_forward, forward, init_params
from jax_hv.optim import build_optimizer, wsd_lr

# Static TPU buckets: (M_max, M_pad, total_feeds_per_step across all chips)
# Must be divisible by n_devices (4 or 8).
M_BUCKETS = [
    (64, 64, 512),       # 512 * 64  = 32,768 candidates
    (128, 128, 256),     # 256 * 128 = 32,768 candidates
    (10**9, 304, 128),   # catch-all (m_pad dynamically raised if max(M) > 304)
]
K_BUCKETS = [64, 256]

PADDING_LOGIT = -1e4


def say(msg: str, t0: float) -> None:
    print(f"[jax_hv {(time.time() - t0) / 60:5.1f}m] {msg}", flush=True)


def ndcg_np(scores: np.ndarray, targets: np.ndarray, offsets: np.ndarray, sizes: np.ndarray) -> float:
    total = 0.0
    for off, m in zip(offsets, sizes):
        s = scores[off:off + m].astype(np.float64)
        y = targets[off:off + m].astype(np.float64)
        order = np.lexsort((y, -s))
        ranked = y[order]
        ideal = np.sort(y)[::-1]
        disc = 1.0 / np.log2(np.arange(m) + 2.0)
        denom = float(ideal @ disc)
        total += float(ranked @ disc) / denom if denom > 0 else 1.0
    return total / len(sizes)


@dataclass
class ViewCol:
    file: str
    scaling: str
    rank_and_z: bool = False
    keep_raw: bool = True

    def scale(self, arr: np.ndarray) -> np.ndarray:
        x = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if self.scaling == "log_count":
            return np.log1p(np.maximum(x, 0.0))
        if self.scaling == "clip_10":
            return np.clip(x, -10.0, 10.0)
        if self.scaling == "clip_5":
            return np.clip(x, -5.0, 5.0)
        if self.scaling == "presence":
            return (arr == arr).astype(np.float32)
        return x


def load_view_from_toml(toml_path: Path) -> tuple[dict[str, Any], list[ViewCol]]:
    with toml_path.open("rb") as f:
        tab = tomllib.load(f)
    cols = [
        ViewCol(
            file=r["file"],
            scaling=r.get("scaling", "clip_10"),
            rank_and_z=bool(r.get("rank_and_z", False)),
            keep_raw=bool(r.get("keep_raw", True)),
        )
        for r in tab["view"]["inputs"]
    ]
    return tab["model"], cols


class HostSplit:
    """Memory-mapped / RAM-resident flat split on the 192-384 GB TPU host."""

    def __init__(self, split: str, flat_dir: Path, cache_dir: Path, raw_dir: Path, view_cols: list[ViewCol],
                 teacher_path: str | None = None, expl_path: str | None = None, min_expl_m: int = 50):
        self.split = split
        fd = flat_dir / split
        feeds = pl.read_parquet(fd / "feeds.parquet")
        self.feed_sizes = feeds["M"].to_numpy().astype(np.int64)
        self.hist_lengths = feeds["H"].to_numpy().astype(np.int64)
        self.cand_offsets = feeds["cand_off"].to_numpy().astype(np.int64)
        self.hist_offsets = feeds["hist_off"].to_numpy().astype(np.int64)
        self.user_ids = feeds["user_id"].to_numpy().astype(np.int64)
        self.is_anon = (self.user_ids == 0)
        ts = feeds["timestamp"].to_numpy().astype(np.int64)
        ang = ((ts + 3 * 3600) % 86400).astype(np.float64) * (2.0 * math.pi / 86400.0)
        self.hour_sin = np.sin(ang).astype(np.float32)
        self.hour_cos = np.cos(ang).astype(np.float32)
        self.n_feeds = len(self.feed_sizes)
        self.n_candidates = int(self.feed_sizes.sum())

        def load_arr(name: str, mmap: bool = False) -> np.ndarray:
            return np.load(fd / f"{name}.npy", mmap_mode="r" if mmap else None)

        self.user_emb = load_arr("user_emb")
        self.cand_emb_idx = load_arr("cand_emb_idx")
        self.cand_cat = load_arr("cand_category_id").astype(np.int32)
        self.cand_num = np.stack([load_arr(f"cand_f{k}").astype(np.float32) for k in range(1, 6)], axis=1)
        self.cand_target = load_arr("cand_target").astype(np.float32) if (fd / "cand_target.npy").exists() else None
        self.cand_pos = load_arr("cand_pos").astype(np.int32) if (fd / "cand_pos.npy").exists() else None
        self.hist_emb_idx = load_arr("hist_emb_idx")
        self.hist_cat = load_arr("hist_category_id").astype(np.int32)
        self.hist_et = load_arr("hist_event_type").astype(np.int32)
        self.hist_es = load_arr("hist_event_source").astype(np.int32)

        # Item embeddings memmap (int8 [N, 128])
        ed = raw_dir / split / "item_embeddings"
        meta = json.loads((ed / "data.meta").read_text())
        self.item_table = np.array(
            np.memmap(ed / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]), order=meta["order"])
        )
        # Pre-normalised unit table in float16 for ultra-fast host gather! (81.5M x 128 x 2B = 20.8 GB; fits in 192 GB RAM!)
        # Actually int8 is 9.7 GB and normalising on TPU takes 0.05ms -> keep int8 to save RAM & PCIe bandwidth!

        # Pre-computed view inputs in float16 [N_cand, n_inputs]
        n_in = len(view_cols)
        self.inputs = np.empty((self.n_candidates, n_in), dtype=np.float16)
        fallback_dir = cache_dir.parent / "feature_cache"
        for j, col in enumerate(view_cols):
            p = cache_dir / split / f"{col.file}.npy"
            if not p.exists():
                p = fallback_dir / split / f"{col.file}.npy"
            arr = np.load(p, mmap_mode="r")
            self.inputs[:, j] = col.scale(np.asarray(arr)).astype(np.float16)

        self.teacher = None
        if teacher_path and split == "train":
            self.teacher = np.load(teacher_path, mmap_mode="r")
            assert len(self.teacher) == self.n_candidates

        self.exploration = np.zeros(self.n_feeds, dtype=np.float32)
        if expl_path and split == "train":
            st = np.load(expl_path)
            p = np.nan_to_num(st["p_random"].astype(np.float32), nan=0.0)
            p[self.feed_sizes < min_expl_m] = 0.0
            self.exploration = p

    def gather_batch(self, feed_ids: np.ndarray, m_pad: int, k_pad: int, with_targets: bool = True) -> dict[str, np.ndarray]:
        """Gather a fixed-shape [B, m_pad], [B, k_pad] batch on CPU using fast vectorized indexing."""
        B = len(feed_ids)
        f_sizes = self.feed_sizes[feed_ids]
        h_lens = np.minimum(self.hist_lengths[feed_ids], k_pad)
        c_offs = self.cand_offsets[feed_ids]
        h_offs = self.hist_offsets[feed_ids]

        # Candidate indexing [B, m_pad]
        c_slot = np.arange(m_pad, dtype=np.int64)[None, :]
        c_mask = c_slot < f_sizes[:, None]
        c_rows = np.where(c_mask, c_offs[:, None] + c_slot, c_offs[:, None])
        c_flat = c_rows.ravel()

        c_eidx = self.cand_emb_idx[c_flat]
        c_no_emb = (c_eidx < 0)
        c_emb = self.item_table[np.maximum(c_eidx, 0)].reshape(B, m_pad, 128)
        if c_no_emb.any():
            c_emb[c_no_emb.reshape(B, m_pad)] = 0

        # History indexing [B, k_pad]
        h_slot = np.arange(k_pad, dtype=np.int64)[None, :]
        h_mask = h_slot < h_lens[:, None]
        n_hist_tot = len(self.hist_emb_idx)
        h_ev = np.minimum(np.where(h_mask, h_offs[:, None] + h_slot, h_offs[:, None]), n_hist_tot - 1)
        h_flat = h_ev.ravel()

        h_eidx = self.hist_emb_idx[h_flat]
        h_miss = (h_eidx < 0).reshape(B, k_pad) | (~h_mask)
        h_emb = self.item_table[np.maximum(h_eidx, 0)].reshape(B, k_pad, 128)
        if h_miss.any():
            h_emb[h_miss] = 0

        u_emb = self.user_emb[feed_ids]  # int8 [B, 128]

        # Normalise embeddings on TPU (pass raw int8 to cut host->TPU bandwidth 4x!)
        out = {
            "feed_size": f_sizes.astype(np.int32),
            "history_length": h_lens.astype(np.int32),
            "is_anonymous": self.is_anon[feed_ids],
            "hour_sin": self.hour_sin[feed_ids],
            "hour_cos": self.hour_cos[feed_ids],
            "candidate_mask": c_mask,
            "candidate_embedding": c_emb,                                   # int8 [B, M, 128]
            "candidate_no_embedding": c_no_emb.reshape(B, m_pad),
            "candidate_category": self.cand_cat[c_flat].reshape(B, m_pad),
            "candidate_numeric": self.cand_num[c_flat].reshape(B, m_pad, 5),
            "history_mask": h_mask,
            "history_embedding": h_emb,                                     # int8 [B, K, 128]
            "history_has_embedding": ~h_miss,
            "history_category": self.hist_cat[h_flat].reshape(B, k_pad),
            "history_event_type": self.hist_et[h_flat].reshape(B, k_pad),
            "history_event_source": self.hist_es[h_flat].reshape(B, k_pad),
            "user_embedding": u_emb,                                        # int8 [B, 128]
            "inputs": self.inputs[c_flat].reshape(B, m_pad, -1),            # fp16 [B, M, n_in]
        }
        if with_targets and self.cand_target is not None:
            out["target"] = (self.cand_target[c_flat].reshape(B, m_pad) * c_mask).astype(np.float32)
            out["position"] = self.cand_pos[c_flat].reshape(B, m_pad) if self.cand_pos is not None else np.zeros((B, m_pad), np.int32)
            p_rand = self.exploration[feed_ids]
            out["exploration"] = p_rand
            out["domain_mix"] = np.stack([1.0 - p_rand, p_rand, np.zeros_like(p_rand)], axis=1).astype(np.float32)
            if self.teacher is not None:
                out["teacher"] = np.asarray(self.teacher[c_flat], dtype=np.float32).reshape(B, m_pad)
        return out


def plan_static_batches(feed_sizes: np.ndarray, hist_lengths: np.ndarray, feed_ids: np.ndarray,
                        rng: np.random.Generator, n_devices: int, drop_last: bool = True) -> list[tuple[np.ndarray, int, int]]:
    """Bucket feeds into 6 static (M_pad, K_pad) shapes so XLA compiles only 6 graphs total."""
    batches: list[tuple[np.ndarray, int, int]] = []
    fs = feed_sizes[feed_ids]
    hl = hist_lengths[feed_ids]
    max_m_seen = int(fs.max()) if len(fs) > 0 else 64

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
            bucket = feed_ids[k_sel]
            if len(bucket) == 0:
                continue
            bucket = rng.permutation(bucket)
            for i in range(0, len(bucket), b_tot):
                chunk = bucket[i:i + b_tot]
                if len(chunk) < b_tot:
                    if drop_last:
                        continue
                    # Pad incomplete batch by repeating last feed (only used during eval; sliced off)
                    pad = np.repeat(chunk[-1:], b_tot - len(chunk))
                    chunk = np.concatenate([chunk, pad])
                batches.append((chunk, m_pad, k_pad))
    order = rng.permutation(len(batches))
    return [batches[i] for i in order]


def _unit_length(x: jax.Array) -> jax.Array:
    xf = x.astype(jnp.float32)
    return xf / jnp.maximum(jnp.linalg.norm(xf, axis=-1, keepdims=True), 1e-3)


def _prep_units(batch: dict[str, jax.Array]) -> dict[str, jax.Array]:
    b = dict(batch)
    b["candidate_unit"] = _unit_length(batch["candidate_embedding"])
    b["history_unit"] = _unit_length(batch["history_embedding"])
    b["user_unit"] = _unit_length(batch["user_embedding"])
    return b


def shard_batch(batch: dict[str, np.ndarray], n_devices: int) -> dict[str, np.ndarray]:
    return {k: v.reshape((n_devices, -1) + v.shape[1:]) for k, v in batch.items()}


def train_user_fold(user_ids: np.ndarray, feed_ids: np.ndarray | None = None, n: int = 5) -> np.ndarray:
    u = user_ids.astype(np.uint64)
    if feed_ids is not None:
        u = np.where(u == 0, feed_ids.astype(np.uint64) + np.uint64(10_000_000_000), u)
    return (((u * np.uint64(2654435761)) % np.uint64(2**32)) >> np.uint64(7)).astype(np.int64) % n


def compute_dense_stats(split: HostSplit, feed_ids: np.ndarray, raw_idx: tuple[int, ...], ranked_idx: tuple[int, ...],
                        extra_v2: bool, n_batches: int = 40, extra_v35: bool = False) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    plan = plan_static_batches(split.feed_sizes, split.hist_lengths, feed_ids, rng, n_devices=1, drop_last=True)[:n_batches]
    jit_dense = jax.jit(lambda b: compute_dense_features(_prep_units(b), raw_idx, ranked_idx, extra_v2, extra_v35)[0])
    s1 = None
    s2 = None
    n_rows = 0
    for fids, mp, kp in plan:
        b = split.gather_batch(fids[:128], mp, kp, with_targets=False)
        d = np.asarray(jit_dense({k: jnp.asarray(v) for k, v in b.items()}), dtype=np.float64)
        m = b["candidate_mask"]
        rows = d[m]
        if s1 is None:
            s1 = rows.sum(axis=0)
            s2 = (rows ** 2).sum(axis=0)
        else:
            s1 += rows.sum(axis=0)
            s2 += (rows ** 2).sum(axis=0)
        n_rows += len(rows)
    mean = (s1 / max(n_rows, 1)).astype(np.float32)
    std = np.sqrt(np.maximum(s2 / max(n_rows, 1) - mean.astype(np.float64) ** 2, 0.0)).astype(np.float32)
    std = np.maximum(std, 1e-3)
    return mean, std


def predict_split(
    split: HostSplit,
    params_rep: dict[str, Any],
    stats_rep: tuple[jax.Array, jax.Array],
    cfg: ModelConfig,
    raw_idx: tuple[int, ...],
    ranked_idx: tuple[int, ...],
    extra_v2: bool,
    n_devices: int,
    feed_ids: np.ndarray | None = None,
    inference_domain: int = 1,
) -> np.ndarray:
    fids_all = np.arange(split.n_feeds) if feed_ids is None else feed_ids

    def _eval_step(params, stats, batch):
        b = _prep_units(batch)
        dense_raw, cos = compute_dense_features(b, raw_idx, ranked_idx, extra_v2)
        scores, _ = forward(params, stats, b, dense_raw, cos, cfg, rng=None, train=False, inference_domain=inference_domain)
        return scores

    p_eval = jax.pmap(_eval_step, axis_name="data")
    scores_out = np.zeros(split.n_candidates, dtype=np.float32)

    # Group by (m_pad, k_pad) in deterministic order
    fs = split.feed_sizes[fids_all]
    hl = split.hist_lengths[fids_all]
    max_m_seen = int(fs.max()) if len(fs) > 0 else 64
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
                b = split.gather_batch(chunk, m_pad, k_pad, with_targets=False)
                sb = shard_batch(b, n_devices)
                preds = np.asarray(p_eval(params_rep, stats_rep, sb)).reshape(b_tot, m_pad)
                for r in range(n_real):
                    fid = real_chunk[r]
                    off = split.cand_offsets[fid]
                    m = split.feed_sizes[fid]
                    scores_out[off:off + m] = preds[r, :m]
    return scores_out


def main() -> None:
    t0 = time.time()
    # Persistent XLA compilation cache across runs/folds/seeds (saves ~10 min compile on reuse!)
    cache_xla = Path.home() / "jax_compile_cache"
    cache_xla.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(cache_xla))
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model-toml", required=True)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--out-dir", default="./outputs")
    ap.add_argument("--gcs-out", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=12.0)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--warmup", type=int, default=600)
    ap.add_argument("--cooldown", type=float, default=0.2)
    ap.add_argument("--expl-prob", type=float, default=0.02)
    ap.add_argument("--pos-w", type=float, default=0.2)
    ap.add_argument("--pos-w-end", type=float, default=0.05)
    ap.add_argument("--ema-decay", type=float, default=0.998)
    ap.add_argument("--teacher", default="")
    ap.add_argument("--teacher-weight", type=float, default=0.5)
    ap.add_argument("--fold", type=int, default=-1)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--dump-train-oof", action="store_true")
    ap.add_argument("--eval-every", type=int, default=3000)
    ap.add_argument("--dcn-layers", type=int, default=-1)
    ap.add_argument("--pop-dropout", type=float, default=-1.0)
    ap.add_argument("--holdout-feeds", type=int, default=4000)
    args = ap.parse_args()

    n_devices = jax.local_device_count()
    say(f"Start {args.name} | devices={n_devices} ({jax.devices()[0].device_kind}) | seed={args.seed}", t0)

    m_tab, view_cols = load_view_from_toml(Path(args.model_toml))
    extra_v2 = bool(m_tab.get("extra_dense_v2", True))
    raw_idx = tuple(i for i, c in enumerate(view_cols) if c.keep_raw)
    ranked_idx = tuple(i for i, c in enumerate(view_cols) if c.rank_and_z)
    n_view_dense = len(raw_idx) + 2 * len(ranked_idx)
    n_dense = N_BASE_DENSE + (N_V2_DENSE if extra_v2 else 0) + n_view_dense

    pop_prefixes = ("it_hist_", "seq_cv_", "xp_imp_")
    base_off = N_BASE_DENSE + (N_V2_DENSE if extra_v2 else 0)
    pop_cols = []
    for pos_i, orig_i in enumerate(raw_idx):
        if view_cols[orig_i].file.startswith(pop_prefixes):
            pop_cols.append(base_off + pos_i)
    r_off = base_off + len(raw_idx)
    for pos_i, orig_i in enumerate(ranked_idx):
        if view_cols[orig_i].file.startswith(pop_prefixes):
            pop_cols.extend([r_off + 2 * pos_i, r_off + 2 * pos_i + 1])

    cfg = ModelConfig(
        n_dense=n_dense,
        d_model=int(m_tab.get("d_model", 384)),
        n_heads=int(m_tab.get("n_heads", 8)),
        n_history_layers=int(m_tab.get("n_history_layers", 3)),
        n_blocks=int(m_tab.get("n_blocks", 4)),
        ffn_mult=int(m_tab.get("ffn_multiplier", 2)),
        dropout=float(m_tab.get("dropout", 0.1)),
        retrieval_slots=int(m_tab.get("retrieval_slots", 16)),
        history_arch=str(m_tab.get("history_arch", "transformer")),
        use_swiglu=bool(m_tab.get("use_swiglu", True)),
        cand_pair_bias=bool(m_tab.get("cand_pair_bias", True)),
        pal_exam=bool(m_tab.get("pal_exam", True)),
        dcn_layers=args.dcn_layers if args.dcn_layers >= 0 else int(m_tab.get("dcn_layers", 0)),
        pop_dropout=args.pop_dropout if args.pop_dropout >= 0 else float(m_tab.get("pop_dropout", 0.0)),
        pop_col_indices=tuple(pop_cols),
    )

    root = Path(args.data_root)
    flat_dir = root / "hv/flat"
    cache_dir = root / "hv/feature_cache"
    raw_dir = root / "avito/competition"
    expl_path = str(root / "hv/exploration/train_prandom.npz")

    say("Loading train & val into host RAM...", t0)
    train_sp = HostSplit("train", flat_dir, cache_dir, raw_dir, view_cols,
                         teacher_path=args.teacher or None, expl_path=expl_path)
    val_sp = HostSplit("val", flat_dir, cache_dir, raw_dir, view_cols)

    all_feeds = np.arange(train_sp.n_feeds)
    holdout_feeds = None
    holdout_rows = None
    if args.fold >= 0:
        folds = train_user_fold(train_sp.user_ids, all_feeds, args.n_folds)
        tr_feeds = all_feeds[folds != args.fold]
        oof_feeds = all_feeds[folds == args.fold]
        # Use exploration feeds inside oof_feeds as honest holdout for checkpoint selection!
        if args.holdout_feeds > 0:
            elig = oof_feeds[(train_sp.exploration[oof_feeds] > 0.5) & (train_sp.feed_sizes[oof_feeds] >= 50)]
            if len(elig) > 0:
                holdout_feeds = np.sort(np.random.default_rng(12345).choice(elig, min(args.holdout_feeds, len(elig)), replace=False))
        say(f"Fold {args.fold}/{args.n_folds}: train_feeds={len(tr_feeds):,}, oof_feeds={len(oof_feeds):,}", t0)
    else:
        if args.holdout_feeds > 0:
            elig = all_feeds[(train_sp.exploration > 0.5) & (train_sp.feed_sizes >= 50)]
            holdout_feeds = np.sort(np.random.default_rng(12345).choice(elig, min(args.holdout_feeds, len(elig)), replace=False))
            tr_feeds = np.setdiff1d(all_feeds, holdout_feeds)
            say(f"Honest holdout: {len(holdout_feeds):,} exploration train feeds held out for cooldown selection", t0)
        else:
            tr_feeds = all_feeds
        oof_feeds = None
    if holdout_feeds is not None:
        h_offs = train_sp.cand_offsets[holdout_feeds]
        h_sizes = train_sp.feed_sizes[holdout_feeds]
        holdout_rows = np.concatenate([np.arange(o, o + m, dtype=np.int64) for o, m in zip(h_offs, h_sizes)])
        h_local_offs = np.r_[0, np.cumsum(h_sizes)[:-1]].astype(np.int64)
        h_targets = train_sp.cand_target[holdout_rows]

    expl_pool = tr_feeds[train_sp.exploration[tr_feeds] > 0.5]
    say(f"Exploration pool={len(expl_pool):,} feeds", t0)

    # Compute dense standardisation
    d_mean, d_std = compute_dense_stats(train_sp, tr_feeds, raw_idx, ranked_idx, extra_v2, n_batches=36)
    stats = (jnp.asarray(d_mean), jnp.asarray(d_std))
    say(f"Dense stats ready (n_dense={n_dense}, pop_cols={len(pop_cols)})", t0)

    # Plan all epochs
    rng_np = np.random.default_rng(args.seed)
    n_ep_ceil = math.ceil(args.epochs)
    ep_plans = [plan_static_batches(train_sp.feed_sizes, train_sp.hist_lengths, tr_feeds, rng_np, n_devices)
                for _ in range(n_ep_ceil)]
    steps_per_ep = len(ep_plans[0])
    total_steps = int(steps_per_ep * args.epochs)
    plan = [b for ep in ep_plans for b in ep][:total_steps]
    cooldown_start = int(round((1.0 - args.cooldown) * total_steps))
    say(f"Plan: {steps_per_ep:,} steps/ep x {args.epochs} ep = {total_steps:,} steps (cooldown from {cooldown_start:,})", t0)

    # Exploration batches pool for cooldown
    expl_rng = np.random.default_rng(args.seed + 1)
    expl_batches: list[tuple[np.ndarray, int, int]] = []
    expl_cursor = 0

    def next_expl():
        nonlocal expl_batches, expl_cursor
        if expl_cursor >= len(expl_batches):
            expl_batches = plan_static_batches(train_sp.feed_sizes, train_sp.hist_lengths, expl_pool, expl_rng, n_devices)
            expl_cursor = 0
        b = expl_batches[expl_cursor]; expl_cursor += 1
        return b

    # Init model & optimiser
    key = jax.random.PRNGKey(args.seed)
    params = init_params(key, cfg)
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
    say(f"Model ready: arch={cfg.history_arch} d={cfg.d_model} L={cfg.n_history_layers}+{cfg.n_blocks} "
        f"dcn={cfg.dcn_layers} pal={cfg.pal_exam} pair={cfg.cand_pair_bias} params={n_params/1e6:.2f}M", t0)

    tx = build_optimizer(params, total_steps, args.lr, args.wd, args.warmup, args.cooldown)
    opt_state = tx.init(params)

    has_teacher = bool(args.teacher)
    tw = float(args.teacher_weight) if has_teacher else 0.0

    def loss_fn(params, stats, batch, rng, pos_w):
        b = _prep_units(batch)
        dense_raw, cos = compute_dense_features(b, raw_idx, ranked_idx, extra_v2)
        scores, pos_scores = forward(params, stats, b, dense_raw, cos, cfg, rng=rng, train=True)
        mask = b["candidate_mask"]
        target = b["target"]
        if has_teacher:
            t_logits = jnp.where(mask, b["teacher"], PADDING_LOGIT)
            t_prob = jax.nn.softmax(t_logits, axis=1) * mask
            n_clk = target.sum(axis=1, keepdims=True)
            target = (1.0 - tw) * target / jnp.maximum(n_clk, 1.0) + tw * t_prob * (n_clk > 0)
        if cfg.pal_exam:
            exam = exam_forward(params, b["position"], b["feed_size"], mask)
            scores_eff = scores + (1.0 - b["exploration"])[:, None] * exam
        else:
            scores_eff = scores
        # Equal feed weight across bucket sizes (normalise by 512 / n_devices = max_feeds_per_chip!)
        log_p = jax.nn.log_softmax(jnp.where(mask, scores_eff, PADDING_LOGIT), axis=1)
        mass = target.sum(axis=1)
        has_t = (mass > 0).astype(jnp.float32)
        per_feed = -(target * log_p).sum(axis=1) / jnp.maximum(mass, 1.0)
        main_loss = (per_feed * has_t).sum() / (512.0 / n_devices)

        # Auxiliary production-order loss
        fw = 1.0 - b["exploration"]
        p_tgt = jax.nn.softmax(jnp.where(mask, -b["position"].astype(jnp.float32) / 10.0, PADDING_LOGIT), axis=1) * mask
        p_logp = jax.nn.log_softmax(jnp.where(mask, pos_scores, PADDING_LOGIT), axis=1)
        p_pf = -(p_tgt * p_logp).sum(axis=1)
        aux_loss = pos_w * (p_pf * fw).sum() / jnp.maximum(fw.sum(), 1e-6)
        return main_loss + aux_loss

    def train_step(params, opt_state, stats, batch, rng, pos_w):
        loss, grads = jax.value_and_grad(loss_fn)(params, stats, batch, rng, pos_w)
        grads = jax.lax.pmean(grads, axis_name="data")
        loss = jax.lax.pmean(loss, axis_name="data")
        updates, opt_state = tx.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    p_train_step = jax.pmap(train_step, axis_name="data", donate_argnums=(0, 1))
    p_ema_upd = jax.pmap(
        lambda ema, cur, d: jax.tree_util.tree_map(lambda e, c: d * e + (1.0 - d) * c, ema, cur),
        in_axes=(0, 0, None), donate_argnums=(0,),
    )

    params_rep = jax.device_put_replicated(params, jax.local_devices())
    opt_rep = jax.device_put_replicated(opt_state, jax.local_devices())
    stats_rep = jax.device_put_replicated(stats, jax.local_devices())
    ema_rep = None

    # Resolve exploration batches deterministically on main thread (100% thread-safe!)
    resolved_plan: list[tuple[np.ndarray, int, int]] = []
    n_expl_used = 0
    for step_idx in range(total_steps):
        if step_idx >= cooldown_start and expl_rng.random() < args.expl_prob and len(expl_pool) >= 512:
            resolved_plan.append(next_expl())
            n_expl_used += 1
        else:
            resolved_plan.append(plan[step_idx])
    say(f"Resolved plan: {total_steps:,} steps ({n_expl_used} cooldown exploration batches)", t0)

    # Prefetch batches on 12 CPU threads!
    def build_step_batch(step_idx: int):
        fids, mp, kp = resolved_plan[step_idx]
        return shard_batch(train_sp.gather_batch(fids, mp, kp, with_targets=True), n_devices)

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=12)
    prefetch_q = {}
    PREFETCH = 16
    for s in range(min(PREFETCH, total_steps)):
        prefetch_q[s] = pool.submit(build_step_batch, s)

    loss_acc, loss_n = 0.0, 0
    step_t0 = time.time()
    last_log_t = time.time()
    last_log_s = 0
    best_hold_nd = -1.0
    best_hold_params = None
    best_hold_step = total_steps
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for step in range(total_steps):
        if step + PREFETCH < total_steps:
            prefetch_q[step + PREFETCH] = pool.submit(build_step_batch, step + PREFETCH)
        sb = prefetch_q.pop(step).result()

        # Position aux weight schedule
        lr_now = wsd_lr(step, total_steps, args.lr, args.warmup, args.cooldown)
        decay_left = max(0.0, min(1.0, (lr_now / args.lr - 0.03) / 0.97)) if step >= cooldown_start else 1.0
        pos_w = args.pos_w_end + (args.pos_w - args.pos_w_end) * decay_left
        pos_w_rep = jnp.full((n_devices,), pos_w, dtype=jnp.float32)

        step_rngs = jax.random.split(jax.random.fold_in(key, step), n_devices)
        params_rep, opt_rep, loss_val = p_train_step(params_rep, opt_rep, stats_rep, sb, step_rngs, pos_w_rep)

        if args.ema_decay > 0 and step >= cooldown_start:
            if ema_rep is None:
                ema_rep = jax.tree_util.tree_map(lambda x: x.copy(), params_rep)
            else:
                ema_rep = p_ema_upd(ema_rep, params_rep, jnp.float32(args.ema_decay))

        if step % 50 == 0:
            loss_acc += float(loss_val[0])
            loss_n += 1

        if (step + 1) % args.eval_every == 0 or step == total_steps - 1:
            now = time.time()
            win_sps = (step + 1 - last_log_s) / max(now - last_log_t, 1e-3)
            last_log_t, last_log_s = now, step + 1
            val_scores = predict_split(val_sp, params_rep, stats_rep, cfg, raw_idx, ranked_idx, extra_v2, n_devices)
            vnd = ndcg_np(val_scores, val_sp.cand_target, val_sp.cand_offsets, val_sp.feed_sizes)
            h_msg = ""
            if holdout_feeds is not None and step >= cooldown_start:
                h_sc = predict_split(train_sp, params_rep, stats_rep, cfg, raw_idx, ranked_idx, extra_v2, n_devices, feed_ids=holdout_feeds)[holdout_rows]
                hnd = ndcg_np(h_sc, h_targets, h_local_offs, h_sizes)
                h_msg = f" | hold_ndcg {hnd:.5f}"
                if hnd > best_hold_nd:
                    best_hold_nd = hnd
                    best_hold_step = step + 1
                    best_hold_params = jax.tree_util.tree_map(lambda x: np.asarray(x[0]), params_rep)
                if ema_rep is not None:
                    h_sc_e = predict_split(train_sp, ema_rep, stats_rep, cfg, raw_idx, ranked_idx, extra_v2, n_devices, feed_ids=holdout_feeds)[holdout_rows]
                    hnd_e = ndcg_np(h_sc_e, h_targets, h_local_offs, h_sizes)
                    h_msg += f" (ema {hnd_e:.5f})"
                    if hnd_e > best_hold_nd:
                        best_hold_nd = hnd_e
                        best_hold_step = step + 1
                        best_hold_params = jax.tree_util.tree_map(lambda x: np.asarray(x[0]), ema_rep)
            say(f"step {step+1:6d}/{total_steps} | loss {loss_acc/max(loss_n,1):.4f} | val_ndcg {vnd:.5f}{h_msg} | "
                f"lr {lr_now:.2e} | {win_sps:.1f} step/s", t0)
            loss_acc, loss_n = 0.0, 0
        elif (step + 1) % 500 == 0:
            now = time.time()
            win_sps = (step + 1 - last_log_s) / max(now - last_log_t, 1e-3)
            last_log_t, last_log_s = now, step + 1
            say(f"step {step+1:6d}/{total_steps} | loss {loss_acc/max(loss_n,1):.4f} | lr {lr_now:.2e} | {win_sps:.1f} step/s", t0)

    pool.shutdown()

    # Final checkpoint selection: prefer honest holdout-selected best cooldown weights (ZERO val leakage!)
    if best_hold_params is not None:
        say(f"Selected honest holdout-best checkpoint from step {best_hold_step} (hold_ndcg={best_hold_nd:.5f})", t0)
        final_rep = jax.device_put_replicated(jax.tree_util.tree_map(jnp.asarray, best_hold_params), jax.local_devices())
        val_scores = predict_split(val_sp, final_rep, stats_rep, cfg, raw_idx, ranked_idx, extra_v2, n_devices)
    elif ema_rep is not None:
        v_raw = predict_split(val_sp, params_rep, stats_rep, cfg, raw_idx, ranked_idx, extra_v2, n_devices)
        v_ema = predict_split(val_sp, ema_rep, stats_rep, cfg, raw_idx, ranked_idx, extra_v2, n_devices)
        nd_raw = ndcg_np(v_raw, val_sp.cand_target, val_sp.cand_offsets, val_sp.feed_sizes)
        nd_ema = ndcg_np(v_ema, val_sp.cand_target, val_sp.cand_offsets, val_sp.feed_sizes)
        say(f"EMA check: raw={nd_raw:.5f} -> ema={nd_ema:.5f} (Δ={nd_ema-nd_raw:+.5f})", t0)
        final_rep = ema_rep if nd_ema >= nd_raw - 1e-4 else params_rep
        val_scores = v_ema if final_rep is ema_rep else v_raw
    else:
        final_rep = params_rep
        val_scores = predict_split(val_sp, final_rep, stats_rep, cfg, raw_idx, ranked_idx, extra_v2, n_devices)

    vnd = ndcg_np(val_scores, val_sp.cand_target, val_sp.cand_offsets, val_sp.feed_sizes)
    say(f"FINAL val_ndcg (all 14423) = {vnd:.5f}", t0)

    # Save val predictions & checkpoint
    np.save(out_dir / f"{args.name}_val.npy", val_scores.astype(np.float32))
    host_params = jax.tree_util.tree_map(lambda x: np.asarray(x[0]), final_rep)
    with open(out_dir / f"{args.name}_ckpt.pkl", "wb") as f:
        pickle.dump({"params": host_params, "dense_mean": d_mean, "dense_std": d_std, "cfg": cfg, "val_ndcg": vnd}, f)

    # Predict test
    test_sp = HostSplit("test", flat_dir, cache_dir, raw_dir, view_cols)
    test_scores = predict_split(test_sp, final_rep, stats_rep, cfg, raw_idx, ranked_idx, extra_v2, n_devices)
    np.save(out_dir / f"{args.name}_test.npy", test_scores.astype(np.float32))
    say(f"Saved {args.name}_{{val,test}}.npy (test std={test_scores.std():.4f})", t0)

    # Optional: dump OOF predictions on held-out train fold!
    if args.dump_train_oof and oof_feeds is not None:
        say(f"Dumping OOF train predictions for fold {args.fold} ({len(oof_feeds):,} feeds)...", t0)
        tr_oof = predict_split(train_sp, final_rep, stats_rep, cfg, raw_idx, ranked_idx, extra_v2, n_devices, feed_ids=oof_feeds)
        np.save(out_dir / f"{args.name}_train_oof.npy", tr_oof.astype(np.float32))
        say(f"Saved {args.name}_train_oof.npy", t0)

    if args.gcs_out:
        cmd = ["gcloud", "storage", "cp",
               str(out_dir / f"{args.name}_val.npy"),
               str(out_dir / f"{args.name}_test.npy"),
               str(out_dir / f"{args.name}_ckpt.pkl"),
               args.gcs_out.rstrip("/") + "/"]
        subprocess.run(cmd, check=False)
        if args.dump_train_oof and oof_feeds is not None:
            subprocess.run(["gcloud", "storage", "cp", str(out_dir / f"{args.name}_train_oof.npy"),
                            args.gcs_out.rstrip("/") + "/"], check=False)
        say(f"Uploaded outputs to {args.gcs_out}", t0)


if __name__ == "__main__":
    main()
