"""Self-supervised contrastive next-item pretrainer over 450M+ user history events (JAX).

Trains a shift-invariant Causal History Transformer (d_model=384, 4 SwiGLU layers, relative-distance attention bias)
+ Item/Category/EventType/EventSource encoders directly on ALL user histories across train + val + test (zero labels,
strictly causal: latest train snapshot per user + earliest val/test snapshot per user -> 0% target leakage!).

In flat storage, history is newest-first: slot 0 = newest, slot K-1 = oldest.
Causal mask allows slot j to attend ONLY to older/current slots k >= j, using shift-invariant relative distance
bucket(k - j) bias. Hidden state h_j then predicts the NEXT event at slot j-1 (and j-2) via:
  1. Global In-Batch InfoNCE (1024 pairs/chip -> 1023 negatives)
  2. Hard Within-Category InfoNCE (forces fine-grained taste within category, not just category matching!)
  3. Auxiliary Next-Category & Next-Event-Type cross-entropy

Evaluates ZERO-SHOT Val Ranking NDCG (purely dot(pred_next(hist), item_key(cand)), NO f1..f5, NO labels!)
so we can verify representation quality directly on the competition metric before ranker fine-tuning!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import pickle
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import polars as pl

from jax_hv.model import (
    EMBEDDING_DIM,
    N_CATEGORIES,
    N_EVENT_SOURCES,
    N_EVENT_TYPES,
    _drop,
    _init_emb,
    _init_linear,
    _init_ln,
    _lin,
    _ln,
)
from jax_hv.train import ndcg_np

N_REL_BUCKETS = 32


@dataclass(frozen=True)
class PretrainConfig:
    d_model: int = 384
    n_heads: int = 8
    n_history_layers: int = 4
    ffn_mult: int = 2
    dropout: float = 0.05
    proj_dim: int = 128
    seq_len: int = 128
    n_targets_per_seq: int = 8


def make_rel_dist_buckets(K: int) -> jnp.ndarray:
    """Upper-triangular shift-invariant relative distance buckets for newest-first order (k >= j).
    Returns int32 [K, K] in [0, N_REL_BUCKETS-1].
    """
    j = np.arange(K)[:, None]
    k = np.arange(K)[None, :]
    d = np.maximum(k - j, 0)
    # Exact for 0..15, log-spaced for 16..255
    b = np.where(d < 16, d, 16 + np.minimum((np.log2(np.maximum(d, 16) / 16.0) * 4.0).astype(np.int32), N_REL_BUCKETS - 17))
    return jnp.asarray(b, dtype=jnp.int32)


def _init_causal_hist_block(key: jax.Array, d: int, n_heads: int, ffn_mult: int) -> dict[str, Any]:
    ks = jax.random.split(key, 9)
    h = ffn_mult * d
    return {
        "nq": _init_ln(d),
        "nf": _init_ln(d),
        "wq": _init_linear(ks[0], d, d),
        "wk": _init_linear(ks[1], d, d),
        "wv": _init_linear(ks[2], d, d),
        "wo": _init_linear(ks[3], d, d),
        "wg": _init_linear(ks[4], d, d),
        "rel_bias": {"emb": jnp.zeros((N_REL_BUCKETS, n_heads), dtype=jnp.float32)},
        "ffn_gate": _init_linear(ks[5], d, h),
        "ffn_val": _init_linear(ks[6], d, h),
        "ffn_out": _init_linear(ks[7], h, d),
    }


def init_pretrain_params(key: jax.Array, cfg: PretrainConfig) -> dict[str, Any]:
    d = cfg.d_model
    ks = jax.random.split(key, 20)
    hks = jax.random.split(ks[10], cfg.n_history_layers)
    return {
        "category": _init_emb(ks[0], N_CATEGORIES, d, std=0.02),
        "hist_content": _init_linear(ks[1], EMBEDDING_DIM, d),
        "hist_miss": jnp.zeros((d,), dtype=jnp.float32),
        "event_type": _init_emb(ks[2], N_EVENT_TYPES + 1, d, std=0.02),
        "event_source": _init_emb(ks[3], N_EVENT_SOURCES, d, std=0.02),
        "hist_norm": _init_ln(d),
        "hist_blocks": {
            f"b{i}": _init_causal_hist_block(hks[i], d, cfg.n_heads, cfg.ffn_mult)
            for i in range(cfg.n_history_layers)
        },
        "out_ln": _init_ln(d),
        # Next-item query projection (predicts next item's key from history state)
        "pred_fc1": _init_linear(ks[4], d, d),
        "pred_fc2": _init_linear(ks[5], d, cfg.proj_dim),
        # Multi-step (+2) query projection
        "pred2_fc": _init_linear(ks[6], d, cfg.proj_dim),
        # Candidate/Target item key encoder (transfers directly into ranker!)
        "key_emb": _init_linear(ks[7], EMBEDDING_DIM, d),
        "key_ln": _init_ln(d),
        "key_fc": _init_linear(ks[8], d, cfg.proj_dim),
        # Auxiliary next-category & next-event-type heads
        "aux_cat": _init_linear(ks[9], d, N_CATEGORIES),
        "aux_et": _init_linear(ks[11], d, N_EVENT_TYPES + 1),
        "log_temp": jnp.array(math.log(1.0 / 0.07), dtype=jnp.float32),
    }


def _causal_hist_block(p: dict[str, Any], x: jax.Array, valid_mask: jax.Array,
                       rel_buckets: jax.Array, causal_mask: jax.Array,
                       n_heads: int, dropout: float, rng: jax.Array | None, train: bool) -> jax.Array:
    k1, k2, k3, k4 = (jax.random.split(rng, 4) if (train and rng is not None) else (None, None, None, None))
    q_in = _ln(p["nq"], x)
    B, K, D = q_in.shape
    hd = D // n_heads
    q = _lin(p["wq"], q_in).reshape(B, K, n_heads, hd).transpose(0, 2, 1, 3)
    k = _lin(p["wk"], q_in).reshape(B, K, n_heads, hd).transpose(0, 2, 1, 3)
    v = _lin(p["wv"], q_in).reshape(B, K, n_heads, hd).transpose(0, 2, 1, 3)

    logits = jnp.einsum("bhnd,bhkd->bhnk", q, k, preferred_element_type=jnp.float32) * (1.0 / math.sqrt(hd))
    # Shift-invariant relative distance bias [1, H, K, K]
    rb = p["rel_bias"]["emb"][rel_buckets].transpose(2, 0, 1)[None, :, :, :]
    logits = logits + rb
    # Mask: key must be valid AND k >= j, with self-diagonal fallback so padded rows never have all -1e9!
    allow = (valid_mask[:, None, None, :] & causal_mask) | jnp.eye(K, dtype=jnp.bool_)[None, None, :, :]
    logits = jnp.where(allow, logits, -1e9)
    attn = jax.nn.softmax(logits, axis=-1).astype(x.dtype)
    attn = _drop(attn, dropout, k1, train)
    out = jnp.einsum("bhnk,bhkd->bhnd", attn, v, preferred_element_type=jnp.float32).astype(x.dtype)
    gate = jax.nn.sigmoid(_lin(p["wg"], q_in)).reshape(B, K, n_heads, hd).transpose(0, 2, 1, 3)
    out = (out * gate).transpose(0, 2, 1, 3).reshape(B, K, D)
    out = _lin(p["wo"], out)
    x = x + _drop(out, dropout, k2, train)

    h = _ln(p["nf"], x)
    ff = _lin(p["ffn_out"], _drop(jax.nn.silu(_lin(p["ffn_gate"], h)) * _lin(p["ffn_val"], h), dropout, k3, train))
    return x + _drop(ff, dropout, k4, train)


def encode_history(params: dict[str, Any], hist_unit: jax.Array, hist_has_emb: jax.Array,
                   hist_cat: jax.Array, hist_et: jax.Array, hist_es: jax.Array,
                   hist_mask: jax.Array, cfg: PretrainConfig,
                   rel_buckets: jax.Array, causal_mask: jax.Array,
                   rng: jax.Array | None = None, train: bool = False) -> jax.Array:
    dtype = jnp.bfloat16
    h = (_lin(params["hist_content"], hist_unit.astype(dtype))
         + params["category"]["emb"][hist_cat].astype(dtype)
         + params["event_type"]["emb"][hist_et].astype(dtype)
         + params["event_source"]["emb"][hist_es].astype(dtype)
         + (~hist_has_emb)[:, :, None].astype(dtype) * params["hist_miss"].astype(dtype))
    h = _ln(params["hist_norm"], h) * hist_mask[:, :, None].astype(dtype)
    ks = jax.random.split(rng, cfg.n_history_layers) if (train and rng is not None) else [None] * cfg.n_history_layers
    for i in range(cfg.n_history_layers):
        h = _causal_hist_block(params["hist_blocks"][f"b{i}"], h, hist_mask, rel_buckets, causal_mask,
                               cfg.n_heads, cfg.dropout, ks[i], train)
        h = h * hist_mask[:, :, None].astype(dtype)
    return _ln(params["out_ln"], h)


def encode_item_key(params: dict[str, Any], item_unit: jax.Array, item_cat: jax.Array) -> jax.Array:
    dtype = jnp.bfloat16
    x = _lin(params["key_emb"], item_unit.astype(dtype)) + params["category"]["emb"][item_cat].astype(dtype)
    x = _ln(params["key_ln"], x)
    k = _lin(params["key_fc"], jax.nn.gelu(x).astype(jnp.float32), high_prec=True)
    return k * jax.lax.rsqrt((k * k).sum(axis=-1, keepdims=True) + 1e-8)


def predict_next_query(params: dict[str, Any], h_state: jax.Array) -> tuple[jax.Array, jax.Array]:
    h32 = h_state.astype(jnp.float32)
    z = jax.nn.gelu(_lin(params["pred_fc1"], h32, high_prec=True))
    q1 = _lin(params["pred_fc2"], z, high_prec=True)
    q1 = q1 * jax.lax.rsqrt((q1 * q1).sum(axis=-1, keepdims=True) + 1e-8)
    q2 = _lin(params["pred2_fc"], z, high_prec=True)
    q2 = q2 * jax.lax.rsqrt((q2 * q2).sum(axis=-1, keepdims=True) + 1e-8)
    return q1, q2


class HistoryCorpus:
    """Strictly-causal 450M-event history corpus across train (latest/user + anon) + val/test (earliest/user)."""

    def __init__(self, data_root: Path):
        flat_dir = data_root / "hv/flat"
        raw_dir = data_root / "avito/competition"
        self.splits: list[dict[str, Any]] = []
        self.seq_refs: list[tuple[int, int]] = []  # (split_idx, feed_idx)
        total_events = 0

        for si, sp in enumerate(("train", "val", "test")):
            fd = flat_dir / sp
            feeds = pl.read_parquet(fd / "feeds.parquet")
            uid = feeds["user_id"].to_numpy().astype(np.int64)
            ts = feeds["timestamp"].to_numpy().astype(np.int64)
            H = feeds["H"].to_numpy().astype(np.int64)
            hoff = feeds["hist_off"].to_numpy().astype(np.int64)

            ed = raw_dir / sp / "item_embeddings"
            meta = json.loads((ed / "data.meta").read_text())
            emb_table = np.array(
                np.memmap(ed / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]), order=meta["order"])
            )
            d = {
                "name": sp,
                "H": H,
                "hoff": hoff,
                "hist_emb_idx": np.load(fd / "hist_emb_idx.npy"),
                "hist_cat": np.load(fd / "hist_category_id.npy").astype(np.int32),
                "hist_et": np.load(fd / "hist_event_type.npy").astype(np.int32),
                "hist_es": np.load(fd / "hist_event_source.npy").astype(np.int32),
                "emb_table": emb_table,
            }
            if sp == "val":
                d["M"] = feeds["M"].to_numpy().astype(np.int64)
                d["coff"] = feeds["cand_off"].to_numpy().astype(np.int64)
                d["cand_emb_idx"] = np.load(fd / "cand_emb_idx.npy")
                d["cand_cat"] = np.load(fd / "cand_category_id.npy").astype(np.int32)
                d["cand_target"] = np.load(fd / "cand_target.npy").astype(np.float32)
            self.splits.append(d)

            # Deduplicate per user: latest snapshot in train, EARLIEST snapshot in val/test (0% leakage!)
            # Keep sequences with H >= 6
            elig = H >= 6
            anon = elig & (uid == 0)
            known = elig & (uid > 0)
            k_idx = np.flatnonzero(known)
            if len(k_idx) > 0:
                # Sort by (uid, ts) -> take last for train, first for val/test
                order = np.lexsort((ts[k_idx], uid[k_idx]))
                u_s = uid[k_idx[order]]
                if sp == "train":
                    keep_u = np.r_[u_s[:-1] != u_s[1:], True]
                else:
                    keep_u = np.r_[True, u_s[1:] != u_s[:-1]]
                chosen = np.concatenate([k_idx[order[keep_u]], np.flatnonzero(anon)])
            else:
                chosen = np.flatnonzero(anon)
            for f in chosen:
                self.seq_refs.append((si, int(f)))
                total_events += int(H[f])

        self.seq_refs_arr = np.array(self.seq_refs, dtype=np.int32)
        self.n_seqs = len(self.seq_refs_arr)
        print(f"[pretrain] Corpus ready: {self.n_seqs:,} causal sequences, {total_events/1e6:.1f}M history events", flush=True)

    def gather_batch(self, indices: np.ndarray, seq_len: int, n_targets: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        B = len(indices)
        h_emb = np.zeros((B, seq_len, EMBEDDING_DIM), dtype=np.int8)
        h_has = np.zeros((B, seq_len), dtype=bool)
        h_cat = np.zeros((B, seq_len), dtype=np.int32)
        h_et = np.zeros((B, seq_len), dtype=np.int32)
        h_es = np.zeros((B, seq_len), dtype=np.int32)
        h_mask = np.zeros((B, seq_len), dtype=bool)
        t_pos = np.ones((B, n_targets), dtype=np.int32)  # context slot j >= 1 predicting j-1
        t_valid = np.zeros((B, n_targets), dtype=bool)

        for b_i, idx in enumerate(indices):
            si, fid = int(self.seq_refs_arr[idx, 0]), int(self.seq_refs_arr[idx, 1])
            sp = self.splits[si]
            hl = int(sp["H"][fid])
            off = int(sp["hoff"][fid])
            # Random window start if hl > seq_len (biased 60% toward newest events start=0!)
            if hl > seq_len:
                start = 0 if rng.random() < 0.6 else int(rng.integers(0, hl - seq_len + 1))
                L = seq_len
            else:
                start = 0
                L = hl
            s0 = off + start
            s1 = s0 + L
            eidx = sp["hist_emb_idx"][s0:s1]
            has = eidx >= 0
            if has.any():
                h_emb[b_i, :L][has] = sp["emb_table"][eidx[has]]
            h_has[b_i, :L] = has
            h_cat[b_i, :L] = sp["hist_cat"][s0:s1]
            h_et[b_i, :L] = sp["hist_et"][s0:s1]
            h_es[b_i, :L] = sp["hist_es"][s0:s1]
            h_mask[b_i, :L] = True

            # Valid target positions j in [1, L-2] where target (j-1) has an embedding!
            cand_j = np.flatnonzero(has[:max(L - 1, 1)]) + 1
            cand_j = cand_j[cand_j < L]
            if len(cand_j) > 0:
                if len(cand_j) <= n_targets:
                    pick = cand_j
                else:
                    # Bias slightly toward recent slots + strong event types (click/contact/fav)
                    pick = rng.choice(cand_j, n_targets, replace=False)
                t_pos[b_i, :len(pick)] = pick
                t_valid[b_i, :len(pick)] = True

        return {
            "h_emb": h_emb, "h_has": h_has, "h_cat": h_cat, "h_et": h_et, "h_es": h_es,
            "h_mask": h_mask, "t_pos": t_pos, "t_valid": t_valid,
        }


def eval_zeroshot_val(params_rep: dict[str, Any], corpus: HistoryCorpus, cfg: PretrainConfig,
                      rel_buckets: jnp.ndarray, causal_mask: jnp.ndarray, n_devices: int) -> float:
    """Zero-shot ranking NDCG on ALL 14,423 val feeds using ONLY dot(pred_next(hist), item_key(cand))!"""
    sp = corpus.splits[1]  # val
    n_feeds = len(sp["M"])
    K = cfg.seq_len

    def _encode_q(params, h_emb, h_has, h_cat, h_et, h_es, h_mask):
        hu = h_emb.astype(jnp.float32)
        hu = hu / jnp.maximum(jnp.linalg.norm(hu, axis=-1, keepdims=True), 1e-3)
        h = encode_history(params, hu, h_has, h_cat, h_et, h_es, h_mask, cfg, rel_buckets, causal_mask, None, False)
        # Slot 0 is newest history event -> predicts NEXT item (which is the candidate in this feed!)
        q1, _ = predict_next_query(params, h[:, 0, :])
        return q1  # [B, proj_dim]

    def _encode_k(params, c_emb, c_cat):
        cu = c_emb.astype(jnp.float32)
        cu = cu / jnp.maximum(jnp.linalg.norm(cu, axis=-1, keepdims=True), 1e-3)
        return encode_item_key(params, cu, c_cat)

    p_q = jax.pmap(_encode_q, axis_name="data")
    p_k = jax.pmap(_encode_k, axis_name="data")

    # 1. Encode all val feed queries [n_feeds, proj_dim]
    B = 256
    Q_all = np.zeros((n_feeds, cfg.proj_dim), dtype=np.float32)
    for i0 in range(0, n_feeds, B):
        i1 = min(i0 + B, n_feeds)
        n_real = i1 - i0
        fids = np.arange(i0, i1)
        if n_real < B:
            fids = np.concatenate([fids, np.repeat(fids[-1:], B - n_real)])
        h_emb = np.zeros((B, K, EMBEDDING_DIM), dtype=np.int8)
        h_has = np.zeros((B, K), dtype=bool)
        h_cat = np.zeros((B, K), dtype=np.int32)
        h_et = np.zeros((B, K), dtype=np.int32)
        h_es = np.zeros((B, K), dtype=np.int32)
        h_mask = np.zeros((B, K), dtype=bool)
        for bi, fid in enumerate(fids):
            hl = min(int(sp["H"][fid]), K)
            if hl > 0:
                off = int(sp["hoff"][fid])
                eidx = sp["hist_emb_idx"][off:off + hl]
                has = eidx >= 0
                if has.any():
                    h_emb[bi, :hl][has] = sp["emb_table"][eidx[has]]
                h_has[bi, :hl] = has
                h_cat[bi, :hl] = sp["hist_cat"][off:off + hl]
                h_et[bi, :hl] = sp["hist_et"][off:off + hl]
                h_es[bi, :hl] = sp["hist_es"][off:off + hl]
                h_mask[bi, :hl] = True
        sh = lambda a: a.reshape((n_devices, -1) + a.shape[1:])
        qs = np.asarray(p_q(params_rep, sh(h_emb), sh(h_has), sh(h_cat), sh(h_et), sh(h_es), sh(h_mask))).reshape(B, -1)
        Q_all[i0:i1] = qs[:n_real]

    # 2. Encode all val candidate keys & dot with feed query
    n_cands = len(sp["cand_cat"])
    scores = np.zeros(n_cands, dtype=np.float32)
    feed_of_cand = np.repeat(np.arange(n_feeds, dtype=np.int32), sp["M"])
    CB = 16384
    for i0 in range(0, n_cands, CB):
        i1 = min(i0 + CB, n_cands)
        n_real = i1 - i0
        eidx = sp["cand_emb_idx"][i0:i1]
        cat = sp["cand_cat"][i0:i1]
        has = eidx >= 0
        c_emb = np.zeros((CB, EMBEDDING_DIM), dtype=np.int8)
        c_cat = np.zeros((CB,), dtype=np.int32)
        if has.any():
            c_emb[:n_real][has] = sp["emb_table"][eidx[has]]
        c_cat[:n_real] = cat
        ks = np.asarray(p_k(params_rep, c_emb.reshape(n_devices, -1, EMBEDDING_DIM), c_cat.reshape(n_devices, -1))).reshape(CB, -1)[:n_real]
        sc = (Q_all[feed_of_cand[i0:i1]] * ks).sum(axis=-1)
        scores[i0:i1] = np.where(has, sc, -1.0)

    return ndcg_np(scores, sp["cand_target"], sp["coff"], sp["M"])


def main() -> None:
    t0 = time.time()
    cache_xla = Path.home() / "jax_compile_cache"
    cache_xla.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(cache_xla))

    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="pretrain_ni_384_4L")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--out-dir", default="./outputs")
    ap.add_argument("--gcs-out", default="")
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    n_devices = jax.local_device_count()
    cfg = PretrainConfig(d_model=args.d_model, n_history_layers=args.n_layers, seq_len=args.seq_len)
    print(f"[pretrain] {args.name} | d={cfg.d_model} L={cfg.n_history_layers} K={cfg.seq_len} "
          f"B={args.batch_size} steps={args.steps} devices={n_devices}", flush=True)

    corpus = HistoryCorpus(Path(args.data_root))
    rel_buckets = make_rel_dist_buckets(cfg.seq_len)
    causal_mask = jnp.asarray(np.triu(np.ones((cfg.seq_len, cfg.seq_len), dtype=bool))[None, None, :, :])

    key = jax.random.PRNGKey(args.seed)
    params = init_pretrain_params(key, cfg)
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
    print(f"[pretrain] Params: {n_params/1e6:.2f}M", flush=True)

    sched = optax.warmup_cosine_decay_schedule(
        init_value=0.0, peak_value=args.lr, warmup_steps=500, decay_steps=args.steps, end_value=args.lr * 0.05
    )
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=sched, weight_decay=0.01))
    opt_state = tx.init(params)

    def loss_fn(params, batch, rng):
        hu = batch["h_emb"].astype(jnp.float32)
        hu = hu / jnp.maximum(jnp.linalg.norm(hu, axis=-1, keepdims=True), 1e-3)
        h = encode_history(params, hu, batch["h_has"], batch["h_cat"], batch["h_et"], batch["h_es"],
                           batch["h_mask"], cfg, rel_buckets, causal_mask, rng, True)
        B = h.shape[0]
        b_idx = jnp.arange(B)[:, None]
        j = batch["t_pos"]           # [B, P]: context slot >= 1
        tgt_idx = j - 1              # [B, P]: next event slot
        valid = batch["t_valid"]     # [B, P]

        h_q = h[b_idx, j]            # [B, P, D]
        q1, _ = predict_next_query(params, h_q)  # [B, P, proj_dim]
        k_tgt = encode_item_key(params, hu[b_idx, tgt_idx], batch["h_cat"][b_idx, tgt_idx])  # [B, P, proj_dim]

        # Flatten [N, proj_dim] across per-chip batch (N = B_chip * P = 512)
        N = q1.shape[0] * q1.shape[1]
        qf = q1.reshape(N, -1)
        kf = k_tgt.reshape(N, -1)
        vf = valid.reshape(N).astype(jnp.float32)
        cat_f = batch["h_cat"][b_idx, tgt_idx].reshape(N)
        et_f = batch["h_et"][b_idx, tgt_idx].reshape(N)

        temp = jnp.exp(jnp.clip(params["log_temp"], math.log(1.0), math.log(40.0)))
        sim = (qf @ kf.T) * temp  # [N, N]
        # Mask invalid keys (except diagonal)
        k_ok = (vf > 0.5)[None, :] | jnp.eye(N, dtype=jnp.bool_)
        sim_g = jnp.where(k_ok, sim, -1e9)
        logp_g = jax.nn.log_softmax(sim_g, axis=-1)
        loss_global = -(jnp.diag(logp_g) * vf).sum() / jnp.maximum(vf.sum(), 1.0)

        # Hard Within-Category InfoNCE!
        same_cat = (cat_f[:, None] == cat_f[None, :]) & k_ok
        n_sc = same_cat.sum(axis=-1)
        has_hard = (vf > 0.5) & (n_sc >= 2)
        sim_c = jnp.where(same_cat, sim, -1e9)
        logp_c = jax.nn.log_softmax(sim_c, axis=-1)
        loss_cat_hard = -(jnp.diag(logp_c) * has_hard.astype(jnp.float32)).sum() / jnp.maximum(has_hard.sum(), 1.0)

        # Auxiliary next-category & next-event-type CE
        hq_f = h_q.reshape(N, -1).astype(jnp.float32)
        cat_logits = _lin(params["aux_cat"], hq_f, high_prec=True)
        et_logits = _lin(params["aux_et"], hq_f, high_prec=True)
        l_cat = -(jax.nn.log_softmax(cat_logits, axis=-1)[jnp.arange(N), cat_f] * vf).sum() / jnp.maximum(vf.sum(), 1.0)
        l_et = -(jax.nn.log_softmax(et_logits, axis=-1)[jnp.arange(N), et_f] * vf).sum() / jnp.maximum(vf.sum(), 1.0)

        return loss_global + 0.5 * loss_cat_hard + 0.15 * l_cat + 0.05 * l_et

    def train_step(params, opt_state, batch, rng):
        loss, grads = jax.value_and_grad(loss_fn)(params, batch, rng)
        grads = jax.lax.pmean(grads, axis_name="data")
        loss = jax.lax.pmean(loss, axis_name="data")
        updates, opt_state = tx.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    p_step = jax.pmap(train_step, axis_name="data", donate_argnums=(0, 1))
    params_rep = jax.device_put_replicated(params, jax.local_devices())
    opt_rep = jax.device_put_replicated(opt_state, jax.local_devices())

    # Prefetch on 10 threads
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=10)
    def build_b(step_i: int):
        r = np.random.default_rng(args.seed * 1000003 + step_i)
        idx = r.integers(0, corpus.n_seqs, size=args.batch_size)
        b = corpus.gather_batch(idx, cfg.seq_len, cfg.n_targets_per_seq, r)
        return {k: v.reshape((n_devices, -1) + v.shape[1:]) for k, v in b.items()}

    q = {i: pool.submit(build_b, i) for i in range(min(16, args.steps))}
    loss_acc, loss_n = 0.0, 0
    best_zs = -1.0
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for step in range(args.steps):
        if step + 16 < args.steps:
            q[step + 16] = pool.submit(build_b, step + 16)
        sb = q.pop(step).result()
        srngs = jax.random.split(jax.random.fold_in(key, step), n_devices)
        params_rep, opt_rep, lv = p_step(params_rep, opt_rep, sb, srngs)
        loss_acc += float(lv[0]); loss_n += 1

        if (step + 1) % 500 == 0:
            sps = (step + 1) / max(time.time() - t0, 1.0)
            print(f"[pretrain {(time.time()-t0)/60:5.1f}m] step {step+1:5d}/{args.steps} | "
                  f"loss {loss_acc/max(loss_n,1):.4f} | {sps:.1f} step/s", flush=True)
            loss_acc, loss_n = 0.0, 0

        if (step + 1) % args.eval_every == 0 or (step + 1) == args.steps:
            zs = eval_zeroshot_val(params_rep, corpus, cfg, rel_buckets, causal_mask, n_devices)
            print(f"[pretrain {(time.time()-t0)/60:5.1f}m] >>> ZERO-SHOT VAL NDCG @ step {step+1}: {zs:.5f} (best {max(zs, best_zs):.5f})", flush=True)
            if zs > best_zs:
                best_zs = zs
                p_host = jax.device_get(jax.tree_util.tree_map(lambda x: x[0], params_rep))
                ck_path = out_dir / f"{args.name}_ckpt.pkl"
                with open(ck_path, "wb") as f:
                    pickle.dump({"params": p_host, "cfg": cfg, "step": step + 1, "zeroshot_val_ndcg": zs}, f)
                if args.gcs_out:
                    subprocess.run(["gcloud", "storage", "cp", str(ck_path), f"{args.gcs_out}/"], check=False)

    pool.shutdown(wait=False)
    print(f"[pretrain {(time.time()-t0)/60:5.1f}m] DONE! Best zero-shot val NDCG = {best_zs:.5f}", flush=True)


if __name__ == "__main__":
    main()
