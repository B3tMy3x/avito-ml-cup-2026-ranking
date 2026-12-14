"""Pure-JAX 5-Fold OOF Aged-Val Fine-Tuning for V3 / V3.5 models (model_v3.py).

Strictly uses 11-day aged val (`feature_cache_M`) to prevent overfitting fresh-val popularity,
5-fold mega.py user folds, low backbone LR (2.5e-5) + 10x head/wide/domain LR, cosine decay, EMA,
and saves 100% leak-free OOF `val_agedM` predictions + 5-fold averaged `test` predictions!
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import pickle

from jax_hv.ckpt_io import load_v3_checkpoint
import subprocess
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from jax_hv.dense import compute_dense_features
from jax_hv.model_v3 import ModelV3Config, forward_v3
from jax_hv.pretrain_next_item import PretrainConfig  # noqa: F401
from jax_hv.train import HostSplit, PADDING_LOGIT, _prep_units, load_view_from_toml, ndcg_np

T0 = time.time()


def say(msg: str) -> None:
    print(f"[ft_v3 {(time.time() - T0) / 60:5.1f}m] {msg}", flush=True)


def mega_val_folds(user_ids: np.ndarray, feed_ids: np.ndarray) -> np.ndarray:
    """EXACT 5-fold user split matching runs/bake/blend26/mega.py bit-for-bit!"""
    inv = np.unique(user_ids, return_inverse=True)[1].astype(np.uint64)
    return ((inv * np.uint64(2654435761)) % np.uint64(2**32) % np.uint64(5)).astype(np.int64)


def main() -> None:
    cache_xla = Path.home() / "jax_compile_cache"
    cache_xla.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(cache_xla))

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model-toml", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--aged-cache", default="./data/hv/feature_cache_M")
    ap.add_argument("--out-dir", default="./outputs")
    ap.add_argument("--gcs-out", default="")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--head-mult", type=float, default=8.0)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--ema-decay", type=float, default=0.985)
    ap.add_argument("--batch-feeds", type=int, default=64)
    args = ap.parse_args()

    root = Path(args.data_root)
    flat_dir = root / "hv/flat"
    cache_dir = root / "hv/feature_cache"
    aged_dir = Path(args.aged_cache)
    raw_dir = root / "avito/competition"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ck = load_v3_checkpoint(args.ckpt)
    base_params: dict[str, Any] = ck["params"]
    base_cfg: ModelV3Config = ck["cfg"]
    stats = (jnp.asarray(ck["dense_mean"]), jnp.asarray(ck["dense_std"]))

    m_tab, view_cols = load_view_from_toml(Path(args.model_toml))
    extra_v2 = bool(m_tab.get("extra_dense_v2", True))
    extra_v35 = bool(m_tab.get("extra_dense_v35", False))
    raw_idx = tuple(i for i, c in enumerate(view_cols) if c.keep_raw)
    ranked_idx = tuple(i for i, c in enumerate(view_cols) if c.rank_and_z)

    val_ag = HostSplit("val", flat_dir, aged_dir, raw_dir, view_cols)
    test_sp = HostSplit("test", flat_dir, cache_dir, raw_dir, view_cols)
    say(f"Loaded {args.ckpt} (base agedM={ck.get('agedM_ndcg', 0):.5f}) | extra_v35={extra_v35}")

    cfg = dataclasses.replace(base_cfg, pop_dropout=0.0)
    m_pad = max(304, ((int(max(val_ag.feed_sizes.max(), test_sp.feed_sizes.max())) + 15) // 16) * 16)
    k_pad = 256
    B_FT = args.batch_feeds
    n_dev = jax.local_device_count()
    devices = jax.local_devices()
    assert B_FT % n_dev == 0
    b_per = B_FT // n_dev

    folds = mega_val_folds(val_ag.user_ids, np.arange(val_ag.n_feeds))
    say(f"Val fold counts: {np.bincount(folds).tolist()} | m_pad={m_pad} B_FT={B_FT} n_dev={n_dev}")

    def shard(b):
        return {k: jnp.asarray(v).reshape((n_dev, b_per) + v.shape[1:]) for k, v in b.items()}

    def gather(sp: HostSplit, fids: np.ndarray, with_targets: bool):
        b = sp.gather_batch(fids, m_pad, k_pad, with_targets=with_targets)
        b.pop("domain_mix", None)
        return b

    stats_rep = jax.device_put_replicated(stats, devices)

    @jax.pmap
    def eval_batch(params, st, batch):
        b = _prep_units(batch)
        dense_raw, cos = compute_dense_features(b, raw_idx, ranked_idx, extra_v2, extra_v35)
        scores, _ = forward_v3(params, st, b, dense_raw, cos, cfg, rng=None, train=False, inference_domain=2)
        return scores

    def predict_fids(sp: HostSplit, params_rep, fids: np.ndarray) -> np.ndarray:
        out = np.zeros(sp.n_candidates, dtype=np.float32)
        for i in range(0, len(fids), B_FT):
            rc = fids[i:i + B_FT]
            nr = len(rc)
            ch = rc if nr == B_FT else np.concatenate([rc, np.repeat(rc[-1:], B_FT - nr)])
            preds = np.asarray(eval_batch(params_rep, stats_rep, shard(gather(sp, ch, False)))).reshape(B_FT, m_pad)
            for r in range(nr):
                fid = rc[r]
                off = sp.cand_offsets[fid]
                m = sp.feed_sizes[fid]
                out[off:off + m] = preds[r, :m]
        return out

    # Prepare base params with domain[2] = domain[0] (proven +0.00076 agedM / +0.00091 L70 stronger init!)
    init_p = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32).copy(), base_params)
    init_p["domain"]["emb"][2] = init_p["domain"]["emb"][0]

    HEAD_KEYS = {"head_ln", "head_fc1", "head_fc2", "wide", "ni_wide", "domain"}
    def label_ft(tree, path=""):
        if isinstance(tree, dict):
            return {k: label_ft(v, f"{path}.{k}" if path else k) for k, v in tree.items()}
        top = path.split(".")[0]
        return "head" if top in HEAD_KEYS else "back"
    ft_labels = label_ft(init_p)

    # Check base score before FT
    base_rep = jax.device_put_replicated(jax.tree_util.tree_map(jnp.asarray, init_p), devices)
    base_va = predict_fids(val_ag, base_rep, np.arange(val_ag.n_feeds))
    say(f"Pre-FT agedM val NDCG = {ndcg_np(base_va, val_ag.cand_target, val_ag.cand_offsets, val_ag.feed_sizes):.5f}")

    oof_val = np.zeros(val_ag.n_candidates, dtype=np.float64)
    test_sum = np.zeros(test_sp.n_candidates, dtype=np.float64)
    n_test_runs = 0
    all_test_fids = np.arange(test_sp.n_feeds)

    for fold in range(5):
        tr_f = np.flatnonzero(folds != fold)
        va_f = np.flatnonzero(folds == fold)
        steps_ep = max(1, len(tr_f) // B_FT)
        tot_steps = steps_ep * args.epochs
        sched_back = optax.warmup_cosine_decay_schedule(0.0, args.lr, max(10, tot_steps // 10), tot_steps, args.lr * 0.05)
        sched_head = optax.warmup_cosine_decay_schedule(0.0, args.lr * args.head_mult, max(10, tot_steps // 10), tot_steps, args.lr * args.head_mult * 0.05)
        tx = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.multi_transform(
                {
                    "back": optax.adamw(sched_back, b1=0.9, b2=0.98, weight_decay=args.wd),
                    "head": optax.adamw(sched_head, b1=0.9, b2=0.98, weight_decay=args.wd),
                },
                ft_labels,
            ),
        )

        def loss_fn(params, st, batch, rng):
            b = _prep_units(batch)
            dense_raw, cos = compute_dense_features(b, raw_idx, ranked_idx, extra_v2, extra_v35)
            scores, _ = forward_v3(params, st, b, dense_raw, cos, cfg, rng=rng, train=True, inference_domain=2)
            mask = b["candidate_mask"]
            y = b["target"]
            n_clk = y.sum(axis=1, keepdims=True)
            has_t = (n_clk[:, 0] > 0).astype(jnp.float32)
            y_norm = y / jnp.maximum(n_clk, 1.0)
            lp = jax.nn.log_softmax(jnp.where(mask, scores, PADDING_LOGIT), axis=1)
            pf = -(y_norm * lp).sum(axis=1)
            return (pf * has_t).sum() / jnp.maximum(has_t.sum(), 1.0)

        def train_step(params, opt_state, st, batch, rng):
            loss, grads = jax.value_and_grad(loss_fn)(params, st, batch, rng)
            grads = jax.lax.pmean(grads, axis_name="data")
            updates, opt_state = tx.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)
            return params, opt_state, jax.lax.pmean(loss, axis_name="data")

        p_step = jax.pmap(train_step, axis_name="data", donate_argnums=(0, 1))
        p_ema = jax.pmap(
            lambda e, c, d: jax.tree_util.tree_map(lambda a, b: d * a + (1.0 - d) * b, e, c),
            in_axes=(0, 0, None), donate_argnums=(0,),
        )

        fold_va_sum = np.zeros(val_ag.n_candidates, dtype=np.float64)
        for seed in range(args.seeds):
            rng_np = np.random.default_rng(1000 * fold + seed)
            key = jax.random.PRNGKey(1000 * fold + seed)
            p0 = jax.tree_util.tree_map(jnp.asarray, init_p)
            opt0 = tx.init(p0)
            p_rep = jax.device_put_replicated(p0, devices)
            o_rep = jax.device_put_replicated(opt0, devices)
            e_rep = jax.device_put_replicated(p0, devices)
            step = 0
            for ep in range(args.epochs):
                perm = rng_np.permutation(tr_f)
                for i in range(0, len(perm) - B_FT + 1, B_FT):
                    sb = shard(gather(val_ag, perm[i:i + B_FT], True))
                    srng = jax.random.split(jax.random.fold_in(key, step), n_dev)
                    p_rep, o_rep, _ = p_step(p_rep, o_rep, stats_rep, sb, srng)
                    e_rep = p_ema(e_rep, p_rep, args.ema_decay)
                    step += 1
            fold_va_sum += predict_fids(val_ag, e_rep, va_f)
            test_sum += predict_fids(test_sp, e_rep, all_test_fids)
            n_test_runs += 1

        fold_va = (fold_va_sum / args.seeds).astype(np.float32)
        for fid in va_f:
            off = val_ag.cand_offsets[fid]; m = val_ag.feed_sizes[fid]
            oof_val[off:off + m] = fold_va[off:off + m]
        # Fold NDCG
        va_offs = val_ag.cand_offsets[va_f]; va_m = val_ag.feed_sizes[va_f]
        f_base = ndcg_np(base_va, val_ag.cand_target, va_offs, va_m)
        f_ft = ndcg_np(fold_va, val_ag.cand_target, va_offs, va_m)
        say(f"Fold {fold}: base={f_base:.5f} -> FT={f_ft:.5f} ({f_ft - f_base:+.5f})")

    oof_val_f32 = oof_val.astype(np.float32)
    test_f32 = (test_sum / max(n_test_runs, 1)).astype(np.float32)
    nd_b = ndcg_np(base_va, val_ag.cand_target, val_ag.cand_offsets, val_ag.feed_sizes)
    nd_ft = ndcg_np(oof_val_f32, val_ag.cand_target, val_ag.cand_offsets, val_ag.feed_sizes)
    nd_50 = ndcg_np(0.5 * base_va + 0.5 * oof_val_f32, val_ag.cand_target, val_ag.cand_offsets, val_ag.feed_sizes)
    say(f"OOF FINAL {args.name}_ft | base={nd_b:.5f} | FT={nd_ft:.5f} ({nd_ft-nd_b:+.5f}) | 50/50={nd_50:.5f} ({nd_50-nd_b:+.5f})")

    vp = out_dir / f"{args.name}_ft_val_agedM.npy"
    tp = out_dir / f"{args.name}_ft_test.npy"
    np.save(vp, oof_val_f32)
    np.save(tp, test_f32)
    if args.gcs_out:
        subprocess.run(["gcloud", "storage", "cp", str(vp), str(tp), args.gcs_out.rstrip("/") + "/"], check=False)
        say(f"Uploaded {vp.name}, {tp.name} to {args.gcs_out}")


if __name__ == "__main__":
    main()
