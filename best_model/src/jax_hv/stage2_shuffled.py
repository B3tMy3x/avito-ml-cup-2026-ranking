"""Unconfounded frozen scroll-curve debiasing and Stage-2 shuffled-pool cooldown.

Loads an existing trained JAX checkpoint (e.g. jax_v2_bigru256_sem_nopal_s0_ckpt.pkl), evaluates BOTH fresh val
and 11-day aged val M (feature_cache_M) at step 0, then tests controlled Stage-2 adaptation recipes on the
~164k-515k shuffled (exploration) train feeds (11-35x larger than val, ZERO val leakage!).

Key physics tested:
  1. Exact unconfounded scroll curve log_theta(pos) estimated purely from shuffled train feeds (p_random > 0.8),
     injected as a FROZEN (non-collapsing!) additive logit offset during training.
  2. Shuffled-domain cooldown (low LR AdamW + EMA + pop_dropout) to strip production ranker bias & staleness overfit.
  3. Optional LambdaNDCG / pairwise-NDCG hybrid loss directly optimizing full NDCG.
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
import optax

from jax_hv.dense import N_BASE_DENSE, N_V2_DENSE, compute_dense_features
from jax_hv.model import MAX_POS, ModelConfig, forward
from jax_hv.train import (
    HostSplit,
    PADDING_LOGIT,
    _prep_units,
    load_view_from_toml,
    ndcg_np,
    plan_static_batches,
    predict_split,
    shard_batch,
)


def say(msg: str, t0: float) -> None:
    print(f"[stage2 {(time.time() - t0) / 60:5.1f}m] {msg}", flush=True)


def estimate_frozen_scroll_curve(train_sp: HostSplit, pr_thr: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """Estimate smooth unconfounded log examination curve log_theta(pos) and log_end(dist_end) from shuffled feeds."""
    fids = np.flatnonzero((train_sp.exploration > pr_thr) & (train_sp.feed_sizes >= 50))
    # Sample up to 60k shuffled feeds for fast low-variance estimation
    rng = np.random.default_rng(42)
    if len(fids) > 60000:
        fids = np.sort(rng.choice(fids, 60000, replace=False))
    pos_n = np.zeros(MAX_POS + 1, dtype=np.float64)
    pos_c = np.zeros(MAX_POS + 1, dtype=np.float64)
    end_n = np.zeros(MAX_POS + 1, dtype=np.float64)
    end_c = np.zeros(MAX_POS + 1, dtype=np.float64)
    for fid in fids:
        off = train_sp.cand_offsets[fid]
        m = train_sp.feed_sizes[fid]
        p = np.clip(train_sp.cand_pos[off:off + m], 0, MAX_POS)
        e = np.clip(m - 1 - p, 0, MAX_POS)
        y = train_sp.cand_target[off:off + m]
        np.add.at(pos_n, p, 1.0)
        np.add.at(pos_c, p, y)
        np.add.at(end_n, e, 1.0)
        np.add.at(end_c, e, y)

    base_ctr = pos_c.sum() / max(pos_n.sum(), 1.0)
    # Empirical Bayes smoothing + gentle moving average for tail positions
    prior_n = 200.0
    ctr_p = (pos_c + prior_n * base_ctr) / (pos_n + prior_n)
    log_pos = np.log(ctr_p / base_ctr)
    # Smooth tail (pos >= 15) with window 7
    k = np.ones(7) / 7.0
    sm = np.convolve(np.pad(log_pos, 3, mode="edge"), k, mode="valid")
    log_pos[15:] = sm[15:]
    log_pos = (log_pos - log_pos.mean()).astype(np.float32)

    ctr_e = (end_c + prior_n * base_ctr) / (end_n + prior_n)
    log_end = np.log(ctr_e / base_ctr).astype(np.float32)
    return log_pos, log_end


def approx_ndcg_loss(scores: jax.Array, target: jax.Array, mask: jax.Array, temp: float = 0.5) -> jax.Array:
    """Differentiable Smooth ApproxNDCG loss per feed [B]."""
    # scores, target: [B, M], mask: [B, M] bool
    s = jnp.where(mask, scores, -1e4)
    # Pairwise prob P(j ranked above i) = sigmoid((s_j - s_i) / temp)
    diff = (s[:, None, :] - s[:, :, None]) / temp  # [B, M, M]: j - i
    pair_mask = mask[:, None, :] & mask[:, :, None]
    # Soft rank of item i (1-based): 1 + sum_{j != i} sigmoid((s_j - s_i)/temp)
    p_above = jnp.where(pair_mask, jax.nn.sigmoid(diff), 0.0)
    # Subtract self-comparison (0.5 on diagonal)
    soft_rank = 1.0 + p_above.sum(axis=-1) - 0.5 * mask.astype(jnp.float32)
    disc = 1.0 / jnp.log2(soft_rank + 1.0)
    dcg = (target * disc * mask.astype(jnp.float32)).sum(axis=-1)
    # Ideal DCG (exact): sort targets descending
    y_sorted = jnp.sort(jnp.where(mask, target, 0.0), axis=-1)[:, ::-1]
    idisc = 1.0 / jnp.log2(jnp.arange(scores.shape[1], dtype=jnp.float32) + 2.0)
    idcg = (y_sorted * idisc[None, :]).sum(axis=-1)
    has_pos = (idcg > 1e-6).astype(jnp.float32)
    ndcg = dcg / jnp.maximum(idcg, 1e-6)
    return (1.0 - ndcg) * has_pos


def main() -> None:
    t0 = time.time()
    cache_xla = Path.home() / "jax_compile_cache"
    cache_xla.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(cache_xla))

    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model-toml", required=True)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--aged-cache", default="./data/hv/feature_cache_M")
    ap.add_argument("--out-dir", default="./outputs")
    ap.add_argument("--gcs-out", default="")
    ap.add_argument("--mode", choices=["shuffled_only", "mixed50", "all_train"], default="shuffled_only")
    ap.add_argument("--pr-thr", type=float, default=0.5)
    ap.add_argument("--min-m", type=int, default=0)
    ap.add_argument("--scroll-alpha", type=float, default=1.0)
    ap.add_argument("--ndcg-w", type=float, default=0.0)
    ap.add_argument("--pop-dropout", type=float, default=0.25)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    n_devices = jax.local_device_count()
    say(f"Start {args.name} | mode={args.mode} alpha={args.scroll_alpha} ndcg_w={args.ndcg_w} "
        f"pop_drop={args.pop_dropout} lr={args.lr} devices={n_devices}", t0)

    ck = load_v3_checkpoint(args.ckpt)
    params_init = jax.tree_util.tree_map(jnp.asarray, ck["params"])
    stats_init = (jnp.asarray(ck["dense_mean"]), jnp.asarray(ck["dense_std"]))
    cfg_base: ModelConfig = ck["cfg"]
    cfg = ModelConfig(**{**cfg_base.__dict__, "pop_dropout": args.pop_dropout})

    m_tab, view_cols = load_view_from_toml(Path(args.model_toml))
    extra_v2 = bool(m_tab.get("extra_dense_v2", True))
    raw_idx = tuple(i for i, c in enumerate(view_cols) if c.keep_raw)
    ranked_idx = tuple(i for i, c in enumerate(view_cols) if c.rank_and_z)

    root = Path(args.data_root)
    flat_dir = root / "hv/flat"
    cache_dir = root / "hv/feature_cache"
    raw_dir = root / "avito/competition"
    expl_path = str(root / "hv/exploration/train_prandom.npz")

    train_sp = HostSplit("train", flat_dir, cache_dir, raw_dir, view_cols, expl_path=expl_path)
    # Note: train_sp.exploration zeroes M<50 by default in HostSplit; reload raw p_random if min_m < 50!
    raw_pr = np.nan_to_num(np.load(expl_path)["p_random"].astype(np.float32), nan=0.0)
    val_fresh = HostSplit("val", flat_dir, cache_dir, raw_dir, view_cols)
    val_aged = HostSplit("val", flat_dir, Path(args.aged_cache), raw_dir, view_cols)
    test_sp = HostSplit("test", flat_dir, cache_dir, raw_dir, view_cols)

    log_pos_np, log_end_np = estimate_frozen_scroll_curve(train_sp, pr_thr=0.8)
    say(f"Frozen scroll curve: pos0={log_pos_np[0]:+.3f} pos1={log_pos_np[1]:+.3f} "
        f"pos5={log_pos_np[5]:+.3f} pos20={log_pos_np[20]:+.3f} pos80={log_pos_np[80]:+.3f} | "
        f"end0={log_end_np[0]:+.3f} end1={log_end_np[1]:+.3f}", t0)
    log_pos_j = jnp.asarray(log_pos_np)

    # Evaluate step 0 baseline on BOTH fresh and aged val M!
    params_rep = jax.device_put_replicated(params_init, jax.local_devices())
    stats_rep = jax.device_put_replicated(stats_init, jax.local_devices())

    def eval_both(p_rep):
        pf = predict_split(val_fresh, p_rep, stats_rep, cfg, raw_idx, ranked_idx, extra_v2, n_devices)
        pa = predict_split(val_aged, p_rep, stats_rep, cfg, raw_idx, ranked_idx, extra_v2, n_devices)
        nf = ndcg_np(pf, val_fresh.cand_target, val_fresh.cand_offsets, val_fresh.feed_sizes)
        na = ndcg_np(pa, val_aged.cand_target, val_aged.cand_offsets, val_aged.feed_sizes)
        # Also M >= 50 and M < 50 breakdown on aged val!
        m50 = val_aged.feed_sizes >= 50
        na_hi = ndcg_np(pa, val_aged.cand_target, val_aged.cand_offsets[m50], val_aged.feed_sizes[m50])
        na_lo = ndcg_np(pa, val_aged.cand_target, val_aged.cand_offsets[~m50], val_aged.feed_sizes[~m50])
        return nf, na, na_hi, na_lo, pf, pa

    nf0, na0, hi0, lo0, _, _ = eval_both(params_rep)
    say(f"STEP 0 BASELINE | fresh={nf0:.5f} | agedM={na0:.5f} (M>=50={hi0:.5f}, M<50={lo0:.5f})", t0)

    # Select training feed pool
    rng = np.random.default_rng(args.seed)
    shuf_mask = (raw_pr > args.pr_thr) & (train_sp.feed_sizes >= args.min_m)
    shuf_fids = np.flatnonzero(shuf_mask)
    all_fids = np.arange(train_sp.n_feeds)
    if args.mode == "shuffled_only":
        pool_fids = shuf_fids
    elif args.mode == "mixed50":
        prod_fids = np.flatnonzero(~shuf_mask)
        take = min(len(shuf_fids), len(prod_fids))
        pool_fids = np.sort(np.concatenate([shuf_fids, rng.choice(prod_fids, take, replace=False)]))
    else:
        pool_fids = all_fids
    say(f"Training pool: {len(pool_fids):,} feeds (shuffled={len(shuf_fids):,})", t0)

    plan = []
    for _ in range(int(np.ceil(args.epochs))):
        plan.extend(plan_static_batches(train_sp.feed_sizes, train_sp.hist_lengths, pool_fids, rng, n_devices))
    total_steps = min(len(plan), args.max_steps)
    plan = plan[:total_steps]
    say(f"Planned {total_steps:,} steps", t0)

    sched = optax.warmup_cosine_decay_schedule(
        init_value=0.0, peak_value=args.lr, warmup_steps=min(100, total_steps // 10),
        decay_steps=max(total_steps, 2), end_value=args.lr * 0.05,
    )
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=sched, weight_decay=args.wd),
    )
    opt_state = tx.init(params_init)
    opt_rep = jax.device_put_replicated(opt_state, jax.local_devices())
    ema_rep = jax.device_put_replicated(params_init, jax.local_devices())

    alpha = float(args.scroll_alpha)
    ndcg_w = float(args.ndcg_w)

    def loss_fn(params, stats, batch, step_rng):
        b = _prep_units(batch)
        dense_raw, cos = compute_dense_features(b, raw_idx, ranked_idx, extra_v2)
        scores, _ = forward(params, stats, b, dense_raw, cos, cfg, rng=step_rng, train=True)
        mask = b["candidate_mask"]
        target = b["target"]
        if alpha != 0.0:
            pos = jnp.clip(b["position"], 0, MAX_POS).astype(jnp.int32)
            scores_eff = scores + alpha * log_pos_j[pos]
        else:
            scores_eff = scores
        log_p = jax.nn.log_softmax(jnp.where(mask, scores_eff, PADDING_LOGIT), axis=1)
        mass = target.sum(axis=1)
        has_t = (mass > 0).astype(jnp.float32)
        per_feed_ce = -(target * log_p).sum(axis=1) / jnp.maximum(mass, 1.0)
        loss_ce = (per_feed_ce * has_t).sum() / jnp.maximum(has_t.sum(), 1.0)
        if ndcg_w > 0.0:
            loss_nd = approx_ndcg_loss(scores_eff, target, mask, temp=0.5).sum() / jnp.maximum(has_t.sum(), 1.0)
            return loss_ce + ndcg_w * loss_nd
        return loss_ce

    def train_step(params, opt_state, stats, batch, step_rng):
        loss, grads = jax.value_and_grad(loss_fn)(params, stats, batch, step_rng)
        grads = jax.lax.pmean(grads, axis_name="data")
        loss = jax.lax.pmean(loss, axis_name="data")
        updates, opt_state = tx.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    p_step = jax.pmap(train_step, axis_name="data", donate_argnums=(0, 1))
    p_ema = jax.pmap(
        lambda e, c, d: jax.tree_util.tree_map(lambda a, b: d * a + (1.0 - d) * b, e, c),
        in_axes=(0, 0, None), donate_argnums=(0,),
    )

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=8)
    def build_b(idx):
        fids, mp, kp = plan[idx]
        return shard_batch(train_sp.gather_batch(fids, mp, kp, with_targets=True), n_devices)

    q = {i: pool.submit(build_b, i) for i in range(min(12, total_steps))}
    key = jax.random.PRNGKey(args.seed)
    best_aged = na0
    best_params = params_init
    best_step = 0
    loss_acc, loss_n = 0.0, 0

    for step in range(total_steps):
        if step + 12 < total_steps:
            q[step + 12] = pool.submit(build_b, step + 12)
        sb = q.pop(step).result()
        srngs = jax.random.split(jax.random.fold_in(key, step), n_devices)
        params_rep, opt_rep, lv = p_step(params_rep, opt_rep, stats_rep, sb, srngs)
        ema_rep = p_ema(ema_rep, params_rep, args.ema_decay)
        loss_acc += float(lv[0]); loss_n += 1

        if (step + 1) % args.eval_every == 0 or (step + 1) == total_steps:
            nf, na, hi, lo, _, _ = eval_both(ema_rep)
            say(f"step {step+1:5d}/{total_steps} | loss {loss_acc/max(loss_n,1):.4f} | "
                f"fresh={nf:.5f} ({nf-nf0:+.5f}) | agedM={na:.5f} ({na-na0:+.5f}) | "
                f"M>=50={hi:.5f} ({hi-hi0:+.5f}) M<50={lo:.5f} ({lo-lo0:+.5f})", t0)
            loss_acc, loss_n = 0.0, 0
            if na > best_aged:
                best_aged = na
                best_step = step + 1
                best_params = jax.device_get(jax.tree_util.tree_map(lambda x: x[0], ema_rep))

    pool.shutdown(wait=False)
    say(f"DONE {args.name} | best agedM={best_aged:.5f} (Δ={best_aged-na0:+.5f} @ step {best_step})", t0)

    if best_aged > na0 + 0.0001:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        best_rep = jax.device_put_replicated(best_params, jax.local_devices())
        nf, na, _, _, pf, pa = eval_both(best_rep)
        pt = predict_split(test_sp, best_rep, stats_rep, cfg, raw_idx, ranked_idx, extra_v2, n_devices)
        np.save(out_dir / f"{args.name}_val.npy", pf)
        np.save(out_dir / f"{args.name}_val_agedM.npy", pa)
        np.save(out_dir / f"{args.name}_test.npy", pt)
        with open(out_dir / f"{args.name}_ckpt.pkl", "wb") as f:
            pickle.dump({"params": jax.tree_util.tree_map(np.asarray, best_params),
                         "dense_mean": ck["dense_mean"], "dense_std": ck["dense_std"],
                         "cfg": cfg_base, "val_ndcg": nf, "agedM_ndcg": na}, f)
        say(f"Saved improved model {args.name}: fresh={nf:.5f} agedM={na:.5f}", t0)
        if args.gcs_out:
            for suf in ("_val.npy", "_val_agedM.npy", "_test.npy", "_ckpt.pkl"):
                subprocess.run(["gcloud", "storage", "cp", str(out_dir / f"{args.name}{suf}"), f"{args.gcs_out}/"], check=False)


if __name__ == "__main__":
    main()
