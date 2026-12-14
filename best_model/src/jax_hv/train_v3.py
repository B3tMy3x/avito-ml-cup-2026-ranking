"""Multi-device JAX trainer for the V3/V3.5 neural feed ranker (model_v3.py).

Supports:
  - --pretrain-ckpt: transfer 450M-event Contrastive Next-Item pretrained backbone + item/query heads!
  - --scroll-alpha: frozen unconfounded scroll curve log_theta(pos) estimated from shuffled train feeds!
  - --ndcg-w: Smooth ApproxNDCG hybrid loss alongside listwise softmax CE!
  - --aged-cache: live evaluation on BOTH fresh val AND 11-day aged val M (test staleness proxy)!
  - --teacher / --teacher-weight: KD from strong ensemble!
  - --fold / --n-folds / --dump-train-oof: bug-fixed user-fold OOF (anonymous uid=0 hashed by feed_id!).
"""
from __future__ import annotations

import argparse
import concurrent.futures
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

from jax_hv.dense import N_BASE_DENSE, N_V2_DENSE, N_V35_DENSE, compute_dense_features
from jax_hv.model import MAX_POS
from jax_hv.model_v3 import ModelV3Config, forward_v3, init_v3_params, load_pretrain_into_v3
from jax_hv.pretrain_next_item import PretrainConfig  # noqa: F401 (for unpickling __main__.PretrainConfig)
from jax_hv.optim import build_optimizer, wsd_lr
from jax_hv.stage2_shuffled import approx_ndcg_loss, estimate_frozen_scroll_curve
from jax_hv.train import (
    HostSplit,
    K_BUCKETS,
    M_BUCKETS,
    PADDING_LOGIT,
    _prep_units,
    compute_dense_stats,
    load_view_from_toml,
    ndcg_np,
    plan_static_batches,
    shard_batch,
    train_user_fold,
)


def say(msg: str, t0: float) -> None:
    print(f"[jax_v3 {(time.time() - t0) / 60:5.1f}m] {msg}", flush=True)


def predict_split_v3(
    split: HostSplit,
    params_rep: dict[str, Any],
    stats_rep: tuple[jax.Array, jax.Array],
    cfg: ModelV3Config,
    raw_idx: tuple[int, ...],
    ranked_idx: tuple[int, ...],
    extra_v2: bool,
    n_devices: int,
    feed_ids: np.ndarray | None = None,
    inference_domain: int = 1,
    extra_v35: bool = False,
) -> np.ndarray:
    fids_all = np.arange(split.n_feeds) if feed_ids is None else feed_ids

    def _eval_step(params, stats, batch):
        b = _prep_units(batch)
        dense_raw, cos = compute_dense_features(b, raw_idx, ranked_idx, extra_v2, extra_v35)
        scores, _ = forward_v3(params, stats, b, dense_raw, cos, cfg, rng=None, train=False, inference_domain=inference_domain)
        return scores

    p_eval = jax.pmap(_eval_step, axis_name="data")
    scores_out = np.zeros(split.n_candidates, dtype=np.float32)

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
    cache_xla = Path.home() / "jax_compile_cache"
    cache_xla.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(cache_xla))

    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model-toml", required=True)
    ap.add_argument("--pretrain-ckpt", default="")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--aged-cache", default="./data/hv/feature_cache_M")
    ap.add_argument("--out-dir", default="./outputs")
    ap.add_argument("--gcs-out", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=10.0)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--warmup", type=int, default=600)
    ap.add_argument("--cooldown", type=float, default=0.2)
    ap.add_argument("--expl-prob", type=float, default=0.05)
    ap.add_argument("--scroll-alpha", type=float, default=0.0)
    ap.add_argument("--ndcg-w", type=float, default=0.0)
    ap.add_argument("--pos-w", type=float, default=0.4)
    ap.add_argument("--pos-w-end", type=float, default=0.05)
    ap.add_argument("--ema-decay", type=float, default=0.998)
    ap.add_argument("--teacher", default="")
    ap.add_argument("--teacher-weight", type=float, default=0.5)
    ap.add_argument("--teacher-temp", type=float, default=1.0)
    ap.add_argument("--pretrain-lr-mult", type=float, default=0.25)
    ap.add_argument("--min-expl-m", type=int, default=15)
    ap.add_argument("--fold", type=int, default=-1)
    ap.add_argument("--n-folds", type=int, default=3)
    ap.add_argument("--dump-train-oof", action="store_true")
    ap.add_argument("--eval-every", type=int, default=3000)
    ap.add_argument("--cooldown-eval-every", type=int, default=1000)
    ap.add_argument("--dropout", type=float, default=-1.0)
    ap.add_argument("--emb-noise", type=float, default=0.0)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--pop-dropout", type=float, default=-1.0)
    ap.add_argument("--holdout-feeds", type=int, default=4000)
    args = ap.parse_args()

    n_devices = jax.local_device_count()
    say(f"Start V3 {args.name} | devices={n_devices} | scroll_alpha={args.scroll_alpha} ndcg_w={args.ndcg_w} "
        f"expl_prob={args.expl_prob} pretrain={bool(args.pretrain_ckpt)}", t0)

    m_tab, view_cols = load_view_from_toml(Path(args.model_toml))
    extra_v2 = bool(m_tab.get("extra_dense_v2", True))
    extra_v35 = bool(m_tab.get("extra_dense_v35", False))
    raw_idx = tuple(i for i, c in enumerate(view_cols) if c.keep_raw)
    ranked_idx = tuple(i for i, c in enumerate(view_cols) if c.rank_and_z)
    n_dense = N_BASE_DENSE + (N_V2_DENSE if extra_v2 else 0) + (N_V35_DENSE if extra_v35 else 0) + len(raw_idx) + 2 * len(ranked_idx)

    # Full stale-item cold-dropout: drops ALL train-stale pop, covis, exposure, funnel, idctr, AND stale pair_v3 (pr_h/pr_c),
    # while KEEPING fresh transductive pr_tvt_* alive!
    pop_prefixes = ("it_hist_", "seq_cv_", "xp_imp_", "fn_et5", "fn_src", "fn_ratio_", "idctr_", "pr_h", "pr_c")
    base_off = N_BASE_DENSE + (N_V2_DENSE if extra_v2 else 0) + (N_V35_DENSE if extra_v35 else 0)
    pop_cols = []
    for pos_i, orig_i in enumerate(raw_idx):
        if view_cols[orig_i].file.startswith(pop_prefixes):
            pop_cols.append(base_off + pos_i)
    r_off = base_off + len(raw_idx)
    for pos_i, orig_i in enumerate(ranked_idx):
        if view_cols[orig_i].file.startswith(pop_prefixes):
            pop_cols.extend([r_off + 2 * pos_i, r_off + 2 * pos_i + 1])

    cfg = ModelV3Config(
        n_dense=n_dense,
        d_model=int(m_tab.get("d_model", 384)),
        n_heads=int(m_tab.get("n_heads", 8)),
        n_history_layers=int(m_tab.get("n_history_layers", 4)),
        n_blocks=int(m_tab.get("n_blocks", 4)),
        ffn_mult=int(m_tab.get("ffn_multiplier", 2)),
        dropout=args.dropout if args.dropout >= 0 else float(m_tab.get("dropout", 0.1)),
        retrieval_slots=int(m_tab.get("retrieval_slots", 16)),
        history_arch=str(m_tab.get("history_arch", "causal_tf")),
        use_plr=bool(m_tab.get("use_plr", True)),
        use_rich_cross_bias=bool(m_tab.get("use_rich_cross_bias", True)),
        use_next_item_head=bool(m_tab.get("use_next_item_head", True)),
        use_v35_pair=bool(m_tab.get("use_v35_pair", extra_v35)),
        dcn_layers=int(m_tab.get("dcn_layers", 2)),
        pop_dropout=args.pop_dropout if args.pop_dropout >= 0 else float(m_tab.get("pop_dropout", 0.20)),
        pop_col_indices=tuple(pop_cols),
    )

    root = Path(args.data_root)
    flat_dir = root / "hv/flat"
    cache_dir = root / "hv/feature_cache"
    raw_dir = root / "avito/competition"
    expl_path = str(root / "hv/exploration/train_prandom.npz")

    say("Loading train, val (fresh & agedM) into host RAM...", t0)
    train_sp = HostSplit("train", flat_dir, cache_dir, raw_dir, view_cols,
                         teacher_path=args.teacher or None, expl_path=expl_path, min_expl_m=args.min_expl_m)
    val_fresh = HostSplit("val", flat_dir, cache_dir, raw_dir, view_cols)
    val_aged = HostSplit("val", flat_dir, Path(args.aged_cache), raw_dir, view_cols) if Path(args.aged_cache).exists() else None

    log_pos_np, _ = estimate_frozen_scroll_curve(train_sp, pr_thr=0.8)
    log_pos_j = jnp.asarray(log_pos_np)
    say(f"Frozen scroll curve ready: pos0={log_pos_np[0]:+.3f} pos10={log_pos_np[10]:+.3f} pos80={log_pos_np[80]:+.3f}", t0)

    all_feeds = np.arange(train_sp.n_feeds)
    holdout_feeds = None
    if args.fold >= 0:
        folds = train_user_fold(train_sp.user_ids, all_feeds, args.n_folds)
        tr_feeds = all_feeds[folds != args.fold]
        oof_feeds = all_feeds[folds == args.fold]
        if args.holdout_feeds > 0:
            elig = oof_feeds[(train_sp.exploration[oof_feeds] > 0.5) & (train_sp.feed_sizes[oof_feeds] >= 50)]
            if len(elig) > 0:
                holdout_feeds = np.sort(np.random.default_rng(12345).choice(elig, min(args.holdout_feeds, len(elig)), replace=False))
        say(f"Fold {args.fold}/{args.n_folds}: train={len(tr_feeds):,}, oof={len(oof_feeds):,}", t0)
    else:
        if args.holdout_feeds > 0:
            elig = all_feeds[(train_sp.exploration > 0.5) & (train_sp.feed_sizes >= 50)]
            holdout_feeds = np.sort(np.random.default_rng(12345).choice(elig, min(args.holdout_feeds, len(elig)), replace=False))
            tr_feeds = np.setdiff1d(all_feeds, holdout_feeds)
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
    d_mean, d_std = compute_dense_stats(train_sp, tr_feeds, raw_idx, ranked_idx, extra_v2, n_batches=36, extra_v35=extra_v35)
    stats = (jnp.asarray(d_mean), jnp.asarray(d_std))
    say(f"Dense stats ready (n_dense={n_dense}, extra_v35={extra_v35}, pop_cols={len(pop_cols)}, expl_pool={len(expl_pool):,})", t0)

    rng_np = np.random.default_rng(args.seed)
    n_ep_ceil = math.ceil(args.epochs)
    ep_plans = [plan_static_batches(train_sp.feed_sizes, train_sp.hist_lengths, tr_feeds, rng_np, n_devices)
                for _ in range(n_ep_ceil)]
    steps_per_ep = len(ep_plans[0])
    total_steps = int(steps_per_ep * args.epochs)
    plan = [b for ep in ep_plans for b in ep][:total_steps]
    cooldown_start = int(round((1.0 - args.cooldown) * total_steps))
    say(f"Plan: {steps_per_ep:,} steps/ep x {args.epochs} = {total_steps:,} steps (cooldown @ {cooldown_start:,})", t0)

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

    key = jax.random.PRNGKey(args.seed)
    params = init_v3_params(key, cfg)
    if args.pretrain_ckpt:
        pt = load_v3_checkpoint(args.pretrain_ckpt)
        params, loaded = load_pretrain_into_v3(params, pt["params"])
        say(f"LOADED 450M PRETRAIN {args.pretrain_ckpt} (zs_ndcg={pt.get('zeroshot_val_ndcg', 0):.5f}): {len(loaded)} modules -> {loaded}", t0)

    n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
    say(f"ModelV3 ready: arch={cfg.history_arch} d={cfg.d_model} L={cfg.n_history_layers}+{cfg.n_blocks} "
        f"plr={cfg.use_plr} rich_ch={cfg.use_rich_cross_bias} ni={cfg.use_next_item_head} params={n_params/1e6:.2f}M", t0)

    pt_lr_m = float(args.pretrain_lr_mult) if args.pretrain_ckpt else 1.0
    tx = build_optimizer(params, total_steps, args.lr, args.wd, args.warmup, args.cooldown, pretrain_lr_mult=pt_lr_m)
    opt_state = tx.init(params)

    has_teacher = bool(args.teacher)
    tw = float(args.teacher_weight) if has_teacher else 0.0
    t_temp = float(args.teacher_temp)
    alpha = float(args.scroll_alpha)
    ndcg_w = float(args.ndcg_w)
    emb_noise = float(args.emb_noise)
    label_smooth = float(args.label_smooth)

    def loss_fn(params, stats, batch, rng, pos_w):
        b = _prep_units(batch)
        if emb_noise > 0.0:
            rn1, rn2, rn3, rng = jax.random.split(rng, 4)
            cu = b["candidate_unit"] + emb_noise * jax.random.normal(rn1, b["candidate_unit"].shape)
            hu = b["history_unit"] + emb_noise * jax.random.normal(rn2, b["history_unit"].shape)
            uu = b["user_unit"] + emb_noise * jax.random.normal(rn3, b["user_unit"].shape)
            b["candidate_unit"] = cu * jax.lax.rsqrt((cu * cu).sum(axis=-1, keepdims=True) + 1e-8)
            b["history_unit"] = hu * jax.lax.rsqrt((hu * hu).sum(axis=-1, keepdims=True) + 1e-8)
            b["user_unit"] = uu * jax.lax.rsqrt((uu * uu).sum(axis=-1, keepdims=True) + 1e-8)
        dense_raw, cos = compute_dense_features(b, raw_idx, ranked_idx, extra_v2, extra_v35)
        scores, pos_scores = forward_v3(params, stats, b, dense_raw, cos, cfg, rng=rng, train=True)
        mask = b["candidate_mask"]
        target = b["target"]
        n_clk = target.sum(axis=1, keepdims=True)
        has_pos_b = (n_clk > 0).astype(jnp.float32)
        y_hard = target / jnp.maximum(n_clk, 1.0)
        if label_smooth > 0.0:
            m_f = mask.astype(jnp.float32)
            unif = m_f / jnp.maximum(m_f.sum(axis=1, keepdims=True), 1.0)
            y_hard = (1.0 - label_smooth) * y_hard + label_smooth * unif * has_pos_b

        # DECOUPLED scroll-bias + KD loss: apply scroll_alpha ONLY to hard clicks, NEVER to debiased teacher!
        if alpha != 0.0:
            pos = jnp.clip(b["position"], 0, MAX_POS).astype(jnp.int32)
            scores_hard = scores + alpha * log_pos_j[pos]
        else:
            scores_hard = scores

        log_p_hard = jax.nn.log_softmax(jnp.where(mask, scores_hard, PADDING_LOGIT), axis=1)
        has_t = (n_clk[:, 0] > 0).astype(jnp.float32)
        pf_hard = -(y_hard * log_p_hard).sum(axis=1)
        hard_loss = (pf_hard * has_t).sum() / (512.0 / n_devices)

        if has_teacher:
            t_logits = jnp.where(mask, b["teacher"] / t_temp, PADDING_LOGIT)
            t_prob = jax.nn.softmax(t_logits, axis=1) * mask
            log_p_clean = jax.nn.log_softmax(jnp.where(mask, scores, PADDING_LOGIT), axis=1)
            pf_kd = -(t_prob * log_p_clean).sum(axis=1)
            kd_loss = (pf_kd * has_t).sum() / (512.0 / n_devices)
            main_loss = (1.0 - tw) * hard_loss + tw * kd_loss
        else:
            main_loss = hard_loss

        if ndcg_w > 0.0:
            nd_l = approx_ndcg_loss(scores_hard, b["target"], mask, temp=0.5)
            main_loss = main_loss + ndcg_w * (nd_l * has_t).sum() / (512.0 / n_devices)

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

    resolved_plan = []
    n_expl_used = 0
    for step_idx in range(total_steps):
        if step_idx >= cooldown_start and expl_rng.random() < args.expl_prob and len(expl_pool) >= 512:
            resolved_plan.append(next_expl())
            n_expl_used += 1
        else:
            resolved_plan.append(plan[step_idx])
    say(f"Resolved plan: {total_steps:,} steps ({n_expl_used} cooldown exploration batches)", t0)

    def build_step_batch(step_idx: int):
        fids, mp, kp = resolved_plan[step_idx]
        return shard_batch(train_sp.gather_batch(fids, mp, kp, with_targets=True), n_devices)

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=12)
    prefetch_q = {s: pool.submit(build_step_batch, s) for s in range(min(16, total_steps))}

    loss_acc, loss_n = 0.0, 0
    last_log_t = time.time()
    last_log_s = 0
    best_hold_nd = -1.0
    best_hold_params = None
    best_hold_step = total_steps
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for step in range(total_steps):
        if step + 16 < total_steps:
            prefetch_q[step + 16] = pool.submit(build_step_batch, step + 16)
        sb = prefetch_q.pop(step).result()

        lr_now = wsd_lr(step, total_steps, args.lr, args.warmup, args.cooldown)
        decay_left = max(0.0, min(1.0, (lr_now / args.lr - 0.03) / 0.97)) if step >= cooldown_start else 1.0
        pos_w = args.pos_w_end + (args.pos_w - args.pos_w_end) * decay_left
        pos_w_rep = jnp.full((n_devices,), pos_w, dtype=jnp.float32)

        step_rngs = jax.random.split(jax.random.fold_in(key, step), n_devices)
        params_rep, opt_rep, loss_val = p_train_step(params_rep, opt_rep, stats_rep, sb, step_rngs, pos_w_rep)
        if step in (0, 9, 49):
            lv0 = float(loss_val[0])
            say(f"SANITY step {step+1} | loss={lv0:.4f} (finite={np.isfinite(lv0)})", t0)

        if step == cooldown_start and args.ema_decay > 0.0:
            ema_rep = jax.tree_util.tree_map(lambda x: x.copy(), params_rep)
        elif step > cooldown_start and ema_rep is not None:
            ema_rep = p_ema_upd(ema_rep, params_rep, args.ema_decay)

        loss_acc += float(loss_val[0]); loss_n += 1

        if (step + 1) % 500 == 0 or (step + 1) == total_steps:
            now = time.time()
            sps = (step + 1 - last_log_s) / max(now - last_log_t, 1e-3)
            last_log_t = now; last_log_s = step + 1
            msg = f"step {step+1:6d}/{total_steps} | loss {loss_acc/max(loss_n,1):.4f} | lr {lr_now:.2e} | {sps:.1f} step/s"
            loss_acc, loss_n = 0.0, 0
            do_eval = (
                ((step + 1) % args.eval_every == 0)
                or (step >= cooldown_start and (step + 1) % args.cooldown_eval_every == 0)
                or ((step + 1) == total_steps)
            )
            if do_eval:
                eval_rep = ema_rep if (ema_rep is not None and step >= cooldown_start + 400) else params_rep
                vf = predict_split_v3(val_fresh, eval_rep, stats_rep, cfg, raw_idx, ranked_idx, extra_v2, n_devices, extra_v35=extra_v35)
                nf = ndcg_np(vf, val_fresh.cand_target, val_fresh.cand_offsets, val_fresh.feed_sizes)
                msg += f" | fresh={nf:.5f}"
                if val_aged is not None:
                    va = predict_split_v3(val_aged, eval_rep, stats_rep, cfg, raw_idx, ranked_idx, extra_v2, n_devices, extra_v35=extra_v35)
                    na = ndcg_np(va, val_aged.cand_target, val_aged.cand_offsets, val_aged.feed_sizes)
                    msg += f" | agedM={na:.5f}"
                if holdout_feeds is not None and step >= cooldown_start:
                    hs = predict_split_v3(train_sp, eval_rep, stats_rep, cfg, raw_idx, ranked_idx, extra_v2, n_devices, feed_ids=holdout_feeds, extra_v35=extra_v35)
                    hnd = ndcg_np(hs[holdout_rows], h_targets, h_local_offs, h_sizes)
                    msg += f" | hold={hnd:.5f}"
                    if hnd > best_hold_nd:
                        best_hold_nd = hnd
                        best_hold_step = step + 1
                        best_hold_params = jax.tree_util.tree_map(lambda x: np.asarray(x[0]), eval_rep)
            say(msg, t0)

    pool.shutdown()

    if best_hold_params is not None:
        say(f"Selected honest holdout-best checkpoint @ step {best_hold_step} (hold={best_hold_nd:.5f})", t0)
        final_rep = jax.device_put_replicated(jax.tree_util.tree_map(jnp.asarray, best_hold_params), jax.local_devices())
    else:
        final_rep = ema_rep if ema_rep is not None else params_rep

    vf = predict_split_v3(val_fresh, final_rep, stats_rep, cfg, raw_idx, ranked_idx, extra_v2, n_devices, extra_v35=extra_v35)
    nf = ndcg_np(vf, val_fresh.cand_target, val_fresh.cand_offsets, val_fresh.feed_sizes)
    na = -1.0
    if val_aged is not None:
        va = predict_split_v3(val_aged, final_rep, stats_rep, cfg, raw_idx, ranked_idx, extra_v2, n_devices, extra_v35=extra_v35)
        na = ndcg_np(va, val_aged.cand_target, val_aged.cand_offsets, val_aged.feed_sizes)
        np.save(out_dir / f"{args.name}_val_agedM.npy", va.astype(np.float32))
    say(f"FINAL {args.name} | fresh={nf:.5f} | agedM={na:.5f}", t0)

    np.save(out_dir / f"{args.name}_val.npy", vf.astype(np.float32))
    host_params = jax.tree_util.tree_map(lambda x: np.asarray(x[0]), final_rep)
    with open(out_dir / f"{args.name}_ckpt.pkl", "wb") as f:
        pickle.dump({"params": host_params, "dense_mean": d_mean, "dense_std": d_std,
                     "cfg": cfg, "val_ndcg": nf, "agedM_ndcg": na}, f)

    test_sp = HostSplit("test", flat_dir, cache_dir, raw_dir, view_cols)
    vt = predict_split_v3(test_sp, final_rep, stats_rep, cfg, raw_idx, ranked_idx, extra_v2, n_devices, extra_v35=extra_v35)
    np.save(out_dir / f"{args.name}_test.npy", vt.astype(np.float32))

    if args.dump_train_oof and oof_feeds is not None:
        tr_oof = predict_split_v3(train_sp, final_rep, stats_rep, cfg, raw_idx, ranked_idx, extra_v2, n_devices, feed_ids=oof_feeds, extra_v35=extra_v35)
        np.save(out_dir / f"{args.name}_train_oof.npy", tr_oof.astype(np.float32))

    if args.gcs_out:
        files = [str(out_dir / f"{args.name}_val.npy"), str(out_dir / f"{args.name}_test.npy"),
                 str(out_dir / f"{args.name}_ckpt.pkl")]
        if val_aged is not None:
            files.append(str(out_dir / f"{args.name}_val_agedM.npy"))
        if args.dump_train_oof and oof_feeds is not None:
            files.append(str(out_dir / f"{args.name}_train_oof.npy"))
        subprocess.run(["gcloud", "storage", "cp", *files, args.gcs_out.rstrip("/") + "/"], check=False)
        say(f"Uploaded all outputs to {args.gcs_out}", t0)


if __name__ == "__main__":
    main()
