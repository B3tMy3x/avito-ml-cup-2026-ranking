"""Standalone inference script for the flagship single model `v3_sota384_pt256_pair_kd_s0`."""
from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jax_hv.ckpt_io import load_v3_checkpoint
from jax_hv.train import HostSplit, load_view_from_toml, ndcg_np
from jax_hv.train_v3 import predict_split_v3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="best_model/artifacts/v3_sota384_pt256_pair_kd_s0_ckpt.pkl")
    ap.add_argument("--model-toml", default="best_model/configs/model_v3_sota384_pt_pair.toml")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--aged-cache", default="./data/hv/feature_cache_M")
    ap.add_argument("--out-dir", default="./outputs/best_model_infer")
    ap.add_argument("--inference-domain", type=int, default=1)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(args.data_root)
    flat_dir = root / "hv/flat"
    cache_dir = root / "hv/feature_cache"
    aged_dir = Path(args.aged_cache)
    raw_dir = root / "avito/competition"

    ck = load_v3_checkpoint(args.ckpt)
    cfg = ck["cfg"]
    m_tab, view_cols = load_view_from_toml(Path(args.model_toml))
    extra_v2 = bool(m_tab.get("extra_dense_v2", True))
    extra_v35 = bool(m_tab.get("extra_dense_v35", False))
    raw_idx = tuple(i for i, c in enumerate(view_cols) if c.keep_raw)
    ranked_idx = tuple(i for i, c in enumerate(view_cols) if c.rank_and_z)

    n_devices = jax.local_device_count()
    devices = jax.local_devices()
    params_rep = jax.device_put_replicated(jax.tree_util.tree_map(jnp.asarray, ck["params"]), devices)
    stats_rep = jax.device_put_replicated((jnp.asarray(ck["dense_mean"]), jnp.asarray(ck["dense_std"])), devices)

    val_fresh = HostSplit("val", flat_dir, cache_dir, raw_dir, view_cols)
    val_aged = HostSplit("val", flat_dir, aged_dir, raw_dir, view_cols)
    test_sp = HostSplit("test", flat_dir, cache_dir, raw_dir, view_cols)

    p_val = predict_split_v3(val_fresh, params_rep, stats_rep, cfg, raw_idx, ranked_idx,
                             extra_v2, n_devices, inference_domain=args.inference_domain, extra_v35=extra_v35)
    p_aged = predict_split_v3(val_aged, params_rep, stats_rep, cfg, raw_idx, ranked_idx,
                              extra_v2, n_devices, inference_domain=args.inference_domain, extra_v35=extra_v35)
    p_test = predict_split_v3(test_sp, params_rep, stats_rep, cfg, raw_idx, ranked_idx,
                              extra_v2, n_devices, inference_domain=args.inference_domain, extra_v35=extra_v35)

    n_f = ndcg_np(p_val, val_fresh.cand_target, val_fresh.cand_offsets, val_fresh.feed_sizes)
    n_a = ndcg_np(p_aged, val_aged.cand_target, val_aged.cand_offsets, val_aged.feed_sizes)
    print(f"Inferred v3_sota384_pt256_pair_kd_s0: fresh_val={n_f:.5f} | agedM_val={n_a:.5f} | test_n={len(p_test):,}")

    np.save(out_dir / "v3_sota384_pt256_pair_kd_s0_val.npy", p_val.astype(np.float32))
    np.save(out_dir / "v3_sota384_pt256_pair_kd_s0_val_agedM.npy", p_aged.astype(np.float32))
    np.save(out_dir / "v3_sota384_pt256_pair_kd_s0_test.npy", p_test.astype(np.float32))


if __name__ == "__main__":
    main()
