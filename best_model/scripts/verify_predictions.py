"""Verify saved predictions, OOF NDCG metrics, and checkpoint integrity for `best_model/`."""
from __future__ import annotations

import argparse
import dataclasses
import pickle
import sys
from pathlib import Path

import numpy as np
import polars as pl


@dataclasses.dataclass(frozen=True)
class _FallbackModelV3Config:
    n_dense: int = 0
    d_model: int = 384
    n_heads: int = 8
    n_history_layers: int = 4
    n_blocks: int = 4
    ffn_mult: int = 2
    dropout: float = 0.1
    retrieval_slots: int = 16
    history_arch: str = "causal_tf"
    use_plr: bool = True
    use_rich_cross_bias: bool = True
    use_next_item_head: bool = True
    use_v35_pair: bool = False
    proj_dim: int = 128
    dcn_layers: int = 2
    pop_dropout: float = 0.15
    pop_col_indices: tuple[int, ...] = ()


class _FallbackUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if name == "ModelV3Config":
            return _FallbackModelV3Config
        return super().find_class(module, name)


def ndcg_feeds(scores: np.ndarray, y: np.ndarray, inv: np.ndarray, nf: int, cnt: np.ndarray) -> np.ndarray:
    npos = np.bincount(inv, y, nf)
    st = np.r_[0, np.cumsum(cnt)[:-1]]
    ideal = np.r_[0, np.cumsum(1.0 / np.log2(np.arange(int(npos.max())) + 2))][npos.astype(int)]
    o = np.lexsort((y, -scores.astype(np.float32), inv))
    return np.bincount(inv[o], y[o] / np.log2(np.arange(len(scores)) - st[inv[o]] + 2), nf) / ideal


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts-dir", type=Path, default=repo / "best_model/artifacts")
    ap.add_argument("--meta-dir", type=Path, default=repo / "blend/artifacts/meta")
    args = ap.parse_args()

    art = args.artifacts_dir
    meta = args.meta_dir

    ref = pl.read_parquet(meta / "team_val.parquet")
    sv_meta = pl.read_parquet(meta / "stack3_val_meta.parquet")
    m_v = np.load(meta / "map_flat_to_sink_val.npy")

    fid_v = ref["feed_id"].to_numpy()
    y = ref["target"].to_numpy().astype(np.float64)
    scored = ref["scored"].to_numpy()
    inv = np.unique(fid_v, return_inverse=True)[1]
    nf = int(inv.max()) + 1
    cnt = np.bincount(inv, None, nf)
    sc = np.zeros(nf, dtype=bool)
    sc[inv] = scored
    ts_feed = np.zeros(nf, dtype=np.int64)
    ts_feed[inv] = sv_meta["timestamp"].to_numpy()
    e30 = sc & (ts_feed <= np.quantile(ts_feed, 0.30))
    l70 = sc & ~e30
    ge50 = sc & (cnt >= 50)

    print("=== Flagship Single Model Verification ===", flush=True)
    checks = [
        ("v3_sota384_pt256_pair_kd_s0_val.npy", "Pre-FT Fresh Val", 0.40160),
        ("v3_sota384_pt256_pair_kd_s0_val_agedM.npy", "Pre-FT AgedM Val", 0.39937),
        ("v3_sota384_pt256_pair_kd_s0_ft_val_agedM.npy", "5-Fold AgedM Val-FT (Production)", 0.40083),
    ]
    for fname, label, exp_all in checks:
        arr = np.load(art / fname)
        assert len(arr) == len(y) and np.isfinite(arr).all(), f"Invalid val array: {fname}"
        n = ndcg_feeds(arr[m_v], y, inv, nf, cnt)
        all_m = float(n[sc].mean())
        e30_m = float(n[e30].mean())
        l70_m = float(n[l70].mean())
        ge50_m = float(n[ge50].mean())
        assert abs(all_m - exp_all) < 2e-5, f"{fname}: got {all_m:.5f}, expected {exp_all:.5f}"
        print(f"  {label:<36} | all={all_m:.5f} | E30={e30_m:.5f} | L70={l70_m:.5f} | M>=50={ge50_m:.5f}")

    for tname in ("v3_sota384_pt256_pair_kd_s0_test.npy", "v3_sota384_pt256_pair_kd_s0_ft_test.npy"):
        tarr = np.load(art / tname)
        assert len(tarr) == 2904806 and np.isfinite(tarr).all(), f"Invalid test array: {tname}"
        print(f"  {tname:<42} | rows={len(tarr):,} | mean={tarr.mean():+.4f} | std={tarr.std():.4f} | finite=True")

    ckpt_path = art / "v3_sota384_pt256_pair_kd_s0_ckpt.pkl"
    try:
        sys.path.insert(0, str(repo / "best_model/src"))
        from jax_hv.ckpt_io import load_v3_checkpoint
        ck = load_v3_checkpoint(ckpt_path)
    except Exception:
        with open(ckpt_path, "rb") as f:
            ck = _FallbackUnpickler(f).load()

    n_params = sum(int(np.asarray(x).size) for x in _iter_leaves(ck["params"]))
    print(f"  Checkpoint {ckpt_path.name}: cfg={ck['cfg']} | params={n_params/1e6:.2f}M")
    assert abs(float(ck["val_ndcg"]) - 0.402059) < 1e-4
    assert abs(float(ck["agedM_ndcg"]) - 0.399683) < 1e-4
    print("ALL BEST_MODEL CHECKS PASSED.")


def _iter_leaves(tree):
    if isinstance(tree, dict):
        for v in tree.values():
            yield from _iter_leaves(v)
    else:
        yield tree


if __name__ == "__main__":
    main()
