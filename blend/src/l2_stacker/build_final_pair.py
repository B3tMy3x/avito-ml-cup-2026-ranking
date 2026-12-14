"""Standalone Reproducible Final Production Pair Builder: Sub #88 & Sub #89.

Reproduces both final private submissions from precomputed L1 artifacts with exact float64
L-BFGS-B listwise softmax optimization (ftol=1e-13, gtol=1e-9), exact 5-fold user OOF
validation, optional same-user future-history post-processing (`postprocess_fhfix.py`), and
strict Parquet schema verification (2,904,806 rows, Int32/Int32/Float32).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import (
    apply_leak_subtraction,
    blend_rrf_dcg,
    leak_r2_on_mask,
    ndcg_feeds,
    z_feed,
)
from postprocess_fhfix import apply_same_user_history_fix


class BlendContext:
    """Loads precomputed val/test L1 matrices, base design, user folds, and evaluation masks."""

    def __init__(self, artifacts_dir: Path) -> None:
        t0 = time.time()
        self.art = artifacts_dir
        meta = self.art / "meta"
        base = self.art / "base_19_and_raw3"
        x87 = self.art / "x87_205"

        ref = pl.read_parquet(meta / "team_val.parquet")
        self.sv = pl.read_parquet(meta / "stack3_val_meta.parquet")
        self.st_meta = pl.read_parquet(meta / "stack3_test_meta.parquet")
        self.tkeys = pl.read_parquet(meta / "test_keys.parquet")

        fid_v = ref["feed_id"].to_numpy()
        self.Y = ref["target"].to_numpy().astype(np.float64)
        scored = ref["scored"].to_numpy()
        self.INV = np.unique(fid_v, return_inverse=True)[1]
        self.NF = int(self.INV.max()) + 1
        self.CNT = np.bincount(self.INV, None, self.NF)

        self.INVt = np.unique(self.tkeys["feed_id"].to_numpy(), return_inverse=True)[1]
        self.NFt = int(self.INVt.max()) + 1
        self.CNTt = np.bincount(self.INVt, None, self.NFt)

        self.NPOS = np.bincount(self.INV, self.Y, self.NF)
        self.ST = np.r_[0, np.cumsum(self.CNT)[:-1]]
        self.IDEAL = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(int(self.NPOS.max())) + 2.0))][
            self.NPOS.astype(int)
        ]

        users = self.sv["user_id"].to_numpy()
        ufold = (np.unique(users, return_inverse=True)[1] * 2654435761 % 2**32) % 5
        self.feed_fold = np.zeros(self.NF, dtype=int)
        self.feed_fold[self.INV] = ufold
        self.sc = np.zeros(self.NF, dtype=bool)
        self.sc[self.INV] = scored
        self.Bt = np.random.default_rng(1).integers(0, int(self.sc.sum()), (1000, int(self.sc.sum())))

        ts_feed = np.zeros(self.NF, dtype=np.int64)
        ts_feed[self.INV] = self.sv["timestamp"].to_numpy()
        self.e30 = self.sc & (ts_feed <= np.quantile(ts_feed, 0.30))
        self.l70 = self.sc & ~self.e30
        self.m_ge50 = self.sc & (self.CNT >= 50)
        self.m_lt50 = self.sc & (self.CNT < 50)
        self.l70_ge50 = self.l70 & (self.CNT >= 50)
        self.l70_lt50 = self.l70 & (self.CNT < 50)

        self.XF0 = np.load(base / "XF0_val.npy").astype(np.float32)
        self.XFt = np.load(base / "XF0_test.npy").astype(np.float32)
        self.XF0_names = json.loads((base / "XF0_names.json").read_text())
        self.OFF0 = np.load(base / "OFF0_val.npy").astype(np.float64)
        self.OFFt = np.load(base / "OFF0_test.npy").astype(np.float64)
        self.A0 = np.array(
            [1.0 / 3.0 if k in ("our", "f12", "h4s12") else 0.0 for k in self.XF0_names],
            dtype=np.float64,
        )
        self.NB = self.XF0.shape[1]

        rc_v = np.load(base / "RC_val.npz")
        rc_t = np.load(base / "RC_test.npz")
        self.lk4_raw = (rc_v["lk4"], rc_t["lk4"])
        self.wit_raw = (rc_v["wit"], rc_t["wit"])

        self.XC_x87_v = np.load(x87 / "XC_x87_val.npy").astype(np.float32)
        self.XC_x87_t = np.load(x87 / "XC_x87_test.npy").astype(np.float32)
        self.m_v = np.load(meta / "map_flat_to_sink_val.npy")
        self.m_t = np.load(meta / "map_flat_to_sink_test.npy")
        self._row_cache: dict[bytes, tuple[np.ndarray, np.ndarray, int, np.ndarray]] = {}
        print(
            f"[BlendContext] Loaded base ({self.NB} + {self.XC_x87_v.shape[1]} x87 cols) in {time.time() - t0:.1f}s",
            flush=True,
        )

    def _rows_of(self, feed_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
        key = feed_mask.tobytes()
        if key not in self._row_cache:
            m = feed_mask[self.INV]
            r = np.flatnonzero(m)
            inv = np.unique(self.INV[r], return_inverse=True)[1]
            nf = int(inv.max()) + 1
            npos = np.bincount(inv, self.Y[r], nf)
            self._row_cache[key] = (r, inv, nf, npos)
        return self._row_cache[key]

    def ci(self, a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
        d = (a - b)[self.sc]
        bs = d[self.Bt].mean(1)
        return float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))

    def eval_report(self, tag: str, o: np.ndarray, ref_n: np.ndarray | None = None) -> np.ndarray:
        n = ndcg_feeds(o, self.Y, self.INV, self.NF, self.ST, self.IDEAL)
        all_m = float(n[self.sc].mean())
        e30_m = float(n[self.e30].mean())
        l70_m = float(n[self.l70].mean())
        ge50_m = float(n[self.m_ge50].mean())
        lt50_m = float(n[self.m_lt50].mean())
        l70_ge = float(n[self.l70_ge50].mean())
        l70_lt = float(n[self.l70_lt50].mean())
        msg = (
            f"{tag:<38} | all={all_m:.5f} | E30={e30_m:.5f} | L70={l70_m:.5f} "
            f"| M>=50={ge50_m:.5f} | M<50={lt50_m:.5f} | L70(>=50:{l70_ge:.5f},<50:{l70_lt:.5f})"
        )
        if ref_n is not None:
            d, lo, hi = self.ci(n, ref_n)
            d_l70 = float((n - ref_n)[self.l70].mean())
            wf = sum(1 for k in range(5) if (n - ref_n)[self.sc & (self.feed_fold == k)].mean() > 0)
            msg += f" | d={d:+.5f} [{lo:+.5f},{hi:+.5f}] dL70={d_l70:+.5f} {wf}/5"
        print(msg, flush=True)
        return n


def fit_weighted_f64(
    ctx: BlendContext, X: np.ndarray, feed_mask: np.ndarray, lam_vec: np.ndarray,
    a0: np.ndarray, feed_w: np.ndarray | None = None, use_off0: bool = True,
) -> tuple[np.ndarray, bool]:
    r, inv, nf, npos = ctx._rows_of(feed_mask)
    Xr = np.ascontiguousarray(X[r], dtype=np.float64)
    off = ctx.OFF0[r] if use_off0 else np.zeros(len(r), dtype=np.float64)
    y = ctx.Y[r]
    yn = y / npos[inv]
    fw = np.ones(nf, dtype=np.float64) if feed_w is None else feed_w[feed_mask].astype(np.float64)
    fw = fw / fw.mean()
    fw_r = fw[inv]
    lam = np.broadcast_to(np.asarray(lam_vec, dtype=np.float64), (Xr.shape[1],))
    a0 = np.asarray(a0, dtype=np.float64)

    def f(a: np.ndarray) -> tuple[float, np.ndarray]:
        s = Xr @ a + off
        mx = np.full(nf, -1e30, dtype=np.float64)
        np.maximum.at(mx, inv, s)
        e = np.exp(s - mx[inv])
        den = np.bincount(inv, e, nf)
        p = e / den[inv]
        pf = -(np.bincount(inv, y * s, nf) / npos - np.log(den) - mx)
        loss = float((pf * fw).sum() / nf)
        gr = (Xr.T @ ((p - yn) * fw_r)) / nf
        d = a - a0
        return float(loss + (lam * d) @ d), gr + 2.0 * lam * d

    res = minimize(
        f, a0.copy(), jac=True, method="L-BFGS-B",
        options={"maxiter": 1000, "ftol": 1e-13, "gtol": 1e-9},
    )
    return res.x, bool(res.success)


def oof_weighted_f64(
    ctx: BlendContext, X: np.ndarray, lam_vec: np.ndarray, a0: np.ndarray,
    feed_w: np.ndarray | None = None, use_off0: bool = True,
) -> tuple[np.ndarray, dict[int, np.ndarray], bool]:
    o = np.full(len(ctx.Y), np.nan, dtype=np.float64)
    ws: dict[int, np.ndarray] = {}
    oks: list[bool] = []
    for k in range(5):
        w, ok = fit_weighted_f64(ctx, X, ctx.feed_fold != k, lam_vec, a0, feed_w=feed_w, use_off0=use_off0)
        ws[k] = w
        oks.append(ok)
        m = (ctx.feed_fold == k)[ctx.INV]
        off_m = ctx.OFF0[m] if use_off0 else 0.0
        o[m] = X[m].astype(np.float64) @ w + off_m
    return o, ws, all(oks)


def load_parq_aligned(keys_df: pl.DataFrame, path: Path) -> np.ndarray:
    df = pl.read_parquet(path)
    col = [c for c in df.columns if c not in ("feed_id", "item_id", "row_id")][0]
    j = keys_df.select("feed_id", "item_id").with_row_index("_row").join(
        df.select([
            pl.col("feed_id").cast(keys_df.schema["feed_id"]),
            pl.col("item_id").cast(keys_df.schema["item_id"]),
            pl.col(col).cast(pl.Float64).alias("s"),
        ]),
        on=["feed_id", "item_id"],
        how="left",
    ).sort("_row")
    arr = j["s"].to_numpy()
    assert len(arr) == len(keys_df) and np.isfinite(arr).all(), f"Bad parquet alignment: {path}"
    return arr


def save_verified_parquet(tkeys: pl.DataFrame, scores_f32: np.ndarray, path: Path) -> None:
    out = pl.DataFrame({
        "feed_id": tkeys["feed_id"].cast(pl.Int32),
        "item_id": tkeys["item_id"].cast(pl.Int32),
        "score": scores_f32.astype(np.float32),
    })
    assert out.schema == {"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32}
    assert np.isfinite(scores_f32).all() and len(out) == 2904806
    assert out.select(pl.struct("feed_id", "item_id").n_unique()).item() == 2904806
    path.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(path)
    print(f"  SAVED VERIFIED PARQUET: {path} ({len(out):,} rows)", flush=True)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    blend_root = repo_root / "blend"
    ap = argparse.ArgumentParser(description="Reproduce final Avito ML Cup 2026 submissions #88 and #89")
    ap.add_argument("--artifacts-dir", type=Path, default=blend_root / "artifacts")
    ap.add_argument("--config", type=Path, default=blend_root / "configs/final_pair_config.json")
    ap.add_argument("--sink-set", type=Path, default=blend_root / "configs/sink_set_x87.json")
    ap.add_argument("--out-dir", type=Path, default=repo_root / "outputs/final")
    ap.add_argument("--flat-dir", type=Path, default=None, help="Pre-flattened data dir for future_hist_fix")
    ap.add_argument("--competition-dir", type=Path, default=None, help="Raw competition dir for future_hist_fix")
    ap.add_argument("--skip-future-hist-fix", action="store_true", help="Skip same-user future_hist_fix post-processing")
    ap.add_argument("--dry-run", action="store_true", help="Run 5-fold OOF evaluation only without writing parquets")
    args = ap.parse_args()

    t0 = time.time()
    cfg = json.loads(args.config.read_text())
    sel_x87 = json.loads(args.sink_set.read_text())
    ctx = BlendContext(args.artifacts_dir)
    assert len(sel_x87) == ctx.XC_x87_v.shape[1]

    sv = ctx.sv
    llr_v, d80_v = sv["llr"].to_numpy(), sv["d80"].to_numpy()
    lk4_v, wit_v = ctx.lk4_raw[0], ctx.wit_raw[0]
    sv_keys = sv.select(["feed_id", "item_id"])

    def flat_val_path(subdir: str, stem: str, aged: bool) -> Path:
        suf = "_val_agedM.npy" if aged else "_val.npy"
        return args.artifacts_dir / subdir / f"{stem}{suf}"

    def flat_test_path(subdir: str, stem: str) -> Path:
        return args.artifacts_dir / subdir / f"{stem}_test.npy"

    def load_flat_val(p: Path) -> np.ndarray:
        arr = np.load(p)
        assert len(arr) == len(ctx.Y) and np.isfinite(arr).all(), f"Bad val array: {p}"
        return z_feed(arr[ctx.m_v], ctx.INV, ctx.NF, ctx.CNT)

    def load_flat_test(p: Path) -> np.ndarray:
        arr = np.load(p)
        assert len(arr) == len(ctx.INVt) and np.isfinite(arr).all(), f"Bad test array: {p}"
        return z_feed(arr[ctx.m_t], ctx.INVt, ctx.NFt, ctx.CNTt)

    models_88 = cfg["models_88"]
    print(f"\nSub #88 Model Roster ({len(models_88)} flat + ods16 + {ctx.NB + len(sel_x87)} base/x87):", flush=True)
    for subdir, stem, aged in models_88:
        print(f"  [{'agedM' if aged else 'val  '}] {stem}", flush=True)

    ods16_v = load_parq_aligned(sv_keys, args.artifacts_dir / "teammate/ods16_val.parquet")
    ods16_vz = z_feed(ods16_v, ctx.INV, ctx.NF, ctx.CNT)
    tm_v = load_parq_aligned(sv_keys, args.artifacts_dir / "teammate/teammate_val.parquet")

    X_new_v = np.column_stack([load_flat_val(flat_val_path(sd, st, ag)) for sd, st, ag in models_88]).astype(np.float32)
    X_88_v = np.column_stack([ctx.XF0, ctx.XC_x87_v, X_new_v, ods16_vz]).astype(np.float32)
    names_88 = ctx.XF0_names + sel_x87 + [m[1] for m in models_88] + ["ods16"]

    top_modern = set(cfg["top_modern"])
    a0_hyb = np.zeros(len(names_88), dtype=np.float64)
    a0_hyb[:ctx.NB] = ctx.A0 * 0.50
    for i, nm in enumerate(names_88):
        if nm in top_modern:
            a0_hyb[i] = 0.50 / len(top_modern)
    lam_88 = np.full(len(names_88), float(cfg["lam_88"]), dtype=np.float64)

    lk4v3_v = np.load(args.artifacts_dir / "jax_v3_v35/lk4_v3_kd2_val.npy")[ctx.m_v].astype(np.float64)
    lk4v3_c_v = (
        (np.maximum(lk4v3_v - 0.70, 0.0) if cfg["clamp_deb"] else (lk4v3_v - 0.70))
        * (np.abs(lk4v3_v) > 1e-6)
    )

    # --- SUB #88 OOF ---
    o88_raw, _, ok88 = oof_weighted_f64(ctx, X_88_v, lam_88, a0_hyb, feed_w=None, use_off0=True)
    assert ok88, "Sub #88 L-BFGS did not converge!"
    o88_fin = o88_raw + float(cfg["deb88"]) * lk4v3_c_v
    n88_raw = ctx.eval_report("Sub88 HybridAnchor RAW", o88_raw)
    n88_fin = ctx.eval_report(f"Sub88 FINAL (deb={cfg['deb88']:+.2f})", o88_fin, n88_raw)
    r2_88 = leak_r2_on_mask(ctx.INV, o88_fin, llr_v, d80_v, lk4_v, wit_v, ctx.l70)
    print(f"  Sub88 L70 leak_R2 = {r2_88:.4f} | TopModern anchor = {sorted(top_modern)}", flush=True)

    # --- SUB #89 (PRIVATE-BIASED HEDGE) OOF ---
    fw_89 = None if cfg["uniform_89"] else np.where(ctx.CNT >= 50, 1.50, 1.00)
    if cfg["uniform_89"]:
        o89_base_raw = o88_raw
    else:
        o89_base_raw, _, ok89a = oof_weighted_f64(ctx, X_88_v, lam_88, a0_hyb, feed_w=fw_89, use_off0=True)
        assert ok89a, "Sub #89 base L-BFGS did not converge!"
    o89_base = o89_base_raw + float(cfg["deb89"]) * lk4v3_c_v

    upf_stems = cfg["upf_stems"]
    lk4v4_v = np.load(args.artifacts_dir / "jax_v3_v35/lk4_v4_v35_val.npy")[ctx.m_v].astype(np.float64)
    X_upf_v = np.column_stack(
        [load_flat_val(flat_val_path("jax_v3_v35", s, True)) for s in upf_stems]
        + [ods16_vz, z_feed(tm_v, ctx.INV, ctx.NF, ctx.CNT), z_feed(lk4v4_v, ctx.INV, ctx.NF, ctx.CNT)]
    ).astype(np.float32)
    lam_upf = np.full(X_upf_v.shape[1], float(cfg["ultrapf_lam"]), dtype=np.float64)
    o_upf, _, ok_upf = oof_weighted_f64(
        ctx, X_upf_v, lam_upf, np.zeros(X_upf_v.shape[1], dtype=np.float64), feed_w=fw_89, use_off0=False
    )
    assert ok_upf, "UltraPF L-BFGS did not converge!"
    ctx.eval_report(f"UltraPF solo ({X_upf_v.shape[1]} cols, 0% x87)", o_upf)

    o89_pm = blend_rrf_dcg(
        o89_base, o_upf, ctx.INV, ctx.NF, ctx.CNT,
        w2=float(cfg["ultrapf_w"]), mode=cfg["blend89_mode"], temp=float(cfg["blend89_temp"]),
    )
    lks89 = float(cfg["lks89"])
    o89_fin = (
        apply_leak_subtraction(o89_pm, llr_v, d80_v, lk4_v, wit_v, ctx.INV, ctx.NF, ctx.CNT, lks=lks89)
        if lks89 > 0 else o89_pm
    )
    ctx.eval_report(f"Sub89 PRIVATE-HEDGE (PM{int(cfg['ultrapf_w']*100)}+LKS{int(lks89*100):02d})", o89_fin, n88_fin)
    r2_89 = leak_r2_on_mask(ctx.INV, o89_fin, llr_v, d80_v, lk4_v, wit_v, ctx.l70)
    fc = lambda a_, b_, inv, nf, cnt: float(
        (np.bincount(inv, z_feed(a_, inv, nf, cnt) * z_feed(b_, inv, nf, cnt), nf) / cnt).mean()
    )
    print(
        f"  Sub89 L70 leak_R2 = {r2_89:.4f} (vs Sub88 {r2_88:.4f}) | val corr(Sub88, Sub89) = {fc(o88_fin, o89_fin, ctx.INV, ctx.NF, ctx.CNT):.5f}",
        flush=True,
    )

    if args.dry_run:
        return

    print("\n=== FITTING 100% VAL & BUILDING VERIFIED FINAL PARQUETS ===", flush=True)
    w88_all, ok = fit_weighted_f64(ctx, X_88_v, np.ones(ctx.NF, bool), lam_88, a0_hyb, feed_w=None, use_off0=True)
    assert ok
    if cfg["uniform_89"]:
        w89a_all = w88_all
    else:
        w89a_all, ok = fit_weighted_f64(ctx, X_88_v, np.ones(ctx.NF, bool), lam_88, a0_hyb, feed_w=fw_89, use_off0=True)
        assert ok
    w_upf_all, ok = fit_weighted_f64(
        ctx, X_upf_v, np.ones(ctx.NF, bool), lam_upf, np.zeros(X_upf_v.shape[1], dtype=np.float64),
        feed_w=fw_89, use_off0=False,
    )
    assert ok

    ods16_t = load_parq_aligned(ctx.tkeys, args.artifacts_dir / "teammate/ods16_test.parquet")
    ods16_tz = z_feed(ods16_t, ctx.INVt, ctx.NFt, ctx.CNTt)
    tm_t = load_parq_aligned(ctx.tkeys, args.artifacts_dir / "teammate/teammate_test.parquet")

    X_new_t = np.column_stack([load_flat_test(flat_test_path(sd, st)) for sd, st, _ in models_88]).astype(np.float32)
    X_88_t = np.column_stack([ctx.XFt, ctx.XC_x87_t, X_new_t, ods16_tz]).astype(np.float32)

    lk4v3_t = np.load(args.artifacts_dir / "jax_v3_v35/lk4_v3_kd2_test.npy")[ctx.m_t].astype(np.float64)
    lk4v3_c_t = (
        (np.maximum(lk4v3_t - 0.70, 0.0) if cfg["clamp_deb"] else (lk4v3_t - 0.70))
        * (np.abs(lk4v3_t) > 1e-6)
    )
    lk4v4_t = np.load(args.artifacts_dir / "jax_v3_v35/lk4_v4_v35_test.npy")[ctx.m_t].astype(np.float64)

    # Sub #88 test
    t88_raw = X_88_t.astype(np.float64) @ w88_all + ctx.OFFt
    t88_fin = (t88_raw + float(cfg["deb88"]) * lk4v3_c_t).astype(np.float32)

    # Sub #89 test
    t89_base = X_88_t.astype(np.float64) @ w89a_all + ctx.OFFt + float(cfg["deb89"]) * lk4v3_c_t
    X_upf_t = np.column_stack(
        [load_flat_test(flat_test_path("jax_v3_v35", s)) for s in upf_stems]
        + [ods16_tz, z_feed(tm_t, ctx.INVt, ctx.NFt, ctx.CNTt), z_feed(lk4v4_t, ctx.INVt, ctx.NFt, ctx.CNTt)]
    ).astype(np.float32)
    t_upf = X_upf_t.astype(np.float64) @ w_upf_all
    t89_pm = blend_rrf_dcg(
        t89_base, t_upf, ctx.INVt, ctx.NFt, ctx.CNTt,
        w2=float(cfg["ultrapf_w"]), mode=cfg["blend89_mode"], temp=float(cfg["blend89_temp"]),
    )
    t89_fin = (
        apply_leak_subtraction(
            t89_pm,
            ctx.st_meta["llr"].to_numpy(),
            ctx.st_meta["d80"].to_numpy(),
            ctx.lk4_raw[1],
            ctx.wit_raw[1],
            ctx.INVt,
            ctx.NFt,
            ctx.CNTt,
            lks=lks89,
        )
        if lks89 > 0 else t89_pm
    ).astype(np.float32)

    fh_applied = False
    if not args.skip_future_hist_fix:
        if args.flat_dir is None and args.competition_dir is None:
            raise ValueError(
                "future_hist_fix requires --flat-dir or --competition-dir (or pass --skip-future-hist-fix)."
            )
        t88_fin, st88 = apply_same_user_history_fix(
            t88_fin, ctx.tkeys, flat_root=args.flat_dir, competition_dir=args.competition_dir, verbose=True
        )
        t89_fin, st89 = apply_same_user_history_fix(
            t89_fin, ctx.tkeys, flat_root=args.flat_dir, competition_dir=args.competition_dir, verbose=True
        )
        fh_applied = True
        print(f"  Applied future_hist_fix to Sub88 & Sub89: {st88}", flush=True)
    else:
        print("  Skipped future_hist_fix (--skip-future-hist-fix); writing pre-fhfix L2+blend outputs.", flush=True)

    print(
        f"  Symmetry corr(88_raw, TM): val={fc(o88_raw, tm_v, ctx.INV, ctx.NF, ctx.CNT):.5f} "
        f"| test={fc(t88_raw, tm_t, ctx.INVt, ctx.NFt, ctx.CNTt):.5f}",
        flush=True,
    )
    print(f"  Test corr(Sub88, Sub89) = {fc(t88_fin, t89_fin, ctx.INVt, ctx.NFt, ctx.CNTt):.5f}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_verified_parquet(ctx.tkeys, t88_fin, args.out_dir / f"{cfg['tag88']}.parquet")
    save_verified_parquet(ctx.tkeys, t89_fin, args.out_dir / f"{cfg['tag89']}.parquet")

    manifest = {
        "tag88": cfg["tag88"],
        "tag89": cfg["tag89"],
        "future_hist_fix_applied": fh_applied,
        "sub88": {
            "all": float(n88_fin[ctx.sc].mean()),
            "e30": float(n88_fin[ctx.e30].mean()),
            "l70": float(n88_fin[ctx.l70].mean()),
            "mge50": float(n88_fin[ctx.m_ge50].mean()),
            "l70_ge50": float(n88_fin[ctx.l70_ge50].mean()),
            "leak_r2": r2_88,
        },
        "sub89": {
            "all": float(ndcg_feeds(o89_fin, ctx.Y, ctx.INV, ctx.NF, ctx.ST, ctx.IDEAL)[ctx.sc].mean()),
            "e30": float(ndcg_feeds(o89_fin, ctx.Y, ctx.INV, ctx.NF, ctx.ST, ctx.IDEAL)[ctx.e30].mean()),
            "l70": float(ndcg_feeds(o89_fin, ctx.Y, ctx.INV, ctx.NF, ctx.ST, ctx.IDEAL)[ctx.l70].mean()),
            "mge50": float(ndcg_feeds(o89_fin, ctx.Y, ctx.INV, ctx.NF, ctx.ST, ctx.IDEAL)[ctx.m_ge50].mean()),
            "l70_ge50": float(ndcg_feeds(o89_fin, ctx.Y, ctx.INV, ctx.NF, ctx.ST, ctx.IDEAL)[ctx.l70_ge50].mean()),
            "leak_r2": r2_89,
        },
    }
    (args.out_dir / f"{cfg['tag88']}_pair_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[build_final_pair] Done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
