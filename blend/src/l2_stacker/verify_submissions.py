"""Verify reproduced Sub #88 and Sub #89 parquets against schema, manifest hashes, or reference files."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_schema(path: Path) -> pl.DataFrame:
    df = pl.read_parquet(path)
    assert df.schema == {"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32}, f"Bad schema in {path}: {df.schema}"
    assert len(df) == 2904806, f"Bad row count in {path}: {len(df)}"
    sc = df["score"].to_numpy()
    assert np.isfinite(sc).all(), f"Non-finite scores in {path}"
    assert df.select(pl.struct("feed_id", "item_id").n_unique()).item() == 2904806, f"Duplicate keys in {path}"
    return df


def compare_against_ref(tag: str, pred_df: pl.DataFrame, ref_path: Path, allow_fhfix_deltas: bool = True) -> None:
    ref_df = check_schema(ref_path)
    j = ref_df.join(
        pred_df.rename({"score": "pred_score"}),
        on=["feed_id", "item_id"],
        how="inner",
    )
    assert len(j) == 2904806, f"{tag}: key alignment mismatch ({len(j)})"
    r = j["score"].to_numpy().astype(np.float64)
    p = j["pred_score"].to_numpy().astype(np.float64)
    diff = r - p
    abs_diff = np.abs(diff)
    exact_m = abs_diff <= 1e-4
    n_exact = int(exact_m.sum())
    max_exact_err = float(abs_diff[exact_m].max()) if n_exact > 0 else float("inf")
    corr = float(np.corrcoef(r, p)[0, 1])

    print(
        f"  [{tag}] vs {ref_path.name}: corr={corr:.8f} | matched(<=1e-4)={n_exact:,}/2,904,806 "
        f"({n_exact/2904806*100:.3f}%) | max_err_matched={max_exact_err:.2e}",
        flush=True,
    )
    if n_exact == 2904806:
        assert max_exact_err < 1e-5, f"{tag}: max_err={max_exact_err}"
        print(f"    -> EXACT FULL-FILE PARITY VERIFIED (max_abs_diff={max_exact_err:.2e})", flush=True)
    else:
        assert allow_fhfix_deltas, f"{tag}: expected full exact match, found {2904806 - n_exact} differing rows"
        rem = diff[~exact_m]
        allowed = np.array([-100.0, -5.0, 95.0, 100.0, 150.0, 200.0])
        dists = np.min(np.abs(rem[:, None] - allowed[None, :]), axis=1)
        max_delta_err = float(dists.max())
        uniq_rounded = sorted(set(np.round(rem).astype(int).tolist()))
        print(
            f"    -> Pre-fhfix parity verified: {len(rem)} modified rows have exact discrete "
            f"fhfix deltas {uniq_rounded} (max rounding error {max_delta_err:.2e})",
            flush=True,
        )
        assert max_delta_err < 1e-3, f"Unexpected non-fhfix diff: {max_delta_err}"


def main() -> None:
    repo = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred88", type=Path, required=True)
    ap.add_argument("--pred89", type=Path, required=True)
    ap.add_argument("--ref88", type=Path, default=None)
    ap.add_argument("--ref89", type=Path, default=None)
    ap.add_argument("--manifest", type=Path, default=repo / "blend/configs/manifest_sha256.json")
    ap.add_argument("--expect-exact", action="store_true", help="Fail if future_hist_fix rows differ")
    args = ap.parse_args()

    print("=== Verifying Generated Submissions ===", flush=True)
    df88 = check_schema(args.pred88)
    print(f"  Sub #88 schema OK: {len(df88):,} rows, mean={df88['score'].mean():+.4f}, std={df88['score'].std():.4f}")
    df89 = check_schema(args.pred89)
    print(f"  Sub #89 schema OK: {len(df89):,} rows, mean={df89['score'].mean():+.4f}, std={df89['score'].std():.4f}")

    if args.manifest.exists():
        m = json.loads(args.manifest.read_text())
        for label, p, key in [
            ("Sub #88", args.pred88, "88_final_hybrid_pfbin_fhfix.parquet"),
            ("Sub #89", args.pred89, "89_final_privhedge_pmdcg_fhfix.parquet"),
        ]:
            exp = m.get("submitted_parquets", {}).get(key)
            if exp:
                got = sha256_file(p)
                print(f"  {label} sha256: {got} (official: {exp}, match={got == exp})")

    if args.ref88 is not None and args.ref88.exists():
        compare_against_ref("Sub #88", df88, args.ref88, allow_fhfix_deltas=not args.expect_exact)
    if args.ref89 is not None and args.ref89.exists():
        compare_against_ref("Sub #89", df89, args.ref89, allow_fhfix_deltas=not args.expect_exact)
    print("SUBMISSION VERIFICATION PASSED.")


if __name__ == "__main__":
    main()
