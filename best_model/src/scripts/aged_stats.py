"""Measure train-side popularity staleness on val vs test across train cutoff days."""
import numpy as np, polars as pl
from pathlib import Path
F = Path(os.environ.get("AVITO_FLAT_DIR", "./data/hv/flat")); O = Path(os.environ.get("AVITO_TR_DIR", "./data/hv/tr"))
U = np.load(O / "U.npy"); days = np.load(O / "days.npy"); hist = np.load(O / "hist_day.npy", mmap_mode="r")[:, :, 0]; imp = np.load(O / "imp_day.npy")
hist = np.asarray(hist)
def rows(s):
    fe = pl.read_parquet(F / s / "feeds.parquet"); fx = np.load(F / s / "cand_fidx.npy")
    t = (fe["timestamp"].to_numpy().astype(np.int64) + 3 * 3600) / 86400
    return np.searchsorted(U, np.load(F / s / "cand_item_id.npy")), t[fx], fx, len(fe)
R = {s: rows(s) for s in ("val", "test")}
def stat(tab, p, tr, cut):
    k = days <= cut
    pres = tab[:, k] > 0
    last = np.where(pres.any(1), days[k][::-1][np.argmax(pres[:, ::-1], 1)] if False else days[k][len(days[k]) - 1 - np.argmax(pres[:, ::-1], 1)], -1)
    l = last[p]; warm = l >= 0
    age = tr[warm] - (l[warm] + 0.5)
    return 1 - warm.mean(), age.mean(), np.median(age)
for name, tab in (("impressions", imp), ("history", hist)):
    print(f"== {name}: cold share, warm age mean / median (days from feed)")
    for s in ("val", "test"):
        p, tr, fx, nf = R[s]
        cuts = [days[-1]] if s == "test" else [20710 - 3, 20710 - 2, 20710 - 1, 20710, 20713, 20714, days[-1]]
        for c in cuts:
            if s == "test":
                for lab, m in (("all", np.ones(len(fx), bool)), ("pub~30%", fx < 0.3 * nf), ("priv~70%", fx >= 0.3 * nf)):
                    cs, am, md = stat(tab, p[m], tr[m], c)
                    print(f"  test {lab:<9} train<=day{c - 20702 + 6:>3}.09  cold {cs:.3f}  age {am:5.2f} / {md:5.2f}")
            else:
                cs, am, md = stat(tab, p, tr, c)
                print(f"  val  all       train<=day{c - 20702 + 6:>3}.09  cold {cs:.3f}  age {am:5.2f} / {md:5.2f}")
