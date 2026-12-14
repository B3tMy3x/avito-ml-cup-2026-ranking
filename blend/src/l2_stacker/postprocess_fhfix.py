"""Same-User & Shifted-History Future-Hit / Duplicate-Candidate Post-Processing Fix.

Supports reading either:
  1. Pre-flattened arrays (`--flat-dir /path/to/hv/flat`)
  2. Official competition parquet files directly (`--competition-dir /path/to/avito/competition`)

Signals:
  - Tier 1 (+200.0): `same_uid` (or `uid==0` >=5 shared 3-gram shifted-history pair) candidate
    appearing in a later feed's NEW history with `event_source == 1`.
  - Tier 2 (+150.0): same pair, `event_source != 1` and NOT `(event_type == 1, event_source == 2)`-only.
  - Duplicate-candidate demotion (-100.0): same `uid > 0` (or matched `uid==0` pair) seeing the same
    `item_id` in >=2 candidate feeds (applied BEFORE Tier 1/2 boosts).
  - Cross-split `val(y=0) -> test` re-shown skipped candidate demotion (-5.0), applied only if not boosted.
"""
from __future__ import annotations

import collections
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl


def _find_uid0_shifted_pairs(
    uid: np.ndarray,
    ts: np.ndarray,
    hi: np.ndarray,
    hf: np.ndarray,
    min_3grams: int = 5,
    max_group: int = 20,
) -> list[tuple[int, int, int]]:
    u0_mask = uid == 0
    if not u0_mask.any() or len(hi) < 3:
        return []
    ev_u0 = u0_mask[hf]
    valid = (
        ev_u0[:-2]
        & (hf[:-2] == hf[2:])
        & ~((hi[:-2] == hi[1:-1]) & (hi[1:-1] == hi[2:]))
    )
    idx = np.nonzero(valid)[0]
    if len(idx) == 0:
        return []
    a = hi[idx].astype(np.uint64)
    b = hi[idx + 1].astype(np.uint64)
    c = hi[idx + 2].astype(np.uint64)
    h = (a * np.uint64(1000003) + b) * np.uint64(1000003) + c
    f = hf[idx].astype(np.int32)
    order = np.argsort(h, kind="mergesort")
    h, f = h[order], f[order]
    diff = np.nonzero(h[1:] != h[:-1])[0] + 1
    starts = np.concatenate(([0], diff))
    ends = np.concatenate((diff, [len(h)]))
    sizes = ends - starts
    pair_cnt: collections.Counter[tuple[int, int]] = collections.Counter()
    for s, e in zip(starts[(sizes >= 2) & (sizes <= max_group)], ends[(sizes >= 2) & (sizes <= max_group)]):
        fs = np.unique(f[s:e])
        if len(fs) < 2:
            continue
        for i in range(len(fs)):
            fi = int(fs[i])
            for j in range(i + 1, len(fs)):
                pair_cnt[(fi, int(fs[j]))] += 1
    out: list[tuple[int, int, int]] = []
    for (fa, fb), cnt in pair_cnt.items():
        if cnt < min_3grams:
            continue
        if ts[fa] > ts[fb]:
            fa, fb = fb, fa
        if ts[fb] > ts[fa]:
            out.append((fa, fb, cnt))
    return out


def _load_split_arrays_from_flat(flat_root: str | Path, split: str) -> dict[str, np.ndarray]:
    sp_dir = Path(flat_root) / split
    feeds = pl.read_parquet(sp_dir / "feeds.parquet")
    out = {
        "M": feeds["M"].to_numpy(),
        "H": feeds["H"].to_numpy(),
        "coff": feeds["cand_off"].to_numpy(),
        "hoff": feeds["hist_off"].to_numpy(),
        "ts": feeds["timestamp"].to_numpy(),
        "uid": feeds["user_id"].to_numpy(),
        "fid": feeds["feed_id"].to_numpy(),
        "cid": np.load(sp_dir / "cand_item_id.npy"),
        "hi": np.load(sp_dir / "hist_item_id.npy"),
        "hf": np.load(sp_dir / "hist_fidx.npy"),
        "ht": np.load(sp_dir / "hist_event_type.npy"),
        "hs": np.load(sp_dir / "hist_event_source.npy"),
    }
    y_path = sp_dir / "cand_target.npy"
    if y_path.exists():
        out["y"] = np.load(y_path)
    return out


def _load_split_arrays_from_competition(competition_dir: str | Path, split: str) -> dict[str, np.ndarray]:
    src = Path(competition_dir) / split / "impressions"
    cols = [
        "feed_id", "timestamp", "user_id", "item_id",
        "history__item_id", "history__event_type", "history__event_source",
    ]
    if split == "val":
        cols.append("target")
    df = pl.read_parquet(sorted(src.glob("*.parquet")), columns=cols).sort(["timestamp", "feed_id"])
    m = df["item_id"].list.len().to_numpy().astype(np.int32)
    h = df["history__item_id"].list.len().to_numpy().astype(np.int32)
    coff = np.r_[0, np.cumsum(m.astype(np.int64))[:-1]]
    hoff = np.r_[0, np.cumsum(h.astype(np.int64))[:-1]]
    cid = df["item_id"].explode().drop_nulls().to_numpy().astype(np.int32)
    hi = df["history__item_id"].explode().drop_nulls().to_numpy().astype(np.int32)
    ht = df["history__event_type"].explode().drop_nulls().to_numpy().astype(np.int8)
    hs = df["history__event_source"].explode().drop_nulls().to_numpy().astype(np.int8)
    hf = np.repeat(np.arange(len(df), dtype=np.int32), h)
    out = {
        "M": m,
        "H": h,
        "coff": coff,
        "hoff": hoff,
        "ts": df["timestamp"].to_numpy(),
        "uid": df["user_id"].to_numpy(),
        "fid": df["feed_id"].to_numpy(),
        "cid": cid,
        "hi": hi,
        "hf": hf,
        "ht": ht,
        "hs": hs,
    }
    if split == "val":
        out["y"] = df["target"].explode().drop_nulls().to_numpy().astype(np.int8)
    return out


def compute_same_user_deltas(
    flat_root: str | Path | None = None,
    competition_dir: str | Path | None = None,
    *,
    split: str = "test",
    include_val_reshown: bool = True,
    include_uid0_3gram: bool = True,
    min_uid0_3grams: int = 5,
    boost_tier1: float = 200.0,
    boost_tier2: float = 150.0,
    penalty_dup_cand: float = -100.0,
    penalty_val_reshown: float = -5.0,
) -> tuple[dict[tuple[int, int], float], dict[str, Any]]:
    """Compute sparse `(feed_id, item_id) -> score_delta` map from flat arrays or competition parquets."""
    if flat_root is not None:
        sp = _load_split_arrays_from_flat(flat_root, split)
    elif competition_dir is not None:
        sp = _load_split_arrays_from_competition(competition_dir, split)
    else:
        raise ValueError("Provide either flat_root or competition_dir")

    m, H, coff, hoff = sp["M"], sp["H"], sp["coff"], sp["hoff"]
    ts, uid, fid = sp["ts"], sp["uid"], sp["fid"]
    cid, hi, hf, ht, hs = sp["cid"], sp["hi"], sp["hf"], sp["ht"], sp["hs"]

    by_uid: dict[int, list[int]] = collections.defaultdict(list)
    for i, u in enumerate(uid):
        if u != 0:
            by_uid[int(u)].append(i)

    deltas: dict[tuple[int, int], float] = {}
    boosted_keys: set[tuple[int, int]] = set()
    stats: dict[str, Any] = {
        "split": split,
        "same_uid_multi_users": 0,
        "uid0_shifted_pairs": 0,
        "hit_es1": 0,
        "hit_es_oth": 0,
        "hit_skipped_et1_es2": 0,
        "hit_feeds": 0,
        "uid0_hits": 0,
        "uid0_hit_feeds": 0,
        "dup_cand_rows": 0,
        "dup_cand_feeds": 0,
        "val_reshown_rows": 0,
        "val_reshown_feeds": 0,
    }
    hit_fset: set[int] = set()
    uid0_hit_fset: set[int] = set()
    dup_fset: set[int] = set()
    val_reshown_fset: set[int] = set()

    def _add_delta(key: tuple[int, int], val: float) -> None:
        deltas[key] = deltas.get(key, 0.0) + val

    # 1. Duplicate candidate demotion (-100.0) across same_uid multi-feed users
    for u, idxs in by_uid.items():
        if len(idxs) < 2:
            continue
        stats["same_uid_multi_users"] += 1
        ic: collections.Counter[int] = collections.Counter()
        for fidx in idxs:
            s, e = int(coff[fidx]), int(coff[fidx] + m[fidx])
            for it in set(cid[s:e].tolist()):
                ic[it] += 1
        dups = {it for it, c in ic.items() if c >= 2}
        if dups:
            for fidx in idxs:
                f_id = int(fid[fidx])
                s, e = int(coff[fidx]), int(coff[fidx] + m[fidx])
                for it in cid[s:e].tolist():
                    if it in dups:
                        _add_delta((f_id, int(it)), penalty_dup_cand)
                        stats["dup_cand_rows"] += 1
                        dup_fset.add(f_id)

    # 2. Same-user future-history hits (Tier 1: es==1 -> +200.0; Tier 2: es!=1 & non-(1,2) -> +150.0)
    def _process_future_hits(earlier_fidx: int, later_fidxs: list[int], is_uid0: bool) -> None:
        f_id = int(fid[earlier_fidx])
        sa = set(hi[int(hoff[earlier_fidx]) : int(hoff[earlier_fidx] + H[earlier_fidx])].tolist())
        ev_map: dict[int, set[tuple[int, int]]] = collections.defaultdict(set)
        for b in later_fidxs:
            if ts[b] <= ts[earlier_fidx]:
                continue
            sb_s, sb_e = int(hoff[b]), int(hoff[b] + H[b])
            for it, et, es in zip(hi[sb_s:sb_e].tolist(), ht[sb_s:sb_e].tolist(), hs[sb_s:sb_e].tolist()):
                if it not in sa:
                    ev_map[it].add((et, es))
        if not ev_map:
            return
        s, e = int(coff[earlier_fidx]), int(coff[earlier_fidx] + m[earlier_fidx])
        for it in cid[s:e].tolist():
            evs = ev_map.get(it)
            if not evs:
                continue
            key = (f_id, int(it))
            if key in boosted_keys:
                continue
            if any(es == 1 for _, es in evs):
                _add_delta(key, boost_tier1)
                boosted_keys.add(key)
                stats["hit_es1"] += 1
                hit_fset.add(f_id)
                if is_uid0:
                    stats["uid0_hits"] += 1
                    uid0_hit_fset.add(f_id)
            elif any(not (et == 1 and es == 2) for et, es in evs):
                _add_delta(key, boost_tier2)
                boosted_keys.add(key)
                stats["hit_es_oth"] += 1
                hit_fset.add(f_id)
                if is_uid0:
                    stats["uid0_hits"] += 1
                    uid0_hit_fset.add(f_id)
            else:
                stats["hit_skipped_et1_es2"] += 1

    for u, idxs in by_uid.items():
        if len(idxs) < 2:
            continue
        idxs_sorted = sorted(idxs, key=lambda i: int(ts[i]))
        for pos, a in enumerate(idxs_sorted[:-1]):
            _process_future_hits(a, idxs_sorted[pos + 1 :], is_uid0=False)

    # 3. Shifted-history `uid == 0` 3-gram matching
    if include_uid0_3gram:
        u0_pairs = _find_uid0_shifted_pairs(uid, ts, hi, hf, min_3grams=min_uid0_3grams)
        stats["uid0_shifted_pairs"] = len(u0_pairs)
        for a, b, _ in u0_pairs:
            sa_c = set(cid[int(coff[a]) : int(coff[a] + m[a])].tolist())
            sb_c = set(cid[int(coff[b]) : int(coff[b] + m[b])].tolist())
            dups_u0 = sa_c & sb_c
            if dups_u0:
                for fidx in (a, b):
                    f_id = int(fid[fidx])
                    for it in dups_u0:
                        key = (f_id, int(it))
                        if key not in boosted_keys:
                            _add_delta(key, penalty_dup_cand)
                            stats["dup_cand_rows"] += 1
                            dup_fset.add(f_id)
            _process_future_hits(a, [b], is_uid0=True)

    # 4. Cross-split `val(y == 0) -> test` re-shown skipped candidate demotion (-5.0)
    if split == "test" and include_val_reshown and penalty_val_reshown != 0.0:
        sp_val = None
        if flat_root is not None and (Path(flat_root) / "val/cand_target.npy").exists():
            sp_val = _load_split_arrays_from_flat(flat_root, "val")
        elif competition_dir is not None and (Path(competition_dir) / "val/impressions").exists():
            sp_val = _load_split_arrays_from_competition(competition_dir, "val")

        if sp_val is not None and "y" in sp_val:
            v_uid, v_m, v_coff, v_cid, v_y = sp_val["uid"], sp_val["M"], sp_val["coff"], sp_val["cid"], sp_val["y"]
            t_uids = {int(u) for u in uid if u != 0}
            val_skipped: dict[int, set[int]] = collections.defaultdict(set)
            for i, u in enumerate(v_uid):
                ui = int(u)
                if ui != 0 and ui in t_uids:
                    s, e = int(v_coff[i]), int(v_coff[i] + v_m[i])
                    for it in v_cid[s:e][v_y[s:e] == 0].tolist():
                        val_skipped[ui].add(int(it))
            if val_skipped:
                for i, u in enumerate(uid):
                    ui = int(u)
                    sk = val_skipped.get(ui)
                    if not sk:
                        continue
                    f_id = int(fid[i])
                    s, e = int(coff[i]), int(coff[i] + m[i])
                    for it in cid[s:e].tolist():
                        if it in sk:
                            key = (f_id, int(it))
                            if key not in boosted_keys and key not in deltas:
                                _add_delta(key, penalty_val_reshown)
                                stats["val_reshown_rows"] += 1
                                val_reshown_fset.add(f_id)

    stats["hit_feeds"] = len(hit_fset)
    stats["uid0_hit_feeds"] = len(uid0_hit_fset)
    stats["dup_cand_feeds"] = len(dup_fset)
    stats["val_reshown_feeds"] = len(val_reshown_fset)
    stats["total_modified_keys"] = len(deltas)
    return deltas, stats


def apply_same_user_history_fix(
    scores_test: np.ndarray,
    tkeys: pl.DataFrame,
    flat_root: str | Path | None = None,
    competition_dir: str | Path | None = None,
    *,
    split: str = "test",
    include_val_reshown: bool = True,
    include_uid0_3gram: bool = True,
    min_uid0_3grams: int = 5,
    boost_tier1: float = 200.0,
    boost_tier2: float = 150.0,
    penalty_dup_cand: float = -100.0,
    penalty_val_reshown: float = -5.0,
    verbose: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    t0 = time.time()
    scores_in = np.asarray(scores_test, dtype=np.float32)
    assert len(scores_in) == len(tkeys), f"Length mismatch: {len(scores_in)} vs {len(tkeys)}"
    assert np.isfinite(scores_in).all(), "Non-finite input scores"

    deltas, stats = compute_same_user_deltas(
        flat_root=flat_root,
        competition_dir=competition_dir,
        split=split,
        include_val_reshown=include_val_reshown,
        include_uid0_3gram=include_uid0_3gram,
        min_uid0_3grams=min_uid0_3grams,
        boost_tier1=boost_tier1,
        boost_tier2=boost_tier2,
        penalty_dup_cand=penalty_dup_cand,
        penalty_val_reshown=penalty_val_reshown,
    )

    out = scores_in.copy()
    if deltas:
        delta_df = pl.DataFrame({
            "feed_id": np.fromiter((k[0] for k in deltas), dtype=np.int32, count=len(deltas)),
            "item_id": np.fromiter((k[1] for k in deltas), dtype=np.int32, count=len(deltas)),
            "_delta": np.fromiter(deltas.values(), dtype=np.float32, count=len(deltas)),
        })
        keys_idx = tkeys.select(
            pl.col("feed_id").cast(pl.Int32),
            pl.col("item_id").cast(pl.Int32),
        ).with_row_index("_row")
        matched = keys_idx.join(delta_df, on=["feed_id", "item_id"], how="inner")
        rows = matched["_row"].to_numpy()
        dvals = matched["_delta"].to_numpy()
        out[rows] = out[rows] + dvals
        stats["rows_applied"] = int(len(rows))
        stats["rows_boosted"] = int((dvals > 0).sum())
        stats["rows_demoted"] = int((dvals < 0).sum())
    else:
        stats["rows_applied"] = 0
        stats["rows_boosted"] = 0
        stats["rows_demoted"] = 0

    assert np.isfinite(out).all(), "Non-finite output scores"
    stats["elapsed_sec"] = round(time.time() - t0, 3)

    if verbose:
        print(
            f"[future_hist_fix:{split}] {stats['elapsed_sec']:.2f}s | "
            f"hit_es1={stats['hit_es1']} hit_es_oth={stats['hit_es_oth']} "
            f"(uid0_hits={stats['uid0_hits']}/{stats['uid0_shifted_pairs']}p, skip_1_2={stats['hit_skipped_et1_es2']}) "
            f"across {stats['hit_feeds']} feeds | "
            f"dup_cand={stats['dup_cand_rows']} ({stats['dup_cand_feeds']} feeds) | "
            f"val_reshown={stats['val_reshown_rows']} ({stats['val_reshown_feeds']} feeds) | "
            f"applied={stats['rows_applied']} (+{stats['rows_boosted']}/-{stats['rows_demoted']})",
            flush=True,
        )
    return out, stats
