"""Unit tests for ranking metrics, post-processing logic, checkpoint compatibility, and configs."""
from __future__ import annotations

import json
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "blend/src/l2_stacker"))
sys.path.insert(0, str(REPO_ROOT / "best_model/src"))

from metrics import blend_probmix, blend_rrf_dcg, ndcg_feeds, softmax_feed, z_feed
from postprocess_fhfix import apply_same_user_history_fix


class TestRankingMetrics(unittest.TestCase):
    def test_z_feed_zero_mean_unit_std(self) -> None:
        inv = np.array([0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
        cnt = np.array([3, 4], dtype=np.int64)
        x = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 30.0, 40.0])
        z = z_feed(x, inv, 2, cnt)
        for fid in (0, 1):
            sub = z[inv == fid]
            self.assertAlmostEqual(float(sub.mean()), 0.0, places=5)
            self.assertAlmostEqual(float(sub.std()), 1.0, places=5)

    def test_softmax_feed_sums_to_one(self) -> None:
        inv = np.array([0, 0, 0, 1, 1], dtype=np.int64)
        s = np.array([0.5, -1.2, 2.3, 4.0, 4.0])
        p = softmax_feed(s, inv, 2, T=2.5)
        self.assertAlmostEqual(float(p[inv == 0].sum()), 1.0, places=6)
        self.assertAlmostEqual(float(p[inv == 1].sum()), 1.0, places=6)
        self.assertAlmostEqual(float(p[3]), 0.5, places=6)

    def test_ndcg_feeds_exact_and_pessimistic_ties(self) -> None:
        inv = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
        cnt = np.array([3, 3], dtype=np.int64)
        st = np.array([0, 3], dtype=np.int64)
        y = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 0.0])
        ideal = np.array([1.0, 1.0])
        # Feed 0: positive ranked #1 -> NDCG = 1.0
        # Feed 1: all scores tied -> pessimistic tie-breaking puts positive last (rank 2) -> 1/log2(4) = 0.5
        s = np.array([0.1, 0.9, 0.2, 0.5, 0.5, 0.5])
        n = ndcg_feeds(s, y, inv, 2, st, ideal)
        self.assertAlmostEqual(float(n[0]), 1.0, places=6)
        self.assertAlmostEqual(float(n[1]), 0.5, places=6)

    def test_blend_rrf_dcg_and_probmix_finite(self) -> None:
        inv = np.array([0, 0, 0, 0, 1, 1, 1], dtype=np.int64)
        cnt = np.array([4, 3], dtype=np.int64)
        s1 = np.array([1.0, 0.5, -0.2, -1.0, 2.0, 0.0, -2.0])
        s2 = np.array([0.2, 1.5, -0.5, -0.8, -1.0, 1.0, 0.5])
        pm = blend_probmix(s1, s2, inv, 2, cnt, w2=0.25, temp=2.5)
        out = blend_rrf_dcg(s1, s2, inv, 2, cnt, w2=0.25, mode="pm_dcg", temp=2.5)
        self.assertTrue(np.isfinite(pm).all())
        self.assertTrue(np.isfinite(out).all())


class TestPostprocessFhfix(unittest.TestCase):
    def test_same_user_boost_and_duplicate_demotion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp) / "test"
            sp.mkdir(parents=True)
            # User 42 has two feeds: feed 100 (t=10) and feed 101 (t=20).
            # Candidate 777 appears in both feeds (dup_cand -> -100) AND in feed 101's new history with es=1 (+200).
            # Net on feed 100 item 777 = +100; net on feed 101 item 777 = -100.
            # Candidate 888 appears in feed 100 only, and in feed 101's new history with (et=2, es=3) -> Tier 2 (+150).
            # Candidate 999 appears in feed 100 only, and in feed 101's new history with (et=1, es=2) -> skipped (0).
            feeds = pl.DataFrame({
                "fidx": np.array([0, 1], dtype=np.int32),
                "feed_id": np.array([100, 101], dtype=np.int32),
                "timestamp": np.array([10, 20], dtype=np.int64),
                "user_id": np.array([42, 42], dtype=np.int32),
                "M": np.array([3, 2], dtype=np.int32),
                "H": np.array([1, 4], dtype=np.int32),
                "cand_off": np.array([0, 3], dtype=np.int64),
                "hist_off": np.array([0, 1], dtype=np.int64),
            })
            feeds.write_parquet(sp / "feeds.parquet")
            np.save(sp / "cand_item_id.npy", np.array([777, 888, 999, 777, 555], dtype=np.int32))
            np.save(sp / "hist_item_id.npy", np.array([111, 777, 888, 999, 111], dtype=np.int32))
            np.save(sp / "hist_fidx.npy", np.array([0, 1, 1, 1, 1], dtype=np.int32))
            np.save(sp / "hist_event_type.npy", np.array([1, 1, 2, 1, 1], dtype=np.int8))
            np.save(sp / "hist_event_source.npy", np.array([1, 1, 3, 2, 1], dtype=np.int8))

            tkeys = pl.DataFrame({
                "feed_id": np.array([100, 100, 100, 101, 101], dtype=np.int32),
                "item_id": np.array([777, 888, 999, 777, 555], dtype=np.int32),
            })
            base_scores = np.zeros(5, dtype=np.float32)
            out, stats = apply_same_user_history_fix(
                base_scores, tkeys, flat_root=tmp, include_val_reshown=False, verbose=False
            )
            np.testing.assert_allclose(out, np.array([100.0, 150.0, 0.0, -100.0, 0.0], dtype=np.float32))
            self.assertEqual(stats["hit_es1"], 1)
            self.assertEqual(stats["hit_es_oth"], 1)
            self.assertEqual(stats["hit_skipped_et1_es2"], 1)


class TestConfigsAndManifest(unittest.TestCase):
    def test_json_configs(self) -> None:
        cfg = json.loads((REPO_ROOT / "blend/configs/final_pair_config.json").read_text())
        x87 = json.loads((REPO_ROOT / "blend/configs/sink_set_x87.json").read_text())
        manifest = json.loads((REPO_ROOT / "blend/configs/manifest_sha256.json").read_text())
        self.assertEqual(len(x87), 205)
        self.assertEqual(len(cfg["models_88"]), 18)
        self.assertEqual(len(cfg["upf_stems"]), 9)
        self.assertIn("88_final_hybrid_pfbin_fhfix.parquet", manifest["submitted_parquets"])
        self.assertIn("89_final_privhedge_pmdcg_fhfix.parquet", manifest["submitted_parquets"])

    def test_all_toml_recipes_parse(self) -> None:
        tomls = list((REPO_ROOT / "best_model/configs").glob("*.toml")) + list(
            (REPO_ROOT / "blend/configs/recipes").glob("*.toml")
        )
        self.assertEqual(len(tomls), 10)
        for p in tomls:
            data = tomllib.loads(p.read_text())
            self.assertIn("model", data, str(p))
            self.assertIn("view", data, str(p))
            self.assertGreater(len(data["view"]["inputs"]), 20, str(p))


if __name__ == "__main__":
    unittest.main()
