"""Chronological splits, audit identities, target-blind selection and resumption."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from mi_alignment.comparison import analysis, cache, decoding, features, mi12, neural


def sample(seed=1):
    eeg = np.random.default_rng(seed).normal(size=(24, 7, 200))
    return {
        "eeg": eeg,
        "y": np.arange(24) % 2,
        "channels": ["FC1", "FC2", "C3", "CZ", "C4", "CP1", "CP2"],
        "first": np.arange(24) < 12,
    }


class Replay(unittest.TestCase):
    def test_locked_test_set_and_model_failure(self):
        data = sample()
        data["eeg"][2] = 0
        data["emg"] = np.full((24, 1), np.nan)
        v, _ = features.prepare("P001", 1, data)
        self.assertNotIn(2, v.train)
        self.assertEqual(list(v.test), list(range(12, 24)))
        row = decoding.participant([v], {"P001": v}, {}, ())[0]
        self.assertIn("power", row["scores"])
        self.assertNotIn("emg", row["scores"])
        self.assertTrue(row["issues"])
        self.assertNotIn("selected", row["scores"])
        with self.assertRaises(ValueError):
            analysis.panel([{**row, "ids": [12, 12]}])

    def test_no_future_labels_or_self_donors(self):
        a, b = [features.prepare("P001", i, sample(i))[0] for i in (1, 3)]
        first = decoding.participant([a, b], {}, {}, ())
        b.y[b.test] = 1 - b.y[b.test]
        second = decoding.participant([a, b], {}, {}, ())
        self.assertEqual(first[1]["choice"], second[1]["choice"])
        self.assertNotIn("fixed", second[1]["scores"])
        self.assertNotIn("peers", second[1]["scores"])
        self.assertIn("ea", second[1]["scores"])
        self.assertNotIn("ea", second[0]["scores"])
        self.assertTrue(np.all(neural.pool(b, [a])[-1][1] < 12))
        with self.assertRaises(ValueError):
            decoding.participant([b, a], {}, {}, ())

    def test_missing_electrophysiology_is_not_zero(self):
        d = sample()
        d["repair"] = np.zeros(24, bool)
        d["position"] = np.arange(24)
        d["pre_beta"] = features.bands(d["eeg"])["beta"]
        d["pre_beta"][0] = np.nan
        v, _ = features.prepare("P001", 1, d)
        self.assertAlmostEqual(v.markers["beta_lateral_db"], 0)
        d["pre_beta"][2] = np.nan
        v, _ = features.prepare("P001", 1, d)
        self.assertNotIn("beta_lateral_db", v.markers)
        self.assertEqual(v.markers["reference_trials"], 4)
        self.assertNotIn("order_balanced", decoding.score(v, v.y[v.test]))

    def test_trial_order_and_separate_recordings(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "run.npz"
            rows = [
                {
                    "key": ["wap", "s", "Trn1", 1, run, i],
                    "label": i % 2,
                    "exclusions": [] if i != 1 else ["x"],
                    "next_781_s": 1.0,
                    "interpolated": [],
                }
                for run in ("r1", "r2")
                for i in range(4)
            ]
            np.savez(
                p,
                x=np.zeros((6, 14, 200)),
                ledger=json.dumps(rows),
                y=[0, 0, 1, 0, 0, 1],
            )
            _, _, position, count, *_ = mi12.read_window(p, [3, 4, 5])
            self.assertEqual(count, 4)
            self.assertEqual(position.tolist(), [0, 2, 3])
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                mi12.read_window(p, [0, 3])
            with self.assertRaisesRegex(ValueError, "trial_order"):
                mi12.read_window(p, [5, 3])

    def test_visit_cache_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "input"
            f.write_bytes(b"version 1")
            args = root, "software", ("cohort", "P001", 1, None), [f]
            v, q = cache.visit(*args, sample)
            loaded, _ = cache.visit(*args, lambda: self.fail("cache missed"))
            np.testing.assert_array_equal(v.train, loaded.train)
            next(root.glob("*.npz")).write_bytes(b"partial")
            _, q2 = cache.visit(*args, sample)
            self.assertEqual(q["input_token"], q2["input_token"])
            f.write_bytes(b"new labels")
            _, q3 = cache.visit(*args, sample)
            self.assertNotEqual(q["input_token"], q3["input_token"])
            self.assertEqual(q["fingerprint"], q3["fingerprint"])

    def test_person_weights_and_unavailable_holm_slots(self):
        d = pd.DataFrame(
            {
                "person": ["p1", "p1", "p2", "p3"],
                "day": [1, 2, 1, 1],
                "power": [60, 60, 55, 50],
                "oas": [70, 70, 55, 40],
            }
        ).set_index(["person", "day"])
        with patch.object(
            analysis, "FAMILIES", {"clf": [("oas", "power"), ("lda", "power")]}
        ):
            t = next(analysis.effects(d, False))
        self.assertAlmostEqual(t["estimate"], 0)
        self.assertEqual((t["n"], t["visits"], t["family_size"]), (3, 4, 2))
        self.assertAlmostEqual(t["gain_10_pct"], 100 / 3)

    def test_history_strata_exclude_first_visits(self):
        d = pd.DataFrame(
            {
                "person": np.repeat(["p1", "p2", "p3"], 2),
                "day": [1, 2] * 3,
                "power": [60, 40] * 3,
                "split_cosine": [0.1, -0.1] * 3,
                "selected": [0, 50] * 3,
            }
        )
        strata = analysis.strata(d.set_index(["person", "day"]))
        self.assertEqual(set(strata.prior_bacc), {"above 50%"})
        self.assertEqual(set(strata.prior_cosine), {"positive"})
        self.assertEqual(strata[strata.metric == "power"]["mean"].item(), 40)
