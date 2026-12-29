"""Signal, temporal-split and inference checks. All data are synthetic."""

import unittest
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import window_data as wd
import windows as w
from synthetic_round4 import synthetic
from threadpoolctl import threadpool_limits


def block(seed=3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(28, 14, 300))
    y = np.arange(28) % 2
    return wd.Block(
        "mi12_Trn1",
        "example",
        str(seed),
        x,
        200,
        y,
        np.arange(28) < 14,
        [c.upper() for c in wd.mi12.CHANNELS],
        source="native",
    )


class Checks(unittest.TestCase):
    def setUp(self):
        self.enterContext(threadpool_limits(limits=1))

    def test_round4_real_reader_synthetic_files(self):
        for same in (False, True):
            with TemporaryDirectory() as d:
                args = synthetic(Path(d), identical=same)
                audit = []
                loaded = list(wd.blocks(args, audit))
                self.assertEqual(len(loaded), 4 if same else 8)
                self.assertEqual({b.source for b in loaded}, {"views", "cache"})
                history = defaultdict(list)
                for b in loaded:
                    rows, _ = w.run_block(b, history, Counter())
                    names = {r["model"] for r in rows}
                    self.assertEqual(("full" in names), b.source == "cache")
                    self.assertEqual(("past_choice" in names), int(b.visit) > 1)
                    self.assertEqual({r["tests"] for r in rows}, {12})

    def test_three_identical_crops_are_one_trial(self):
        b = block()
        x = b.x[:, :, 0:8].mean(axis=-1)
        train, test = np.arange(14), np.arange(14, 28)
        a = w.decision([x], [x], b.y, train, test)
        c = w.decision([x] * 3, [x] * 3, b.y, train, test)
        np.testing.assert_allclose(a, c, rtol=1e-8, atol=1e-8)

    def test_calibration_and_temporal_boundary(self):
        b = block()
        inputs = w.feature_arrays(b, np.arange(28))
        result, train = w.evaluate(inputs, b.y, b.early)
        self.assertTrue(b.early[train].all())
        self.assertEqual({r["tests"] for r in result.values()}, {14})
        self.assertEqual(
            [result[k]["training"] for k in ("six", "eight", "twelve", "middle")],
            [6, 8, 12, 14],
        )
        self.assertEqual(
            [result[k]["end_ms"] for k in ("crop_train", "crop_both", "full")],
            [1250, 1500, 1500],
        )
        b.x[:, :, -50:] *= 30
        new = w.feature_arrays(b, np.arange(28))
        for name in ["middle", "early", "power", "bank"]:
            np.testing.assert_array_equal(new[name], inputs[name])
        self.assertFalse(np.array_equal(new["late"], inputs["late"]))

    def test_no_late_label_can_change_fit(self):
        b = block()
        train, test = np.arange(14), np.arange(14, 28)
        f = w.feature_arrays(b, np.arange(28))
        crops = [f[k] for k in w.CROPS]

        def scores():
            return w.decision(crops, crops, b.y, train, test)

        a = scores()
        b.y[test] = 1 - b.y[test]
        np.testing.assert_array_equal(a, scores())
        for data in crops:
            data[-1] *= 1000
        np.testing.assert_allclose(a[:-1], scores()[:-1])

    def test_bad_crop_drops_the_whole_trial(self):
        b = block()
        b.x[-1, :, :200] = 0
        b.x[-2, :, -100:] = b.x[1, :, -100:]
        keep = w.retained(b)
        np.testing.assert_array_equal(keep, np.arange(28) < 26)
        rows, _ = w.run_block(b, defaultdict(list), Counter())
        self.assertEqual({r["tests"] for r in rows}, {12})

    def test_state_control_requires_verified_reference(self):
        b = block()
        self.assertIsNone(w.phase_control(b))
        b.fixation = np.full((28, 14, 200), np.nan)
        self.assertIsNone(w.phase_control(b))
        b.fixation = block(77).x[:, :, :200]
        b.fixation[-1] = np.nan
        phase = w.phase_control(b)
        self.assertEqual(phase["pairs"], 13)
        self.assertAlmostEqual(
            phase["bacc"], (phase["imagery_pct"] + phase["fixation_pct"]) / 2
        )
        tab = w.phase_table([phase])
        self.assertTrue((tab.n == 1).all())

    def test_previous_only_transfer_and_current_selection(self):
        h = defaultdict(list)
        first, _ = w.run_block(block(1), h, Counter())
        best = max(
            w.CHOICES, key=lambda k: next(r["bacc"] for r in first if r["model"] == k)
        )
        self.assertNotIn("previous", {r["model"] for r in first})
        second, _ = w.run_block(block(2), h, Counter())
        rows = {r["model"]: r for r in second}
        self.assertEqual(rows["past_choice"]["selected"], best)
        self.assertEqual(rows["pooled"]["training"], 28)
        self.assertEqual(rows["previous"]["training"], 14)
        self.assertEqual(rows["centered"]["tests"], 14)
        self.assertRaises(ValueError, w.run_block, block(1), h, Counter())

    def test_adjusted_rank_and_rare_visits(self):
        t = np.arange(12)
        z = pd.DataFrame(
            {
                "visit": t,
                "calibrated": 6,
                "bacc": (t % 3),
                "marker": 10 * (t % 3),
                "flat": 1,
            }
        )
        self.assertAlmostEqual(w.adjusted_rank(z, "marker", "bacc"), 1)
        self.assertTrue(np.isnan(w.adjusted_rank(z, "flat", "bacc")))
        self.assertTrue(np.isnan(w.adjusted_rank(z[:7], "marker", "bacc")))

    def test_equal_person_weights_and_exclusions(self):
        rows = []
        for p, visits, change in [(1, 3, 10), (2, 1, -10), (3, 2, 3)]:
            for day in range(visits):
                for model in ["middle", "six", "eight"]:
                    if p == 2 and model == "eight":
                        continue
                    rows.append(
                        {
                            "person": p,
                            "visit": day,
                            "model": model,
                            "training": 10,
                            "bacc": 50 + (change if model != "six" else 0),
                        }
                    )
        results = w.comparisons(pd.DataFrame(rows), {})
        more = next(
            r for r in results if r["contrast"] == "middle" and r["reference"] == "six"
        )
        self.assertAlmostEqual(more["estimate"], 1)
        self.assertEqual(more["blocks"], 6)
        eight = next(r for r in results if r["contrast"] == "eight")
        self.assertEqual(eight["n"], 2)
        self.assertIsNone(eight["p"])

    def test_workbook_privacy_and_overwrite_protection(self):
        history = defaultdict(list)
        s = []
        u = []
        for day in (1, 2):
            rows, z = w.run_block(block(day), history, Counter())
            s.extend(rows)
            u.append(z)
        tables = w.report(s, u, [])
        for table in tables.values():
            self.assertFalse(set(table.columns) & {"person", "visit", "flag"})
        with TemporaryDirectory() as d:
            path = Path(d) / "scores.xlsx"
            w.write(tables, path)
            self.assertGreater(len(pd.read_excel(path, sheet_name="Performance")), 10)
            with self.assertRaises(FileExistsError):
                w.write(tables, path)


if __name__ == "__main__":
    unittest.main()
