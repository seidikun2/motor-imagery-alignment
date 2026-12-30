"""Synthetic controls for chronological public-cohort transfer."""

import json
import unittest

import numpy as np
import transfer
from threadpoolctl import threadpool_limits

from mi_alignment.comparison import decoding, features


def visit(person, day, beta=1, column=0, early=12):
    y = np.arange(early + 8) % 2
    x = np.zeros((len(y), 6))
    x[:, column] = 2 * y - 1
    return features.Visit(
        person=person,
        day=day,
        y=y,
        early=np.arange(early),
        train=np.arange(6),
        test=np.arange(early, len(y)),
        cells=y.copy(),
        x={"oas": x},
        clean=np.ones(len(y), bool),
        cov=np.zeros((len(y), 3, 3)),
        qc={},
        markers={"beta_lateral_db": beta, "beta_task_db": 1.0},
    )


class Transfer(unittest.TestCase):
    def setUp(self):
        self.enterContext(threadpool_limits(limits=1))

    def test_first_eligible_visit_and_known_profiles(self):
        a = visit("a", 3)
        b = visit("b", 1, beta=-1)
        c = visit("c", 1)
        del c.markers["beta_lateral_db"]
        d = visit("d", 1, early=10)
        e = visit("e", 1)
        e.x["oas"][6:12] *= -1
        f = visit("f", 1)
        f.markers.clear()
        visits = [a, b, c, d, e, f]
        visits += [visit(v.person, 8, beta=-1) for v in visits]
        rows = list(transfer.evaluate(reversed(visits)))
        for r in rows[::2]:
            self.assertTrue(r["first"])
            self.assertEqual((r["profile"], r["prior"]), ("unknown", {}))
            self.assertEqual(list(r["scores"]), ["oas"])
        later = rows[1::2]
        self.assertEqual(
            [r["profile"] for r in later],
            ["high", "other", "unknown", "unknown", "other", "unknown"],
        )
        self.assertEqual(later[0]["prior"]["day"], 3)
        self.assertFalse(later[1]["prior"]["beta_ok"])
        self.assertIsNone(later[2]["prior"]["beta_source"])
        self.assertIsNone(later[2]["prior"]["beta_ok"])
        self.assertEqual(later[2]["prior"]["beta_task_db"], 1.0)
        self.assertIsNone(later[3]["prior"]["performance_ok"])
        self.assertFalse(later[4]["prior"]["repeat_ok"])
        self.assertIsNone(later[5]["prior"]["beta_ok"])
        json.dumps(rows, allow_nan=False)

    def test_native_split_and_uneven_class_order(self):
        rng = np.random.default_rng(42)
        early = [0] * 5 + [1] * 5 + [0, 1] * 3
        y = np.array(early + [0, 1] * 4 + [1])
        v, _ = features.prepare(
            "a",
            1,
            {
                "eeg": rng.normal(size=(len(y), 7, 200)),
                "y": y,
                "first": np.arange(len(y)) < len(early),
                "channels": ["FC1", "FC2", "C3", "CZ", "C4", "CP1", "CP2"],
            },
        )
        row = next(transfer.evaluate([v]))
        self.assertEqual(row["train_ids"], [0, 1, 2, 5, 6, 7])
        self.assertEqual(row["calibration"]["validation_ids"], [8, 9, 10, 11, 12, 14])
        self.assertEqual(row["test_n"], 9)
        score = row["scores"]["oas"]
        self.assertAlmostEqual(score["bacc"], (score["recall0"] + score["recall1"]) / 2)
        self.assertEqual(score["bacc"], decoding.fit(v, "oas", [(v, v.train)])["bacc"])
        self.assertAlmostEqual(score["split_cosine"], row["markers"]["split_cosine"])

    def test_all_high_does_not_supply_a_selection_contrast(self):
        a = visit("a", 1, beta=-1)
        visits = [a, visit("a", 2), visit("b", 1), visit("c", 1)]
        _, target, donor, _ = transfer.evaluate(visits)
        self.assertTrue(donor["donor_eligible"])
        self.assertEqual(donor["calibration_profile"], "high")
        # Both donors carry the same axis. Do not retain arbitrary null directions.
        self.assertEqual((target["donors"], target["dimension"]), (2, 1))
        self.assertEqual(set(target["scores"]), {"oas", "high", "random"})
        self.assertIn("selection_all_high", target["issues"])

    def test_donors_matched_and_recipient_excluded(self):
        a, b = visit("a", 1), visit("b", 2)
        c, d = visit("c", 3, column=1), visit("d", 1, beta=-1, column=2)
        flagged = visit("e", 2)
        flagged.qc["donor_ok"] = False
        visits = [a, visit("a", 5), b, c, d, flagged, visit("b", 7)]

        def replay():
            return list(transfer.evaluate(visits))[1]

        row = replay()
        self.assertEqual((row["donors"], row["pool"], row["dimension"]), (2, 3, 2))
        self.assertEqual(row["donor_trials"], 24)
        self.assertEqual(row["donor_ids"]["high"], [["b", "c"]])
        for group in row["donor_ids"]["unselected"]:
            self.assertEqual(len(set(group)), 2)
            self.assertTrue(set(group) <= {"b", "c", "d"})
        for name, count in (("oas", 1), ("high", 1), ("unselected", 3), ("random", 3)):
            self.assertEqual(len(row["predictions"][name]), count)
        # Neither someone's later visit nor any first-visit suffix may train a basis.
        for v in (a, b, c, d):
            v.x["oas"][v.test] *= -20
            v.y[v.test] = 1 - v.y[v.test]
        visits[-1].x["oas"] *= -1
        self.assertEqual(row, replay())
        # Changing the recipient's earlier profile cannot change their donor pool.
        a.markers["beta_lateral_db"] = -2
        self.assertEqual(replay()["predictions"], row["predictions"])
        self.assertEqual(replay()["donor_ids"], row["donor_ids"])
        self.assertEqual(replay()["profile"], "other")
        # Current suffix truth changes the score, never the predictions.
        target = visits[1]
        target.y[target.test] = 1 - target.y[target.test]
        changed = replay()
        self.assertEqual(changed["predictions"], row["predictions"])
        self.assertEqual(changed["scores"]["oas"]["bacc"], 0)

    def test_current_probe_and_random_controls(self):
        v = visit("a", 5)
        v.x["cb"] = v.x["oas"].copy()
        v.x["cb_random0"] = v.x["cb"].copy()
        v.x["cb_random1"] = np.zeros_like(v.x["cb"])
        v.x["cb_random2"] = v.x["cb"].copy()
        v.x["cb_random2"][v.test] *= -1
        row = next(transfer.evaluate([v], select=False))
        self.assertEqual(row["truth"], v.y[v.test].tolist())
        self.assertEqual(row["ids"], v.test.tolist())
        self.assertEqual(row["train_n"], 6)
        self.assertEqual(row["cb_seeds"], 3)
        self.assertEqual(row["scores"]["cb"]["split_cosine"], 1)
        self.assertEqual(
            row["scores"]["oas"]["bacc"],
            decoding.fit(v, "oas", [(v, v.train)])["bacc"],
        )
        ctrl = row["scores"]["cb_random"]
        self.assertEqual(ctrl["bacc"], 50)
        self.assertAlmostEqual(ctrl["constant_pct"], 100 / 3)
        self.assertAlmostEqual(ctrl["recall0"], 200 / 3)
        self.assertAlmostEqual(ctrl["recall1"], 100 / 3)
        self.assertIsNone(ctrl["split_cosine"])
        for broken in (None, np.full_like(v.x["cb"], np.nan), v.x["cb"][:-1]):
            if broken is None:
                del v.x["cb_random1"]
            else:
                v.x["cb_random1"] = broken
            row = next(transfer.evaluate([v]))
            self.assertEqual(set(row["scores"]), {"oas", "cb"})
            self.assertNotIn("cb_random", row["predictions"])
            self.assertEqual(row["cb_seeds"], 0)
            self.assertTrue(row["issues"])

    def test_invalid_splits_and_no_supported_donors(self):
        v = visit("a", 2)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            list(transfer.evaluate([v, v]))
        for attr in ("test", "early", "train"):
            invalid = visit("a", 1)
            getattr(invalid, attr)[0] += 1
            with self.assertRaises(ValueError):
                list(transfer.evaluate([invalid]))
        b = visit("b", 1)
        b.x["oas"][:] = 0
        visits = [v, visit("a", 4), b, visit("b", 2)]
        rows = list(transfer.evaluate(visits))
        self.assertEqual(rows[1]["donors"], 0)
        self.assertEqual(rows[3]["profile"], "unknown")
        for row in transfer.evaluate(visits, select=False):
            self.assertEqual(row["profile"], "unknown")
            self.assertEqual(set(row["scores"]), {"oas"})
