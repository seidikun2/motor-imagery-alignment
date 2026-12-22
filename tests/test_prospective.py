"""Offline regression checks for the longitudinal replay."""

import io
import unittest
from unittest.mock import patch

import numpy as np
from test_practice import synthetic

from mi_alignment.replication import practice, prospective, zhou


class ProspectiveTests(unittest.TestCase):
    def setUp(self):
        self.data = synthetic(3)

    def test_frozen_personal_decoder_and_unlabelled_calibration(self):
        source = self.data["stieger", "P001", 5]
        target = self.data["stieger", "P001", 7]
        ref = prospective.donors(self.data)["openbmi"]
        model = prospective.train(source)
        before = prospective.score(target, model, ref)
        target["y"][:16] = [2] * 16
        after = prospective.score(target, model, ref)
        self.assertEqual(before, after)
        x = target["late"]["x"]
        weight = practice.fit(source["late"]["x"], np.asarray(source["y"]))
        expected = practice.bacc(
            (x[16:] - x[:16].mean(0)) @ weight, np.asarray(target["y"])[16:]
        )
        self.assertEqual(after["full_bacc"], expected)
        parts = prospective.features(x)
        np.testing.assert_array_equal(parts["variance"], parts["augmented"][:, :7])

    def test_physiology_and_separation_have_disjoint_trials(self):
        target = self.data["stieger", "P001", 7]
        initial = prospective.split(target)
        target["late"]["x"][:24] *= 5
        self.assertEqual(prospective.split(target), initial)
        target["late"]["x"][24:, 1] += np.tile([5, -5], 12)
        self.assertNotEqual(
            prospective.split(target)["separation"], initial["separation"]
        )

    def test_zhou_event_map_and_electrodes(self):
        x = np.arange(6000 * 46, dtype=float).reshape(6000, 46)
        f = io.BytesIO()
        np.savez(f, signal=x, SampleRate=[500], MarkOnSignal=[[1000, 769], [4000, 770]])
        rows = list(zhou.run_trials(f.getvalue()))
        self.assertEqual([y for _, y in rows], [2, 1])
        np.testing.assert_array_equal(
            rows[0][0][:, 1000], x[1000, [7, 9, 13, 15, 17, 21, 23]]
        )

    def test_missing_common_visit_excludes_only_slope(self):
        ref = prospective.donors(self.data)["openbmi"]
        with patch.object(prospective.stats, "PERMUTATIONS", 99):
            tests, people, visits = prospective.summarize("stieger", self.data, ref)
        self.assertEqual(tests[1]["n"], 0)
        self.assertEqual(tests[0]["n"], 3)
        self.assertTrue(all(r["n_test_visits"] == 2 for r in people))
        self.assertEqual({r["session"] for r in visits if "source" in r}, {7, 11})
