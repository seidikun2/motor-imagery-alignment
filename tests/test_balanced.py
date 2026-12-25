"""Checks for equal-trial contrasts and independent participant references."""

import unittest

import numpy as np

from mi_alignment.data import Unavailable
from mi_alignment.extensive import balanced
from mi_alignment.replication import templates


def directions(rng, n, draws=5):
    x = rng.normal(size=(n, draws, 28))
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class BalancedTrials(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(16).normal(size=(120, 28))
        self.y = np.tile([1, 2, 3, 4], 30)
        self.first = np.arange(120) < 40
        self.ptp = np.full(120, 200.0)

    def test_exact_hand_budget_cutoff_and_sign(self):
        self.ptp[-16:] = 201
        valid = (~self.first) & (self.ptp <= 200)
        right = valid & (self.y == 1)
        left = valid & (self.y == 2)
        self.x[~(right | left)] = np.nan
        expected = self.x[right].mean(0) - self.x[left].mean(0)
        expected /= np.linalg.norm(expected)
        values, log = balanced.sample(self.x, self.y, self.first, self.ptp, 15)
        self.assertEqual(values.shape, (128, 28))
        np.testing.assert_allclose(values, np.tile(expected, (128, 1)), atol=1e-14)
        self.assertEqual(log["right_late"], 20)
        self.assertEqual(log["left_clean"], 16)
        self.assertEqual(log["late_flagged_pct"], 20)

    def test_reproducibility_and_ineligible_visits(self):
        def draw():
            return balanced.sample(self.x, self.y, self.first, self.ptp, 32)

        vectors, _ = draw()
        self.assertFalse(np.allclose(vectors[0], vectors[1]))
        self.x[self.first | (self.y > 2)] *= 100
        np.testing.assert_array_equal(vectors, draw()[0])
        self.ptp[-20::4] = 201
        result, log = draw()
        self.assertIsNone(result)
        self.assertEqual(log["right_clean"], 15)
        self.assertEqual(log["left_clean"], 20)
        self.ptp[:] = 0
        self.x[:] = 3
        self.assertIsNone(draw()[0])


class BalancedCohort(unittest.TestCase):
    def test_matches_each_pair_each_visit_including_delete_one(self):
        rng = np.random.default_rng(88)
        source = directions(rng, 6)
        future = [directions(rng, count) for count in (1, 3, 2, 1, 4, 2)]
        for idx in (np.arange(6), np.array([3, 1, 5, 0])):
            actual = balanced.geometry(source[idx], [future[i] for i in idx])
            for i, pid in enumerate(idx):
                peers = source[idx[idx != pid]]
                rows = [
                    templates.geometry(own, donors, target)
                    for visit in future[pid]
                    for own, donors, target in zip(
                        source[pid], peers.swapaxes(0, 1), visit, strict=True
                    )
                ]
                for name, result in actual.items():
                    self.assertAlmostEqual(result[i], np.mean([r[name] for r in rows]))

    def test_undefined_references(self):
        s = np.ones((3, 2, 28)) / np.sqrt(28)
        with self.assertRaises(Unavailable):
            balanced.geometry(s[:2], [s[:1]] * 2)
        with self.assertRaises(Unavailable):
            balanced.geometry(s, [s[:1]] * 3)
        with self.assertRaises(ValueError):
            balanced.geometry(s * 2, [s[:1]] * 3)
