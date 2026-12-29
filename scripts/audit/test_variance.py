"""Synthetic checks for archived PCA evidence and the optional diagnostic."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
import variance as v
from sklearn.decomposition import PCA

from mi_alignment.comparison import features, sources


def block(channels=7):
    return {
        "eeg": np.random.default_rng(246).normal(size=(24, channels, 200)),
        "first": np.arange(24) < 12,
        "y": np.arange(24) % 2,
    }


class VarianceTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_numeric_order_and_equal_participant_weights(self):
        values = np.vstack((np.ones(28), np.ones(28), [27] + [1] * 27))
        d = pd.DataFrame(values, columns=[f"variance_{i}" for i in range(1, 29)])
        d = d[sorted(d)].assign(
            dataset="zhou",
            task="Hands",
            phase="Task",
            session=[1, 2, 1],
            participant=["a", "a", "b"],
            participation_ratio=[28, 28, 54**2 / (27**2 + 27)],
        )
        (table,) = v._geometry(d)
        self.assertEqual((table.people[0], table.visits[0]), (2, 3))
        self.assertAlmostEqual(table.mean_pct[0], 50 * (1 / 28 + 0.5))
        self.assertAlmostEqual(table.mean_pct.iloc[-1], 100)
        self.assertNotIn("participant", table.columns)
        for bad in (-1, np.nan, 15):
            with self.assertRaises(ValueError):
                list(v._geometry(d.assign(variance_11=bad)))
        with self.assertRaisesRegex(ValueError, "participation ratio"):
            list(v._geometry(d.assign(participation_ratio=1.0)))

    def test_adaptive_projection_is_not_a_fixed_k(self):
        d = pd.DataFrame(
            {
                "dataset": "farabbi",
                "participant": ["a", "a", "b"],
                "source": 1,
                "full_dims": 28,
                "pca3_dims": 3,
                "pca3_variance_pct": [66, 66, 51],
                "pca90_dims": [14, 14, 16],
                "pca90_variance_pct": [92, 92, 91],
            }
        )
        fixed, adaptive = v._templates(d)
        self.assertEqual(fixed.people[0], 2)
        self.assertEqual(fixed.mean_pct[0], 58.5)
        self.assertTrue(pd.isna(adaptive.k[0]))
        self.assertEqual(adaptive.median_k[0], 15)
        d.loc[0, "pca90_dims"] += 1
        with self.assertRaises(ValueError):
            list(v._templates(d))

    def test_repeated_fits_count_once(self):
        a = pd.DataFrame(
            {
                "participant": ["a", "b"],
                "session": 1,
                "sensors": "a b c d e f",
                "retained_pca4": 0.5,
                "retained_pca8": 0.7,
                "retained_pca16": 0.9,
            }
        )
        b = pd.DataFrame(
            {
                "participant": ["a", "a", "b"],
                "session": 1,
                "profile": "5-35",
                "k": 4,
                "retained": [0.5, 0.5, 0.5],
            }
        )
        c = b.rename(columns={"session": "source"}).assign(task="LR", full_dim=21)
        with ZipFile(self.root / "report.zip", "w") as z:
            z.writestr("stieger/visits.csv", a.to_csv(index=False))
        with ZipFile(self.root / "overnight.zip", "w") as z:
            z.writestr("within.csv", b.to_csv(index=False))
            z.writestr("transfer.csv", c.to_csv(index=False))
        d = pd.concat(v._stieger(self.root))
        self.assertEqual(len(d), 4)
        self.assertTrue(d.visits.eq(2).all())
        self.assertEqual(d[d.scope.eq("source_runs")].mean_pct.iloc[0], 50)

    def test_late_samples_and_labels_excluded(self):
        d = block()
        key, before = v._early(d)
        trained = features.tangent(features.covariance(features.spatial(d["eeg"][:12])))
        direct = PCA(svd_solver="full").fit(trained)
        np.testing.assert_allclose(
            before[:12], 100 * np.cumsum(direct.explained_variance_ratio_)
        )
        np.testing.assert_allclose(before[11:], 100)
        d["eeg"][12:] = np.nan
        d["y"][12:] = 0
        other_key, after = v._early(d)
        self.assertEqual(key, other_key)
        np.testing.assert_array_equal(before, after)
        d["first"][-1] = True
        with self.assertRaises(ValueError):
            v._early(d)

    def test_diagnostic_and_strict_aggregate_schema(self):
        data = {"stieger": 7, "mi12_Trn1": 14, "mi12_BarTrn1": 14, "imu": 9}
        jobs = {
            site: [("example", 1, (), None, lambda n=n: block(n))] * 2
            for site, n in data.items()
        }
        with patch.object(sources, "inventory", return_value=(jobs, [], {}, [])):
            d = v.diagnostic(SimpleNamespace(datasets=list(data)))
        self.assertEqual(len(d), 28 + 105 + 105 + 45)
        self.assertTrue(d.visits.eq(1).all())
        path = self.root / "variance.csv"
        d.to_csv(path, index=False)
        pd.testing.assert_frame_equal(v.validate_diagnostic(path), d)
        self.assertNotIn("example", path.read_text())
        for bad in (
            d.iloc[1:],
            d.assign(participant="private"),
            d.assign(scope="first_half"),
            d.assign(dataset="unknown"),
            d.assign(mean_pct=0),
            d.assign(people=2),
            d.assign(k=1),
        ):
            bad.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                v.validate_diagnostic(path)
