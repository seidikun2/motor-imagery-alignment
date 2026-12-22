"""Post hoc controls must preserve time, identity, test trials and class weights."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pyriemann.utils.tangentspace import tangent_space
from test_practice import synthetic

from mi_alignment.replication import controls, forecast, practice


class ControlTests(unittest.TestCase):
    def test_covariance_then_diagonal(self):
        cov = np.diag(np.arange(1.0, 8.0))
        cov[1, 0] = cov[0, 1] = 0.7
        x = tangent_space(cov[None], np.eye(7), metric="riemann")
        diagonal = controls.log_variances(x)[0]
        np.testing.assert_allclose(diagonal, np.log(cov.diagonal()), atol=1e-12)
        self.assertNotAlmostEqual(diagonal[0], x[0, 0])

    def test_shared_pool_size_and_trial_matching(self):
        pool = [
            SimpleNamespace(row={"selected_donor": j < 3}, weight=w)
            for j, w in enumerate(np.eye(7))
        ]
        directions = controls.random_references(pool, 31, 100)
        self.assertTrue((np.count_nonzero(directions, axis=1) == 3).all())
        np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1)
        np.testing.assert_equal(directions, controls.random_references(pool, 31, 100))
        self.assertIsNone(controls.random_references(pool[:3], 31, 100))
        v = SimpleNamespace(
            prefix_centered=np.random.default_rng(42).normal(size=(12, 7)),
            y=np.array([1, 2, 1, 1, 2, 1, 4, 3, 2, 2, 2, 1]),
        )
        mask = slice(5, None)
        w = np.ones(7) / np.sqrt(7)
        expected = [
            practice.bacc(v.prefix_centered[mask] @ (0.75 * w + 0.25 * r), v.y[mask])
            for r in directions
        ]
        np.testing.assert_allclose(
            controls.random_scores(v, w, mask, directions), expected
        )

    def test_followup_variance_fit_uses_only_s5_and_equal_people(self):
        data = synthetic()
        del data["stieger", "P001", 7]
        records = practice.prepare(data, [], True)
        practice.compare(records)
        with patch.object(practice, "fit", wraps=practice.fit) as fit:
            people, ref = controls.cohort(records, data, "stieger", True, 55, 50)
        self.assertEqual(len(fit.call_args_list), 12)
        self.assertEqual(ref["n"], 12)
        self.assertEqual(people[0]["visits"], 1)
        self.assertEqual(people[1]["visits"], 2)
        self.assertAlmostEqual(
            ref["random_bacc"], np.mean([p["random_bacc"] for p in people])
        )
        for row, call in zip(people, fit.call_args_list, strict=True):
            source = data["stieger", row["participant"], 5]
            np.testing.assert_allclose(
                call.args[0], controls.log_variances(source["late"]["x"])
            )

    def test_forecast_does_not_train_on_the_recipient_or_use_future_outcomes(self):
        rng = np.random.default_rng(22)
        group = {
            p: {
                d: {
                    forecast.EARLY: rng.uniform(40, 90),
                    forecast.LATE: rng.uniform(40, 90),
                    forecast.BETA: rng.normal(),
                }
                for d in (3, 5, 7, 9, 11)
            }
            for p in range(10)
        }
        del group[3][9]
        checks = {r["period"]: r["n"] for r in forecast.sensitivity(group)}
        self.assertEqual(checks["S5 to common"], 9)
        self.assertEqual(checks["S5 to available"], 10)
        with patch.object(forecast.stats, "BOOTSTRAPS", 1000):
            stats, rows = forecast.predict(group)
            group[0][3][forecast.LATE] = 0
            group[0][7][forecast.LATE] = 0
            group[0][11][forecast.BETA] = 100
            _, alternative = forecast.predict(group)
        self.assertEqual(len(rows), 29)
        self.assertEqual(rows[0]["n_train"], 9)
        self.assertEqual(rows[0]["participant"], 0)
        self.assertNotEqual(rows[0]["observed_pct"], alternative[0]["observed_pct"])
        for k in ("cursor_pct", "cursor_beta_pct"):
            self.assertAlmostEqual(rows[0][k], alternative[0][k])
        losses = [
            np.mean(
                [
                    abs(r["cursor_pct"] - r["observed_pct"])
                    for r in rows
                    if r["participant"] == p
                ]
            )
            for p in group
        ]
        self.assertAlmostEqual(stats[2]["estimate"], np.mean(losses))
        self.assertAlmostEqual(
            stats[-1]["estimate"], stats[2]["estimate"] - stats[3]["estimate"]
        )
