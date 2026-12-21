"""Prefix isolation, S3-only axes and physiological controls."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import savemat
from threadpoolctl import threadpool_limits

from mi_alignment import replay as p


def setUpModule():
    limiter = threadpool_limits(limits=1)
    unittest.addModuleCleanup(limiter.restore_original_limits)


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.b = p.demo(3), p.demo(5)

    def test_readout(self):
        rows, cosine = p.representation_diagnostics(self.a, self.b)
        self.assertTrue(-1 <= cosine <= 1)
        engine = p.Replay(self.a, "causal")

        def contrast(session, skip):
            cov = np.stack(
                [p.matrix_at_decision(q, "causal") for q in session.x[skip:]]
            )
            features = engine.pca.transform(engine.transform(cov))[:, :16]
            y = session.labels[skip:]
            return features[y == 1].mean(axis=0) - features[y == 2].mean(axis=0)

        a, b = contrast(self.a, 0), contrast(self.b, p.K)
        expected = (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
        self.assertAlmostEqual(cosine, expected)
        self.assertEqual(len(rows), 8)
        self.assertEqual(sum(r["omit_four"] for r in rows), 4)
        for r in rows:
            self.assertTrue(np.isfinite(r["fraction_reduced"]))
            self.assertLessEqual(r["fraction_reduced"], 1.0)
        np.testing.assert_allclose(
            [r["mse_reference"] for r in rows[:4]],
            [r["mse_reference"] for r in rows[4:]],
        )

        # Multiplying marker signals by a fixed voltage factor in both sessions
        # leaves dB ratios and the held-out-sensor readout unchanged.
        def scaled(s):
            z = s.x.copy()
            z[:, [0, 1, 6, 7]] *= 3
            return p.Session(z, s.labels, s.runs, s.channels, {})

        more, _ = p.representation_diagnostics(scaled(self.a), scaled(self.b))
        np.testing.assert_allclose(
            [r["fraction_reduced"] for r in rows[:4]],
            [r["fraction_reduced"] for r in more[:4]],
            atol=1e-7,
        )

    def test_prefix_freezes_after_16_and_logistic_shift_is_intercept(self):
        engine = p.Replay(self.a, "causal")
        source = self.b.x[:17]
        for x in source[:16]:
            engine.predict(x)
        prefix = engine.transform(
            np.stack([p.matrix_at_decision(x, "causal") for x in source[:16]])
        )
        shift = engine.origin - prefix.mean(axis=0, keepdims=True)
        np.testing.assert_allclose(engine.shift, shift, atol=1e-10)
        before = engine.shift.copy()
        engine.predict(source[16])
        np.testing.assert_array_equal(engine.shift, before)
        target = engine.transform(p.matrix_at_decision(source[16], "causal")[None])
        z = engine.pca.transform(target)[:, :16]
        shifted = engine.pca.transform(target + shift)[:, :16]
        clf = engine.evals[0][2]
        intercept_delta = (shift @ engine.pca.components_[:16].T @ clf.coef_.T).item()
        np.testing.assert_allclose(
            clf.decision_function(z) + intercept_delta,
            clf.decision_function(shifted),
            atol=1e-10,
        )

    def test_short_secondary_suffix_preserves_primary_score(self):
        labels = self.b.labels[:30]
        preds = [{name: [int(y), int(y)] for name, _, _ in p.MODELS} for y in labels]
        rows = p.score(preds, np.ones(len(labels)), labels, "causal")
        for r in rows:
            if r["first_trial"] == 33:
                self.assertEqual(r["reason"], "missing_test_class")
            else:
                self.assertEqual(r["shifted"], 100.0)
                self.assertEqual(r["delta_pp"], 0.0)

    def test_cosine_uses_matched_axes_and_only_the_scored_suffix(self):
        y = np.array([1, 2, 1, 2])
        source = np.array([[2.0, 0.0], [0.0, 0.0], [2.0, 1.0], [0.0, 1.0]])
        prefix = np.full((p.K, 2), 1e3)
        labels = np.r_[np.ones(p.K), y]

        def similarity(target):
            return p.contrast_cosine(source, y, np.vstack([prefix, target]), labels)

        self.assertAlmostEqual(similarity(3 * source + 17), 1.0)
        self.assertAlmostEqual(similarity(-source), -1.0)
        self.assertAlmostEqual(similarity(source[:, ::-1]), 0.0)
        self.assertIsNone(similarity(np.ones_like(source)))
        self.assertIsNone(
            p.contrast_cosine(source, y, np.vstack([prefix, source[:3]]), labels[:-1])
        )

    def test_graph(self):
        points, var = p.map_points(self.a, self.b)
        self.assertEqual(len(points), 4)
        self.assertTrue(0 < var.sum() <= 1.00001)
        self.assertEqual(points[5, 2].shape, (7, 2))
        v2 = p.Session(self.b.x * 1.1, self.b.labels, self.b.runs, self.b.channels, {})
        more, w = p.map_points(self.a, v2)
        np.testing.assert_allclose(var, w)
        np.testing.assert_allclose(points[3, 1], more[3, 1])

    def test_contrast_and_baseline(self):
        markers = p.markers(self.a, 3)
        for row in markers:
            if (
                row["baseline"] == "primary"
                and row["block"] == "all"
                and row["roi"] == "central"
            ):
                self.assertGreater(row["L_db"], 0)
                self.assertLess(row["contra_db"], 0)
        x = np.tile(self.b.x[:, :, :1000], (1, 1, 4))
        x[:, :, 2750:3750] = x[:, :, 500:1500]
        for row in p.markers(
            p.Session(x, self.b.labels, self.b.runs, self.b.channels, {}), 5
        ):
            if row["baseline"] == "primary":
                self.assertAlmostEqual(row["contra_db"], 0)
                self.assertAlmostEqual(row["ipsi_db"], 0)

    def test_future_and_reset(self):
        for mode in ("closed", "causal"):
            engine = p.Replay(self.a, mode)
            x = self.b.x[:45]
            pred, _ = p.stream(engine, x)
            shift = engine.shift.copy()
            self.assertTrue(np.linalg.norm(shift) > 1e-8)
            changed = x.copy()
            changed[23:] = changed[23:] * 4.0
            pred2, _ = p.stream(engine, changed)
            self.assertEqual(pred[:23], pred2[:23])
            np.testing.assert_allclose(engine.shift, shift)
            self.assertEqual(pred, p.stream(engine, x)[0])
            self.assertTrue(all(v[0] == v[1] for r in pred[:16] for v in r.values()))
            # Changing the scoring labels must leave the already-recorded output alone.
            before = repr(pred)
            p.score(pred, np.ones(len(x)), self.b.labels[:45], mode)
            p.score(pred, np.ones(len(x)), 3 - self.b.labels[:45], mode)
            self.assertEqual(repr(pred), before)
            with self.assertRaises(ValueError):
                engine.predict(x[0, :, :3999])

    def test_mat_boundary(self):
        b = self.b
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            n = 60
            data, clock = np.empty(n, object), np.empty(n, object)
            td = np.empty(
                n,
                dtype=[
                    (k, "f8")
                    for k in (
                        "runnumber",
                        "resultind",
                        "triallength",
                        "tasknumber",
                        "targetnumber",
                        "artifact",
                        "result",
                    )
                ],
            )
            for i in range(n):
                data[i] = np.pad(b.x[i], ((0, 0), (0, 600)))
                clock[i] = np.arange(4600) - 2000
                td[i] = (i // 10 + 1, 4301, 0.3, 1, b.labels[i], 0, i % 2)
            payload = {
                "data": data,
                "time": clock,
                "TrialData": td,
                "SRATE": 1000,
                "chaninfo": {"label": np.array(b.channels, object), "noisechan": []},
            }
            fn = root / "S1_Session_5.mat"
            savemat(fn, {"BCI": payload})
            x = p.load_session(root, 1, 5)
            for i in range(n):
                data[i][:, 4000:] = np.nan
            td["artifact"] = 1
            td["resultind"] = 0
            td["triallength"] = 5
            td["result"] = np.nan
            td["targetnumber"] = 3 - td["targetnumber"]
            payload["chaninfo"]["noisechan"] = [1, 2]
            savemat(fn, {"BCI": payload})
            y = p.load_session(root, 1, 5)
            np.testing.assert_array_equal(x.x, y.x)
            self.assertTrue((y.labels == 3 - x.labels).all())
            self.assertEqual(len(y.x), n)
            for mode in ("closed", "causal"):
                engine = p.Replay(x, mode)
                self.assertEqual(p.stream(engine, x.x)[0], p.stream(engine, y.x)[0])
            for day in [1, 2, 4, 6, 7, 9, 11]:
                with self.assertRaises(ValueError):
                    p.load_session(root, 1, day)
