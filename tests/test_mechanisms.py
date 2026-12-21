"""Temporal and subject isolation, matched ablations and S5 calibration."""

import io
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io import savemat
from sklearn.covariance import oas
from test_study import task_fixture
from threadpoolctl import threadpool_limits

from mi_alignment import mechanism_report, replay, replay_report, stieger, study
from mi_alignment import mechanism_stats as stats
from mi_alignment import mechanisms as m
from mi_alignment.__main__ import main
from mi_alignment.report import read_csv


def setUpModule():
    limiter = threadpool_limits(limits=1)
    unittest.addModuleCleanup(limiter.restore_original_limits)


class Calibration(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(55)
        self.a = rng.normal(size=(54, 23))
        self.y = np.tile([1, 2], 27)
        self.a[:, 0] += self.y * 2
        self.b = rng.normal(size=(54, 23)) * np.linspace(1, 3, 23) + 0.75

    def test_threshold_equivalence_is_linear_only(self):
        for name in ("lr", "rbf_svm"):
            clf = study.classifier(name, self.a, self.y)
            result, info = m.decide(
                clf, self.a, self.b[:16], self.b[16:], linear=name == "lr"
            )
            difference = result["translation"].margin - result["threshold"].margin
            self.assertAlmostEqual(np.max(abs(difference)), info["max_margin_error"])
            if name == "lr":
                self.assertLess(info["max_margin_error"], 1e-10)
                self.assertEqual(info["prediction_disagreements"], 0)
                offset = self.a.mean(0) - self.b[:16].mean(0)
                self.assertAlmostEqual(info["score_shift"], offset @ clf.coef_[0])
                self.assertAlmostEqual(
                    m._score(result["raw"], self.y[16:])["auc"],
                    m._score(result["threshold"], self.y[16:])["auc"],
                )
            else:
                self.assertGreater(info["max_margin_error"], 0.01)

    def test_coral_maps_regularized_covariance_with_small_prefix(self):
        x, z = self.a[:, :16], self.b[:16, :16]
        whitening, _ = m._sqrt_cov(z, inverse=True)
        coloring, _ = m._sqrt_cov(x)
        transform = whitening @ coloring
        np.testing.assert_allclose(
            transform.T @ oas(z)[0] @ transform, oas(x)[0], atol=1e-10
        )
        clf = study.classifier("lr", x, self.y)
        result, info = m.decide(clf, x, np.ones_like(z), z, shape=True)
        self.assertNotIn("coral", result)
        self.assertIn("coral_missing", info)

    def test_predictions_invariant_to_future_and_calibration_labels(self):
        changed = self.b.copy()
        changed[38:] *= -20
        original = m.alignment(self.a, self.b, self.y)
        now = m.alignment(self.a, changed, self.y)
        for (name, k, results, _), (other, budget, alt, _) in zip(
            original, now, strict=True
        ):
            self.assertEqual((name, k), (other, budget))
            for key in results:
                np.testing.assert_allclose(
                    results[key].margin[: 38 - k], alt[key].margin[: 38 - k], atol=1e-10
                )
        labels = self.y.copy()
        labels[:16] = 3 - labels[:16]
        first, _ = m.score_alignment(original, self.y)
        second, _ = m.score_alignment(original, labels)
        self.assertEqual(first, second)
        suffix = [r for r in first if r["first_trial"] == 33 and r["method"] == "raw"]
        self.assertEqual([r["budget"] for r in suffix], [16, 32])
        self.assertEqual([r["n_test"] for r in suffix], [22, 22])
        self.assertEqual(suffix[0]["bacc"], suffix[1]["bacc"])

    def test_s3_forecast_fits_early_runs_only(self):
        rng = np.random.default_rng(45)
        x = rng.normal(size=(54, 7, 20))
        cov = x @ x.transpose(0, 2, 1)
        runs = np.repeat([4, 5, 6, 10, 11, 12], 9)
        with patch.object(
            m.model, "tangent_coordinates", wraps=m.model.tangent_coordinates
        ) as fit:
            r = m.forecast(cov, self.y, runs)
            np.testing.assert_array_equal(fit.call_args.args[0], cov[:27])
        self.assertEqual((r["n_train"], r["n_test"]), (27, 11))
        labels = self.y.copy()
        labels[27:43] = 3 - labels[27:43]
        alt = m.forecast(cov, labels, runs)
        self.assertEqual(r["forecast_pct"], alt["forecast_pct"])
        self.assertEqual(r["cosine_s3"], alt["cosine_s3"])
        labels[43:] = 1
        self.assertIsNone(m.forecast(cov, labels, runs)["forecast_pct"])


class Features(unittest.TestCase):
    def test_erd_and_correlation_controls(self):
        day = replay.demo(3)
        x = day.x[:8]
        alt = x.copy()
        alt[:, 0, 2750:3750] *= 2
        db = m._erd(x, [0, 1])
        more = m._erd(alt, [0, 1])
        for key in ("primary", "alternate"):
            np.testing.assert_allclose(
                more[key][:, 0] - db[key][:, 0], 20 * np.log10(2)
            )
            np.testing.assert_allclose(more[key][:, 1], db[key][:, 1])
        power, corr = m._relations(x)
        scaled = x.copy()
        scaled[:, 0] *= 3
        p2, c2 = m._relations(scaled)
        np.testing.assert_allclose(corr, c2, atol=1e-12)
        np.testing.assert_allclose(p2[:, 0] - power[:, 0], 2 * np.log(3))
        self.assertEqual(corr.shape, (8, 28))

    def test_ablation_recomputes_after_omission_and_never_fits_s5(self):
        day = replay.demo(3)
        x = day.x[:24]
        other = day.x[24:44]

        def collect(a, b):
            return dict(
                m.representations(a, b, day.channels, m._windows(a), m._windows(b))
            )

        original = collect(x, other)
        changed = other.copy()
        changed[-1] *= 12
        alt = collect(x, changed)
        self.assertEqual(len(original), 20)
        self.assertTrue(set(m.BANK).issubset(original))
        for name, (a, b) in original.items():
            np.testing.assert_allclose(alt[name][0], a, atol=1e-10)
            np.testing.assert_allclose(alt[name][1][:-1], b[:-1], atol=1e-10)
        changed = other.copy()
        changed[:, :2] *= 4
        # Only compute the central controls and the first sensor omission.
        for name, (_, z) in m.representations(
            x, changed, day.channels, m._windows(x), m._windows(changed)
        ):
            if name == "omit_central":
                np.testing.assert_allclose(z, original[name][1], atol=1e-10)
                break
        else:
            self.fail("central omission missing")

    def test_aligned_reference_matches_existing_sequential_replay(self):
        source, target = replay.demo(3), replay.demo(5)
        a, b = m._tangent(m._oas(m._windows(source.x)), m._oas(m._windows(target.x)))
        trials = m.alignment(a, b, source.labels)
        engine = replay.Replay(source, "causal")
        original, _ = replay.stream(engine, target.x)
        for name, budget, decisions, _ in trials:
            if budget != 16:
                continue
            for i, method in enumerate(["raw", "translation"]):
                np.testing.assert_array_equal(
                    decisions[method].predicted, [row[name][i] for row in original[16:]]
                )


class Reports(unittest.TestCase):
    def test_missing_endpoint_and_prespecified_families(self):
        rows = [
            {
                "forecast_pct": i if i else None,
                "target_pct": i + 40,
                "translation_gain": 2 * i,
                "central_vs_posterior": i - 1,
                "coral_increment": 0.0,
            }
            for i in range(5)
        ]
        records = stats.contrasts(rows)
        self.assertEqual([r["n"] for r in records[:3]], [4, 5, 5])
        self.assertAlmostEqual(records[0]["estimate"], 1)
        self.assertEqual([r["family_size"] for r in records[:11]], [3] * 3 + [8] * 8)
        self.assertIsNone(records[3]["p"])
        self.assertTrue(all(r["p"] is None for r in records[11:]))

    def test_run_isolation_recovery_privacy_and_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "external"
            root.mkdir()
            for d in (3, 5):
                savemat(root / f"S1_Session_{d}.mat", {"BCI": task_fixture(d)})
            for d in (1, 2, 4, 6, 7, 9, 11):
                (root / f"S1_Session_{d}.mat").write_bytes(b"forbidden")
            (root / "S2_Session_5.mat").touch()
            out = Path(tmp) / "new.zip"
            args = [
                "--mechanisms",
                "--stieger",
                str(root),
                "--limit",
                "2",
                "--output",
                str(out),
            ]
            events = []

            def record(name, fn):
                def wrapper(*args, **kwargs):
                    events.append(args[-1] if name == "load" else name)
                    return fn(*args, **kwargs)

                return wrapper

            with (
                patch.object(
                    stieger, "session_path", wraps=stieger.session_path
                ) as paths,
                patch.object(
                    replay,
                    "load_session",
                    side_effect=record("load", replay.load_session),
                ),
                patch.object(m, "forecast", side_effect=record("forecast", m.forecast)),
            ):
                with (
                    patch.object(
                        mechanism_report, "summarize", side_effect=KeyboardInterrupt
                    ),
                    self.assertRaises(KeyboardInterrupt),
                ):
                    main(args)
                self.assertFalse(out.exists())
                main(args)
                (root / "S1_Session_7.mat").write_bytes(b"still reserved")
                main(args)
                self.assertEqual(events, [3, "forecast", 5])
                self.assertEqual({c.args[2] for c in paths.call_args_list}, {3, 5})
            meta = replay_report.verify(out, mode="mechanisms")
            self.assertEqual(meta["participants"], ["P001"])
            self.assertEqual(meta["missing_sessions"], {"P002": [3]})
            self.assertFalse(meta["target_labels_for_calibration"])
            self.assertEqual(meta["validation_sessions"], [7, 8, 9, 10, 11])
            with zipfile.ZipFile(out) as z:
                for name in z.namelist():
                    self.assertNotIn(b"external/", z.read(name))
                    self.assertNotIn(str(root).encode(), z.read(name))
                for stem in ("primary", "alignment", "features", "source"):
                    for ext in ("pdf", "svg", "png"):
                        self.assertGreater(len(z.read(f"figures/{stem}.{ext}")), 500)
                self.assertEqual(len(read_csv(z, "ablations.csv")), 40)
                self.assertEqual(len(read_csv(z, "alignment.csv")), 18)
                self.assertEqual(len(read_csv(z, "paired.csv")), 1)
                self.assertTrue(
                    all(r["p"] == "" for r in read_csv(z, "statistics.csv"))
                )
                self.assertNotIn("local_trials.csv", z.namelist())
            with self.assertRaises(ValueError):
                replay_report.verify(out)
            (root / "S1_Session_5.mat").touch()
            with self.assertRaisesRegex(SystemExit, "Different report"):
                main(args)

    def test_cli_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for d in [3, 5]:
                (root / f"S1_Session_{d}.mat").touch()
            with patch.object(replay_report, "run_replay") as run:
                main(["--simulate", "--stieger", tmp, "--mechanisms"])
                self.assertEqual(
                    [c.args[:3] for c in run.call_args_list],
                    [
                        (Path("results/stieger/mechanisms-simulation.zip"), None, 6),
                        (Path("results/stieger/mechanisms.zip"), root, 62),
                    ],
                )
                self.assertTrue(
                    all(c.kwargs == {"mode": "mechanisms"} for c in run.call_args_list)
                )
            for args in [
                ["--data", tmp],
                ["--s3-s5", "--simulate"],
                ["--stieger", tmp, "--output", str(root / "oops.zip")],
            ]:
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main(["--mechanisms", *args])
