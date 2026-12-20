"""Checks of the longitudinal estimands and Stieger development boundary."""

import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from scipy.io import loadmat, savemat
from test_study import task_fixture
from threadpoolctl import threadpool_limits

from mi_alignment import profiles, stieger, study
from mi_alignment.__main__ import main
from mi_alignment.data import Unavailable
from mi_alignment.report import read_csv


def setUpModule():
    limiter = threadpool_limits(limits=1)
    unittest.addModuleCleanup(limiter.restore_original_limits)


class Profiles(unittest.TestCase):
    def test_outcomes_per_run_missing_and_unexpected(self):
        def trial(run, result, task=1):
            return SimpleNamespace(
                tasknumber=task, runnumber=run, result=result, artifact=1
            )

        trials = [
            trial(1, 1),
            trial(1, 1),
            trial(2, 0),
            trial(2, np.nan),
            trial(3, 0),
            trial(4, 1),
            trial(5, 1),
            trial(6, 0),
            trial(9, 8, 2),
        ]
        summary = stieger.cursor_summary(trials)
        self.assertAlmostEqual(summary["cursor_pct"], 50.0)
        self.assertAlmostEqual(summary["late_cursor_pct"], 200 / 3)
        self.assertEqual(summary["cursor_valid"], 7)
        self.assertEqual(summary["cursor_missing"], 1)
        for extra in (trial(6, 99), trial(2, 0), trial(7, 1)):
            self.assertNotIn("cursor_pct", stieger.cursor_summary([*trials, extra]))
        trials[0].result = trials[1].result = np.nan
        self.assertEqual(
            stieger.cursor_summary(trials)["cursor_reason"], "run_without_valid_result"
        )

    def test_signed_contrasts(self):
        y = np.tile([1, 1, 2, 2], 2)
        early = np.arange(len(y)) < 4
        cov = np.stack([np.diag([np.exp(float(label == 1)), 1.0]) for label in y])
        self.assertAlmostEqual(profiles.geometry(cov, y, early)["separation"], 1)
        y[~early] = 3 - y[~early]
        g = profiles.geometry(cov, y, early)
        self.assertAlmostEqual(g["separation"], -1)
        self.assertAlmostEqual(g["block_cosine"], -1)
        cov[~early] = np.eye(2)
        self.assertNotIn("block_cosine", profiles.geometry(cov, y, early))
        cov[-1, 0, 0] = 0
        with self.assertRaises(Unavailable):
            profiles.geometry(cov, y, early)

    def test_late_block_cannot_change_training(self):
        crops, names = study.synthetic(1, 1)
        x, y, runs = crops["LR"]

        def measure():
            with patch.object(study, "classifier", wraps=study.classifier) as fit:
                metrics = profiles.measure(x, names, y, runs)
                return metrics, [c.args[1:3] for c in fit.call_args_list]

        first, train1 = measure()
        x[runs >= 3, 0] *= 3
        y[runs >= 3] = 3 - y[runs >= 3]
        second, train2 = measure()
        self.assertEqual([x.shape[1] for x, _ in train1], [36, 4, 8, 16])
        for (x1, y1), (x2, y2) in zip(train1, train2, strict=True):
            assert_allclose(x1, x2)
            assert_allclose(y1, y2)
        for k, metric in profiles.PCA_METRICS.items():
            self.assertTrue(0 <= first[metric] <= 100)
            self.assertEqual(first[f"retained_pca{k}"], second[f"retained_pca{k}"])
        self.assertLess(first["retained_pca4"], first["retained_pca8"])
        self.assertLess(first["retained_pca8"], first["retained_pca16"])
        self.assertEqual(first["early_beta_lateral"], second["early_beta_lateral"])
        self.assertNotEqual(first["beta_lateral"], second["beta_lateral"])
        with self.assertRaisesRegex(Unavailable, "six_ordered"):
            profiles.measure(x, names, y, runs[::-1])
        y[runs < 3] = 1
        with self.assertRaisesRegex(Unavailable, "insufficient_class"):
            profiles.measure(x, names, y, runs)

    def test_missing_sessions_and_reversals(self):
        rows = [
            {"participant": "P001", "session": d, "cursor_pct": v}
            for d, v in ((1, 60), (3, 80), (4, 60))
        ]
        rows.append({"participant": "P002", "session": 3, "cursor_pct": 100})
        grouped = list(profiles.series(rows))
        a, b = [
            r for r in profiles.trajectories(grouped) if r["metric"] == "cursor_pct"
        ]
        self.assertEqual(a["change"], 0)
        self.assertEqual(a["span"], 20)
        self.assertTrue(a["direction_reversal"])
        self.assertAlmostEqual(
            a["slope_per_session"], np.polyfit([1, 3, 4], [60, 80, 60], 1)[0]
        )
        self.assertNotIn("change", b)
        changes, _ = profiles.summarize(grouped)
        self.assertEqual(changes[0]["participants"], 1)
        self.assertEqual(changes[0]["estimate"], 20)
        self.assertNotIn("ci_low", changes[0])
        with self.assertRaises(ValueError):
            list(profiles.series(rows + [rows[0]]))
        with self.assertRaises(ValueError):
            list(profiles.series([{"participant": "P001", "session": 5}]))

    def test_paired_changes_and_constant_predictor(self):
        rows = []
        for i in range(10):
            for d in (1, 3):
                rows.append(
                    {
                        "participant": str(i),
                        "session": d,
                        "cursor_pct": i * (d - 1),
                        "bacc_pct": 50 + i * (d - 1),
                        "separation": -i * (d - 1),
                        "sensors": "X",
                        "mu_lateral": 1,
                    }
                )
        rows.append({"participant": "extra", "session": 1, "cursor_pct": 99})
        changes, corr = profiles.summarize(list(profiles.series(rows)))
        self.assertEqual(changes[0]["median"], 9)
        self.assertEqual(changes[0]["participants"], 10)
        self.assertEqual(corr[0]["participants"], 10)
        self.assertAlmostEqual(corr[0]["rho"], -1)
        self.assertNotIn("rho", corr[1])
        self.assertAlmostEqual(
            next(r for r in corr if r["metric_change"] == "bacc_pct")["rho"], 1
        )
        rows[0]["sensors"] = "Y"
        self.assertEqual(
            profiles.summarize(list(profiles.series(rows)))[1][0]["participants"], 9
        )

    def test_cli_development_only_no_s1_needed(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "profiles.zip"
            root = Path(folder) / "MAT"
            root.mkdir()
            for day in (2, 4):
                bci = task_fixture(day)
                bci["TrialData"]["result"][:] = int(day == 4)
                savemat(root / f"S1_Session_{day}.mat", {"BCI": bci})
            (root / "S1_Session_5.mat").touch()
            args = [
                "--stieger",
                str(root),
                "--profiles",
                "--limit",
                "1",
                "--output",
                str(out),
            ]
            with patch.object(stieger, "loadmat", wraps=loadmat) as reader:
                main(args)
            self.assertEqual(
                [call.args[0].name for call in reader.call_args_list],
                ["S1_Session_2.mat", "S1_Session_4.mat"],
            )
            estimates = profiles.verify(out)
            cursor = [r for r in estimates if r["metric"] == "cursor_pct"]
            self.assertEqual(cursor[0]["participants"], 0)
            self.assertEqual(cursor[1]["estimate"], 100.0)
            with zipfile.ZipFile(out) as z:
                m = json.loads(z.read("manifest.json"))
                self.assertEqual(m["reserved"], list(range(5, 12)))
                self.assertNotIn(str(root), str(m))
                rows = read_csv(z, "sessions.csv")
                self.assertEqual(rows[0]["eeg_reason"], "missing_mat")
                self.assertEqual(rows[1]["early_n"], "24")
                self.assertEqual(rows[1]["late_n"], "24")
                self.assertEqual(rows[3]["cursor_valid"], "48")
                self.assertTrue(rows[3]["bacc_pct"])
            for options in (
                args,
                args + ["--investigate"],
                ["--data", str(root), "--profiles"],
            ):
                with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                    main(options)
