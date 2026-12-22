"""Deployment boundaries and numerical checks for the shared beta model."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from mi_alignment import mechanisms, replay, stieger
from mi_alignment import transfer as t
from mi_alignment import transfer_report as report
from mi_alignment import transfer_stats as stats
from mi_alignment.__main__ import main
from mi_alignment.report import read_csv


def setUpModule():
    limiter = threadpool_limits(limits=1)
    unittest.addModuleCleanup(limiter.restore_original_limits)


def small(day, person):
    b = replay.demo(day, person)
    return replay.Session(
        b.x[:32], b.labels[:32], b.runs[:32], b.channels, {"retained": 32}
    )


class Transfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.b = small(3, 1), small(5, 2)
        with patch.object(t, "contexts", return_value={"LR": cls.a}):
            cls.record = t.train_day(None, 1, day=3)
        cls.source = t.combine({3: cls.record})

    def test_external_axis_excludes_all_visits_and_equalizes_donors(self):
        def record(v):
            return {"channels": ["C3", "C4"], "directions": {"beta": v}}

        sources = {
            1: t.combine({1: record([-1, 0]), 4: record([0, -1])}),
            2: t.combine({1: record([1, 0]), 2: record([1, 0]), 4: record([1, 0])}),
            3: t.combine({3: record([0, 1])}),
        }

        def collective():
            return t.templates(t.donors_for(sources, 1, ["C3", "C4"]))["beta"]

        np.testing.assert_allclose(collective(), np.ones(2) / np.sqrt(2))
        sources[1].directions["beta"][:] = 200
        np.testing.assert_allclose(collective(), np.ones(2) / np.sqrt(2))
        with self.assertRaises(ValueError):
            t.combine({5: record([0, 1])})
        with self.assertRaises(ValueError):
            t.train_day(None, 1, day=5)

    def test_benchmark_reproduces_previous_translated_beta_model(self):
        def old_cov(s):
            return mechanisms._oas(mechanisms._windows(s.x, t.FILTERS["beta"]))

        a, b = old_cov(self.a), old_cov(self.b)
        z = mechanisms._reduce(*mechanisms._tangent(a, b))
        old = mechanisms.ablations([("beta", z)], self.a.labels)["beta"][1][1]
        new = t._anchor_scores(self.source.anchor, b)
        np.testing.assert_allclose(new, old.margin, atol=1e-9)

    def test_future_and_omitted_electrodes_cannot_change_predictions(self):
        def predict(x):
            return t.predict(x, self.b.channels, self.source.directions, self.source)

        a, ts, _ = predict(self.b.x)
        x = self.b.x.copy()
        x[23:, 0] *= 50
        b, other, _ = predict(x)
        for key in a:
            np.testing.assert_allclose(a[key][: 23 - t.K], b[key][: 23 - t.K])
        np.testing.assert_allclose(ts[: 23 - t.K], other[: 23 - t.K])
        np.testing.assert_allclose(a["omit_four"], b["omit_four"])
        x = self.b.x.copy()
        x[:, :, 2000:] *= 20
        c, _, _ = predict(x)
        np.testing.assert_allclose(a["pre"], c["pre"])

    def test_2d_mask_follows_all_target_prefix(self):
        q = self.b
        labels = np.r_[np.tile([3, 4], 8), np.tile([1, 2, 3, 4], 4)]
        ctx = replay.Session(q.x, labels, q.runs, q.channels, q.counts)
        with patch.object(t, "contexts", return_value={"LR": q, "2D": ctx}):
            result = t.evaluate(None, 2, sources={1: self.source})
        self.assertEqual(result["donors"], [1])
        self.assertEqual(result["local"]["2D"]["y"], [1, 2] * 4)
        scores = result["scores"]
        self.assertFalse(any(r["method"] in ("personal", "hybrid") for r in scores))
        by_task = {r["task"]: r for r in scores if r["method"] == "beta"}
        self.assertEqual(by_task["2D"]["n_test"], 8)
        np.testing.assert_allclose(
            result["local"]["2D"]["margins"],
            np.asarray(result["local"]["LR"]["margins"])[np.isin(labels[16:], [1, 2])],
        )
        self.assertEqual(len(result["temporal"]), 2 * 7 * 7)

    def test_residual_correlation_removes_run_and_hand(self):
        a = np.tile([-1.0, 1], 4)
        y = np.repeat([1, 2, 1, 2], 2)
        run = np.repeat([1, 2], 4)
        self.assertAlmostEqual(t._within_corr(a + 30 * run, 2 * a - 10 * y, y, run), 1)
        self.assertIsNone(t._within_corr(a, y.astype(float), y, run))

    def test_bootstrap_refits_nonself_mean_before_mixing(self):
        src = {
            i: t.Source([], {"beta": v}, None, (3,)) for i, v in enumerate(np.eye(3))
        }
        x = np.array([[1, -2, 1], [-1, 1, -1.5], [1, 1, -2], [-1, -1, 1]])
        y = np.array([1, 2, 1, 2])
        local = {"y": y, "personal": x[:, 0], "margins": x[:, 1:]}
        targets = {0: {"donors": [1, 2], "local": {"LR": local}}}
        counts = np.array([[1, 1, 1], [2, 1, 0], [1, 0, 2], [3, 0, 0]])
        ans = stats._draws(src, targets, counts, [0, 1, 2])
        self.assertEqual(len(ans["shared_lr"]), 3)

        def ba(scores):
            return 100 * ((scores > 0) == (y == 2)).mean()

        for i, k in enumerate(counts[:-1]):
            axis = t._unit(np.array([0, *k[1:]], float))
            self.assertAlmostEqual(ans["shared_lr"][i], ba(x @ axis) - 50)
            self.assertAlmostEqual(
                ans["hybrid_gain"][i], ba(x @ axis + x[:, 0]) - ba(x[:, 0])
            )
        targets[0]["donors"] = [0, 1]
        with self.assertRaisesRegex(ValueError, "leakage"):
            stats._draws(src, targets, counts, [0, 1, 2])


class Report(unittest.TestCase):
    def test_isolation_incomplete_histories_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            root.mkdir()
            path = Path(tmp) / "transfer.zip"
            for person, days in [(1, [1, 5, 7]), (2, [2, 3, 4]), (3, [5, 9, 11])]:
                for d in days:
                    (root / f"S{person}_Session_{d}.mat").touch()
            order = []

            def load(root, person, day):
                order.append((person, day))
                return {"LR": small(day, person)}

            original = stieger.session_path

            def safe(root, p, d, **kwargs):
                self.assertIn(d, (1, 2, 3, 4, 5))
                return original(root, p, d, **kwargs)

            with (
                patch.object(t, "contexts", side_effect=load),
                patch.object(stieger, "session_path", side_effect=safe),
                patch("mi_alignment.transfer_figures.figures", return_value={}),
                patch.object(stats.stats, "BOOTSTRAPS", 500),
            ):
                with (
                    patch.object(t, "evaluate", side_effect=KeyboardInterrupt),
                    self.assertRaises(KeyboardInterrupt),
                ):
                    report.run_transfer(path, root, 3, False)
                self.assertFalse(path.exists())
                report.run_transfer(path, root, 3, False)
                (root / "S1_Session_7.mat").write_bytes(b"reserved")
                report.run_transfer(path, root, 3, False)
                self.assertEqual(
                    order, [(1, 1), (2, 2), (2, 3), (2, 4), (1, 5), (3, 5)]
                )
            info = report.verify(path)
            self.assertEqual(info["sources"], ["P001", "P002"])
            self.assertEqual(info["participants"], ["P001", "P003"])
            with ZipFile(path) as z:
                self.assertEqual(read_csv(z, "folds.csv")[0]["donors"], "P002")
                self.assertEqual(read_csv(z, "statistics.csv")[1]["n"], "0")
                for name in z.namelist():
                    self.assertNotIn(str(root).encode(), z.read(name))
                    self.assertNotIn(b"margins", z.read(name))

    def test_cli_guards_and_separate_reports(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()):
            root = Path(tmp)
            for args in (
                ["--data", tmp],
                ["--stieger", tmp],
                ["--simulate", "--s3-s5"],
            ):
                with self.assertRaises(SystemExit):
                    main(["--transfer", *args])
            for i in [1, 2]:
                for d in [3, 5]:
                    (root / f"S{i}_Session_{d}.mat").touch()
            with patch.object(report, "run_transfer") as run:
                main(["--transfer", "--simulate", "--stieger", tmp])
                self.assertEqual(
                    [c.args[0].name for c in run.call_args_list],
                    ["transfer-simulation.zip", "transfer.zip"],
                )
                self.assertEqual(run.call_args.args[2], 62)
