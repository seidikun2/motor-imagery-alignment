"""Stieger development invariants on generated MAT and covariance fixtures."""

import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from scipy.io import loadmat, savemat
from sklearn.svm import SVC
from test_stieger import fixture
from threadpoolctl import threadpool_limits

from mi_alignment import stieger, study, study_report
from mi_alignment.__main__ import main
from mi_alignment.data import Unavailable
from mi_alignment.protocol import participant
from mi_alignment.report import read_csv


def setUpModule():
    limiter = threadpool_limits(limits=1)
    unittest.addModuleCleanup(limiter.restore_original_limits)


def task_fixture(day):
    bci = fixture(day, n=144)
    td = bci["TrialData"]
    for i in range(len(td)):
        run = i // 8
        task = run // 3 % 3 + 1
        td[i]["runnumber"] = run + 1
        td[i]["tasknumber"] = task
        td[i]["targetnumber"] = stieger.CLASSES[stieger.TASKS[task]][
            i % len(stieger.CLASSES[stieger.TASKS[task]])
        ]
    return bci


def trials(seed):
    rng = np.random.default_rng(seed)
    matrices = rng.normal(size=(48, 5, 8))
    return study.Trials(
        {study.REF: matrices @ matrices.transpose(0, 2, 1)},
        np.tile([1, 2], 24),
        np.repeat([1, 2, 3, 10, 11, 12], 8),
        {},
    )


class Study(unittest.TestCase):
    def test_binary_rotation_geometry(self):
        points = np.array([[1.0, 0.0], [-1.0, 0.0], [2.0, 0.0], [-2.0, 0.0]])
        prefix = points[:, ::-1] + 4
        labels = np.array([1, 2, 1, 2])
        for method, expected, angle in (
            ("half", np.sqrt(0.5) * np.ones(2), 45),
            ("rotation", [1.0, 0.0], 90),
        ):
            z, info = study.align(
                points, labels, prefix, labels, prefix, (1, 2), method
            )
            assert_allclose(z[0], expected, atol=1e-12)
            assert_allclose(z @ z.T, points @ points.T)
            self.assertAlmostEqual(info["turn_deg"], angle)
        a, _ = study.align(
            points, labels, prefix, labels, prefix, (1, 2), "translation"
        )
        b, _ = study.align(
            points, labels, prefix, labels * 0, prefix, (1, 2), "translation"
        )
        assert_allclose(a, b)
        with self.assertRaisesRegex(Unavailable, "antiparallel"):
            study.align(points, labels, -points, labels, prefix, (1, 2), "half")
        with self.assertRaisesRegex(Unavailable, "insufficient_class"):
            study.align(points, labels, prefix, labels * 0, prefix, (1, 2), "rotation")

    def test_four_class_balanced_accuracy_and_geometry(self):
        y = np.array([1, 1, 1, 2, 3, 4])
        scores = study.scores(y, np.ones_like(y), (1, 2, 3, 4))
        self.assertEqual(scores["ba_pct"], 25)
        self.assertEqual(scores["predicted_classes"], 1)
        self.assertEqual(scores["rest"], 0)
        with self.assertRaisesRegex(Unavailable, "missing_test"):
            study.scores(y[:-1], y[:-1], (1, 2, 3, 4))
        x = np.repeat(np.eye(4), 2, axis=0)
        labels = np.repeat([1, 2, 3, 4], 2)
        cos = study.contrast_cosines(x, labels, x + 7, labels, (1, 2, 3, 4))
        self.assertEqual(len(cos), 6)
        assert_allclose(list(cos.values()), 1)
        with self.assertRaises(ValueError):
            study.align(x, labels, x, labels, x, (1, 2, 3, 4), "rotation")

    def test_rbf_recovers_nonlinear_control(self):
        # Equally weighted XOR corners have identical class means.
        x = np.tile([[1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]], (6, 1))
        y = np.tile([1, 1, 2, 2], 6)
        probe = x[:4] * 0.85
        rbf = study.classifier("rbf_svm", x, y)
        linear = study.classifier("lr", x, y)
        self.assertEqual(study.scores(y[:4], rbf.predict(probe), (1, 2))["ba_pct"], 100)
        self.assertEqual(
            study.scores(y[:4], linear.predict(probe), (1, 2))["ba_pct"], 50
        )

    def test_scale_and_forward_validation(self):
        a = trials(12)
        x = a.cov[study.REF][:, 0, :]
        rbf = study.classifier("rbf_svm", x, a.y)
        default = SVC(kernel="rbf", gamma="scale").fit(x, a.y)
        assert_allclose(rbf.decision_function(x), default.decision_function(x))
        with patch.object(
            study, "tangent_coordinates", wraps=study.tangent_coordinates
        ) as fit:
            result = study.tune(a, (1, 2))
            self.assertEqual(set(result), set(study.DECODERS))
            self.assertEqual(fit.call_count, 1)
            assert_allclose(fit.call_args.args[0], a.cov[study.REF][:24])
        a.runs = a.runs[::-1]
        with self.assertRaisesRegex(Unavailable, "six_ordered"):
            study.tune(a, (1, 2))

    def test_test_suffix_does_not_change_fits(self):
        def run(change):
            a, b = trials(13), trials(14)
            if change:
                b.cov[study.REF][16:] *= 10
                b.y[16:] = 3 - b.y[16:]
            with patch.object(study, "classifier", wraps=study.classifier) as fit:
                rows = list(study.evaluate(a, b, "LR", study.REF, {}))
                inputs = [call.args for call in fit.call_args_list]
            selected = [
                (r["decoder"], r["C"], r.get("gamma"), r.get("turn_deg"))
                for r in rows
                if "decoder" in r
            ]
            return inputs, selected

        fits1, selected1 = run(False)
        fits2, selected2 = run(True)
        self.assertEqual(selected1, selected2)
        for args1, args2 in zip(fits1, fits2, strict=True):
            self.assertEqual(args1[0], args2[0])
            for v, w in zip(args1[1:], args2[1:], strict=True):
                assert_allclose(v, w)

    def test_physiology_and_pairing(self):
        y = np.array([1, 2, 3, 4])
        power = {
            "C3_mu": np.array([2.0, 3.0, 1.0, 2.0]),
            "C4_mu": np.array([4.0, 2.0, 3.0, 6.0]),
            "C3_beta": np.zeros(4),
            "C4_beta": np.zeros(4),
        }
        signals = study.physiology(study.Trials({}, y, None, power), 0)
        self.assertEqual(signals["mu_lateral"], 3.0)
        self.assertEqual(signals["mu_bilateral"], 2.0)
        groups = {
            study_report.ANCHOR: {"a": 53.0, "b": 80.0},
            study_report.CONTROL: {"a": 55.0, "c": 25.0},
        }
        result = study_report.primary(groups)
        self.assertEqual(result["estimate"], -2.0)
        self.assertEqual(result["participants"], 1)
        self.assertNotIn("ci_low", result)
        self.assertEqual(result["worse_people"], 1)

    def test_independent_tasks_and_invalid_codes(self):
        with tempfile.TemporaryDirectory() as t:
            bci = task_fixture(1)
            td = bci["TrialData"]
            td["targetnumber"][24] = 1
            td["artifact"][49] = 1
            td["result"][:] = np.nan
            savemat(Path(t) / "S1_Session_1.mat", {"BCI": bci})
            audit = []
            crops, _ = stieger.read_crops(t, 1, 1, audit=audit, tasks=(1, 2, 3))
            self.assertEqual(audit[0]["task_target_counts"]["2/1"], 1)
            details = audit[0]["tasks"]
            self.assertEqual(details["UD"]["excluded"]["invalid_ud_target"], 1)
            self.assertEqual(details["2D"]["artifact_by_class"], {"left": 1})
            self.assertEqual(details["LR"]["kept_duration_below_2s"], 48)
            self.assertEqual(crops["LR"][1][:4].tolist(), [1, 2, 1, 2])
            self.assertEqual(crops["UD"][1][:3].tolist(), [4, 3, 4])
            self.assertEqual(crops["2D"][1][:3].tolist(), [1, 3, 4])
            self.assertEqual(
                details["LR"]["run_counts"], {i: 8 for i in (1, 2, 3, 10, 11, 12)}
            )

    def test_end_to_end_and_legacy_s3(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / "sessions"
            root.mkdir()
            out = Path(t) / "test.zip"
            for day in (1, 3):
                savemat(root / f"S1_Session_{day}.mat", {"BCI": task_fixture(day)})
            for day in (2, 4, 5, 7, 9, 11):
                (root / f"S1_Session_{day}.mat").touch()
            args = [
                "--stieger",
                str(root),
                "--limit",
                "1",
                "--investigate",
                "--output",
                str(out),
            ]
            with patch.object(stieger, "loadmat", wraps=loadmat) as reader:
                main(args)
            self.assertEqual(
                [x.args[0].name for x in reader.call_args_list],
                ["S1_Session_1.mat", "S1_Session_3.mat"],
            )
            self.assertEqual(study_report.verify(out)["participants"], 1)
            with zipfile.ZipFile(out) as z:
                m = json.loads(z.read("manifest.json"))
                self.assertEqual(m["reserved"], list(range(5, 12)))
                self.assertNotIn(str(root), str(m))
                cells = study_report.group(read_csv(z, "sessions.csv"))
                self.assertEqual({k[0] for k in cells}, {"LR", "UD", "2D", study.CROSS})
                self.assertEqual(
                    {k[-1] for k in cells if k[0] == "2D"}, {"identity", "translation"}
                )
                self.assertEqual({k[1] for k in cells}, set(study.PIPELINES))
                self.assertIn(
                    ("LR", "5-35", "8", "tuned", "rbf_svm", "translation"), cells
                )
                diag = read_csv(z, "diagnostics.csv")
                self.assertEqual(
                    [row["test_n_left"] for row in diag if row["task"] == study.CROSS],
                    ["4"],
                )

            def load(p, d):
                if d != 3 and d != 1:
                    raise Unavailable("missing_mat")
                return stieger.read_day(root, p, d, audit=[])

            legacy = participant(1, load, prepared_hz=200)
            matched = 0
            for r in legacy:
                if (
                    r["k"] == "8"
                    and r["budget"] == 16
                    and r["suffix"] == "own"
                    and r["session"] == 3
                    and r["method"] != "target_lr"
                ):
                    key = ("LR", "5-35", "8", "fixed", "lr", r["method"])
                    self.assertAlmostEqual(cells[key]["P001"], r["ba_pct"])
                    matched += 1
            self.assertEqual(matched, 3)

    def test_no_pairs_and_invalid_options(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / "empty"
            root.mkdir()
            (root / "S1_Session_1.mat").touch()
            out = Path(t) / "missing.zip"
            args = [
                "--investigate",
                "--stieger",
                str(root),
                "--limit",
                "1",
                "--output",
                str(out),
            ]
            with self.assertRaisesRegex(SystemExit, "No primary pairs"):
                main(args)
            self.assertEqual(study_report.verify(out)["participants"], 0)
            for args2 in (args, ["--investigate", "--data", str(root)]):
                with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                    main(args2)
            for day in (2, 4, 5, 7):
                with self.assertRaises(ValueError):
                    study.load(root, 1, day, [])

    def test_combined_job_paths(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / "data"
            root.mkdir()
            (root / "S1_Session_1.mat").touch()
            out = Path(t) / "new.zip"
            with patch.object(study_report, "investigate") as run:
                main(
                    [
                        "--investigate",
                        "--stieger",
                        str(root),
                        "--simulate",
                        "--output",
                        str(out),
                    ]
                )
                self.assertEqual(
                    run.call_args_list[0].args,
                    (out.with_stem("new-simulation"), None, 6, False),
                )
                self.assertEqual(run.call_args_list[1].args, (out, root, 62, False))
