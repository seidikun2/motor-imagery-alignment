"""Resumable sweep, common test suffix and held-out visit boundaries."""

import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io import savemat
from test_study import task_fixture, trials
from threadpoolctl import threadpool_limits

from mi_alignment import overnight, profiles, stieger, study
from mi_alignment.__main__ import main
from mi_alignment.report import read_csv


def setUpModule():
    limiter = threadpool_limits(limits=1)
    unittest.addModuleCleanup(limiter.restore_original_limits)


class Overnight(unittest.TestCase):
    def test_auxiliary_failure_keeps_horizontal_profile(self):
        crops, names = study.synthetic(2, 5)
        x, y, runs = crops["LR"]
        baseline = profiles.measure(x, names, y, runs)
        crops["UD"][0][:] = 0
        errors = {}
        expanded = study.prepare(crops, names, errors=errors)
        self.assertIn("UD_5-35", errors)
        self.assertNotIn("UD", expanded)
        for k, v in profiles.measure_trials(expanded["LR"]).items():
            self.assertAlmostEqual(v, baseline[k])

    def test_budget_and_fit_isolation(self):
        a, b = trials(41), trials(42)
        # Six sensors provide 21 tangent coordinates, enough to tune PCA16.
        rng = np.random.default_rng(42)
        for t in (a, b):
            x = rng.normal(size=(len(t.y), 6, 9))
            t.cov[study.REF] = x @ x.transpose(0, 2, 1)

        def run():
            with patch.object(study, "classifier", wraps=study.classifier) as fit:
                rows = list(
                    study.evaluate(
                        a,
                        b,
                        "LR",
                        study.REF,
                        {},
                        budgets=overnight.BUDGETS,
                        tuned_dims=overnight.TUNED_DIMS,
                    )
                )
            return [r for r in rows if "ba_pct" in r], fit.call_args_list

        rows, fits = run()
        self.assertEqual({r["test_start"] for r in rows}, {32})
        self.assertEqual({r["budget"] for r in rows}, {8, 16, 32})
        self.assertEqual({r["decoder"] for r in rows}, set(study.DECODERS))
        self.assertEqual(
            {r["k"] for r in rows if r["selection"] == "tuned"}, {"8", "16"}
        )
        b.y[32:] = 3 - b.y[32:]
        b.cov[study.REF][32:] *= 5
        after, changed = run()
        for u, v in zip(fits, changed, strict=True):
            np.testing.assert_allclose(u.args[1], v.args[1])
            np.testing.assert_array_equal(u.args[2], v.args[2])
        for before, later in zip(rows, after, strict=True):
            for key in ("gamma", "turn_deg", "C", "source_validation_pct"):
                self.assertEqual(before.get(key), later.get(key))

    def test_source_contrast_matches_the_same_people(self):
        rows = [
            {
                "participant": pid,
                "source": source,
                "target": 5,
                "task": "LR",
                "profile": "5-35",
                "k": "16",
                "selection": "fixed",
                "decoder": "lr",
                "method": "translation",
                "budget": 16,
                "ba_pct": score,
            }
            for pid, source, score in [
                ("a", 1, 63),
                ("a", 3, 71),
                ("b", 3, 52),
                ("c", 1, 82),
            ]
        ]
        delta = next(
            r
            for r in overnight.transfer_stats(rows)
            if r["contrast"] == "minus_source1"
        )
        self.assertEqual(delta["participants"], 1)
        self.assertEqual(delta["estimate"], 8)

    def test_controlled_restart_and_file_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Stieger"
            root.mkdir()
            out = Path(tmp) / "one.zip"
            for day in (3, 5):
                savemat(root / f"S1_Session_{day}.mat", {"BCI": task_fixture(day)})
            for day in range(6, 12):
                (root / f"S1_Session_{day}.mat").touch()
            cmd = [
                "--overnight",
                "--stieger",
                str(root),
                "--limit",
                "1",
                "--output",
                str(out),
            ]
            with (
                patch.object(
                    stieger, "session_path", wraps=stieger.session_path
                ) as paths,
                patch.object(stieger, "loadmat", wraps=stieger.loadmat) as reader,
            ):
                with (
                    patch.object(
                        overnight, "transfer_stats", side_effect=KeyboardInterrupt
                    ),
                    self.assertRaises(KeyboardInterrupt),
                ):
                    main(cmd)
                self.assertFalse(out.exists())
                self.assertEqual(
                    len(list(out.with_suffix(".parts").glob("*.json.gz"))), 1
                )
                main(cmd)
                main(cmd)
                self.assertEqual(reader.call_count, 2)
                self.assertEqual(
                    {c.args[2] for c in paths.call_args_list}, {1, 2, 3, 4, 5}
                )
            self.assertEqual(overnight.verify(out)["participants"], 1)
            with zipfile.ZipFile(out) as z:
                m = json.loads(z.read("manifest.json"))
                self.assertEqual(m["mode"], "overnight")
                self.assertNotIn(str(root), str(m))
                self.assertEqual(m["validation_sessions"], list(range(7, 12)))
                rows = [r for r in read_csv(z, "transfer.csv") if r["ba_pct"]]
                self.assertEqual({r["task"] for r in rows}, {"LR", "UD", "2D"})
                self.assertEqual({r["source"] for r in rows}, {"3"})
                self.assertEqual(
                    {r["method"] for r in rows if r["task"] == "2D"},
                    {"identity", "translation"},
                )
                self.assertEqual({r["profile"] for r in rows}, set(study.PIPELINES))
                self.assertEqual(len(rows), m["overnight"]["scored_transfer_rows"])
                sessions = read_csv(z, "sessions.csv")
                within = read_csv(z, "within.csv")
                for d in (3, 5):
                    measured = next(
                        r
                        for r in within
                        if r["session"] == str(d)
                        and r["profile"] == "5-35"
                        and r["k"] == "16"
                        and r["decoder"] == "lr"
                    )
                    self.assertAlmostEqual(
                        float(measured["ba_pct"]),
                        float(sessions[d - 1]["bacc_pca16_pct"]),
                    )
            (root / "S1_Session_7.mat").write_bytes(b"reserved")
            with patch.object(overnight, "participant", side_effect=AssertionError):
                main(cmd)
            (root / "S1_Session_5.mat").write_bytes(b"changed")
            with self.assertRaisesRegex(SystemExit, "Different report"):
                main(cmd)

    def test_corrupt_checkpoint_recomputes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "P001-key.json.gz").write_bytes(b"incomplete")
            with patch.object(
                overnight, "participant", return_value={"audit": []}
            ) as run:
                for _ in range(2):
                    self.assertEqual(
                        overnight.part(folder, None, 1, "key", False), {"audit": []}
                    )
                run.assert_called_once()

    def test_conflicting_inputs(self):
        for args in (
            ["--profiles", "--simulate"],
            ["--longitudinal", "--simulate"],
            ["--investigate", "--simulate"],
            ["--data", "."],
        ):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                main(["--overnight", *args])
