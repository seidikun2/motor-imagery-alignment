"""Follow-up invariants on local generated files and deterministic summaries."""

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
from scipy.io import loadmat, savemat
from test_study import task_fixture
from threadpoolctl import threadpool_limits

from mi_alignment import longitudinal as study
from mi_alignment import profiles, stieger
from mi_alignment.__main__ import main
from mi_alignment.report import read_csv


def setUpModule():
    limiter = threadpool_limits(limits=1)
    unittest.addModuleCleanup(limiter.restore_original_limits)


def observation(person, day, cursor, bacc, sensors="C3 C4"):
    return {
        "participant": person,
        "session": day,
        "sensors": sensors,
        "cursor_pct": cursor,
        study.PCA16: bacc,
        "bacc_pct": 100 - bacc,
        "bacc_pca4_pct": bacc,
        "bacc_full_pct": bacc,
    }


class FollowUp(unittest.TestCase):
    def test_explicit_opt_in_and_hard_stop(self):
        for d in (0, 5, 6, 7, 9, 11):
            with self.assertRaises(ValueError):
                stieger.session_path(".", 1, d)
        self.assertEqual(
            stieger.session_path(".", 1, 5, longitudinal=True).name, "S1_Session_5.mat"
        )
        with patch.object(stieger, "loadmat") as reader:
            for d in (0, 6, 7, 8, 9, 10, 11, 12):
                with self.assertRaises(ValueError):
                    stieger.read_crops(".", 1, d, longitudinal=True, audit=[])
            reader.assert_not_called()

    def test_run_denominators_durations_and_no_imputation(self):
        def trial(run, result, seconds, task=1):
            return SimpleNamespace(
                tasknumber=task,
                runnumber=run,
                triallength=seconds,
                result=result,
                artifact=1,
            )

        trials = [
            trial(1, 1, 1),
            trial(1, 1, 3),
            trial(1, [], 6),
            trial(1, np.nan, 6),
            trial(2, 0, np.nan),
            trial(3, 0, 2),
            trial(4, 1, 1),
            trial(5, 1, 2),
            trial(6, 0, 4),
            trial(7, 99, 4, task=2),
        ]
        runs = []
        result = stieger.cursor_summary(trials, runs=runs)
        self.assertEqual(len(runs), 6)
        self.assertEqual(runs[0]["empty_or_absent"], 1)
        self.assertEqual(runs[0]["nan"], 1)
        self.assertEqual(runs[0]["hit_mean_s"], 2)
        self.assertEqual(runs[0]["missing_mean_s"], 6)
        self.assertEqual(runs[1]["error_timed"], 0)
        self.assertNotIn("error_mean_s", runs[1])
        self.assertEqual(result["cursor_trials"], 9)
        self.assertEqual(result["cursor_hits"], 4)
        self.assertEqual(result["cursor_errors"], 3)
        self.assertEqual(result["cursor_missing"], 2)
        self.assertAlmostEqual(result["coverage_pct"], 700 / 9)
        self.assertAlmostEqual(result["hits_all_pct"], 400 / 9)
        self.assertEqual(result["cursor_pct"], 50)
        self.assertAlmostEqual(result["early_cursor_pct"], 100 / 3)
        self.assertAlmostEqual(result["late_cursor_pct"], 200 / 3)
        self.assertAlmostEqual(
            result["run_sd_pp"], np.std([100, 0, 0, 100, 100, 0], ddof=1)
        )
        invalid = stieger.cursor_summary([*trials, trial(6, -1, 2)], runs=[])
        self.assertNotIn("hits_all_pct", invalid)
        self.assertEqual(invalid["cursor_reason"], "unknown_result_codes")
        trials[4].result = np.nan
        empty = stieger.cursor_summary(trials, runs=[])
        self.assertNotIn("cursor_pct", empty)
        self.assertEqual(empty["cursor_reason"], "run_without_valid_result")
        self.assertAlmostEqual(empty["coverage_pct"], 600 / 9)

    def test_follow_up_independent_of_baseline_and_optional_days(self):
        rows = [
            observation(str(i), j, 50 + i * (j - 3), 70 - i * (j - 3))
            for i in range(1, 7)
            for j in (3, 5)
        ]
        rows[1].pop("bacc_pct")
        rows.extend(
            [
                observation("1", 2, 60, 40, "other"),
                observation("2", 1, 70, 50),
                observation("7", 3, 80, 40),
                observation("8", 5, 40, 50),
                observation("9", 3, 75, 60),
                observation("9", 5, 80, 70, "other"),
            ]
        )
        tables, primary = study.tables(rows)
        self.assertEqual(primary["pair"], "S5-S3")
        self.assertEqual(primary["participants"], 6)
        self.assertAlmostEqual(primary["rho"], -1)
        self.assertIn("ci_low", primary)
        self.assertTrue(
            all(r["participants"] == 5 for r in tables["matched_models.csv"])
        )
        self.assertEqual(tables["coverage.csv"][1]["s3_n"], 2)
        self.assertEqual(tables["coverage.csv"][1]["s3_mean"], 77.5)
        changes = [r for r in tables["changes.csv"] if r["metric"] == study.PCA16]
        self.assertEqual(changes[0]["participants"], 6)
        self.assertEqual(changes[0]["estimate"], -7)
        self.assertEqual(changes[0]["start_mean"], 70)
        self.assertEqual(changes[0]["end_mean"], 63)
        self.assertEqual(changes[2]["participants"], 1)
        self.assertEqual(changes[3]["participants"], 0)
        traj = next(
            r
            for r in tables["trajectories.csv"]
            if r["participant"] == "2" and r["metric"] == "cursor_pct"
        )
        self.assertEqual(traj["s3_minus_s1"], -20)
        self.assertEqual(traj["s5_minus_s3"], 4)
        self.assertEqual(traj["second_minus_first"], 24)
        self.assertTrue(traj["direction_reversal"])
        self.assertAlmostEqual(traj["slope_per_session"], -4)
        stages = next(r for r in tables["stages.csv"] if r["metric"] == "cursor_pct")
        self.assertEqual(stages["participants"], 1)
        self.assertEqual(stages["reversals"], 1)
        self.assertEqual(stages["second_minus_first"], 24)
        self.assertNotIn("ci_low", stages)
        # When only the cursor is constant, paired means remain available.
        fixed = [dict(r, cursor_pct=50) for r in rows]
        self.assertNotIn("rho", study.tables(fixed)[1])

    def test_cli_files_and_archive_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "Local Stieger"
            root.mkdir()
            out = Path(tmp) / "follow.zip"
            for day in (3, 5):
                mat = task_fixture(day)
                mat["TrialData"]["result"][:] = int(day == 5)
                savemat(root / f"S1_Session_{day}.mat", {"BCI": mat})
            for day in (6, 7, 8, 9, 10, 11):
                (root / f"S1_Session_{day}.mat").write_bytes(b"untouched")
            args = [
                "--longitudinal",
                "--stieger",
                str(root),
                "--limit",
                "1",
                "--output",
                str(out),
            ]
            original = stieger.session_path
            with (
                patch.object(stieger, "session_path", wraps=original) as paths,
                patch.object(stieger, "loadmat", wraps=loadmat) as reader,
            ):
                main(args)
            self.assertEqual(
                {call.args[2] for call in paths.call_args_list}, set(range(1, 6))
            )
            self.assertEqual(
                [call.args[0].name for call in reader.call_args_list],
                ["S1_Session_3.mat", "S1_Session_5.mat"],
            )
            self.assertEqual(study.verify(out)["participants"], 1)
            with zipfile.ZipFile(out) as z:
                m = json.loads(z.read("manifest.json"))
                self.assertEqual(m["reserved"], list(range(6, 12)))
                self.assertEqual(m["validation_sessions"], list(range(7, 12)))
                self.assertNotIn(str(root), str(m))
                self.assertNotIn("rho", m["primary"])
                self.assertEqual(len(read_csv(z, "runs.csv")), 12)
                sessions = read_csv(z, "sessions.csv")
                self.assertEqual(len(sessions), 5)
                self.assertEqual(sessions[0]["eeg_reason"], "missing_mat")
                self.assertEqual(sessions[4]["cursor_hits"], "48")
                self.assertTrue(sessions[4][study.PCA16])
                self.assertEqual(
                    read_csv(z, "individual_changes.csv")[0]["cursor_pct"], "100.0"
                )
            for invalid in [
                args,
                args + ["--profiles"],
                args + ["--investigate"],
                ["--longitudinal", "--data", str(root)],
                args + ["--output", str(root / "bad.zip")],
            ]:
                with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                    main(invalid)
            self.assertFalse((root / "bad.zip").exists())
            with self.assertRaises(ValueError):
                profiles.verify(out)

    def test_preflight_requires_same_subject_and_never_uses_s7(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ["S1_Session_3.mat", "S2_Session_5.mat", "S1_Session_7.mat"]:
                (Path(tmp) / name).touch()
            with (
                patch.object(stieger, "loadmat") as reader,
                self.assertRaises(SystemExit),
                redirect_stderr(io.StringIO()) as errors,
            ):
                main(["--stieger", tmp, "--longitudinal", "--simulate"])
            reader.assert_not_called()
            self.assertIn("both S3 and S5", errors.getvalue())

    def test_diagnostic_report_for_unusable_s5(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            root.mkdir()
            out = Path(tmp) / "diagnostics.zip"
            for d in (3, 5):
                (root / f"S1_Session_{d}.mat").write_bytes(b"not_mat")
            with self.assertRaisesRegex(SystemExit, "No valid S3/S5"):
                main(
                    [
                        "--longitudinal",
                        "--stieger",
                        str(root),
                        "--limit",
                        "1",
                        "--output",
                        str(out),
                    ]
                )
            self.assertEqual(study.verify(out)["participants"], 0)
            with zipfile.ZipFile(out) as z:
                self.assertFalse(read_csv(z, "runs.csv"))
                self.assertTrue(read_csv(z, "sessions.csv")[4]["eeg_reason"])


if __name__ == "__main__":
    unittest.main()
