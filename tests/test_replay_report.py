"""Paired inference, S3/S5 isolation, recovery and scientific figure exports."""

import io
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io import savemat
from scipy.stats import spearmanr
from test_study import task_fixture
from threadpoolctl import threadpool_limits

from mi_alignment import replay, replay_report, replay_stats, stieger
from mi_alignment.__main__ import main
from mi_alignment.report import read_csv


def setUpModule():
    limiter = threadpool_limits(limits=1)
    unittest.addModuleCleanup(limiter.restore_original_limits)


class Inference(unittest.TestCase):
    def test_exact_tests_and_missing_participants(self):
        r = replay_stats.estimate("rho", [1, 2, 3, 4, 50], "rho", y=[4, 3, 2, 1, None])
        self.assertEqual(r["n"], 4)
        self.assertAlmostEqual(r["estimate"], -1)
        self.assertEqual(r["permutations"], 24)
        self.assertAlmostEqual(r["p"], 2 / 24)
        self.assertTrue(r["exact"])
        r = replay_stats.estimate("gain", [1, 2, None, 3, 4], "pp")
        self.assertAlmostEqual(r["estimate"], 2.5)
        self.assertAlmostEqual(r["p"], 2 / 16)
        self.assertEqual(r["boot_valid"], replay_stats.BOOTSTRAPS)
        self.assertLess(r["lo"], r["estimate"])
        self.assertGreater(r["hi"], r["estimate"])
        self.assertEqual(replay_stats.estimate("same", [0] * 6, "pp")["p"], 1)
        self.assertIsNone(replay_stats.estimate("tiny", [1, 2], "pp")["p"])
        self.assertIsNone(
            replay_stats.estimate("tied", [1] * 4, "rho", y=range(4))["p"]
        )

    def test_seeded_permutation_and_average_ranks(self):
        x = [0, 1, 1, 1, 2, 2, 3, 4, 5, 5]
        y = [1, 4, 4, 2, 3, 6, 9, 10, 8, 7]
        first = replay_stats.estimate("rho", x, "rho", y=y)
        self.assertFalse(first["exact"])
        self.assertEqual(first["permutations"], replay_stats.PERMUTATIONS)
        self.assertAlmostEqual(first["estimate"], spearmanr(x, y).statistic)
        self.assertEqual(first, replay_stats.estimate("rho", x, "rho", y=y))
        self.assertGreater(first["p"], 0)

    def test_holm_includes_unavailable_and_preserves_order(self):
        rows = [{"p": p, "p_holm": None} for p in [0.03, 0.01, None, 0.034]]
        replay_stats.holm(rows, "set")
        self.assertIsNone(rows[2]["p_holm"])
        np.testing.assert_allclose(
            [rows[i]["p_holm"] for i in [0, 1, 3]], [0.09, 0.04, 0.09]
        )
        self.assertTrue(all(r["family_size"] == 4 for r in rows))

    def test_cosine_summary_ignores_missing_and_keeps_zero(self):
        r = replay_stats.cosine_summary([None, 0, np.nan, -1, 0.5, 1])
        self.assertEqual((r["n"], r["positive"], r["negative"]), (4, 2, 1))
        self.assertEqual(r["median"], 0.25)
        self.assertLessEqual(r["lo"], r["median"])
        self.assertGreaterEqual(r["hi"], r["median"])
        self.assertEqual(r, replay_stats.cosine_summary([0, -1, 0.5, 1]))
        self.assertIsNone(replay_stats.cosine_summary([None])["median"])
        self.assertIsNone(replay_stats.cosine_summary([-1, 1])["lo"])

    def test_primary_indicators_are_not_duplicated_or_pooled(self):
        data = {
            "visits": [],
            "physiology": [],
            "readout": [],
            "replay": [],
            "geometry": [],
        }
        for i in range(4):
            pid = f"P{i}"
            data["geometry"].append({"participant": pid, "cos_right_left": i / 4})
            for d in [3, 5]:
                data["visits"].append(
                    {
                        "participant": pid,
                        "session": d,
                        "late_cursor_pct": 30 + i * d if i else None,
                    }
                )
                for region in replay_stats.REGIONS:
                    for band in replay.BANDS:
                        for hand in ("right", "left"):
                            data["physiology"].append(
                                {
                                    "participant": pid,
                                    "baseline": "primary",
                                    "block": "early",
                                    "roi": region,
                                    "band": band,
                                    "session": d,
                                    "hand": hand,
                                    "L_balanced_db": d * i,
                                }
                            )
            for omit in [1, 0]:
                data["readout"].append(
                    {
                        "participant": pid,
                        "band": "mu",
                        "roi": "central",
                        "omit_four": omit,
                        "fraction_reduced": 0.1 if omit else 0.99,
                    }
                )
            data["readout"].append(
                {
                    "participant": pid,
                    "band": "beta",
                    "roi": "central",
                    "omit_four": 1,
                    "fraction_reduced": -0.02,
                }
            )
            for cut in [1, 17, 33]:
                data["replay"].append(
                    {
                        "participant": pid,
                        "mode": "causal",
                        "model": "logistic16",
                        "first_trial": cut,
                        "delta_pp": cut - 16,
                        "unchanged": 40,
                        "shifted": 24 + cut,
                    }
                )
        rows = replay_stats.indicators(data)
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[1]["delta_L_central_mu"], 2)
        self.assertEqual(rows[1]["cos_right_left"], 0.25)
        stats = replay_stats.tests(rows)
        self.assertEqual([r["n"] for r in stats[:3]], [3, 4, 4])
        self.assertEqual([r["family_size"] for r in stats], [3] * 3 + [4] * 4)
        np.testing.assert_allclose([r["estimate"] for r in stats[:3]], [1, 10, 1])
        comparisons = replay_stats.context(rows, stats)
        self.assertEqual(len(comparisons), 8)
        self.assertEqual(sum(r["primary"] for r in comparisons), 2)
        for primary, plot in zip(stats[:2], comparisons[:2], strict=True):
            for key in ["n", "estimate", "lo", "hi"]:
                self.assertEqual(primary[key], plot[key])
        self.assertEqual(comparisons[3]["estimate"], -2)
        self.assertEqual(comparisons[5]["n"], 0)
        self.assertIsNone(comparisons[5]["estimate"])
        self.assertFalse(any("p" in r for r in comparisons))


class Integration(unittest.TestCase):
    def test_only_s3_s5_resume_and_privacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "external MAT"
            root.mkdir()
            path = Path(tmp) / "study.zip"
            for day in [3, 5]:
                savemat(root / f"S1_Session_{day}.mat", {"BCI": task_fixture(day)})
            for day in (1, 2, 4, 6, 7, 9, 11):
                (root / f"S1_Session_{day}.mat").touch()
            (root / "S2_Session_3.mat").touch()
            args = [
                "--s3-s5",
                "--stieger",
                str(root),
                "--limit",
                "2",
                "--output",
                str(path),
            ]
            with (
                patch.object(
                    stieger, "session_path", wraps=stieger.session_path
                ) as paths,
                patch.object(replay, "loadmat", wraps=replay.loadmat) as reader,
            ):
                with (
                    patch.object(
                        replay_report, "_summarize", side_effect=KeyboardInterrupt
                    ),
                    self.assertRaises(KeyboardInterrupt),
                ):
                    main(args)
                self.assertFalse(path.exists())
                main(args)
                (root / "S1_Session_7.mat").write_bytes(b"reserved")
                main(args)
                self.assertEqual({c.args[2] for c in paths.call_args_list}, {3, 5})
                self.assertEqual(
                    [c.args[0].name for c in reader.call_args_list],
                    ["S1_Session_3.mat", "S1_Session_5.mat"],
                )
            manifest = replay_report.verify(path)
            self.assertEqual(manifest["sessions"], [3, 5])
            self.assertEqual(manifest["participants"], ["P001"])
            self.assertEqual(manifest["validation_sessions"], [7, 8, 9, 10, 11])
            self.assertEqual(manifest["missing_sessions"], {"P002": [5]})
            with zipfile.ZipFile(path) as archive:
                self.assertEqual(len(read_csv(archive, "replay.csv")), 18)
                self.assertEqual(len(read_csv(archive, "readout.csv")), 8)
                self.assertEqual(len(read_csv(archive, "projection.csv")), 28)
                (indicators,) = read_csv(archive, "indicators.csv")
                (geometry,) = read_csv(archive, "geometry.csv")
                self.assertEqual(geometry["participant"], "P001")
                self.assertEqual(
                    (geometry["source"], geometry["target"], geometry["first_trial"]),
                    ("3", "5", "17"),
                )
                self.assertEqual(
                    indicators["cos_right_left"], geometry["cos_right_left"]
                )
                self.assertTrue(-1 <= float(geometry["cos_right_left"]) <= 1)
                (summary,) = read_csv(archive, "cosine_summary.csv")
                self.assertEqual(summary["median"], geometry["cos_right_left"])
                self.assertEqual(summary["lo"], "")
                self.assertEqual(len(read_csv(archive, "context.csv")), 8)
                self.assertEqual(len(read_csv(archive, "statistics.csv")), 7)
                self.assertTrue(
                    all(r["p"] == "" for r in read_csv(archive, "statistics.csv"))
                )
                for name in archive.namelist():
                    self.assertNotIn("local_trials", name)
                    self.assertNotIn(bytes(str(root), "utf-8"), archive.read(name))
                for stem in ["primary", "lateralization", "geometry"]:
                    for ext in ["pdf", "png", "svg"]:
                        self.assertGreater(
                            len(archive.read(f"figures/{stem}.{ext}")), 500
                        )
            local = path.with_suffix(".parts") / manifest["signature"][:16]
            self.assertTrue((local / "P001.pdf").is_file())
            self.assertTrue((local / "P001_local_trials.csv").is_file())
            (root / "S1_Session_5.mat").touch()
            with self.assertRaisesRegex(SystemExit, "Different report"):
                main(args)

    def test_input_guards_and_separate_simulation(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            root = folder / "data"
            root.mkdir()
            for day in [3, 5]:
                (root / f"S1_Session_{day}.mat").touch()
            for args in [
                ["--data", str(root)],
                ["--overnight", "--simulate"],
                ["--stieger", str(root), "--output", str(root / "bad.zip")],
            ]:
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main(["--s3-s5", *args])
            with patch.object(replay_report, "run_replay") as run:
                main(["--s3-s5", "--simulate", "--stieger", str(root)])
                self.assertEqual(
                    run.call_args_list[0].args,
                    (Path("results/stieger/s3-s5-simulation.zip"), None, 6, False),
                )
                self.assertEqual(
                    run.call_args_list[1].args,
                    (Path("results/stieger/s3-s5.zip"), root, 62, False),
                )
