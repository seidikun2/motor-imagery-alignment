"""Generated EEG only. Confirm matching, isolation, cache checks and effect directions."""

import json
import runpy
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import calibration as cal
import calibration_report as report
import native
import numpy as np
import pandas as pd
import prospective as protocol
from threadpoolctl import threadpool_limits

from mi_alignment.comparison import neural

cli = runpy.run_path(str(Path(__file__).with_name("__main__.py")))


def signals(seed, n=28):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    data = {
        "y": y,
        "position": np.arange(n) + 2,
        "repair": np.zeros(n, bool),
        "raw_cues": n + 2,
    }
    task = rng.normal(size=(n, 14, 200))
    return data, {"task": task, "fixation": task * 2}


def visit(seed):
    return cal.prepare(*signals(seed), {"sfreq_hz": 200})


def stamp(day, person="synthetic", site=protocol.BAR):
    return {"day": day, "dataset": site, "person": person, "token": f"test-{day}"}


def replay(source, target, day=2):
    return protocol.replay(
        (source, stamp(1, site=protocol.TRAIN)), target, stamp(day), lambda *_: ({}, {})
    )


class Calibration(unittest.TestCase):
    def setUp(self):
        self.enterContext(threadpool_limits(limits=1))
        self.source, self.target = visit(1), visit(2)

    def test_covariance_mapping_and_held_out_labels(self):
        x, t = self.source, self.target
        prior = x["cov"][cal.source_indices(x)]
        prefix = t["cov"][:8]
        np.testing.assert_allclose(
            cal.align(prior, prefix, prefix).mean(0), prior.mean(0), atol=1e-10
        )
        before = replay(x, t)
        protocol.verify(before)
        t["y"][8:] = 1 - t["y"][8:]
        after = replay(x, t)
        for key, z in before["scores"].items():
            np.testing.assert_allclose(z, after["scores"][key])
        for method in ("intercept", "center"):
            self.assertLess(
                np.ptp(
                    np.subtract(before["scores"]["fixed"], before["scores"][method])
                ),
                1e-9,
            )

    def test_no_later_samples_or_labels_in_earlier_predictions(self):
        data, epochs = signals(2)
        epochs["task"][-4:] *= 1e5
        after = cal.prepare(data, epochs, {"sfreq_hz": 200})
        self.assertEqual(len(after["y"]), 24)
        a, b = replay(self.source, self.target), replay(self.source, after)
        for key, z in a["scores"].items():
            np.testing.assert_allclose(z[:-4], b["scores"][key], atol=1e-9)
        np.testing.assert_allclose(
            a["from_start"]["score"][:-4], b["from_start"]["score"][:-4]
        )

    def test_budget_and_signed_power(self):
        data, epochs = signals(5)
        data["repair"][3] = True
        data["window_end_s"] = 2.5 + 8 * np.arange(len(data["y"]))
        t = cal.prepare(data, epochs, {"sfreq_hz": 200})
        t["calibration_s"] = np.asarray(t["calibration_s"])
        row = replay(self.source, t)
        self.assertIsInstance(row["calibration_s"], float)
        self.assertEqual(row["calibration_s"], 66.5)
        self.assertEqual(row["prefix"][-1] + 1, 11)
        for band in ("mu_db", "beta_db"):
            self.assertAlmostEqual(row["markers"][band], -10 * np.log10(4))
        epochs["fixation"][:] = np.nan
        miss = cal.prepare(data, epochs, {"sfreq_hz": 200})
        self.assertNotIn("mu_db", replay(self.source, miss)["markers"])

    def test_duplicate_epoch_and_invalid_scores(self):
        same = deepcopy(self.target)
        same["digests"][-1] = self.source["digests"][0]
        with self.assertRaises(native.Rejected):
            replay(self.source, same)
        for value in (np.nan, 1.0):
            row = replay(self.source, self.target)
            row["scores"]["eegnet"] = [value] * (
                len(row["ids"]) if np.isnan(value) else 1
            )
            with self.assertRaises(ValueError):
                protocol.verify(row)
        row = replay(self.source, self.target)
        row["from_start"]["score"] = [0.0]
        with self.assertRaises(ValueError):
            protocol.verify(row)
        errors = []
        with patch.object(cal, "eegnet", return_value=(np.zeros(1), 100)):
            scores, _ = cal.competitors(
                self.source,
                self.target,
                ["eegnet"],
                neural.Suite(),
                lambda name, _: errors.append(name),
            )
        self.assertEqual(errors, ["eegnet"])
        self.assertEqual(set(scores), {"fbcsp"})

    def test_order_and_identity(self):
        with self.assertRaises(ValueError):
            replay(self.source, self.target, 1)
        people = {}
        check = cli["check_identity"]
        check(people, stamp(1), {"subject": "a", "session": 1})
        with self.assertRaises(native.Rejected):
            check(people, stamp(2), {"subject": "b", "session": 2})
        check(people, stamp(2, "other"), {"subject": "b", "session": 2})

    def test_expanding_forecast(self):
        df = pd.DataFrame(
            {
                "person": "p",
                "day": range(10),
                "refit": np.arange(10) + 50.0,
                **{k: np.arange(10) for k in report.FEATURES},
            }
        )
        a = report.forecasts(df)
        self.assertEqual(list(a.day), [6, 7, 8, 9])
        df.loc[6:, report.FEATURES] = 50
        df.loc[7:, "refit"] = 10
        b = report.forecasts(df)
        pd.testing.assert_series_equal(a.iloc[0], b.iloc[0])

    def test_participant_weighting_and_holm_family(self):
        df = pd.DataFrame(
            {
                "dataset": protocol.BAR,
                "person": ["a", "a", "b", "c"],
                "day": [1, 2, 1, 1],
                "align": [80.0, 80.0, 40.0, 60.0],
                "center": 50.0,
                "fixed": 50.0,
                "refit": 60.0,
            }
        )
        effects, individuals = report.effects(df)
        result = effects.query("family=='alignment'").iloc[0]
        self.assertEqual((result.n, result.blocks, result.family_size), (3, 4, 1))
        self.assertAlmostEqual(result.estimate, 10.0)
        self.assertAlmostEqual(individuals.align_minus_center_pp.mean(), 10.0)
        self.assertEqual(effects.query("family=='calibration'").iloc[0].family_size, 5)

    def test_matched_days_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = {k: [] for k in (protocol.TRAIN, protocol.BAR)}
            for blocks in jobs.values():
                for day in (1, 2, 3):
                    blocks.append(("demo", day))

            def read(job, *args, **kwargs):
                day = job[1]
                site = next(s for s in jobs if any(j is job for j in jobs[s]))
                seed = day + (10 if site == protocol.BAR else 0)
                return (
                    {
                        "checks": {"sfreq_hz": 200},
                        "fingerprint": str(seed),
                        "subject": "hidden",
                        "session": day,
                    },
                    visit(seed),
                    str(seed),
                    False,
                )

            args = cli["arguments"](
                [
                    "--calibration",
                    "--datasets",
                    *jobs,
                    "--models",
                    "--results",
                    str(root),
                ]
            )
            with (
                patch.object(
                    protocol.sources, "inventory", return_value=(jobs, [], {}, [])
                ),
                patch.dict(cli["run"].__globals__, cached_native=read),
            ):
                for _ in range(2):
                    self.assertEqual(cli["run"](args), 0)
            archives = sorted(root.glob("calibration-*.zip"))
            self.assertEqual(len(archives), 2)
            ids = []
            for archive in archives:
                with ZipFile(archive) as z:
                    self.assertNotIn("ledger.json.gz", z.namelist())
                    self.assertTrue(
                        {"Report-PT.pdf", "Report-EN.pdf", "Methods.md", "Results.xlsx"}
                        <= set(z.namelist())
                    )
                    payload = z.read("tables.json")
                    self.assertNotIn(b"hidden", payload)
                    self.assertNotIn(b"demo", payload)
                    data = json.loads(payload)
                    ids.append(data["run"][0]["analysis_id"])
                    self.assertTrue(
                        all(c["paired_blocks"] == 2 for c in data["coverage"])
                    )
            self.assertEqual(ids[0], ids[1])
            self.assertTrue(all(c["models_reused"] == 2 for c in data["coverage"]))
