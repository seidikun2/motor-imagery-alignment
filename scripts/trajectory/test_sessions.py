"""Integration with generated EEG. No private WAP project or measurements."""

import gzip
import json
import runpy
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import measures
import native
import numpy as np
import pairing
import pandas as pd
import quality
import sessions
import stream
import trajectory_report
from threadpoolctl import threadpool_limits

HERE = Path(__file__).parent
checkpoint = runpy.run_path(str(HERE.parent / "validation" / "__main__.py"))[
    "checkpoint"
]
SITE = quality.DATASET


def recording(seed, n=40):
    rng = np.random.default_rng(seed)
    y = rng.permutation(np.arange(n) % 2)
    epochs = rng.normal(size=(3, n, 14, 200))
    epochs[0, y == 1, 4] *= 1.6
    cues = list(zip(np.arange(n) * 1000, 769 + y, strict=True))
    info = {"sfreq_hz": 200}
    x = stream._features(info, cues, *epochs, np.arange(n) * 5.0 + 4.0)
    return x


def item(token, task, start, day="2025-01-01", n=40):
    return {
        "token": token,
        "task": task,
        "date": day,
        "subject": "synthetic-private",
        "path": Path(token),
        "start": start,
        "end": start + 2,
        "raw_cues": n,
        "left": n // 2,
        "right": n - n // 2,
        "complete": n == 40,
        "wap_positions": list(range(n)),
        "wap_review": 0,
        "wap_absolute_kept": n,
        "status": "checked",
        "muscle_report": "unknown",
        "sfreq_hz": 200,
        "minimum_per_leg": 10,
    }


class Sessions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(threadpool_limits(limits=1))
        cls.train = recording(1)
        cls.test = recording(2)

    def setUp(self):
        self.trn = item("train", "Trn2", 0)
        self.bar = item("test", "BarTrn1", 8)
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        for name, x in (("train", self.train), ("test", self.test)):
            np.savez(self.folder / (name + ".npz"), **x)

    def replay(self, items):
        return sessions.replay(
            items,
            self.folder,
            {("synthetic-private", "2025-01-01"): 72.0},
            None,
            Counter(),
        )

    def test_intersection_and_no_fit_on_feedback(self):
        self.bar["wap_positions"].remove(9)
        t = quality.arrays(self.folder, self.bar)
        fit = sessions.calibrate(self.trn, self.train, 0)

        def run(x):
            return sessions.evaluate(self.trn, self.bar, self.train, x, fit, None, None)

        a = run(t)
        b = run({**t, "y": 1 - t["y"]})
        self.assertEqual(a["trial_log"]["scores"], b["trial_log"]["scores"])
        self.assertEqual(a["tests"], 39)
        self.assertNotIn(9, a["trial_log"]["test"])
        self.assertAlmostEqual(a["refit"] + b["refit"], 100)
        self.assertAlmostEqual(a["miss"] + a["wrong"] + a["command"], 100)
        self.assertEqual(a["calibration_s"], 199)
        self.assertEqual(a["prefix8_s"], 39)
        self.assertIn("fbcsp", a)
        self.assertNotIn("frozen_side", a)
        with self.assertRaisesRegex(native.Rejected, "repeated_epoch"):
            run(self.train)

    def test_repeat_and_failed_final_complete(self):
        extra = item("unknown", "Trn1", 3, n=9)
        rows, records = self.replay([self.trn, extra, self.bar])
        self.assertEqual(rows[0]["recorded_pct"], 72)
        self.assertEqual(records[2]["selected_run"], 1)
        extra.update(complete=True, raw_cues=40, status="repaired_channels")
        rows, records = self.replay([self.trn, extra, self.bar])
        self.assertFalse(rows)
        self.assertEqual(records[2]["pair"], "training_qc")

    def test_native_quality_and_minimum_after_intersection(self):
        x = deepcopy(self.test)
        x["ptp"][:11] *= 100
        np.savez(self.folder / "test.npz", **x)
        rows, records = self.replay([self.trn, self.bar])
        self.assertFalse(rows)
        self.assertEqual(records[-1]["pair"], "low_native_retention")
        small = item("test", "BarTrn1", 8, n=20)
        small["wap_positions"].remove(3)
        np.savez(self.folder / "test.npz", **recording(9, 20))
        rows, records = self.replay([self.trn, small])
        self.assertFalse(rows)
        self.assertEqual(records[-1]["pair"], "insufficient_bar_per_side")
        data = measures.tables(rows, records, {SITE: Counter()}, [])
        self.assertEqual(data["retention_check"].tests.iloc[0], 19)
        self.assertTrue(data["qc_over_time"].tested_kept.isna().all())

    def test_day_weights_and_opportunities(self):
        extra = item("extra", "BarTrn2", 15)
        later = "2025-01-02"
        np.savez(self.folder / "extra.npz", **recording(8))
        np.savez(self.folder / "next.npz", **recording(9))
        np.savez(self.folder / "last.npz", **recording(10))
        self.bar["wap_positions"].remove(9)
        rows, records = self.replay(
            [
                self.trn,
                self.bar,
                extra,
                item("next", "Trn1", 0, later),
                item("last", "BarTrn1", 8, later),
            ]
        )
        self.assertEqual(len(rows), 3)
        self.assertNotIn("recorded_pct", rows[0])
        self.assertIn("previous_trn_cosine", rows[2])
        self.assertIn("frozen_side", rows[2])
        for r, v in zip(rows, [20, 40, 90], strict=True):
            r["refit"] = v
        tables = measures.tables(rows, records, {SITE: Counter()}, [])
        self.assertEqual(tables["profiles"].blocks.tolist(), [2])
        self.assertEqual(tables["trajectories"].phase_pairs.tolist(), [79, 40])
        p = tables["performance"].set_index("model")
        self.assertEqual(p.loc["refit", "mean"], 60)
        self.assertEqual(p.loc["refit", "tests"], 119)
        self.assertEqual(p.loc["all_opportunities_pct", "tests"], 120)
        self.assertEqual(p.loc["negative_refit", "blocks"], 0)

    def test_cache_identity_unreadable_cues_and_retries(self):
        path = self.folder / "signal.gdf"
        path.write_bytes(b"fixture")
        (self.folder / "trajectory.parts").mkdir()
        old = deepcopy(self.trn)
        old["start"], old["end"] = 0, 1
        new = dict(self.trn, path=path, conflict=False, start=2, end=4)
        checks = {"status": "no_cues", "complete": False, "event_digest": "no_cues"}
        wap = {"status": "no_timed_windows", "event_digest": "40_cues"}
        identity = {"native_session": "v1", "wap_qc": "w1", "minimum_per_leg": 10}
        counts = Counter()
        with (
            patch.object(stream, "read", return_value=(checks, {})) as read,
            patch.object(quality, "_wap", return_value=(wap, {})),
        ):
            for _ in range(2):
                quality.inspect(
                    [new], {}, identity, self.folder, checkpoint, counts, {}
                )
                self.assertIsNone(new["complete"])
                self.assertIsNone(pairing.select([new, self.bar, old])[0][1])
            self.assertEqual(read.call_count, 1)
            self.assertEqual((counts["reused"], counts["wap_reused"]), (1, 1))
            path.write_bytes(b"changed")
            quality.inspect([new], {}, identity, self.folder, checkpoint, counts, {})
            self.assertEqual(read.call_count, 2)

    def test_malformed_native_checkpoint(self):
        for field, value in [
            ("position", np.arange(40, dtype=np.uint32)[::-1]),
            ("position", np.arange(40) - 1),
            ("window_end_s", np.full(40, np.nan)),
            ("bank", self.train["bank"][:, :2]),
            ("eeg", self.train["eeg"][:, :7]),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                quality._validate({**self.train, field: value})

    def test_missing_marker_cannot_change_association_on_matched_blocks(self):
        rows = []
        for person in range(3):
            for day, marker in enumerate([8, 2, 5, 3, 7, 6, 1, 4]):
                key = {"dataset": SITE, "person": person, "day": day}
                rows.extend(
                    [
                        {**key, "refit": 30 + marker / 2, "mu_db": marker},
                        {**key, "refit": 100 - marker},
                    ]
                )
        data = measures._same_day(pd.DataFrame(rows)).set_index("contrast")
        self.assertAlmostEqual(data.loc["mu_db", "estimate"], 1)
        self.assertEqual(data.loc["mu_db", "blocks"], 24)

    def test_archive_contains_no_local_keys(self):
        rows, records = self.replay([self.trn, self.bar])
        (self.folder / "trajectory.parts").mkdir()

        def render(dest, tables, identifier):
            for fig in trajectory_report.pages(tables, lambda en, pt: pt):
                fig.canvas.draw()

        self.assertEqual(
            measures.publish(
                self.folder, {}, rows, records, {SITE: Counter()}, [], render
            ),
            0,
        )
        with ZipFile(next(self.folder.glob("trajectory-*.zip"))) as archive:
            doc = archive.read("tables.json")
            self.assertNotIn(b"synthetic-private", doc)
            self.assertNotIn(b"2025-01-01", doc)
            self.assertNotIn(b'"token"', doc)
            self.assertIn("Results.xlsx", archive.namelist())
        with gzip.open(next(self.folder.glob("trajectory.parts/*.gz"))) as ledger:
            content = json.load(ledger)
            self.assertEqual(len(content["blocks"][0]["trial_log"]["test"]), 40)
