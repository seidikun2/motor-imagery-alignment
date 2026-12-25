"""EEG and privacy checks use only synthetic data and a temporary directory."""

import unittest
from collections import Counter
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import mne
import numpy as np
import pandas as pd

from mi_alignment.mi12 import analysis, recordings, report, screen, workflow


def recording():
    fs = recordings.FS
    samples = np.random.default_rng(42).normal(size=(14, 14 * 6 * fs))
    events = []
    for trial in range(14):
        t = 6 * trial + 2
        events.extend(
            [
                (t - 1.8, 768),
                (t - 1.5, 786),
                (t, 769 + trial % 2),
                (t + 1, 781),
                (t + 3, 800),
            ]
        )
        samples[:, (t - 1) * fs : t * fs] += 5 * np.sin(
            2 * np.pi * 10 * np.arange(fs) / fs
        )
    info = mne.create_info(recordings.CHANNELS, fs, "eeg")
    raw = mne.io.RawArray(samples * 1e-6, info, verbose=False)
    return raw, np.asarray([(round(t * fs), 0, code) for t, code in events])


def visit(day, task):
    y = np.tile([0, 1], 10)
    x = np.zeros((20, 105))
    x[:, 0] = 2 * y - 1
    hf = np.zeros((20, 14))
    hf[:, 0] = y
    return analysis.Visit("P1", day, task, x, y, x, -np.ones((20, 2)), hf)


class Windows(unittest.TestCase):
    def test_strictly_bounded_markers(self):
        _, events = recording()
        marker = events[3]
        counts = Counter()
        list(recordings.trials(np.delete(events, 3, axis=0), 20000, counts))
        self.assertEqual(counts["no_marker"], 1)
        list(recordings.trials(np.insert(events, 3, marker, axis=0), 20000, counts))
        self.assertEqual(counts["multiple_markers"], 1)
        events[4, 0] = marker[0] + recordings.FS
        list(recordings.trials(events, 20000, counts))
        self.assertEqual(counts["past_boundary"], 1)

    def test_paired_trial_rejection_and_medial_power(self):
        raw, events = recording()
        raw.set_annotations(mne.Annotations([3.5], [0], ["BAD boundary"]))
        counts = Counter()
        arrays = recordings.extract(raw, events, counts)
        self.assertEqual(counts["discontinuity"], 1)
        self.assertEqual(counts["attention_pairs"], 13)
        self.assertEqual(arrays["x"].shape, (13, 105))
        self.assertLess(arrays["erd"][:, 0].mean(), -3)
        missing = recordings.extract(raw, events[events[:, 2] != 786], Counter())
        repaired = recordings.extract(raw, events, Counter(), measured_medial=False)
        for out in (missing, repaired):
            np.testing.assert_array_equal(out["x"], arrays["x"])
            self.assertTrue(np.isnan(out["erd"]).all())

    def test_native_control_excludes_mains(self):
        time = np.arange(500) / 500
        x = np.zeros((14, 500))
        for i, freq in enumerate((50, 60, 78)):
            x[i] = np.sin(2 * np.pi * freq * time)
        energy = recordings.high_frequency((x, 500), 0)
        self.assertGreater(energy[2], max(energy[:2]) + 2)


class RelativeQC(unittest.TestCase):
    def test_gain_sensitivity_preserves_pairs_and_audits_the_original_rule(self):
        raw, events = recording()
        large = raw.copy().apply_function(lambda values: 100 * values)
        strict = Counter()
        self.assertFalse(recordings.extract(large, events, strict))
        self.assertEqual(strict["signal_reject"], 14)
        self.assertEqual(strict["absolute_amplitude_reject"], 14)
        results = []
        for eeg in (raw, large):
            counts = Counter()
            arrays = recordings.extract(
                eeg,
                events,
                counts,
                relative=True,
                native=(eeg.get_data(units="uV"), recordings.FS),
                use_hf=True,
            )
            self.assertEqual(counts["relative_kept"], 14)
            self.assertEqual(counts["absolute_kept"], 14 if eeg is raw else 0)
            self.assertEqual(counts["both_kept"], counts["absolute_kept"])
            self.assertEqual(counts["integrity_reject"], 0)
            results.append(arrays)
        for key in ("x", "cue", "y", "erd", "hf"):
            np.testing.assert_allclose(results[0][key], results[1][key], atol=1e-8)
        self.assertFalse(np.allclose(results[0]["full_cov"], results[1]["full_cov"]))
        np.testing.assert_allclose(
            results[0]["full_cov"], recordings.extract(raw, events, Counter())["x"]
        )

    def test_relative_rule_still_rejects_bad_windows_flat_raw_and_discontinuities(self):
        raw, events = recording()
        raw.set_annotations(
            mne.Annotations([3.5, 8.3], [0, 0.2], ["BAD boundary", "BAD movement"])
        )
        measured = raw.get_data(units="uV")
        measured[0, 14 * 200 : 15 * 200] = 0
        counts = Counter()
        recordings.extract(raw, events, counts, relative=True, native=(measured, 200))
        self.assertEqual(counts["discontinuity"], 1)
        self.assertEqual(counts["cue_bad_or_nonfinite"], 1)
        self.assertEqual(counts["cue_native_flat"], 1)
        self.assertEqual(counts["integrity_reject"], 2)
        self.assertEqual(counts["relative_kept"], 11)

    def test_extreme_trial_and_zero_mad(self):
        # A rare, very large spike in a single channel must remain excluded.
        windows = np.tile([0.0, 400.0], (20, 14, 100))
        windows[2, 0] *= 100
        counts = Counter()
        fixed, robust = recordings._masks(windows, "cue", counts)
        self.assertFalse(fixed.any())
        self.assertEqual(np.flatnonzero(~robust).tolist(), [2])
        self.assertEqual(counts["cue_relative_outlier"], 1)

    def test_review_suspended_and_no_new_gain_contrast(self):
        data = [visit(day, "Trn1") for day in range(8)]
        tables = analysis.analyse(data)
        screen.evaluate(tables, set(), relative=True)
        self.assertEqual(tables["Review"].iloc[0].status, "Calibration pending")
        self.assertEqual(len(tables["Effects"]), 4)
        screen.evaluate(tables, {"P1"}, relative=True)
        self.assertEqual(tables["Review"].iloc[0].status, "Flagged exclusion")

    def test_precheck_fails_early_then_can_resume(self):
        n = 120
        catalog = pd.DataFrame(
            {
                "subject": np.repeat([f"person{i}" for i in range(6)], 20),
                "date": np.tile(pd.date_range("2020-01-01", periods=10), 12),
                "type": np.tile(np.repeat(analysis.TASKS, 10), 6),
                "cohort": "study",
                "relpath": [f"{i}.gdf" for i in range(n)],
                "inventory_issue": "",
            }
        )
        failed = {
            "status": "Too few matched trials",
            "timed": 20,
            "absolute_kept": 0,
            "relative_kept": 0,
        }
        with (
            TemporaryDirectory() as tmp,
            patch.object(workflow, "process_one", return_value=failed) as read,
        ):
            args = (catalog, Path(tmp), {"_mi12_relative": True}, Path(tmp), "test")
            with self.assertRaisesRegex(ValueError, "early check"):
                workflow.scan(*args)
            self.assertEqual(read.call_count, 12)
            self.assertFalse((Path(tmp) / "private-audit.csv").exists())
            read.reset_mock()
            frame = workflow.scan(*args, continue_after_check=True)
            self.assertEqual(read.call_count, n)
            self.assertEqual(frame.record.tolist(), list(range(1, n + 1)))
            self.assertEqual(workflow.totals(frame).timed.sum(), 20 * n)


class Integration(unittest.TestCase):
    def test_duplicate_signal_and_ambiguous_day(self):
        df = pd.DataFrame(
            {
                "person": ["P1", "P2", "P1", "P1"],
                "day": [1, 2, 3, 3],
                "task": "Trn1",
                "fingerprint": ["a", "a", "b", "c"],
                "status": "OK",
            }
        )
        workflow.quarantine(df)
        self.assertFalse(df.status.eq("OK").any())

    def test_resumption_and_signal_invalidation(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(
                recordings,
                "process",
                return_value=({"status": "Too few matched trials"}, {}),
            ) as process,
        ):
            path = Path(tmp) / "signal.gdf"
            path.touch()
            for source_id in ("one", "one", "two"):
                workflow.process_one(path, {}, Path(tmp), source_id)
            path.write_bytes(b"changed")
            workflow.process_one(path, {}, Path(tmp), "two")
            self.assertEqual(process.call_count, 3)

    def test_early_profile_matched_days_and_controls(self):
        source = [visit(0, "Trn1"), visit(1, "Trn1")]
        data = [visit(day, task) for day in range(2, 22) for task in analysis.TASKS]
        tables = analysis.analyse(data + source + [visit(91, "BarTrn1")])
        pd.testing.assert_frame_equal(
            tables["Baseline"], analysis.analyse(source)["Baseline"]
        )
        self.assertEqual(tables["Baseline"].iloc[0].day2_pct, 100)
        self.assertTrue(tables["Transfer"].hf_pct.eq(100).all())
        screen.evaluate(tables, {"P1"})
        self.assertTrue(tables["Review"].iloc[0].flagged)
        tables["Run"] = pd.DataFrame([{"behavior": "Unavailable"}])
        tables["Audit"] = pd.DataFrame([{"status": "OK"}])
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.zip"
            report.write(out, tables)
            with ZipFile(out) as z:
                self.assertIn(b"Reference screening", z.read("Study.html"))
                periods = pd.read_excel(
                    BytesIO(z.read("Results.xlsx")), sheet_name="Progression", header=1
                )
        self.assertEqual(len(periods), 4)
        self.assertEqual(set(periods.start_day), {2, 12})
        self.assertEqual(set(periods.end_day), {11, 21})

    def test_empty_study_still_produces_audit(self):
        tables = analysis.analyse([])
        screen.evaluate(tables, set())
        tables["Audit"] = pd.DataFrame([{"status": "No usable files"}])
        tables["Run"] = pd.DataFrame([{"behavior": "Unavailable"}])
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "empty.zip"
            report.write(out, tables)
            with ZipFile(out) as z:
                self.assertIn(b"No eligible test days", z.read("Study.html"))
