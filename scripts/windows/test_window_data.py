"""Small synthetic input checks. Never open a user recording."""

import argparse
import io
import json
import sys
import unittest
from collections import Counter
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import window_data as w
from scipy.io import savemat


def _job(
    inconsistent=False, reordered=False, reported=None, repair=False, invalid=False
):
    """Three task windows, one cue, and a missing early trial in the ledger."""
    x = np.arange(5 * 14 * 300, dtype=float).reshape(5, 14, 300) / 1e9
    selected = {}
    for name, start in (("start250", 50), ("start0", 0), ("start500", 100), ("cue", 0)):
        values = x[:, :, start : start + 200].copy()
        if inconsistent and name == "start250":
            values[: 5 if inconsistent == "all" else 1, 0, 100] += 1e-8
        if invalid and name == "start500":
            values[2, 0, :] = 0
        if invalid and name == "start0":
            values[4, 0, 0] = np.nan
        ledger = [
            {
                "key": ["wap", "synthetic", "Trn1", 1, "record", i * 1000],
                "label": i % 2,
                "next_781_s": 1,
                "exclusions": ["gap"] if i == 1 else [],
                "interpolated": [],
            }
            for i in range(6)
        ]
        if reordered and name == "cue":
            ledger[0]["key"][-1] += 1
        if repair and name == "start500":
            ledger[2]["interpolated"] = ["C3"]
        stream = io.BytesIO()
        np.savez(stream, ledger=json.dumps(ledger), x=values, y=[0, 0, 1, 0, 1])
        stream.seek(0)
        selected[name] = (stream, list(range(len(x))))
    load = partial(w.mi12.session, (1, 1, "Trn1"), selected, reported or {}, None)
    return ("synthetic", 1, list(selected), None, load), x * 1e6


class WindowTests(unittest.TestCase):
    def test_fully_repaired_recording_has_explicit_exclusion(self):
        job, _ = _job()
        data = job[-1]()
        data["repair"][:] = True
        counts = Counter()
        site = w.PRIVATE[0]
        with patch.object(w.mi12, "session", return_value=data):
            self.assertIsNone(w._private_block(site, job, counts))
        self.assertEqual(counts[site, "no_unrepaired_trials_blocks"], 1)
        self.assertEqual(counts[site, "repaired_excluded_trials"], len(data["y"]))

    def test_round4_exact_overlap_and_original_position(self):
        job, expected = _job()
        v = w._private_block(w.PRIVATE[0], job, Counter())
        np.testing.assert_array_equal(v.x, expected)
        np.testing.assert_array_equal(v.early, [True, True, False, False, False])
        self.assertEqual(v.fs, 200)
        self.assertEqual(v.source, "cache")
        self.assertIsNone(v.views)
        self.assertIsNone(v.flagged)

    def test_round4_verified_flags_and_native_source(self):
        for flag in (False, True):
            job, expected = _job(inconsistent=True, reported={"SYNTHETIC": flag})
            job[2].append(Path("unused.gdf"))
            with patch.object(
                w, "_native_mi12", return_value=(expected, 200, expected[..., :200])
            ):
                v = w._private_block(w.PRIVATE[0], job, Counter())
            self.assertIs(v.flagged, flag)
            self.assertEqual(v.source, "native")
            np.testing.assert_array_equal(v.y, [0, 0, 1, 0, 1])
            np.testing.assert_array_equal(v.x, expected)

    def test_round4_mismatched_overlap(self):
        for mismatch in (True, "all"):
            job, expected = _job(inconsistent=mismatch)
            counts = Counter()
            v = w._private_block(w.PRIVATE[0], job, counts)
            self.assertEqual(counts[w.PRIVATE[0], "independent_views_blocks"], 1)
            self.assertEqual(counts[w.PRIVATE[0], "matched_cache_blocks"], 0)
            self.assertEqual(v.source, "views")
            self.assertIs(v.x, v.views[1])
            self.assertEqual(v.x.shape, (5, 14, 200))
            np.testing.assert_array_equal(v.views[0], expected[:, :, :200])
            np.testing.assert_array_equal(v.views[2], expected[:, :, 100:])
            self.assertNotEqual(v.x[0, 0, 100], expected[0, 0, 150])
            np.testing.assert_array_equal(v.early, [True, True, False, False, False])

    def test_round4_views_share_the_signal_mask(self):
        job, _ = _job(inconsistent=True, invalid=True)
        counts = Counter()
        v = w._private_block(w.PRIVATE[0], job, counts)
        self.assertEqual(counts[w.PRIVATE[0], "invalid_signal_trials"], 2)
        self.assertTrue(all(x.shape == (3, 14, 200) for x in v.views))
        np.testing.assert_array_equal(v.early, [True, True, False])
        np.testing.assert_array_equal(v.y, [0, 0, 0])

    def test_round4_repair_excluded_across_all_sources(self):
        for source in ("native", "cache", "views"):
            job, expected = _job(inconsistent=source == "views", repair=True)
            if source == "native":
                job[2].append(Path("unused.gdf"))
            counts = Counter()
            with patch.object(
                w, "_native_mi12", return_value=(expected, 200, expected[..., :200])
            ):
                v = w._private_block(w.PRIVATE[0], job, counts)
            self.assertEqual(v.source, source)
            self.assertEqual(counts[w.PRIVATE[0], "repaired_excluded_trials"], 1)
            self.assertEqual(len(v.x), 4)
            np.testing.assert_array_equal(v.early, [True, False, False, False])
            np.testing.assert_array_equal(v.y, [0, 1, 0, 1])

    def test_round4_inaccessible_original_can_use_views(self):
        job, _ = _job(inconsistent=True)
        job[2].append(Path("unused.gdf"))
        with patch.object(w, "_native_mi12", side_effect=FileNotFoundError):
            v = w._private_block(w.PRIVATE[0], job, Counter())
        self.assertEqual(v.source, "views")

    def test_failed_native_verification_never_uses_cache(self):
        modules = {"motor_imagery.datasets": SimpleNamespace(wap=object())}
        good = {
            "timing": "matched",
            "header": "matches_mne",
            "order_errors": 0,
            "native_cues": 6,
            "matched_trials": 5,
        }
        for changes, rows, reason in [
            ({"header": "not_gdf"}, np.arange(5), "header"),
            ({"header": "unverified"}, np.arange(5), "header"),
            ({"order_errors": 1}, np.arange(5), "order"),
            ({}, np.arange(5)[::-1], "order"),
            ({"native_cues": 7}, np.arange(5), "timing"),
        ]:
            job, _ = _job(inconsistent=True)
            job[2].append(Path("unused.gdf"))
            counts = Counter()
            result = good | changes, rows, []
            with (
                patch.dict(sys.modules, modules),
                patch.object(w.validation, "_native", return_value=result),
            ):
                v = w._private_block(w.PRIVATE[0], job, counts)
            self.assertIsNone(v)
            self.assertEqual(counts[w.PRIVATE[0], f"native_{reason}_error_blocks"], 1)

    def test_round4_inconsistent_identity_fails(self):
        job, _ = _job(reordered=True)
        with self.assertRaises(ValueError):
            w._private_block(w.PRIVATE[0], job, Counter())

    def test_native_mi12_uses_actual_marker_and_rejects_next_trial(self):
        job, _ = _job()
        selection = job[-1].args[1]
        # A nonzero recording origin must be removed exactly once.
        raw = SimpleNamespace(
            info={"sfreq": 200, "bads": []}, n_times=6000, first_samp=50
        )
        calls = []

        def read(*, picks, start, stop, **kwargs):
            calls.append((start, stop))
            return np.tile(np.arange(start, stop), (len(picks), 1)) * 1e-6

        def segments(raw, period, event):
            self.assertEqual((period, event), ((0.25, 1.25), "781"))
            info = SimpleNamespace(ch_names=list(w.mi12.CHANNELS))
            for i in range(6):
                yield 1000 * i, 769 + i % 2, info, 0.25, np.zeros((14, 200)), [], 1.0

        raw.get_data = read
        wap = SimpleNamespace(_open=lambda p: nullcontext(raw), _read_segments=segments)
        events = [
            (0, 769),
            (200, 781),
            (400, 800),
            (1700, 786),
            (2000, 769),
            (2200, 781),
            (3000, 770),
            (3200, 781),
            (4000, 769),
            (4200, 781),
            (5000, 770),
            (5200, 781),
        ]
        modules = {"motor_imagery.datasets": SimpleNamespace(wap=wap)}
        with (
            patch.dict(sys.modules, modules),
            patch.object(w.mi12, "_timeline", return_value=(events, [(4300, 4300)])),
        ):
            x, fs, fixation = w._native_mi12(Path("synthetic.fif"), selection)
        self.assertEqual(fs, 200)
        self.assertEqual(
            calls, [(2150, 2450), (1730, 1930), (3150, 3450), (5150, 5450)]
        )
        self.assertTrue(np.isnan(x[[0, 3]]).all())
        self.assertTrue(np.isnan(fixation[[0, 2, 3, 4]]).all())
        np.testing.assert_allclose(fixation[1, 0], np.arange(1730, 1930))
        np.testing.assert_allclose(x[1, 0], np.arange(2150, 2450))

    def test_test_half_never_reuses_calibration_signal(self):
        x = np.arange(4 * 300, dtype=float).reshape(4, 1, 300)
        x[2] = x[0]
        counts = Counter()
        v = w._block("bnci2a", 1, 1, x, 200, [0, 1, 0, 1], [1, 1, 0, 0], ["CZ"], counts)
        np.testing.assert_array_equal(v.early, [True, True, False])
        self.assertEqual(counts["bnci2a", "duplicate_trials"], 1)

    def test_bnci_clock_and_original_half(self):
        fs = 250
        cues = np.arange(8) * 1500 + 500
        a = np.arange(12500.0)
        eeg = np.tile(a[:, None], (1, 25))
        # Native BNCI trial starts are one-based. Trial 3 is a right hand (2).
        record = {
            "X": eeg,
            "fs": fs,
            "trial": cues - 2 * fs + 1,
            "y": [3, 4, 2, 3, 1, 2, 4, 1],
            "classes": np.array(
                ["left_hand", "right_hand", "feet", "tongue"], dtype=object
            ),
        }
        stream = io.BytesIO()
        savemat(stream, {"data": record})
        stream.seek(0)
        v = w._bnci_session(stream, 1, 1, Counter())
        self.assertEqual(v.source, "public")
        self.assertEqual(v.x.shape, (4, 7, 375))
        np.testing.assert_array_equal(v.early, [True, False, False, False])
        np.testing.assert_array_equal(v.y, [1, 0, 1, 0])
        np.testing.assert_array_equal(v.x[0, 0], np.arange(3625, 4000))

    def test_stieger_tasks_and_feedback_boundary(self):
        trials = [
            (task, run, y)
            for task in (1, 2, 3)
            for run in range(1, 7)
            for y in w.stieger.CLASSES[w.stieger.TASKS[task]]
        ]
        events = np.empty(
            len(trials),
            dtype=[
                ("tasknumber", "O"),
                ("runnumber", "O"),
                ("targetnumber", "O"),
                ("resultind", "O"),
            ],
        )
        clocks = np.empty(len(trials), dtype=object)
        data = np.empty_like(clocks)
        for i, trial in enumerate(trials):
            events[i] = (*trial, 4001)
            clocks[i] = np.arange(-2000, 2001)
            data[i] = np.tile(np.arange(4001, dtype=float), (7, 1)) + i * 10000
            data[i][:, 4000] = np.nan
        clocks[0][2] = 4
        events[2]["resultind"] = 3700
        info = {"label": np.array(w.readers.COMMON, dtype=object)}
        stream = io.BytesIO()
        savemat(
            stream,
            {
                "BCI": {
                    "SRATE": 1000,
                    "TrialData": events,
                    "data": data,
                    "time": clocks,
                    "chaninfo": info,
                }
            },
        )
        stream.seek(0)
        counts = Counter()
        rows = w._stieger_session(stream, w.TASKS, counts)
        self.assertEqual(counts["stieger_LR", "invalid_clock_trials"], 1)
        self.assertEqual(counts["stieger_LR", "invalid_result_boundary_trials"], 1)
        self.assertEqual(counts["stieger_2D", "bilateral_excluded_trials"], 6)
        self.assertEqual(rows["stieger_LR"][1][0], 0)
        self.assertEqual(rows["stieger_UD"][1], (1, 0) * 6)
        self.assertEqual(rows["stieger_2D"][1], (1, 1, 0) * 6)
        self.assertEqual(sum(rows["stieger_2D"][2]), 9)
        np.testing.assert_array_equal(
            rows["stieger_LR"][0][0][0], np.arange(12500, 14000)
        )

    def test_aggregate_only(self):
        cli = argparse.ArgumentParser()
        w.add_arguments(cli)
        site = w.PRIVATE[0]
        args = cli.parse_args(["--datasets", site])
        audit = []

        def inventory_private(config, jobs, issues):
            jobs[site].extend([_job()[0], _job()[0]])
            return {}, []

        with patch.object(w.sources, "_private", side_effect=inventory_private):
            blocks = list(w.blocks(args, audit))
        self.assertEqual(len(blocks), 1)
        self.assertIn(
            {"dataset": site, "status": "duplicate_blocks", "count": 1}, audit
        )
        self.assertTrue(all(set(r) == {"dataset", "status", "count"} for r in audit))
        self.assertNotIn("synthetic", json.dumps(audit))

    def test_unavailable_directories(self):
        cli = argparse.ArgumentParser()
        w.add_arguments(cli)
        name = "synthetic_nonexistent_directory"
        args = cli.parse_args(["--native", name, "--root", name, "--foundation", name])
        audit = []
        self.assertEqual(list(w.blocks(args, audit)), [])
        self.assertEqual({row["dataset"] for row in audit}, set(w.DATASETS))
        self.assertNotIn(name, json.dumps(audit))


if __name__ == "__main__":
    unittest.main()
