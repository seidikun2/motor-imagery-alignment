"""Synthetic native validation, matching, aggregation and restart tests."""

import runpy
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import activation
import native
import numpy as np
import pandas as pd
import statistics_eeg as stats
from threadpoolctl import threadpool_limits

launcher = runpy.run_path(str(Path(__file__).with_name("__main__.py")))


class Native(unittest.TestCase):
    def setUp(self):
        self.enterContext(threadpool_limits(limits=1))
        rng = np.random.default_rng(42)
        idx = np.arange(24)
        self.data = {
            "y": idx % 2,
            "position": idx,
            "first": idx < 12,
            "report_known": False,
            "reported": False,
            "raw_cues": 24,
            "repair": np.zeros(len(idx), bool),
        }
        self.epochs = {
            k: rng.normal(size=(24, 14, 200)) for k in ("task", "cue", "fixation")
        }
        self.epochs["cache"] = self.epochs["task"] / 2
        self.checks = {"sfreq_hz": 200, "lowpass_hz": 100}

    def prepare(self):
        return native.transform(self.data, self.epochs, self.checks)

    def test_native_boundaries_and_absolute_sample_origin(self):
        raw = SimpleNamespace(
            first_samp=50,
            n_times=5000,
            ch_names=native.CHANNELS,
            info={"sfreq": 200, "lowpass": 90},
        )
        raw.get_data = lambda *, start, stop, **kw: (
            np.tile(np.arange(start, stop), (14, 1)) * 1e-6
        )
        wap = SimpleNamespace(_open=lambda p: nullcontext(raw))
        modules = {"motor_imagery.datasets": SimpleNamespace(wap=wap)}
        keys = [
            ("wap", "synthetic", "Trn1", 1, "r", s) for s in [1000, 2000, 3000, 4000]
        ]
        y = np.array([0, 1, 1, 0])
        ledger = (keys, y, np.arange(4), 4, np.array([1.0, 0.9, 1.0, 1.0]), None, None)
        native_data = (
            {
                "header": "not_gdf",
                "timing": "matched",
                "native_cues": 4,
                "matched_trials": 4,
                "order_errors": 0,
                "bad_channels": 0,
                "sfreq_hz": 200,
            },
            np.arange(4),
            np.ones((4, 14, 200)),
        )
        events = [
            (750, 786),
            (1000, 769),
            (1200, 781),
            (1750, 786),
            (2000, 770),
            (2180, 781),
            (3000, 770),
            (3200, 781),
            (4000, 769),
            (4200, 781),
            (4300, 800),
        ]
        with (
            patch.dict(sys.modules, modules),
            patch.object(native.mi12, "read_window", return_value=ledger),
            patch.object(native.validation, "_native", return_value=native_data),
            patch.object(native.mi12, "_timeline", return_value=(events, [])),
        ):
            inputs = (
                Path("synthetic.fif"),
                {"start250": ()},
                {"eeg": self.epochs["cache"][:4]},
            )
            checks, x = native.extract(*inputs)
            self.assertEqual(checks["cue_overlap"], 1)
            self.assertAlmostEqual(x["fixation"][0, 0, 0], 730)
            self.assertAlmostEqual(x["cue"][0, 0, 0], 950)
            self.assertTrue(np.isnan(x["cue"][1]).all())
            self.assertTrue(np.isnan(x["fixation"][2]).all())
            self.assertTrue(np.isnan(x["task"][3]).all())
            self.assertTrue(np.isfinite(x["task"][:3]).all())
            # A recording boundary breaks the pair even if both endpoints look clean.
            with patch.object(
                native.mi12, "_timeline", return_value=(events, [(1050, 1060)])
            ):
                _, cut = native.extract(*inputs)
                self.assertTrue(np.isnan(cut["fixation"][0]).all())
                self.assertTrue(np.isnan(cut["cue"][0]).all())
                self.assertTrue(np.isfinite(cut["task"][0]).all())
            native_data[0]["native_cues"] = 5
            with self.assertRaisesRegex(native.Rejected, "timing"):
                native.extract(*inputs)
            with self.assertRaisesRegex(native.Rejected, "header"):
                native.extract(Path("unused.gdf"), *inputs[1:])

    def test_downsampling_preserves_signal_with_large_channel_offsets(self):
        t = np.arange(2000) / 2000
        phase = np.random.default_rng(42).uniform(0, 2 * np.pi, (10, 14, 1))
        x = 10 * np.sin(20 * np.pi * t + phase) + 5 * np.sin(40 * np.pi * t + phase)
        offsets = 10000 * np.array([-1, 1] * 7)[None, :, None]
        ids = np.ones(len(x), dtype=bool)
        target = x[..., ::10]
        result = native.waveform(x + offsets, target, 2000, ids)
        self.assertGreater(result["waveform_r"], 0.999)
        self.assertAlmostEqual(result["native_cache_rms_ratio"], 1, delta=0.01)
        shifted = native.waveform(x + offsets, np.roll(target, 1, axis=0), 2000, ids)
        self.assertLess(abs(shifted["waveform_r"]), 0.3)

    def test_waveform_gain_is_separate_from_shape(self):
        self.prepare()
        self.assertAlmostEqual(self.checks["waveform_r"], 1.0)
        self.assertAlmostEqual(self.checks["native_cache_rms_ratio"], 2.0)
        self.assertEqual(self.checks["muscle_report"], "unknown")
        self.epochs["cache"][12:] *= -1
        self.prepare()
        self.assertAlmostEqual(self.checks["early_waveform_r"], 1.0)
        self.assertAlmostEqual(self.checks["waveform_r"], 0.0)

    def test_screen_repaired_copies_flat_channels_and_future_extremes(self):
        reference = self.prepare()
        task = self.epochs["task"]
        self.data["repair"][12] = True
        task[13] = task[2]
        task[14, 0] = 0
        task[15] = np.nan
        task[16:] *= 100
        x = self.prepare()
        self.assertFalse(x["task_ok"][12:].any())
        self.assertEqual(self.checks["task_invalid"], 2)
        self.assertEqual(self.checks["task_duplicates"], 1)
        self.assertEqual(self.checks["task_screened_out"], 8)
        np.testing.assert_array_equal(
            x["task_motor"][:12], reference["task_motor"][:12]
        )

    def test_invalid_cue_does_not_change_phase_pairs(self):
        self.epochs["cue"][14] = self.epochs["cue"][14, :1]
        x = self.prepare()
        row, _ = activation.phase(x, "all", True, None)
        self.assertEqual(len(row["ids"]), 12)
        self.assertEqual(len(row["cue_ids"]), 11)
        self.assertNotIn(14, row["cue_ids"])
        stats.verify(row)
        row["cue_ids"][0] = 1
        with self.assertRaises(ValueError):
            stats.verify(row)

    def test_missing_fixation_and_lowpass(self):
        self.epochs["fixation"][:] = np.nan
        self.checks["lowpass_hz"] = 40
        rows = list(activation.evaluate(self.prepare(), self.checks, {}, 2))
        self.assertEqual({r["kind"] for r in rows}, {"side"})
        self.assertNotIn("high", rows[0]["scores"])
        self.assertIn("cache", rows[-1]["scores"])
        for row in rows:
            stats.verify(row)

    def test_strict_limits_do_not_change_primary_screen(self):
        self.checks["samples_at_limits"] = 1
        x = self.prepare()
        self.assertTrue(x["task_ok"].all())
        self.assertFalse(x["task_strict"].any())
        self.assertIsNone(activation.side(x, "strict", True))

    def test_prior_model_counts_and_chronology(self):
        history = {}
        x = self.prepare()
        x["fixation_ok"][6:12] = False
        list(activation.evaluate(x, self.checks, history, 3))
        rows = list(activation.evaluate(self.prepare(), self.checks, history, 8))
        phase = next(r for r in rows if r["kind"] == "phase" and r["sample"] == "all")
        self.assertEqual(
            (phase["source_day"], phase["source_n"], phase["train_n"]), (3, 6, 12)
        )
        phase.update(dataset="mi12_Trn1", person="synthetic", day=8)
        data = stats.summaries([phase])
        prior = next(r for r in data["performance"] if r["model"] == "previous")
        self.assertEqual((prior["train_n"], prior["current_n"]), (6, 12))
        with self.assertRaises(ValueError):
            list(activation.evaluate(self.prepare(), self.checks, history, 7))

    def test_prediction_audit_rejects_relabelled_trials(self):
        row = activation.side(self.prepare(), "all", True)
        stats.verify(row)
        row["scores"]["motor"]["bacc"] += 1
        with self.assertRaisesRegex(ValueError, "Recall"):
            stats.verify(row)


class Integrity(unittest.TestCase):
    def test_average_within_person_before_inference(self):
        frame = pd.DataFrame(
            {
                "person": ["a", "a", "b", "c", "d"],
                "model": [70, 90, 30, 55, 99],
                "base": [50, 50, 50, 50, None],
            }
        )
        r = stats.compare(frame, "model", "base")
        self.assertEqual((r["n"], r["blocks"], r["gain10"], r["loss10"]), (3, 4, 1, 1))
        self.assertEqual(r["permutations"], 8)
        self.assertEqual(r["estimate"], 5)
        self.assertIsNone(stats.compare(frame, "model", "base", descriptive=True)["p"])

    def test_corrupt_checkpoint_recomputes(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            compute = Mock(return_value=({"rate": np.int64(200)}, {"x": np.arange(5)}))
            checkpoint = launcher["checkpoint"]
            self.assertFalse(checkpoint(folder, "token", compute)[2])
            meta, arrays, hit = checkpoint(folder, "token", compute)
            self.assertTrue(hit)
            self.assertEqual(meta, {"rate": 200})
            np.testing.assert_array_equal(arrays["x"], np.arange(5))
            (folder / "token.npz").write_bytes(b"partial")
            self.assertFalse(checkpoint(folder, "token", compute)[2])
            self.assertEqual(compute.call_count, 2)

    def test_missing_native_never_falls_back_to_processed(self):
        with self.assertRaisesRegex(native.Rejected, "no_verified_recording"):
            launcher["cached_native"](("synthetic", 1, [], None, None), None, None)

    def test_conflicting_subject_or_session(self):
        check = launcher["check_identity"]
        stamp = {"dataset": "test", "person": "p", "day": 2}
        meta = {"subject": "hash", "session": 1}
        people = {}
        check(people, stamp, meta)
        with self.assertRaisesRegex(native.Rejected, "chronology"):
            check(people, dict(stamp, day=3), meta)
        with self.assertRaisesRegex(native.Rejected, "subject"):
            check(people, dict(stamp, person="q"), meta)
