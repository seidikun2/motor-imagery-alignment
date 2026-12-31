"""Synthetic WAP events and MNE signals. No local recording index is needed."""

import json
import sys
import unittest
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mne
import native
import numpy as np
import stream
from threadpoolctl import threadpool_limits


def recording(n=10, fs=200, *, short=(), missing=(), annotations=(), labels=None):
    """Reversed channel order, nonzero sample origin and a 2:1 fixation amplitude."""
    rng = np.random.default_rng(42)
    if labels is None:
        labels = np.arange(n) % 2
    info = mne.create_info(native.CHANNELS[::-1], fs, "eeg")
    data = rng.normal(0, 1e-6, (14, 5 * n * fs))
    events = list(annotations)
    rows = []
    for i, label in enumerate(labels):
        t = 2 + i * 5
        delay = 0.75 if i in short else 1.0
        code = 769 + int(label)
        if i not in missing:
            events.append((t - 1.2, "786"))
        events.extend([(t, str(code)), (t + delay, "781")])
        a = round(fs * (t + delay + 0.25))
        pre = round(fs * (t - 1.1))
        epoch = data[:, a : a + fs]
        data[:, pre : pre + fs] = 2 * epoch
        rows.append((25 + fs * t, code, info, 0.25, epoch, (), delay))
    raw = mne.io.RawArray(data, info, first_samp=25, verbose=False)
    raw.set_meas_date(datetime(2024, 1, 1, tzinfo=UTC))
    times, names = zip(*events)
    raw.set_annotations(mne.Annotations(times, 0, names))
    return raw, rows


def read(raw, rows, header=None):
    wap = SimpleNamespace(
        _open=Mock(return_value=raw),
        _read_segments=Mock(return_value=iter(rows)),
        _apply_template=lambda _, meta: meta.update(channel_source="header"),
    )
    modules = {"motor_imagery.datasets": SimpleNamespace(wap=wap)}
    with (
        patch.dict(sys.modules, modules),
        patch.object(stream.validation, "_header", return_value=header),
    ):
        checks, x = stream.read(Path("generated.gdf" if header else "generated.fif"))
    json.dumps(checks, allow_nan=False)
    if x:
        wap._read_segments.assert_called_once_with(raw, (0.25, 1.25), "781")
    return checks, x


class Stream(unittest.TestCase):
    def setUp(self):
        self.enterContext(threadpool_limits(limits=1))

    def test_acquisition_times_order_units_and_power(self):
        raw, rows = recording(fs=400)
        checks, x = read(raw, rows)
        self.assertEqual(checks["status"], "ok")
        self.assertEqual(checks["start"], raw.info["meas_date"].timestamp() + 25 / 400)
        self.assertEqual(checks["end"], checks["start"] + 50)
        self.assertEqual(checks["channels"], "fif_labels")
        self.assertFalse(checks["complete"])
        self.assertEqual(x["cov"].shape, (10, 14, 14))
        self.assertEqual(x["bank"].shape, (10, 3, 14, 14))
        self.assertEqual(x["eeg"].shape, (10, 14, 200))
        self.assertEqual(x["eeg"].dtype, np.float32)
        self.assertEqual(x["cue"].shape, (10, 105))
        self.assertEqual(x["fixation"].shape, (10, 105))
        self.assertTrue(all(v.dtype.kind != "O" for v in x.values()))
        for key in ("cov", "bank"):
            np.testing.assert_allclose(np.trace(x[key], axis1=-2, axis2=-1), 1.0)
        for key in ("mu", "beta"):
            self.assertEqual(x[key].shape, (10, 14))
            np.testing.assert_allclose(x[key], -10 * np.log10(4))
        task = 1e6 * rows[0][4][::-1]
        cue = 1e6 * raw.get_data(picks=native.CHANNELS, start=800, stop=1200)
        np.testing.assert_allclose(x["ptp"][0], np.ptp(task, axis=1))
        np.testing.assert_allclose(x["fixation_ptp"][0], 2 * np.ptp(task, axis=1))
        np.testing.assert_allclose(x["cue_ptp"][0], np.ptp(cue, axis=1))
        self.assertEqual(x["digests"][0], sha256(task.tobytes()).hexdigest())

    def test_original_census_survives_rejections_and_relative_outliers(self):
        raw, rows = recording(n=40)
        rows[0][4][0] = np.linspace(0, 0.04e-6, 200)
        rows[1][4][:] = np.nan
        rows[3][4][:] = rows[2][4]
        rows[4] = (*rows[4][:4], None, ("incomplete",), None)
        rows[-1][4][:] *= 10000
        checks, x = read(raw, rows)
        self.assertTrue(checks["complete"])
        self.assertEqual(
            (checks["raw_cues"], checks["left"], checks["right"]), (40, 20, 20)
        )
        pos = np.r_[2, 5:40]
        np.testing.assert_array_equal(x["position"], pos)
        np.testing.assert_array_equal(x["y"], pos % 2)
        self.assertTrue(x["train_ok"][:-1].all())
        self.assertFalse(x["train_ok"][-1])
        self.assertFalse(x["strict"][-1])
        self.assertTrue(np.isfinite(x["cov"][-1]).all())
        self.assertTrue(np.isfinite(x["fixation"][-1]).all())

    def test_training_limits_use_first_eight_valid_epochs_only_and_no_labels(self):
        def features(labels):
            raw, rows = recording(n=24, labels=labels)
            for row in rows[:3]:
                row[4][:] = 0
            for row in rows[11:]:
                row[4][:] *= 100
            return read(raw, rows)[1]

        x = features(np.arange(24) % 2)
        switched = features(1 - np.arange(24) % 2)
        np.testing.assert_array_equal(x["position"], np.arange(3, 24))
        np.testing.assert_array_equal(x["train_ok"], np.arange(21) < 8)
        for key in x:
            expected = 1 - x[key] if key == "y" else x[key]
            np.testing.assert_array_equal(switched[key], expected)

    def test_control_windows_have_independent_support(self):
        raw, rows = recording(
            short=(1,),
            missing=(2,),
            annotations=[
                (2.5, "EDGE boundary"),
                (16.15, "BAD boundary"),
                (23.5, "EDGE boundary"),
            ],
        )
        raw.set_meas_date(None)
        checks, x = read(raw, rows)
        self.assertIsNone(checks["start"])
        self.assertIsNone(checks["end"])
        np.testing.assert_array_equal(x["position"], np.r_[0:4, 5:10])
        for key in ("fixation", "fixation_ptp", "mu", "beta"):
            self.assertTrue(np.isfinite(x[key][:2]).all())
            self.assertTrue(np.isnan(x[key][2:4]).all())
        for key in ("cue", "cue_ptp"):
            self.assertTrue(np.isnan(x[key][:2]).all())
            self.assertTrue(np.isfinite(x[key][2:4]).all())

    def test_missing_gdf_clock_and_flat_control_channels(self):
        raw, rows = recording(n=3)
        raw.set_meas_date(None)

        def flatten(channel):
            channel[180:380] = np.linspace(0, 0.049e-6, 200)
            channel[1400:1600] = np.linspace(0, 0.049e-6, 200)
            return channel

        raw.apply_function(flatten, picks=["Cz"])
        checks, x = read(raw, rows, {"header": "matches_mne"})
        self.assertIsNone(checks["start"])
        self.assertIsNone(checks["end"])
        self.assertEqual(checks["raw_cues"], 3)
        np.testing.assert_array_equal(x["position"], [0, 1, 2])
        for key in ("fixation", "fixation_ptp", "mu", "beta"):
            self.assertTrue(np.isnan(x[key][0]).all())
            self.assertTrue(np.isfinite(x[key][1:]).all())
        for key in ("cue", "cue_ptp"):
            self.assertTrue(np.isnan(x[key][1]).all())
            self.assertTrue(np.isfinite(x[key][[0, 2]]).all())

    def test_header_and_montage_failures_keep_the_census(self):
        raw, rows = recording(n=40)
        for header, status in (
            ({"header": "mismatch"}, "header_unverified"),
            (None, "bad_montage_channel"),
        ):
            raw.info["bads"] = ["Cz"]
            checks, x = read(raw, rows, header)
            self.assertEqual(checks["status"], status)
            self.assertEqual(checks["raw_cues"], 40)
            self.assertTrue(checks["complete"])
            self.assertEqual(x, {})
        raw, rows = recording(n=40, labels=[0] * 21 + [1] * 19)
        checks, x = read(raw, rows, {"header": "matches_mne", "samples_at_limits": 1})
        self.assertIs(checks["complete"], False)
        self.assertEqual(checks["channels"], "header")
        self.assertFalse(x["strict"].any())
        self.assertTrue(x["train_ok"].all())

    def test_unknown_counts_and_safe_failure_codes(self):
        raw, rows = recording()
        raw.set_annotations(None)
        checks, x = read(raw, rows)
        self.assertIsNone(checks["complete"])
        self.assertIsNone(checks["raw_cues"])
        self.assertEqual(x, {})
        wap = SimpleNamespace(_open=Mock(side_effect=OSError("sensitive path")))
        with patch.dict(
            sys.modules, {"motor_imagery.datasets": SimpleNamespace(wap=wap)}
        ):
            checks, x = stream.read(Path("private.gdf"))
        self.assertEqual(x, {})
        self.assertEqual(checks["status"], "input_OSError")
        self.assertIsNone(checks["complete"])
        self.assertNotIn("sensitive", json.dumps(checks))

    def test_unmatched_cue_or_no_valid_windows_returns_no_signal(self):
        raw, rows = recording(n=40)
        for row in rows:
            row[4][:] = 0
        checks, x = read(raw, rows)
        self.assertEqual(checks["status"], "no_valid_task")
        self.assertTrue(checks["complete"])
        self.assertEqual(x, {})
        checks, x = read(raw, rows[::-1])
        self.assertEqual(checks["status"], "cue_identity")
        self.assertTrue(checks["complete"])
        self.assertEqual(x, {})
