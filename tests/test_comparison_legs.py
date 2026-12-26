"""Small synthetic recordings for the two public lower-limb adapters."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import edfio
import numpy as np
from scipy.io import savemat

from mi_alignment.comparison import legs
from mi_alignment.data import Unavailable


def _write_events(path, fs, events):
    rows = ["onset\tduration\ttrial_type\tvalue\tsample"]
    for sample, code in events:
        # Zuo stores a remapped index in value, so only trial_type is usable.
        duration, value = (
            (0, code - 1) if fs == 500 else (4, 1 + (code == "right_foot"))
        )
        rows.append(f"{sample / fs}\t{duration}\t{code}\t{value}\t{sample}")
    legs.dependencies(path)[1].write_text("\n".join(rows) + "\n")


def _zuo():
    x = np.zeros((33, 532000), dtype=np.int16)
    events = []
    for i in range(100):
        sample = 1000 + i * 5000 + 30000 * (i >= 50)
        code = 2 if i % 2 == 0 else 5
        for offset, event in [(0, code), (2000, code + 1), (4000, 4)]:
            x[-1, sample + offset : sample + offset + 8] = event
            events.append((sample + offset, event))
        x[7, sample - 500] = 100  # FCz in the pre-onset window.
        x[12, sample + 250] = 250  # Cz in the first second.
        x[13 + i % 2, sample + 1250] = 500  # C3/C4 during the task.
        x[30:32, sample + 1150] = 10
    return x, events


def _write_brainvision(path, signal, events):
    header = [
        "Brain Vision Data Exchange Header File Version 1.0",
        "[Common Infos]",
        "Codepage=UTF-8",
        f"DataFile={path.stem}.eeg",
        f"MarkerFile={path.stem}.vmrk",
        "DataFormat=BINARY",
        "DataOrientation=MULTIPLEXED",
        "NumberOfChannels=32",
        "SamplingInterval=2000",
        "[Binary Infos]",
        "BinaryFormat=INT_16",
        "[Channel Infos]",
    ]
    header.extend(f"Ch{i}={name},,1,µV" for i, name in enumerate(legs._ZUO, 1))
    path.write_text("\n".join(header) + "\n")
    signal[:-1].T.astype("<i2", copy=False).tofile(path.with_suffix(".eeg"))
    markers = [
        "Brain Vision Data Exchange Marker File, Version 1.0",
        "[Common Infos]",
        f"DataFile={path.stem}.eeg",
        "[Marker Infos]",
    ]
    markers.extend(
        f"Mk{i}=Stimulus,S  {code - 1},{sample + 1},1,0"
        for i, (sample, code) in enumerate(events, 1)
    )
    path.with_suffix(".vmrk").write_text("\n".join(markers) + "\n")
    _write_events(path, 500, events)


class LegRecordings(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.mat = self.root / "sub-01_ses-02_task-MI.mat"
        self.header = self.root / "sub-01_ses-02_task-mi_eeg.vhdr"
        self.foot = self.root / "sub-1_ses-0_task-imagery_acq-foot_run-1_eeg.edf"

    def test_mat_and_brainvision_match_in_microvolts(self):
        x, events = _zuo()
        savemat(self.mat, {"EEG": x})
        self.assertEqual(
            list(legs.inventory("zuo", self.root)), [("P001", 2, self.mat)]
        )
        result = legs.read("zuo", self.mat)
        self.assertFalse(result["baseline_verified"])
        self.assertEqual(result["eeg"].shape, (100, 9, 200))
        np.testing.assert_array_equal(result["y"], np.arange(100) % 2)
        np.testing.assert_array_equal(result["first"], np.arange(100) < 50)
        np.testing.assert_allclose(result["eeg"].mean(1), 0, atol=1e-12)
        np.testing.assert_allclose(result["ptp_uv"], 500)
        self.assertEqual(result["aux"].shape, (100, 2))
        for name, channel in [("cue", "CZ"), ("pre", "FCZ"), ("eeg", "C3")]:
            peak = np.unravel_index(result[name][0].argmax(), (9, 200))
            self.assertEqual(peak, (legs.CHANNELS.index(channel), 100))
        _write_brainvision(self.header, x, events)
        converted = legs.read("zuo", self.header)
        for name in ("eeg", "pre", "cue", "aux", "ptp_uv", "y"):
            np.testing.assert_allclose(converted[name], result[name], atol=1e-8)
        marker = self.header.with_suffix(".vmrk")
        marker.write_text(marker.read_text().replace("S  1,", "S  4,", 1))
        with self.assertRaisesRegex(Unavailable, "markers disagree"):
            legs.read("zuo", self.header)
        with self.assertRaisesRegex(Unavailable, "Duplicate"):
            list(legs.inventory("zuo", self.root))

    def test_transposed_mat_and_invalid_markers(self):
        x, _ = _zuo()
        savemat(self.mat, {"data": x.T})
        self.assertEqual(legs.read("zuo", self.mat)["y"].sum(), 50)
        x[-1, 3000:3008] = 6
        savemat(self.mat, {"data": x})
        with self.assertRaisesRegex(Unavailable, "event sequence"):
            legs.read("zuo", self.mat)

    def test_imu_edf_uses_only_foot_events(self):
        self.foot.with_name(self.foot.name.replace("foot", "hand")).touch()
        events = [
            (2000 + i * 5000, side)
            for i, side in enumerate(
                ["left_foot", "right_foot", "right_foot", "left_foot"] * 6
            )
        ]
        _write_events(self.foot, 1000, events)
        rng = np.random.default_rng(42)
        signals = [
            edfio.EdfSignal(
                rng.normal(size=123000), 1000, label=c, physical_dimension="uV"
            )
            for c in legs.CHANNELS
        ]
        edfio.Edf(signals).write(self.foot)
        self.assertEqual(
            list(legs.inventory("imu", self.root)), [("P001", 0, self.foot)]
        )
        result = legs.read("imu", self.foot)
        np.testing.assert_array_equal(result["y"], [0, 1, 1, 0] * 6)
        np.testing.assert_array_equal(result["first"], np.arange(24) < 12)
        self.assertEqual(result["cue"].shape, (24, 9, 200))
        self.assertNotIn("pre", result)
        _write_events(self.foot, 1000, events[:-1])
        with self.assertRaisesRegex(Unavailable, "Classic Arrow"):
            legs.read("imu", self.foot)

    def test_metadata_only_is_unavailable(self):
        self.header.write_text("/annex/objects/test")
        with self.assertRaisesRegex(Unavailable, "pointers"):
            legs.read("zuo", self.header)
        with self.assertRaisesRegex(Unavailable, "Missing"):
            legs.read("imu", self.foot)
