"""Synthetic native files for testing cue timing, label maps and trial order."""

import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from scipy.io import savemat

from mi_alignment.data import Unavailable
from mi_alignment.extensive import recordings
from mi_alignment.replication import readers


def write_stieger(root, person=1, days=(5, 7)):
    """Write six runs per task and visit, with 24 observations per half."""
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    names = recordings.NATIVE[::-1]
    fields = "runnumber tasknumber targetnumber artifact result resultind triallength"
    paths = []
    for day in days:
        rng = np.random.default_rng([person, day])
        events = np.empty(96, dtype=[(k, "f8") for k in fields.split()])
        signals, clocks = np.empty(96, object), np.empty(96, object)
        for i in range(96):
            block, run = divmod(i // 8, 6)
            task = 1 if run < 3 else 3
            target = 1 + i % (2 if task == 1 else 4)
            number = 9 * block + run + (1 if task == 1 else 4)
            hit = np.nan if i == 0 else int(rng.random() < 0.65)
            events[i] = number, task, target, 0, hit, 5001, 1.0
            x = rng.standard_normal((len(names), 5010), dtype=np.float32)
            if target <= 2:
                side = names.index("C4" if target == 1 else "C3")
                x[side, 2500:5000] += rng.uniform(0, 0.6) * np.sin(
                    2 * np.pi * 20 * np.arange(2500) / 1000
                )
            x[:, 5000:] = np.nan  # The result and all later samples must be excluded.
            signals[i], clocks[i] = x, np.arange(5010) - 2000
        bci = {
            "SRATE": 1000,
            "TrialData": events,
            "data": signals,
            "time": clocks,
            "chaninfo": {"label": np.array(names, object)},
        }
        paths.append(root / f"S{person}_Session_{day}.mat")
        savemat(paths[-1], {"BCI": bci})
    return paths


class NativeReaders(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.mat = self.root / "session.mat"
        self.rng = np.random.default_rng(6)

    def test_stieger_lateral_and_two_dimensional_runs(self):
        (path,) = write_stieger(self.root, days=(5,))
        tasks = dict(recordings.horizontal_and_2d(path))
        self.assertEqual(tasks.keys(), {1, 3})
        self.assertEqual(tasks[1].counts["cursor_valid"], 47)
        self.assertEqual(tasks[1].counts["cursor_trials"], 48)
        self.assertNotIn("cursor_pct", tasks[3].counts)
        for task, labels in ((1, [1, 2]), (3, [1, 2, 3, 4])):
            v = tasks[task]
            self.assertEqual(v.names, recordings.NATIVE)
            self.assertEqual(v.x.shape, (48, 17, 5000))
            self.assertTrue(np.isfinite(v.x).all())
            np.testing.assert_array_equal(v.y, labels * (48 // len(labels)))
            np.testing.assert_array_equal(v.first, np.arange(48) < 24)

    def test_openbmi_emg_and_split_before_exclusions(self):
        x = self.rng.normal(size=(20000, 7))
        emg = self.rng.normal(size=(20000, 4))
        train = {
            "fs": 1000,
            "x": x,
            "chan": np.array(readers.COMMON, object),
            "class": np.array([[1, "right"], [2, "left"]], object),
            "t": [2000, 7000, 12000, 17001],
            "y_dec": [2, 1, 2, 1],
        }
        for aux in (emg, emg.T, None):
            if aux is not None:
                train["EMG"] = aux
            else:
                del train["EMG"]
            savemat(self.mat, {"EEG_MI_train": train, "EEG_MI_test": "unused"})
            self.assertEqual(len(next(readers.continuous("openbmi", self.mat))), 5)
            v = recordings.external("openbmi", self.mat)
            self.assertEqual(v.counts, {"recorded": 4, "retained": 3})
            np.testing.assert_array_equal(v.first, [True, True, False])
            np.testing.assert_array_equal(v.y, [2, 1, 2])
            np.testing.assert_array_equal(v.x[1], x[5000:10000].T)
            if aux is emg:
                np.testing.assert_array_equal(v.aux[-1], emg[10000:15000].T)
            else:
                self.assertIsNone(v.aux)

    def test_bnci_one_based_trial_starts_and_eog(self):
        x = self.rng.normal(size=(5000, 25))
        run = {"X": x, "fs": 250, "trial": 1 + np.arange(4) * 1250, "y": [1, 2, 3, 4]}
        for missing in (False, True):
            if missing:
                x[0, -1] = np.nan
            savemat(self.mat, {"data": np.array([{"trial": []}, run], object)})
            old = next(readers.continuous("bnci2a", self.mat))
            self.assertEqual(len(old), 5)
            np.testing.assert_array_equal(old[1], [500, 1750, 3000, 4250])
            v = recordings.external("bnci2a", self.mat)
            np.testing.assert_array_equal(v.y, [2, 1, 3, 4])
            np.testing.assert_array_equal(v.first, [True, True, False, False])
            np.testing.assert_array_equal(v.x[0, 2], x[:1250, 7])
            if missing:
                self.assertIsNone(v.aux)
            else:
                np.testing.assert_array_equal(v.aux[2], x[2500:3750, -3:].T)

    def test_zhou_optional_and_seven_sessions_required(self):
        path = self.root / "S01.zip"
        with ZipFile(path, "w") as archive:
            archive.writestr("__MACOSX/day1/A.npz", b"")
            for day in range(7, 1, -1):
                archive.writestr(f"day{day}/A.npz", b"")
        self.assertEqual(list(recordings.inventory(self.root, None, None)), [])
        self.assertEqual(
            list(recordings.inventory(self.root, None, self.root)),
            [("zhou", 1, 0, path)],
        )
        with self.assertRaisesRegex(Unavailable, "seven Zhou"):
            recordings.zhou_days(path)
        with ZipFile(path, "a") as archive:
            archive.writestr("day1/B.npz", b"")
            archive.writestr("day1/A.npz", b"")
        days = recordings.zhou_days(path)
        self.assertEqual(days[0], ["day1/A.npz", "day1/B.npz"])
        self.assertEqual(days[1:], [[f"day{d}/A.npz"] for d in range(2, 8)])

    def test_zhou_shared_layout_and_one_scale_per_recording(self):
        for person, width, unit in ((1, 46, "uV"), (13, 29, "V")):
            path = self.root / f"S{person:02}.zip"
            x = self.rng.normal(size=(5000, width))
            x[:2500, :26] *= 1e-6  # A quiet epoch must keep the run's scale.
            raw = x.copy() if unit == "uV" else x * 1e-6
            raw[:, 28:] = 769  # Trigger and mastoids cannot set EEG units.
            with ZipFile(path, "w") as archive:
                for name, codes in (("A", [769, 770]), ("B", [771, 780])):
                    buf = BytesIO()
                    np.savez(
                        buf,
                        SampleRate=500,
                        signal=raw,
                        MarkOnSignal=np.column_stack(([1000, 3500], codes)),
                    )
                    archive.writestr(f"{name}.npz", buf.getvalue())
            v = recordings.zhou_visit(path, ["A.npz", "B.npz"])
            np.testing.assert_array_equal(v.y, [2, 1, 3, 4])
            np.testing.assert_array_equal(v.first, [True, True, False, False])
            np.testing.assert_allclose(v.x[:2, 2].ravel(), x[:, 13])
            np.testing.assert_allclose(v.aux[1], x[2500:, 26:28].T)
            self.assertEqual(v.counts["source_units_by_run"], f"{unit} {unit}")
            self.assertIn("Inferred", v.counts["scale_status"])
            self.assertIn("hEOG", v.counts["aux_status"])

    def test_zhou_flat_eog_keeps_eeg_and_records_missing_control(self):
        path = self.root / "S01.zip"
        x = self.rng.normal(size=(2500, 46))
        x[:, 27] = 0
        buf = BytesIO()
        np.savez(buf, SampleRate=500, signal=x, MarkOnSignal=[[1000, 770]])
        with ZipFile(path, "w") as archive:
            archive.writestr("run.npz", buf.getvalue())
        v = recordings.zhou_visit(path, ["run.npz"])
        self.assertIsNone(v.aux)
        self.assertIn("unavailable", v.counts["aux_status"])
        self.assertEqual(v.counts["retained"], 1)

    def test_common_channel_failure_is_local_to_the_trial(self):
        rows = recordings.Collector(readers.COMMON, 250)
        x = self.rng.normal(size=(7, 1250))
        rows.add(x, 1, True)
        x[1] = 0
        rows.add(x, 2, True)
        rows.add(x[:, :1200], 1, False)
        self.assertEqual(rows.finish().counts, {"recorded": 3, "retained": 1})
        with self.assertRaises(Unavailable):
            recordings.Collector((*readers.COMMON, "C3"), 250)
