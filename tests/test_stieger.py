"""Small local MATLAB fixtures for the pre-feedback LR study."""

import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from scipy.io import loadmat, savemat
from scipy.signal import butter, resample_poly, sosfiltfilt

from mi_alignment import stieger
from mi_alignment.__main__ import main
from mi_alignment.data import Unavailable
from mi_alignment.report import verify


def fixture(day, n=12, *, milliseconds=True):
    names = [
        "VEOG",
        "F3",
        "F4",
        "FC1",
        "FC2",
        "C3",
        "CZ",
        "C4",
        "CP1",
        "CP2",
        "P3",
        "P4",
        "PZ",
        "O1",
        "O2",
    ]
    data, time = np.empty(n, object), np.empty(n, object)
    trials = np.empty(
        n,
        dtype=[
            (field, "f8")
            for field in (
                "tasknumber",
                "targetnumber",
                "artifact",
                "resultind",
                "triallength",
                "runnumber",
                "result",
            )
        ],
    )
    rng = np.random.default_rng(day)
    for i in range(n):
        duration = 40 + (i % 5) * 40
        clock = np.arange(4200 + duration) - 2000
        time[i] = clock if milliseconds else clock / 1000
        data[i] = rng.normal(size=(len(names), len(clock))).astype("f4")
        trials[i] = (
            1,
            1 + i % 2,
            0,
            4001 + duration,
            duration / 1000,
            1 + i // 25,
            (i // 2) % 2,
        )
    return {
        "SRATE": 1000,
        "data": data,
        "time": time,
        "TrialData": trials,
        "chaninfo": {"label": np.array(names, object), "noisechan": []},
    }


class Stieger(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "Stieger MAT"
        self.root.mkdir()
        self.output = self.root.parent / "pilot.zip"
        self.audit = []

    def read(self, bci):
        savemat(self.root / "S1_Session_1.mat", {"BCI": bci})
        return stieger.read_day(self.root, 1, 1, audit=self.audit)

    def test_lr_orientation_exclusions_and_order(self):
        bci = fixture(1)
        trials = bci["TrialData"]
        trials["tasknumber"][[1, 2]] = [3, 2]
        trials["targetnumber"][3] = 4
        trials["artifact"][4] = 1
        trials["resultind"][5] = 0
        trials["resultind"][6] -= 40
        trials["resultind"][7] = np.nan
        bci["time"][8][-1] += 1
        bci["data"][9][2, 3000] = np.nan
        trials["result"][10] = np.nan
        x, y, names = self.read(bci)
        self.assertEqual(y.tolist(), [2, 2, 1])
        self.assertNotIn("VEOG", names)
        self.assertEqual(x.shape, (3, 14, 300))
        self.assertEqual(
            self.audit[0]["excluded"],
            {
                "other_task": 2,
                "invalid_lr_target": 1,
                "artifact": 1,
                "invalid_result_index": 1,
                "inconsistent_time_origin": 1,
                "missing_result_index": 1,
                "invalid_time_grid": 1,
                "nonfinite_window": 1,
            },
        )
        self.assertAlmostEqual(self.audit[0]["control_offset_s"]["median"], 2)
        sos = butter(4, [5, 35], btype="bandpass", fs=1000, output="sos")
        expected = resample_poly(
            sosfiltfilt(sos, bci["data"][0][5, 2500:4000].astype(float)), 1, 5
        )
        assert_allclose(x[0, names.index("C3")], expected, atol=1e-10)

    def test_interpolation_is_epoch_local_and_ignores_outcome(self):
        bci = fixture(2, milliseconds=False)
        bci["chaninfo"]["noisechan"] = [6]
        x, y, names = self.read(bci)
        self.assertEqual(self.audit[0]["time_units"], {"s": 12})
        self.assertEqual(self.audit[0]["interpolated"], ["C3"])
        for trial in bci["data"]:
            trial[:, :2500] = 100
            trial[:, 4000:] = 200
            trial[5] = 1000
        bci["data"][-1][:, 2500:4000] *= 5
        bci["TrialData"]["result"][:] = 0
        second, labels, _ = self.read(bci)
        assert_allclose(y, labels)
        assert_allclose(x[:-1], second[:-1], atol=1e-9)
        self.assertFalse(np.allclose(x[-1], second[-1]))
        self.assertTrue(np.std(x[:, names.index("C3")]) > 0)

    def test_holdout_and_bad_timing(self):
        with self.assertRaises(ValueError):
            stieger.read_day(self.root, 1, 5, audit=self.audit)
        self.assertFalse(self.audit)
        bci = fixture(3)
        bci["TrialData"]["resultind"] -= 2000
        with self.assertRaisesRegex(Unavailable, "no_eligible_lr_trials"):
            self.read(bci)
        self.assertEqual(self.audit[0]["excluded"], {"inconsistent_time_origin": 12})
        bci["SRATE"] = 250
        with self.assertRaisesRegex(Unavailable, "unexpected_sampling_rate"):
            self.read(bci)

    def test_archive_and_no_day_substitution(self):
        for day in (1, 2, 4):
            bci = fixture(day, 40, milliseconds=day != 2)
            savemat(
                self.root / f"S1_Session_{day}.mat",
                {"BCI": bci},
                do_compression=day == 4,
            )
        (self.root / "S1_Session_5.mat").write_bytes(b"reserved")
        with patch("mi_alignment.stieger.loadmat", wraps=loadmat) as reader:
            main(
                [
                    "--stieger",
                    str(self.root),
                    "--limit",
                    "1",
                    "--output",
                    str(self.output),
                ]
            )
        self.assertEqual(
            [call.args[0].name for call in reader.call_args_list],
            [f"S1_Session_{d}.mat" for d in (1, 2, 4)],
        )
        self.assertEqual(verify(self.output)["days"], "2")
        with zipfile.ZipFile(self.output) as z:
            meta = json.loads(z.read("manifest.json"))
            self.assertEqual(meta["dataset"], "Stieger2021 LR")
            self.assertEqual(meta["fs"], 200)
            self.assertEqual(meta["samples"], [0, 300])
            self.assertIn("source", meta)
            self.assertEqual(meta["session_audit"][2]["error"], "missing_mat")
            self.assertNotIn("Ma2022", z.read("README.md").decode())
            self.assertNotIn(str(self.root), str(meta))
            self.assertNotIn("M1 acquisition", str(meta))

    def test_missing_source_and_invalid_file(self):
        (self.root / "S1_Session_5.mat").touch()
        args = [
            "--stieger",
            str(self.root),
            "--limit",
            "1",
            "--output",
            str(self.output),
        ]
        with patch("mi_alignment.stieger.loadmat") as reader:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(args)
            reader.assert_not_called()
        self.assertFalse(self.output.exists())
        (self.root / "S1_Session_1.mat").touch()
        with self.assertRaisesRegex(Unavailable, "invalid_mat"):
            stieger.read_day(self.root, 1, 1, audit=self.audit)

    def test_marker_boundaries(self):
        from types import SimpleNamespace

        trial = SimpleNamespace(resultind=np.array([]), triallength=np.array([]))
        with self.assertRaisesRegex(Unavailable, "missing_result_index"):
            stieger.check_result(trial, 5000, [])
        trial.resultind = 4000
        with self.assertRaisesRegex(Unavailable, "short_window"):
            stieger.check_result(trial, 5000, [])
        trial.resultind = 4001
        stieger.check_result(trial, 5000, [])
        trial.triallength = 0.001
        stieger.check_result(trial, 5000, [])
        trial.triallength = 0.002
        with self.assertRaisesRegex(Unavailable, "inconsistent_time_origin"):
            stieger.check_result(trial, 5000, [])

    def test_independent_combined_command(self):
        (self.root / "S1_Session_1.mat").touch()
        with patch("mi_alignment.__main__.run") as run:
            main(
                [
                    "--stieger",
                    str(self.root),
                    "--simulate",
                    "--output",
                    str(self.output),
                ]
            )
        sim, real = run.call_args_list
        self.assertEqual(
            sim.args, (self.root.parent / "pilot-simulation.zip", None, 6, False)
        )
        self.assertEqual(real.args, (self.output, self.root, 62, False))
        self.assertTrue(real.kwargs["use_stieger"])
        for args in (["--data", str(self.root)], ["--limit", "63"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--stieger", str(self.root), *args])
