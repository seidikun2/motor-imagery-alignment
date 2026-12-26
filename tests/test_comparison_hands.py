"""Synthetic hand visits verify units, trial identity and chronology."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from scipy.io import savemat

from mi_alignment import checkpoints
from mi_alignment.comparison import hands
from mi_alignment.data import Unavailable
from mi_alignment.extensive import pipeline, recordings
from mi_alignment.replication import cohorts, readers


class HandRecordings(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = self.root / "extensive.parts"
        self.farabbi = self.root / "Farabbi"
        self.args = (self.root, self.root / "native", self.root, None, self.farabbi)

    def _manifest(self, sites):
        self.cache.mkdir(exist_ok=True)
        index = []
        y = np.tile([1, 2, 3, 4], 5)
        for i, site in enumerate(sites):
            token = checkpoints.digest(i)
            identity = {"dataset": site, "participant": "P001", "session": 1}
            index.append({"row": identity, "token": token})
            row = dict(**identity, retained=20, channels=" ".join(readers.COMMON))
            row["aux"] = "EMG" if site == "openbmi" else "EOG"
            np.savez(
                self.cache / f"{token}.npz",
                metadata=pipeline.dump({"row": row, "token": token}),
                y=y,
                first=np.arange(20) < 9,
                eeg=np.zeros((20, 7, 200)),
                eeg_ptp_uv=np.arange(20) + 1,
                mu_asymmetry_db=np.arange(20),
                beta_asymmetry_db=-np.arange(20),
                aux_rms_uv=np.full(20, 2.0),
            )
        data = {"index": index}
        self._save(data)
        return data

    def _save(self, data):
        pipeline.atomic_json(
            self.cache / "run.json", {"data": data, "digest": checkpoints.digest(data)}
        )

    def test_only_indexed_visits_and_original_halves(self):
        self._manifest(recordings.SOURCES)
        (self.cache / ("0" * 64 + ".npz")).touch()
        with patch.object(pipeline, "prepare", side_effect=AssertionError):
            visits, failures = hands.prepare(*self.args)
        self.assertEqual(failures, [])
        self.assertEqual([v[0] for v in visits], list(recordings.SOURCES))
        selected = np.array([0, 1, 4, 5, 8, 9, 12, 13, 16, 17])
        for site, _, _, item in visits:
            data = hands.read(item)
            self.assertTrue(hands.dependencies(item)[0].is_file())
            self.assertEqual(data["channels"], readers.COMMON)
            np.testing.assert_array_equal(data["y"], [1, 0] * 5)
            np.testing.assert_array_equal(data["first"], selected < 9)
            np.testing.assert_array_equal(data["ptp_uv"], selected + 1)
            np.testing.assert_array_equal(data["mu_asymmetry_db"], selected)
            np.testing.assert_array_equal(data["beta_asymmetry_db"], -selected)
            if site == "openbmi":
                self.assertNotIn("aux", data)
                self.assertEqual(data["emg"].shape, (10, 1))
                np.testing.assert_allclose(data["emg"], np.log(4))

    def test_invalid_manifest_and_mismatched_metadata(self):
        data = self._manifest(["stieger"])
        data["index"][0]["row"]["participant"] = "P002"
        self._save(data)
        visits, _ = hands.prepare(*self.args)
        with self.assertRaises(Unavailable):
            hands.read(visits[0][-1])
        data["index"] *= 2
        self._save(data)
        for digest in (checkpoints.digest(data), "wrong"):
            pipeline.atomic_json(
                self.cache / "run.json", {"data": data, "digest": digest}
            )
            visits, errors = hands.prepare(*self.args)
            self.assertFalse(visits)
            self.assertTrue(errors)
            self.assertNotIn("P002", str(errors))

    def test_extract_bnci_without_stieger_and_keep_only_hands(self):
        folder = self.root / "001-2014"
        folder.mkdir()
        x = np.random.default_rng(42).normal(size=(40 * 1250, 25))
        x[20 * 1250, 7] = np.nan  # C3 invalid on a left trial after the half split.
        run = {
            "X": x,
            "fs": 250,
            "trial": 1 + np.arange(40) * 1250,
            "y": [1, 2, 3, 4] * 10,
        }
        for phase in ("T", "E"):
            savemat(folder / f"A01{phase}.mat", {"data": run})
        # A partial archive can be completed without writing to the original study.
        index = self._manifest(["stieger"])
        for day in (1, 2):
            index["index"].append(
                {
                    "row": {"dataset": "bnci2a", "participant": "P001", "session": day},
                    "token": checkpoints.digest(day),
                }
            )
        self._save(index)
        original = list(self.cache.iterdir())
        visits, errors = hands.prepare(*self.args)
        self.assertEqual(errors, [])
        self.assertEqual(original, list(self.cache.iterdir()))
        self.assertEqual(visits.pop(0)[0], "stieger")
        self.assertEqual(
            [v[:3] for v in visits], [("bnci2a", "P001", d) for d in (1, 2)]
        )
        data = hands.read(visits[0][-1])
        self.assertEqual(
            hands.dependencies(visits[0][-1])[0].parent,
            self.root / "study.parts" / "hands",
        )
        np.testing.assert_array_equal(data["y"], [0, 1] * 5 + [1] + [0, 1] * 4)
        np.testing.assert_array_equal(data["first"], np.arange(19) < 10)
        self.assertEqual(data["eeg"].shape, (19, 7, 200))
        np.testing.assert_allclose(data["eeg"].mean(1), 0, atol=1e-6)
        self.assertEqual(data["aux"].shape, (19, 1))
        expected = np.log(x[1000:1250, -3:].var(axis=0).mean())
        self.assertAlmostEqual(data["aux"][0, 0], expected)

    def test_farabbi_converts_volts_and_isolates_broken_archives(self):
        self.farabbi.mkdir()
        (self.farabbi / "01.zip").write_bytes(b"damaged")
        with ZipFile(self.farabbi / "02.zip", "w") as archive:
            for day in (1, 2, 3):
                for run in range(4):
                    archive.writestr(f"a_session_{day}/run{run}.gdf", str(run))
        x = np.random.default_rng(13).normal(size=(12500, 7))
        cues = 500 + np.arange(10) * 1250

        def fake_gdf(path):
            date = 4 - int(path.read_text())
            return date, cohorts.Run(
                x * date * 1e-6, readers.COMMON, 250, cues, [2, 1] * 5
            )

        with patch.object(cohorts, "_gdf", fake_gdf):
            visits, errors = hands.prepare(*self.args)
        self.assertFalse(self.cache.exists())
        self.assertEqual(errors, [{"dataset": "farabbi", "reason": "BadZipFile"}])
        self.assertEqual(
            [v[:3] for v in visits], [("farabbi", "P002", d) for d in (1, 2, 3)]
        )
        data = hands.read(visits[0][-1])
        np.testing.assert_array_equal(data["y"], [0, 1] * 20)
        np.testing.assert_array_equal(data["first"], np.arange(40) < 20)
        peak = max(np.ptp(x[a : a + 250], axis=0).max() for a in (125, 1000))
        np.testing.assert_allclose(data["ptp_uv"][::10], np.arange(1, 5) * peak)
        with patch.object(cohorts, "_gdf", side_effect=AssertionError):
            self.assertEqual(hands.prepare(*self.args)[0], visits)
