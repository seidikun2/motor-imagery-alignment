"""Leakage, dimensionality, report and checkpoint contracts without internet access."""

import unittest
from io import BytesIO
from itertools import permutations, product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook
from pptx import Presentation
from test_extensive_readers import write_stieger

from mi_alignment.extensive import evidence, foundation, pipeline, recordings, report
from mi_alignment.extensive import representation as rep
from mi_alignment.replay import K


class GeometryTests(unittest.TestCase):
    def test_rank_bound_and_negative_generalization(self):
        y = np.tile([1, 2, 3, 4], 12)
        first = np.arange(len(y)) < 24
        x = np.eye(4)[y - 1]
        two = rep.geometry(x, y, first, (1, 2))
        four = rep.geometry(x, y, first, (1, 2, 3, 4))
        self.assertEqual(two["fitted_axes"], 1)
        self.assertNotIn("cv_2", two)
        self.assertEqual(four["fitted_axes"], 3)
        self.assertAlmostEqual(four["cv_trace"], 1)
        self.assertAlmostEqual(four["balanced_trace"], 1)
        self.assertAlmostEqual(four["participation_ratio"], 3)
        x[~first] *= -1
        reverse = rep.geometry(x, y, first, (1, 2, 3, 4))
        self.assertAlmostEqual(reverse["cv_trace"], -1)
        self.assertAlmostEqual(reverse["d2_1_2"], -2)
        self.assertAlmostEqual(reverse["stability_3"], -1)
        self.assertEqual(reverse["train_1"], four["train_1"])

    def test_prefix_labels_do_not_change_replay(self):
        y = np.tile([1, 2], 24)
        first = np.arange(48) < 24
        x = (1.5 - y[:, None]) * 2 + 10
        model = (np.ones(1), np.zeros(1))
        score = rep.replay(model, x, y, first)
        self.assertEqual(score["bacc"], 100)
        self.assertEqual(score["frozen_bacc"], 50)
        y[:K] = 4
        self.assertEqual(score, rep.replay(model, x, y, first))
        self.assertEqual(pipeline.targets("stieger", [1, 3, 5, 6, 7, 9]), [7, 9])

    def test_permutation_expectation_cancels_dimensional_bias(self):
        y = np.repeat([1, 2], 3)
        first = np.zeros(len(y), bool)
        x = np.random.default_rng(5).normal(size=(len(y), 700))
        scores = []
        for a, b in product(permutations([1, 2, 3]), permutations([5, 7, 9])):
            values = np.array(a + b)
            scores.append(rep.cka(x, y, first, {"db": values})["cka_excess_db"])
        self.assertAlmostEqual(np.mean(scores), 0)

    def test_one_vote_per_person_despite_unequal_follow_up(self):
        rows = [
            {"participant": pid, "a": a, "b": b}
            for pid, a, b in (
                ("P1", 60, 40),
                ("P1", 60, 40),
                ("P2", 60, 70),
                ("P3", 63, 60),
                ("P4", 60, None),
            )
        ]
        score = evidence.effect(rows, "a", "pp", "b")
        self.assertEqual(score["n"], 3)
        self.assertAlmostEqual(score["estimate"], 13 / 3)
        self.assertAlmostEqual(score["harmed_pct"], 100 / 3)
        self.assertAlmostEqual(score["gain_10pp_pct"], 100 / 3)
        self.assertAlmostEqual(evidence.icc(np.array([[2, 2], [3, 3], [4, 4]])), 1)


class ModelStub:
    def __init__(self):
        self.metadata = {"source": "unit_test", "seed": 11, "tuned_sha256": "fixture"}
        self.trained = []

    def transform(self, x, *, random=False):
        return x[:, :, int(random)]

    def finetune(self, x, y):
        self.trained.append((x, y))
        return self


class StudyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_reserved_data_and_aliases_rejected(self):
        for name in ("MI-12", "mi12", "Mi_12"):
            with self.assertRaisesRegex(ValueError, "reserved"):
                list(recordings.inventory(self.root / name, None, None))
        path = self.root / "MI-12"
        path.mkdir()
        (self.root / "alias").symlink_to(path)
        with self.assertRaisesRegex(ValueError, "reserved"):
            list(recordings.inventory(self.root / "alias", None, None))
        (self.root / "S1_Session_5.mat").symlink_to(path / "P001.mat")
        with self.assertRaisesRegex(ValueError, "reserved"):
            list(recordings.inventory(self.root, None, None))

    def test_refresh_replay_reports_and_source_only_finetune(self):
        write_stieger(self.root)
        inventory = list(recordings.inventory(self.root, None, None))
        visits, coverage = pipeline.prepare(self.root, inventory, {})
        self.assertEqual(len(visits), 2)
        self.assertEqual([r["status"] for r in coverage], ["Processed"] * 2)
        token = visits[0]["token"]
        (self.root / f"{token}.npz").write_bytes(b"invalid")
        visits, coverage = pipeline.prepare(self.root, inventory, {"P001": "MBSR"})
        self.assertEqual([r["status"] for r in coverage], ["Processed", "Reused"])
        rows = pipeline.classical(self.root, visits)
        self.assertNotIn("bacc", rows[0])
        self.assertIsNotNone(rows[1]["bacc"])
        self.assertEqual(rows[1]["group"], "MBSR")
        self.assertEqual(rows[1]["peak_visit"], 5)
        tables = evidence.classical(visits, coverage)
        model = ModelStub()
        args = (self.root, visits, model, "tiny")
        scores, audit = foundation.run(*args)
        self.assertEqual(len(scores), 5)
        self.assertEqual({r["session"] for r in scores}, {7})
        source = pipeline.read(self.root, token)[1]
        np.testing.assert_array_equal(model.trained[0][0], source["eeg"])
        np.testing.assert_array_equal(model.trained[0][1], source["y"])
        with patch.object(model, "finetune", side_effect=AssertionError):
            self.assertEqual(foundation.run(*args), (scores, audit))
        tables.update(evidence.model_tables(scores, audit, {"tiny": model.metadata}))
        self.assertEqual(tables["D Comparisons"][0]["family_size"], 32)
        self.assertEqual(tables["D Geometry"][0]["family_size"], 40)
        model.metadata["seed"] = 22
        with patch.object(
            model, "finetune", side_effect=recordings.Unavailable("Zero channel IQR")
        ):
            excluded, log = foundation.run(*args)
        self.assertFalse(excluded)
        self.assertEqual(log[0]["status"], "Zero channel IQR")
        report.publish(self.root, tables, {"tiny": "Unit test"})
        with ZipFile(self.root / "extensive-partial.zip") as bundle:
            self.assertIsNone(bundle.testzip())
            self.assertEqual(
                set(bundle.namelist()), {"Results.xlsx", "Study.html", "Figures.pptx"}
            )
            wb = load_workbook(BytesIO(bundle.read("Results.xlsx")), read_only=True)
            self.assertTrue(
                {"A Power", "B Geometry", "C Prediction", "D Comparisons"}
                <= set(wb.sheetnames)
            )
            self.assertEqual(wb["D Visits"].max_row, 7)
            self.assertGreaterEqual(
                len(Presentation(BytesIO(bundle.read("Figures.pptx"))).slides), 3
            )
            self.assertIn(b"Unit test", bundle.read("Study.html"))
            self.assertNotIn(b"P001", bundle.read("Study.html"))
            wb.close()
