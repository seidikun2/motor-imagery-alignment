"""Verify the review pipeline without any study data."""

import csv
import json
import runpy
import unittest
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd
from calibration import calibrate, evaluate
from decoding import estimate
from openpyxl import load_workbook
from tables import HERE, HISTORY, REQUIRED, SOURCES, locate, sha

api = runpy.run_path(str(HERE / "__main__.py"))


class AuditTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.inputs = {k: {"sha256": "a" * 64} for k in REQUIRED}
        self.frames = {
            k: pd.DataFrame({"value": [0.5], "note": ["=1+1"]}) for k in SOURCES
        }

    def doc(self):
        return api["payload"](self.frames, self.inputs, [])

    def test_register_and_sheets(self):
        with (HERE / "studies.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertTrue(all(None not in r and all(r.values()) for r in rows))
        archived = [row["archive"] for row in rows]
        self.assertEqual(len(archived), len(set(archived)))
        self.assertFalse(set(REQUIRED + HISTORY) - set(archived))
        self.assertTrue(all(len(k) <= 31 and all(meta) for k, meta in SOURCES.items()))

    def test_missing_and_conflicting_files(self):
        (self.root / "other").mkdir()
        name = "stub.zip"
        self.assertIsNone(locate(self.root, name))
        first = self.root / name
        second = self.root / "other" / name
        first.write_bytes(b"A")
        second.write_bytes(b"A")
        self.assertEqual(sha(locate(self.root, name)), sha(first))
        second.write_bytes(b"B")
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            locate(self.root, name)
        self.assertEqual(locate(self.root, name, sha(second)), second)
        self.assertIsNone(locate(self.root, name, "missing"))

    def test_legacy_requires_complete_workbook(self):
        self.frames["Coverage"].to_excel(self.root / "BCI-Review.xlsx", index=False)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            api["compare_legacy"](self.frames, self.root)

    def test_aggregate_only(self):
        self.frames["Coverage"]["Subject_ID"] = "synthetic"
        with self.assertRaisesRegex(ValueError, "Non-aggregate"):
            self.doc()

    def test_sensitive_to_source_and_numerical_changes(self):
        reference = self.doc()
        trial = deepcopy(reference)
        trial["tables"]["Coverage"]["rows"][0]["value"] += 1e-10
        api["compare"](reference, trial)
        trial["tables"]["Coverage"]["rows"][0]["value"] += 1e-5
        with self.assertRaises(AssertionError):
            api["compare"](reference, trial)
        trial["inputs"][REQUIRED[0]]["sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "Source changed"):
            api["compare"](reference, trial)

    def test_verify_every_zip_member(self):
        doc = self.doc()
        raw = api["encode"](doc)
        name = self.root / "snapshot.zip"
        files = {"evidence.json": raw, "report": b"text"}
        manifest = {
            "schema": api["SCHEMA"],
            "files": {k: sha256(v).hexdigest() for k, v in files.items()},
        }

        def write(items):
            with ZipFile(name, "w") as z:
                z.writestr("manifest.json", json.dumps(manifest))
                for k, v in items.items():
                    z.writestr(k, v)

        write(files)
        self.assertEqual(api["read_snapshot"](name), doc)
        write({**files, "report": b"changed"})
        with self.assertRaisesRegex(ValueError, "checksum"):
            api["read_snapshot"](name)
        write({"evidence.json": raw})
        with self.assertRaisesRegex(ValueError, "incomplete"):
            api["read_snapshot"](name)

    def test_workbook_has_index_and_literal_text(self):
        path = self.root / "book.xlsx"
        api["excel"](self.doc(), self.frames, path)
        book = load_workbook(path)
        self.addCleanup(book.close)
        self.assertEqual(book.sheetnames, ["Index", *SOURCES, "Inputs"])
        for i, k in enumerate(SOURCES, 2):
            self.assertEqual(book["Index"][f"A{i}"].hyperlink.location, f"'{k}'!A1")
            self.assertEqual(book[k]["B2"].data_type, "s")

    def test_exact_two_sided_sign_flip(self):
        result = estimate([1, 1, 1, 1], test=True)
        self.assertEqual(result["p"], 2 / 16)
        self.assertEqual((result["lo"], result["hi"]), (1, 1))
        self.assertEqual(estimate([1, -1], test=True)["p"], 1)


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(32)
        self.source = (rng.normal(size=(20, 4)), np.tile([0, 1], 10))
        self.target = SimpleNamespace(x=rng.normal(size=(16, 4)), y=np.tile([0, 1], 8))

    def test_test_labels_never_change_the_fitted_scores(self):
        scores = calibrate(self.source, self.target)
        self.target.y[8:] = 1 - self.target.y[8:]
        changed = calibrate(self.source, self.target)
        for model in "ABCD":
            np.testing.assert_array_equal(scores[model], changed[model])
        metrics = evaluate(self.target.y[8:], scores)
        np.testing.assert_allclose(
            metrics.loc[list("ABC"), "auc"], metrics.loc["A", "auc"]
        )

    def test_centering_does_not_use_target_labels(self):
        scores = calibrate(self.source, self.target)
        self.target.y[:8] = 0
        single = calibrate(self.source, self.target)
        self.assertEqual(set(single), {"A", "B"})
        for model in single:
            np.testing.assert_array_equal(scores[model], single[model])

    def test_later_samples_do_not_affect_earlier_predictions(self):
        scores = calibrate(self.source, self.target)
        self.target.x[-1] += 1e6
        altered = calibrate(self.source, self.target)
        for model in scores:
            np.testing.assert_allclose(scores[model][:-1], altered[model][:-1])
