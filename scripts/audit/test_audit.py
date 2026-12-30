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

import consolidate
import numpy as np
import pandas as pd
from calibration import calibrate, evaluate
from decoding import estimate
from measurements import local_series, time_course
from openpyxl import load_workbook
from questions import analysis_id, decision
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
        with self.assertRaisesRegex(ValueError, "Identifying"):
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

    def test_decisions_use_unrounded_adjusted_p(self):
        self.assertEqual(decision(0.5, 0.0501), "uncertain")
        self.assertEqual(decision(0.5, 0.05), "uncertain")
        self.assertEqual(decision(0.01, 0.0499), "positive")
        self.assertEqual(decision(-0.02, 0.01), "negative")
        self.assertEqual(decision(1, None), "descriptive")
        with self.assertRaises(ValueError):
            decision(1, 1.01)

    def test_reviewer_input_hides_answers(self):
        doc = self.doc()
        doc["tables"]["Questions"] = {
            "rows": [
                {
                    "question": "Q1",
                    "objective": "test",
                    "focus": "contrast",
                    "result": "hidden",
                }
            ]
        }
        doc["tables"]["Evidence links"] = {
            "rows": [
                {
                    "question": "Q1",
                    "measure": "metric",
                    "dataset": "test",
                    "unit": "rho",
                    "source": "Coverage",
                    "field": "value",
                    "filters": "{}",
                    "direction": "hidden",
                }
            ]
        }
        doc["analysis_id"] = analysis_id(doc)
        packet = api["blind_input"](doc)
        self.assertNotIn("hidden", json.dumps(packet))
        self.assertEqual(set(packet["tables"]), set(SOURCES))
        self.assertEqual(packet["analysis_id"], analysis_id(doc))

    def test_identifiers_and_complete_windows(self):
        values = pd.Series([20, 10, 20, None])
        with self.assertRaises(ValueError):
            local_series(values)
        cols = ["session", "block", "hand", "start_ms"]
        g = pd.MultiIndex.from_product(
            [[3, 5], ["early", "late"], ["right", "left"], range(0, 1001, 200)],
            names=cols,
        ).to_frame(index=False)
        g = g.assign(participant="synthetic", end_ms=g.start_ms + 1000, n=2)
        for electrode in ("C3", "C4", "O1", "O2"):
            for band in ("mu", "beta"):
                g[f"{electrode}_{band}_db"] = -1.0
        a = time_course(g)
        self.assertNotIn("participant", a)
        pd.testing.assert_frame_equal(a, time_course(g.sample(frac=1, random_state=42)))
        for bad in [g.iloc[:-1], pd.concat([g, g.iloc[:1]])]:
            with self.assertRaisesRegex(ValueError, "Unmatched"):
                time_course(bad)

    def test_version_identifies_results_independently_of_runtime(self):
        doc = self.doc()
        doc["inputs"][REQUIRED[0]]["use"] = "calculation"
        first = analysis_id(doc)
        doc["run"] = {}
        self.assertEqual(first, analysis_id(doc))
        doc["inputs"][REQUIRED[0]]["sha256"] = "1" * 64
        self.assertNotEqual(first, analysis_id(doc))
        doc["inputs"][REQUIRED[0]]["sha256"] = "a" * 64
        doc["tables"]["Coverage"]["rows"][0]["value"] = 100
        self.assertNotEqual(first, analysis_id(doc))

    def test_check_workbook_agrees_with_json(self):
        doc = self.doc()
        doc["analysis_id"] = analysis_id(doc)
        file = self.root / "Evidence.xlsx"
        api["excel"](doc, self.frames, file)
        package = self.root / "package.zip"
        with ZipFile(package, "w") as z:
            z.write(file, file.name)
        api["check_workbook"](package, doc)
        doc["tables"]["Coverage"]["rows"][0]["value"] = 7
        with self.assertRaisesRegex(ValueError, "Workbook mismatch"):
            api["check_workbook"](package, doc)

    def test_review_workbook_links_and_sources_are_checked(self):
        doc = self.doc()
        doc.update(analysis_id="synthetic", versions={"Input": "test"})
        doc["tables"]["Evidence links"] = {
            "rows": [{"source": "Coverage", "excel_row": 2}],
            "source": "test",
            "evidence": "test",
            "definition": "test link",
        }
        path = self.root / "Review.xlsx"
        api["excel"](doc, api["frames"](doc), path)
        api["check_workbook"](path, doc)
        for sheet, field, value, message in (
            ("Evidence links", "A2", None, "Unexpected link"),
            ("Inputs", "B2", "changed", "Workbook mismatch"),
            ("Index", "G8", "other", "Source version"),
        ):
            book = load_workbook(path)
            if value is None:
                book[sheet][field].hyperlink.location = "'Coverage'!A3"
            else:
                book[sheet][field] = value
            changed = self.root / "changed.xlsx"
            book.save(changed)
            book.close()
            with self.assertRaisesRegex(ValueError, message):
                api["check_workbook"](changed, doc)

    def test_reject_substituted_id_or_missing_workbook(self):
        doc = self.doc()
        doc["schema"] = api["CURRENT"]
        for name in api["registry"]({"Visits detail"}):
            doc["tables"].setdefault(name, {"rows": []})
        doc["analysis_id"] = analysis_id(doc)
        parts = {
            "evidence.json": api["encode"](doc),
            "README.md": b"guide",
            "studies.csv": b"register",
            "Evidence.xlsx": b"test",
        }
        for absent, error in [(False, "Changed analysis"), (True, "Missing study")]:
            if absent:
                del parts["Evidence.xlsx"]
            manifest = {
                "schema": api["CURRENT"],
                "analysis_id": "wrong",
                "files": {k: sha256(v).hexdigest() for k, v in parts.items()},
            }
            path = self.root / "package.zip"
            with ZipFile(path, "w") as z:
                z.writestr("manifest.json", json.dumps(manifest))
                for k, v in parts.items():
                    z.writestr(k, v)
            with self.assertRaisesRegex(ValueError, error):
                api["read_snapshot"](path)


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


class StudyReview(unittest.TestCase):
    """Cross-export checks using synthetic study rows only."""

    def setUp(self):
        self.result = {
            "questions": "Q4 Q8",
            "kind": "side",
            "dataset": "test",
            "sample": "all",
            "period": "all",
            "family": "decoding",
            "family_size": 2,
            "n": 5,
            "blocks": 8,
            "unit": "pp",
            "mean": 55.0,
            "reference_mean": 50.0,
            "estimate": 5.0,
            "contrast": "motor",
            "reference": "chance",
            "lo": -1,
            "hi": 11,
            "p": 0.04,
            "p_holm": 0.08,
        }
        self.unavailable = dict(
            self.result,
            contrast="missing",
            mean=None,
            estimate=None,
            p=None,
            p_holm=None,
            lo=None,
            hi=None,
        )

    def test_holm_includes_missing_tests_and_checks_recall(self):
        data = {
            "performance": [{"recall0": 50, "recall1": 60, "bacc": 55}],
            "effects": [self.result, self.unavailable],
            "associations": [dict(self.result, family_size=1, p_holm=0.04)],
        }
        consolidate.verify_statistics(data)
        for key, field, value in [
            ("effects", "p_holm", 0.04),
            ("effects", "estimate", 6),
            ("performance", "bacc", 56),
        ]:
            wrong = deepcopy(data)
            wrong[key][0][field] = value
            with self.assertRaises(AssertionError):
                consolidate.verify_statistics(wrong)

    def test_expected_families_counts_and_values(self):
        base = {
            "dataset": "test",
            "kind": "public",
            "sample": "all",
            "period": "first",
            "n": 6,
            "blocks": 6,
        }
        row = {**base, "model": "oas", "bacc": 55, "recall0": 60, "recall1": 50}
        data = {
            "performance": [row],
            "effects": [
                {
                    **base,
                    "family": "pretraining",
                    "contrast": str(i),
                    "reference": "ref",
                }
                for i in range(4)
            ],
            "associations": [
                {**base, "family": "first_block", "contrast": str(i), "outcome": "test"}
                for i in range(4)
            ],
        }
        consolidate.check_slots(data)
        for field, value in (("n", -2), ("bacc", 105)):
            bad = {**row, field: value}
            with self.assertRaises(ValueError):
                consolidate.check_slots({**data, "performance": [bad]})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            consolidate.check_slots({**data, "performance": [row, row]})
        with self.assertRaisesRegex(ValueError, "family"):
            consolidate.check_slots({**data, "effects": data["effects"][:-1]})

    def test_retired_rows_keep_their_excel_offsets(self):
        data = {
            "effects": [dict(self.result, sample="concordant"), self.result],
            "associations": [],
        }
        (link,) = consolidate.rows_for_review(data)
        self.assertEqual((link["source"], link["excel_row"]), ("V effects", 3))
        self.assertEqual(link["direction"], "uncertain")
        self.assertEqual(json.loads(link["filters"])["sample"], "all")

    def test_waveform_denominator_and_original_values(self):
        stats = {"blocks": 2, "median": 0.1, "q25": 0.05, "q75": 0.2}
        row = {
            "blocks": 2,
            "expected": 2,
            "missing": {},
            "trials": 10,
            "blocks_without_anchor_metadata": 0,
            "original_rms_ratio": stats,
        }
        row["replayed_within_tolerance"] = 0
        for key in (
            "different_trial_r",
            "replay_r",
            "replay_max_abs_nominal_uv",
            "replay_relative_error",
            "edge_rms_ratio",
            "centered_rms_ratio",
        ):
            row[key] = stats.copy()
        for method in ("original", "edge", "centered"):
            row[method + "_r"] = stats.copy()
            row[method + "_early_r"] = {**stats, "at_least_0.80": 0}
        sites = ["mi12_Trn1", "mi12_BarTrn1"]
        waves = {"conditions": {s: deepcopy(row) for s in sites}}
        quality = [
            dict(dataset=s, measure=k, total=n, **stats)
            for s in sites
            for k, n in {
                "relationship_trials": 10,
                "trials": 12,
                "repaired": 2,
                **dict.fromkeys(consolidate.ORIGINAL.values()),
            }.items()
        ]
        consolidate.check_waves(waves, quality)
        for item, field, value in [
            ("edge_early_r", "blocks", 1),
            ("edge_r", "q75", 5),
            ("original_r", "median", 0.2),
        ]:
            wrong = deepcopy(waves)
            wrong["conditions"][sites[0]][item][field] = value
            with self.assertRaises(ValueError):
                consolidate.check_waves(wrong, quality)

    def test_changed_archive_member(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "validation.zip"
            with ZipFile(path, "w") as z:
                z.writestr(
                    "manifest.json", json.dumps({"files": {"tables.json": "a" * 64}})
                )
                z.writestr("tables.json", b"{}")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                consolidate.archive(path, "manifest.json")
