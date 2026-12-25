"""Chronological MI-12 decoding on synthetic data only."""

import json
import unittest
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from mi_alignment.mi12 import analysis, report, screen, within, workflow


def visit(labels=None):
    y = np.asarray(labels if labels is not None else [0, 1] * 10)
    x = np.zeros((len(y), 105))
    x[:, 0] = (2 * y - 1) * np.linspace(1, 2, len(y))
    return analysis.Visit(
        "private-code",
        0,
        "BarTrn1",
        x,
        y,
        np.zeros_like(x),
        np.full((len(y), 2), -2.0),
        full_cov=x,
    )


class Chronology(unittest.TestCase):
    def test_exact_training_rows_and_odd_late_half(self):
        v = visit([0, 0, 0, 0, 1, 1, 1, 1] + [1, 0] * 3 + [1] * 3)
        block, rows = within.decode(v, 1, False)
        self.assertEqual([r["trial"] for r in rows if r["trained"]], [1, 2, 3, 5, 6, 7])
        self.assertEqual([r["trial"] for r in rows if r["expanded"]], list(range(1, 9)))
        self.assertEqual(
            [r["trial"] for r in rows if "task_pred" in r], list(range(9, 18))
        )
        self.assertEqual(block["task_pct"], 100)
        self.assertEqual(block["cue_pct"], 50)
        self.assertTrue(np.isnan(block["hf_pct"]))
        self.assertAlmostEqual(block["cosine"], 1)
        self.assertGreater(block["late_separation"], 0)
        self.assertEqual(
            block["late_separation"], within.decode(v, 1, False)[0]["late_separation"]
        )

    def test_late_labels_cannot_change_predictions(self):
        v = visit()
        v = replace(v, hf=v.x[:, :14])
        inverted = replace(v, y=np.r_[v.y[:10], 1 - v.y[10:]])
        a, first = within.decode(v, 1, False)
        b, second = within.decode(inverted, 1, False)
        self.assertEqual((a["task_pct"], b["task_pct"]), (100, 0))
        self.assertAlmostEqual(b["cosine"], -1)
        for key in ["task_pred", "expanded_pred", "cue_pred", "hf_pred", "parity_pred"]:
            self.assertEqual(
                [r[key] for r in first[10:]], [r[key] for r in second[10:]]
            )

    def test_fixed_boundary_and_missing_markers(self):
        few = [0] * 8 + [1] * 2
        for labels in [few + [1, 0] * 5, [1, 0] * 5 + few]:
            block, rows = within.decode(visit(labels), 1, False)
            self.assertNotEqual(block["status"], "OK")
            self.assertEqual(rows, [])
        v = visit([0, 1] * 6)
        block, _ = within.decode(replace(v, erd=v.erd * np.nan, x=v.cue), 1, False)
        self.assertTrue(np.isnan(block["cosine"]))
        self.assertEqual(block["early_erd_n"], 0)
        self.assertEqual(block["expanded_gain_pp"], 0)
        self.assertFalse(block["increased"])

    def test_person_means_and_matched_hf(self):
        v = visit()
        good = within.decode(replace(v, hf=v.x[:, :14]), 1, True)[0]
        bad = within.decode(replace(v, y=np.r_[v.y[:10], 1 - v.y[10:]]), 2, True)[0]
        blocks = [
            good,
            dict(bad, day=1),
            dict(good, person="B", flagged=False),
            dict(good, person="C", flagged=False),
        ]
        tables = within.summarize(pd.DataFrame(blocks))
        people = tables["People"].set_index("person")
        self.assertEqual(people.loc[v.person, "task_pct"], 50)
        self.assertEqual(people.loc[v.person, "task_hf_pp"], 0)
        summary = tables["Summary"].query("task == 'BarTrn1'").set_index("sample")
        self.assertAlmostEqual(summary.loc["All", "task_pct"], 250 / 3)
        self.assertEqual(summary.loc["Unflagged", "task_pct"], 100)
        effects = tables["Effects"]
        self.assertTrue(effects.family_size.eq(8).all())
        self.assertEqual(effects.n.max(), 3)
        self.assertTrue(effects.loc[effects.n.eq(0), "p_holm"].isna().all())


class Cache(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "old.zip"
        self.output = Path(tmp.name) / "new.zip"
        parts = self.source.with_suffix(".parts")
        parts.mkdir()
        self.file = parts / "features.npz"
        v = visit()
        self.arrays = {
            "x": v.x,
            "cue": v.cue,
            "erd": v.erd,
            "y": v.y,
            "full_cov": v.full_cov,
            "meta": json.dumps({"status": "OK", "fingerprint": "original"}),
        }
        np.savez(self.file, **self.arrays)
        row = {
            "record": 1,
            "person": v.person,
            "task": v.task,
            "day": v.day,
            "status": "OK",
            "hf_available": False,
            "attention_pairs": len(v.y),
        }
        audit = pd.DataFrame([row, dict(row, record=2, day=1, status="Repeated EEG")])
        self.private = parts / "private-audit.csv"
        audit.assign(
            fingerprint="original", cache=["moved/features.npz", "other.npz"]
        ).to_csv(self.private, index=False)
        tables = analysis.analyse([v])
        screen.evaluate(tables, {v.person}, relative=True)
        tables["Audit"] = audit
        tables["Run"] = pd.DataFrame(
            [
                {
                    "feature_version": "synthetic",
                    "analysis": "Relative QC sensitivity",
                    "covariance": "OAS / trace",
                    "behavior": "Unavailable",
                }
            ]
        )
        report.write(self.source, tables, relative=True)

    def test_first_block_only_without_transfer_or_raw_files(self):
        original = self.file.read_bytes()
        within.run(self.source, self.output)
        self.assertEqual(self.file.read_bytes(), original)
        with ZipFile(self.output) as z:
            self.assertEqual(
                set(z.namelist()), {"Study.html", "Results.xlsx", "Figures.pptx"}
            )
            self.assertNotIn(b"private-code", z.read("Study.html"))
            data = pd.read_excel(
                BytesIO(z.read("Results.xlsx")),
                header=1,
                sheet_name=["Blocks", "Trials", "People"],
            )
        self.assertEqual(data["Blocks"].person.tolist(), ["P01"])
        self.assertTrue(data["People"].flagged.all())
        rows = data["Trials"]
        self.assertEqual(rows.trained.sum(), 6)
        self.assertEqual(rows.task_pred.notna().sum(), 10)
        self.assertTrue(rows.loc[rows.phase.eq("early"), "task_pred"].isna().all())
        self.assertNotIn("private-code", str(data))

    def test_invalid_inputs_cannot_replace_a_report(self):
        with self.assertRaises(ValueError):
            within.run(self.source, self.source)
        self.output.write_bytes(b"untouched")
        index, _ = workflow.relative_index(self.source)
        r = next(index.itertuples())
        for change in (
            {"fingerprint": "wrong"},
            {"left_test": 0},
            {"agreement": -1},
        ):
            with self.assertRaisesRegex(ValueError, "record 1"):
                workflow.cached_visit(r._replace(**change))
        self.file.write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "record 1"):
            within.run(self.source, self.output)
        self.assertEqual(self.output.read_bytes(), b"untouched")
        self.private.write_text(
            self.private.read_text().replace("private-code", "other")
        )
        with self.assertRaisesRegex(ValueError, "do not match"):
            workflow.relative_index(self.source)
