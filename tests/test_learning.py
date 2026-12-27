"""Synthetic study-to-learning migration, diagnostics and fixed-axis controls."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from functools import partial
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from mi_alignment.comparison import __main__ as study
from mi_alignment.comparison import cache, decoding, features, mi12, neural, sources
from mi_alignment.comparison.learning import __main__ as learning
from mi_alignment.comparison.learning import replay, retention, validation


def job(root, person, day):
    """Use real ledger readers without requiring the private project."""
    code = f"SYNTHETIC_{person}"
    y = np.tile([1, 0, 0, 1], 8)
    rng = np.random.default_rng(person * 10 + day)
    ledger = [
        {
            "key": ["wap", code, "Trn1", day, "local", i * 1000],
            "label": int(label),
            "interpolated": [],
            "exclusions": [],
            "next_781_s": 1,
        }
        for i, label in enumerate(y)
    ]
    path = root / f"{code}-{day}.npz"
    np.savez(
        path,
        x=rng.normal(size=(len(y), 14, 200)) * 1e-5,
        y=y,
        ledger=json.dumps(ledger),
    )
    windows = {w: (path, list(range(len(y)))) for w in mi12.WINDOWS}
    load = partial(mi12.session, (person, day, "Trn1"), windows, {code: False}, None)
    return code, day, [path] * 4, None, load


class Analysis(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = study.arguments(
            [
                "--results",
                tmp.name,
                "--foundation",
                tmp.name,
                "--datasets",
                "mi12_Trn1",
                "--models",
            ]
        )
        self.enterContext(redirect_stdout(StringIO()))

    def test_original_checkpoints_resumption_and_aggregate_archive(self):
        items = [job(self.root, p, d) for p in range(3) for d in range(1, 5)]
        original = self.root / "study.parts"
        original.mkdir()
        with (
            patch.object(
                study.analysis,
                "summarize",
                return_value=({"sensitivity": pd.DataFrame()}, pd.DataFrame()),
            ),
            patch.object(study.analysis, "focus", return_value=pd.DataFrame()),
        ):
            summary, _ = study.cohort(
                "mi12_Trn1",
                items,
                original,
                cache.software(self.root),
                {},
                [],
                [],
                neural.Suite(),
            )
        self.assertEqual(summary["visits"], 12)
        self.enterContext(
            patch.object(
                sources, "inventory", return_value=({"mi12_Trn1": items}, [], {}, [])
            )
        )
        self.enterContext(
            patch.object(decoding, "participant", side_effect=AssertionError)
        )
        self.enterContext(patch.object(features, "quality", side_effect=AssertionError))
        result = learning.run(self.args)
        self.assertEqual(result["coverage"].iloc[0].refits, 0)
        self.assertEqual(result["coverage"].iloc[0].extracted, 0)
        self.assertTrue(result["retention"].query("contrast == 'h4'").n.eq(3).all())
        self.assertTrue(result["label_budget"].query("budget == 12").visits.eq(9).all())
        with ZipFile(self.root / "learning.zip") as outer:
            self.assertTrue(outer.read("Study.pdf").startswith(b"%PDF"))
            self.assertIn(b"<text", outer.read("Figures/01.svg"))
            with ZipFile(BytesIO(outer.read("Results.xlsx"))) as book:
                self.assertNotIn(b"SYNTHETIC_", book.read("xl/sharedStrings.xml"))
            self.assertFalse(any("private" in name for name in outer.namelist()))
        # No analysis, including the per-recording audit, should repeat on a hit.
        with (
            patch.object(learning, "summarize", side_effect=AssertionError),
            patch.object(validation, "audit", side_effect=AssertionError),
        ):
            resumed = learning.run(self.args)
            pd.testing.assert_frame_equal(result["retention"], resumed["retention"])

    def test_mismatch_cannot_train_a_later_visit(self):
        items = [job(self.root, 1, d) for d in (1, 2)]
        values = [
            {"cache": "matched", "timing": s, "header": "matches_mne"}
            for s in ("mismatch", "matched")
        ]
        errors = []
        with patch.object(validation, "audit", side_effect=values):
            groups, initial, counts, _ = replay.recordings(
                "mi12_Trn1", items, self.root, self.root, "v", errors.append
            )
        self.assertEqual(counts["incompatible"], 1)
        self.assertEqual([v.day for g in groups.values() for v in g], [2])
        self.assertFalse(initial)
        self.assertEqual(errors, ["timing mismatch"])

    def test_missing_inputs_leave_previous_report_intact(self):
        original = self.root / "learning.zip"
        original.write_bytes(b"previous run")
        with (
            patch.object(sources, "inventory", return_value=({}, [], {}, [])),
            self.assertRaises(SystemExit),
        ):
            learning.run(self.args)
        self.assertEqual(original.read_bytes(), b"previous run")
        with ZipFile(self.root / "learning-diagnostic.zip") as archive:
            self.assertIn("Results.xlsx", archive.namelist())

    def test_persistent_gain_is_explained_by_fixed_axis(self):
        visits = []
        for p in range(3):
            for day, amp in enumerate((1, 1, 3, 3), 1):
                person, _, _, _, load = job(self.root, p, day)
                v, _ = features.prepare(person, day, load())
                v.x["beta"][:] = (0.5 - v.y[:, None]) * amp * np.log(10) / 10
                visits.append(v)
        row = (
            retention.fixed_axis(visits, draws=32)
            .query("band == 'beta' and contrast == 'h4'")
            .iloc[0]
        )
        self.assertAlmostEqual(row.observed, 4)
        self.assertAlmostEqual(row.simulated_median, row.observed)
