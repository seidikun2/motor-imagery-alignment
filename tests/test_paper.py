"""Small synthetic fixtures for timing, inference and editable exports."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from pptx import Presentation
from test_replication import matlab, stieger_mat

from mi_alignment import replay, transfer
from mi_alignment.paper import audit, evidence, figures, workbook
from mi_alignment.replication import analysis, readers


class PaperTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_external_post_reproduces_seven_channel_features(self):
        for site in ("openbmi", "bnci2a"):
            files = matlab(self.root, site, 1)
            visit = next(readers.visits(self.root, site, 1, files))
            original = analysis.extract(visit, bridge=True)
            pre, post = audit.external_windows(site, files[0])
            self.assertEqual(pre[1].shape[-1], 2 * visit.fs)
            self.assertEqual(pre[3][0, -1], 0)
            np.testing.assert_array_equal(post[3][:, 2], visit.labels)
            np.testing.assert_allclose(
                audit.covariance(post[1], post[2], False), original.common
            )
            if site == "bnci2a":
                self.assertEqual(set(pre[3][:, 2]), {1, 2, 3, 4})

    def test_pre_control_ignores_future_data_and_keeps_real_predecessor(self):
        x = np.random.default_rng(42).normal(size=(12000, 7))

        def get():
            visits = [(x, [2000, 6000, 10000], [2, 1, 2], readers.COMMON, 1000)]
            with patch.object(audit, "continuous", return_value=visits):
                return list(audit.external_windows("openbmi", None))

        pre, post = get()
        x[2000:4000] = np.nan
        updated, other = get()
        np.testing.assert_array_equal(pre[1], updated[1])
        self.assertEqual(len(post[1]) - len(other[1]), 1)
        self.assertEqual(other[3][0, -1], 2)
        x[4000:6000] = np.nan
        pre, post = get()
        self.assertEqual(pre[3][-1, -1], 1)

    def test_native_prefix_matches_both_frozen_windows(self):
        stieger_mat(self.root, 1, 5)
        names, windows = audit.native_windows(self.root, 1, 5)
        reference, _ = transfer.features(windows[1][1], names, training=False)
        for key, x, fs, events in windows:
            self.assertTrue(np.all(events[::6, 3] == 0))
            expected = reference["pre" if key == "pre" else "beta"]
            np.testing.assert_allclose(
                transfer._features(audit.covariance(x, fs, True), replay.K), expected
            )
        with patch.object(replay, "load_contexts", wraps=replay.load_contexts):
            for day in (6, 7, 9, 11):
                with self.assertRaises(ValueError):
                    audit.native_windows(self.root, 1, day)

    def test_matched_strata_can_remove_previous_hand_information(self):
        # A rule that always switches hands wins on three of four transitions
        # but has no discrimination within either previous-hand stratum.
        prev = np.repeat([1, 2], 4)
        y = np.array([2, 2, 2, 1, 1, 1, 1, 2])
        events = np.column_stack([np.arange(8), np.ones(8), y, prev])
        sample = {
            k: {"events": events, "x": (v - 1.5)[:, None]}
            for k, v in (("pre", 3 - prev), ("post", y))
        }
        row = audit.score(sample, {"pre": [1], "post": [1]})
        self.assertEqual(row["n_strata"], 2)
        self.assertEqual(row["switch"], 75)
        self.assertEqual(row["pre_eligible"], 75)
        self.assertEqual(row["pre_balanced"], 50)
        self.assertEqual(row["post_balanced"], 100)
        events[:, 1] = np.arange(8)
        row = audit.score(sample, {"pre": [1], "post": [1]})
        self.assertIsNone(row["pre_balanced"])
        self.assertEqual(row["n_balanced"], 0)

    def test_holm_counts_sites_even_if_one_is_missing(self):
        rows = [
            dict.fromkeys(
                (
                    "pre",
                    "post",
                    "pre_matched",
                    "post_matched",
                    "switch",
                    "previous_hand",
                    "pre_balanced",
                    "post_balanced",
                    "pre_eligible",
                ),
                60,
            )
            for _ in range(4)
        ]
        for r in rows:
            r["dataset"] = "openbmi"
        tests = audit.summarize(rows)
        self.assertEqual(tests[0]["family_size"], 3)
        self.assertAlmostEqual(tests[0]["p_holm"], 3 * tests[0]["p"])
        self.assertIsNone(tests[1]["p"])
        self.assertNotIn("p", tests[-1])

    def test_protect_held_out_data_and_incomplete_inputs(self):
        valid = {
            "partial": False,
            "history_only": False,
            "failures": {},
            "mi12": False,
            "temporal_validation": False,
            "common_sensors": list(readers.COMMON),
            "calibration": 16,
            "public_sites": ["openbmi", "bnci2a"],
            "history": {"transfer": {}},
        }
        for key in ("temporal_validation", "mi12", "partial", "history_only"):
            with (
                patch.object(
                    evidence.report, "verify", return_value={**valid, key: True}
                ),
                self.assertRaises(ValueError),
            ):
                evidence.load(self.root / "missing.zip", self.root)

    def test_repeated_csv_keeps_both_sources_and_one_sheet(self):
        archives = {}
        for name in ("report", "transfer"):
            archives[name] = self.root / (name + ".zip")
            with ZipFile(archives[name], "w") as z:
                z.writestr("paired.csv", "participant,estimate\nP001,68.2\n")
        study = evidence.Study(
            Path(), {}, {"estimates": [{"n": 1}]}, archives, [{"source": "test"}]
        )
        dest = self.root / "data.xlsx"
        workbook.write(dest, study)
        with ZipFile(dest) as z:
            index = z.read("xl/worksheets/sheet1.xml")
            self.assertIn(b"report.zip / paired.csv", index)
            self.assertIn(b"transfer.zip / paired.csv", index)
            self.assertIn(b"R paired", z.read("xl/workbook.xml"))
            self.assertNotIn(b"T paired", z.read("xl/workbook.xml"))

    def test_editable_text_and_workbook_safety(self):
        panel = figures.Panel("EEG", "Is it editable?", "A paired contrast", "Control.")
        panel.text(30, 40, "Hand & cue")
        panel.line(50, 60, 70, 80)
        panel.box(30, 20, 5, 5, "#334455", True)
        svg = ElementTree.fromstring(panel.svg())
        self.assertIn("Hand & cue", "".join(svg.itertext()))
        binary = io.BytesIO()
        figures.slides(binary, [panel])
        slide = Presentation(binary).slides[0]
        self.assertEqual(slide.shapes[-1].shapes[0].text, "Hand & cue")
        self.assertFalse(any(s.has_chart for s in slide.shapes))
        study = evidence.Study(
            Path(),
            {},
            {"estimates": [{"label": "=1+1", "estimate": 0.55}]},
            {},
            [{"source": "test"}],
        )
        dest = self.root / "data.xlsx"
        workbook.write(dest, study)
        with ZipFile(dest) as z:
            self.assertIsNone(z.testzip())
            self.assertIn(b"E estimates", z.read("xl/worksheets/sheet1.xml"))
            self.assertNotIn(b"<f>", z.read("xl/worksheets/sheet3.xml"))
