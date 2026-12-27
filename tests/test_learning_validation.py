"""Synthetic MI-12 recording checks, independent of the private drive."""

import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from mi_alignment.comparison import mi12
from mi_alignment.comparison.learning import validation


class Validation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "private.npz"
        self.paths = [path] * 4
        self.x = np.random.default_rng(7).normal(size=(3, 14, 200)) * 1e-6
        rows = [
            {
                "key": ["wap", "private", "BarTrn1", 1, "private", t],
                "label": i % 2,
                "exclusions": ["bad"] if i == 1 else [],
                "next_781_s": 0.5 if i == 2 else 1.0,
                "interpolated": [],
            }
            for i, t in enumerate([400, 1400, 2400, 3400])
        ]
        np.savez(path, x=self.x, ledger=json.dumps(rows), y=[0, 0, 1])

    def test_cache_only_and_original_cue_parity(self):
        row = validation.audit(None, self.paths, indices=[1, 2])
        self.assertEqual((row["cues"], row["trials"], row["overlap_trials"]), (4, 2, 1))
        self.assertEqual(row["native"], "unavailable")
        self.assertEqual(row["feedback"], "frame_unobserved")
        self.assertEqual(row["muscle_report"], "unknown")
        self.assertNotIn("matched_trials", row)
        self.assertEqual(validation.audit(None, self.paths)["parity_gap"], 1.0)
        self.assertNotIn("private", json.dumps(row, allow_nan=False))

    def test_cache_identity_ignores_rejected_placeholders(self):
        epochs = (self.x * 1e6).astype(np.float32)
        epochs[1] = epochs[0]
        visit = SimpleNamespace(
            early=np.array([0]),
            test=np.array([2]),
            y=np.array([0, 0, 1]),
            x={"_epochs": epochs, "order": np.array([[0, 0], [2, 0], [3, 1]])},
            qc={"report_known": True, "reported": True},
        )
        row = validation.audit(visit, self.paths)
        self.assertEqual(row["cache"], "matched")
        self.assertEqual(row["muscle_report"], "flagged")
        epochs[2] *= 1e6
        self.assertEqual(validation.audit(visit, self.paths)["cache"], "mismatch")

    def test_native_pairs_require_matching_order_label_and_latency(self):
        info = SimpleNamespace(ch_names=mi12.CHANNELS)
        raw = SimpleNamespace(
            info={"sfreq": 200, "bads": []},
            first_samp=0,
            first_time=0,
            n_times=4500,
            annotations=[
                {"onset": t, "description": str(code)}
                for t, code in [(0.6, 786), (2, 769), (3, 781)]
            ],
        )
        native = np.linspace(-120e-6, 120e-6, 200) * np.ones((14, 1))
        native[1] = 0
        segments = [
            (400, 769, info, 0.25, native, (), 1.0),
            (1400, 770, info, 0.25, None, ("bad",), 1.0),
            (2400, 769, info, 0.25, native, (), 0.55),
            (3400, 769, info, 0.25, native, (), 1.0),
        ]
        wap = SimpleNamespace(
            _open=lambda _: nullcontext(raw), _read_segments=lambda *_: segments
        )
        modules = {"motor_imagery.datasets": SimpleNamespace(wap=wap)}
        with patch.dict(sys.modules, modules):
            row = validation.audit(None, [*self.paths, Path("private.fif")])
            self.assertEqual(row["timing"], "mismatch")
            self.assertEqual((row["paired_trials"], row["baseline_trials"]), (1, 1))
            self.assertEqual((row["repeated_extrema"], row["flat_trials"]), (1, 1))
            self.assertAlmostEqual(row["native_ptp_uv"], 240)
            self.assertAlmostEqual(
                row["processed_ptp_uv"], np.ptp(self.x[0], axis=1).max() * 1e6
            )
            self.assertEqual((row["above_200_native"], row["above_200_band"]), (1, 0))
            self.assertEqual(row["gain"], "unverified")
            self.assertNotIn("private", json.dumps(row, allow_nan=False))
            segments.pop(1)
            row = validation.audit(None, [*self.paths, Path("private.fif")])
            self.assertEqual(row["order_errors"], 2)

    def test_header_and_unavailable_data(self):
        channel = {
            "uv_per_unit": 0.2,
            "at_limits": 1,
            "outside_limits": 2,
            "max_error_uv": 1.5,
            "matches": False,
        }
        raw = SimpleNamespace(
            ch_names=["Cz"], n_times=200, load_data=lambda **kwargs: None
        )
        inspect = SimpleNamespace(calibration=lambda *_: {"channels": [channel]})
        with patch.dict(sys.modules, {"motor_imagery.datasets.inspect_wap": inspect}):
            checks = validation._header(None, raw)
        self.assertEqual(
            (checks["header"], checks["samples_at_limits"]), ("mismatch", 1)
        )
        with patch.object(validation, "_native", side_effect=OSError("private")):
            row = validation.audit(None, [*self.paths, Path("private.gdf")])
        self.assertEqual(row["native"], "unreadable")
        self.assertNotIn("private", json.dumps(row, allow_nan=False))

    def test_aggregate_preserves_missing_denominators(self):
        rows = [
            {"person": "private", "trials": 4, "matched_trials": 0, "native": "FIF"},
            {"person": "private", "trials": 6, "native": "unavailable"},
        ]
        tables = validation.summarize(pd.DataFrame(rows))
        s = tables["validation"].set_index("metric")
        self.assertEqual(s.at["trials", "total"], 10)
        self.assertEqual(s.at["matched_trials", "blocks"], 1)
        self.assertEqual(tables["checks"]["blocks"].sum(), 2)
        self.assertNotIn("private", repr(tables))
