"""Synthetic controls for chronological phase and side replay."""

import json
import unittest

import control
import native
import numpy as np


def block():
    pos = np.arange(20)
    y = pos % 2
    sign = y * 2 - 1
    one = np.ones(len(y))
    return {
        "y": y,
        "position": pos,
        "early": pos < 10,
        "task_motor": np.c_[one, sign],
        "fixation_motor": np.c_[-one, one * 0],
        "cue_motor": np.c_[-one, -sign],
        **{p + "_ok": one.astype(bool) for p in ("fixation", "task", "cue")},
    }


class Control(unittest.TestCase):
    def test_omissions_wrong_side_and_raw_denominator(self):
        x = block()
        x["task_motor"][10, 0] = -1  # correct side, no activation
        x["task_motor"][11, 1] = -1  # activation on the wrong side
        x["fixation_ok"][19] = False
        row = control.evaluate(x, {"raw_cues": 20}, 1, {})
        self.assertEqual(row["phase_pairs"], 9)
        self.assertEqual(row["control_coverage"], 90)
        self.assertEqual(row["frozen_all_pct"], 70)
        self.assertAlmostEqual(row["frozen_phase"], 50 * (1 + 8 / 9))
        self.assertEqual(row["frozen_side"], 87.5)
        self.assertEqual(row["frozen_miss"], 10)
        self.assertEqual(row["frozen_wrong"], 12.5)
        self.assertEqual(row["frozen_command"], 77.5)
        log = row["decisions"]
        self.assertEqual(log["frozen"], log["local"])
        self.assertEqual(log["ids"], list(range(10, 19)))
        self.assertEqual(log["frozen"]["command"][:2], [-1, 0])
        json.dumps(row, allow_nan=False)

    def test_cue_is_a_matched_control_only(self):
        x = block()
        x["cue_ok"][10] = False
        x["task_motor"][10, 0] = -1
        row = control.evaluate(x, {}, 1, {})
        self.assertEqual(row["phase_pairs"], 10)
        self.assertEqual(row["cue_triples"], 9)
        self.assertEqual(row["decisions"]["cue_ids"], list(range(11, 20)))
        self.assertEqual(row["frozen_command"], 90)
        self.assertEqual(row["fixation_calls"], 0)
        self.assertEqual(row["cue_calls"], 0)
        self.assertEqual(row["task_calls"], 100)
        self.assertEqual(row["frozen_fixation_side"], 50)
        self.assertEqual(row["frozen_cue_side"], 0)
        self.assertEqual(row["frozen_task_side"], 100)
        x["cue_ok"][:] = False
        del x["cue_motor"]
        other = control.evaluate(x, {}, 1, {})
        self.assertNotIn("cue_calls", other)
        self.assertNotIn("task_calls", other)
        self.assertEqual(other["frozen_command"], row["frozen_command"])

    def test_frozen_source_and_local_reversal(self):
        history = {}
        x = block()
        x["task_ok"][10:] = False
        first = control.evaluate(x, {}, 2, history)
        self.assertNotIn("frozen_phase", first)
        x = block()
        x["task_motor"][:, 1] *= -1
        row = control.evaluate(x, {}, 5, history)
        self.assertEqual(row["control_day"], 2)
        self.assertEqual(row["frozen_command"], 0)
        self.assertEqual(row["local_command"], 100)
        x["fixation_ok"][:10] = False
        later = control.evaluate(x, {}, 8, history)
        self.assertNotIn("local_phase", later)
        self.assertEqual(later["frozen_side"], 0)
        with self.assertRaisesRegex(ValueError, "control day"):
            control.evaluate(x, {}, 7, history)

    def test_loss_of_test_opportunities(self):
        x = block()
        x["task_ok"][13:] = False
        history = {}
        row = control.evaluate(x, {"raw_cues": 21}, 1, history)
        self.assertEqual(row["control_opportunities"], 11)
        self.assertEqual(row["phase_pairs"], 3)
        self.assertNotIn("frozen_phase", row)
        self.assertAlmostEqual(row["frozen_all_pct"], 300 / 11)
        self.assertEqual(row["decisions"]["frozen"]["command"], [0, 1, 0])
        x["task_ok"][:] = False
        del x["task_motor"]
        row = control.evaluate(x, {"raw_cues": 21}, 2, history)
        self.assertEqual(row["frozen_all_pct"], 0)
        self.assertNotIn("local_all_pct", row)

    def test_local_band_controls_share_trials_and_are_optional(self):
        x = block()
        x["fixation_ok"][[2, 12]] = False
        x["task_slow"] = x["task_motor"].copy()
        x["task_high"] = x["task_motor"].copy()
        x["task_high"][10:, 1] *= -1
        # Neither rejected trials nor unused first-half pairs enter any control.
        x["task_high"][[2, 9, 12]] = np.nan
        row = control.evaluate(x, {"lowpass_hz": 45}, 1, {})
        self.assertEqual(row["slow_side"], 100)
        self.assertEqual(row["high_side"], 0)
        log = row["decisions"]["local"]
        self.assertEqual(log["slow"]["side"], log["task"]["side"])
        self.assertEqual(len(log["high"]["side_score"]), 9)
        x["task_slow"][10] = np.nan
        other = control.evaluate(x, {"lowpass_hz": 40}, 1, {})
        self.assertNotIn("slow_side", other)
        self.assertNotIn("high_side", other)
        self.assertEqual(other["local_command"], row["local_command"])

    def test_sparse_prefix_and_test_labels(self):
        x = block()
        x["task_ok"][[3, 5, 7, 9]] = False
        history = {}
        first = control.evaluate(x, {}, 1, history)
        self.assertNotIn("control_day", first)
        x["task_ok"][9] = True
        row = control.evaluate(x, {}, 3, history)
        self.assertEqual(row["control_day"], 3)
        frozen = row["decisions"]["frozen"]
        self.assertEqual(frozen["train_ids"], [0, 1, 2, 4, 6, 9])
        x["y"][10:] = 0
        other = control.evaluate(x, {}, 3, {})
        self.assertEqual(frozen, other["decisions"]["frozen"])
        self.assertNotIn("frozen_side", other)
        self.assertNotIn("frozen_command", other)
        self.assertIn("frozen_phase", other)

    def test_invalid_ledger(self):
        for key, index, value in (("position", 8, 7), ("early", 8, False), ("y", 8, 2)):
            x = block()
            x[key][index] = value
            with self.assertRaisesRegex(ValueError, "ledger"):
                control.evaluate(x, {}, 1, {})
        with self.assertRaisesRegex(ValueError, "positions"):
            control.evaluate(block(), {"raw_cues": 18}, 1, {})

    def test_native_quality_and_missing_fixation(self):
        x = block()
        data = {
            "position": x["position"],
            "y": x["y"],
            "first": x["early"],
            "raw_cues": 20,
            "repair": np.zeros(20, bool),
            "reported": False,
            "report_known": False,
        }
        rng = np.random.default_rng(42)
        epochs = {
            phase: rng.normal(size=(20, 14, 200))
            for phase in ("fixation", "task", "cache", "cue")
        }
        checks = {"sfreq_hz": 200, "samples_at_limits": 1}
        features = native.transform(data, epochs, checks)
        row = control.evaluate(features, checks, 1, {})
        self.assertEqual(row["strict_pairs"], 0)
        self.assertIn("frozen_command", row)
        json.dumps(row, allow_nan=False)
        epochs["fixation"][:] = np.nan
        row = control.evaluate(native.transform(data, epochs, checks), checks, 1, {})
        self.assertEqual(row["phase_pairs"], 0)
        self.assertNotIn("frozen_command", row)
