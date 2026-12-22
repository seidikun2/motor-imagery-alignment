"""Small matched-window fixtures. No downloaded data, network or held-out recordings."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from scipy.io import savemat
from test_replication import matlab

from mi_alignment.paper import __main__ as cli
from mi_alignment.paper import evidence
from mi_alignment.replication import periods, practice, readers


def native(root, day, *, person=1, late_wave=0, invert=False):
    """The first trial ends one sample early. Samples at or after result are NaN."""
    rng = np.random.default_rng([day, person])
    n = 48
    names = [*readers.COMMON, "O1", "O2"]
    clock, signals = np.empty(n, object), np.empty(n, object)
    td = np.empty(
        n,
        dtype=[
            (k, "f8")
            for k in (
                "runnumber",
                "tasknumber",
                "targetnumber",
                "artifact",
                "result",
                "resultind",
                "triallength",
            )
        ],
    )
    for i in range(n):
        pos = 4999 if i == 0 else 5000
        target = 1 + i % 2
        sig = rng.normal(size=(len(names), 5010)).astype("f")
        sig[:, pos:] = np.nan
        # Larger ipsilateral beta in the control period only.
        sig[names.index("C4" if target == 1 else "C3"), 4000:5000] += (
            late_wave * np.sin(np.arange(1000) * np.pi * 0.04)
        )
        signals[i] = sig
        clock[i] = np.arange(sig.shape[1]) - 2000
        td[i] = (
            1 + i // 8,
            1,
            target,
            i % 2,
            int((i % 3 == 0) ^ invert),
            pos + 1,
            (pos - 4000) / 1000,
        )
    path = root / f"S{person}_Session_{day}.mat"
    savemat(
        path,
        {
            "BCI": {
                "SRATE": 1000,
                "TrialData": td,
                "data": signals,
                "time": clock,
                "chaninfo": {"label": np.array(names, object)},
            }
        },
    )
    return path


def synthetic(n=12):
    result = {}
    for index, s in enumerate(periods.SITES):
        for p in range(n):
            for d in (1, 3, 5, 7, 11) if s == "stieger" else (1, 2):
                rng = np.random.default_rng([index, p, d])
                labels = np.tile([1, 2], 24)
                r = {
                    "y": labels,
                    "train": np.arange(48) < 24,
                    "coverage": {"late_cursor_pct": p + d * (p % 3)},
                }
                for k in periods.WINDOWS:
                    x = rng.normal(size=(48, 28))
                    x[:, 0] += (1.5 - labels) * (2 + p / 2)
                    r[k] = {
                        "x": x,
                        "markers": {
                            "all_central_beta_db": p,
                            "early_runs_central_beta_db": p * d,
                            "early_runs_central_mu_db": p + d,
                        },
                    }
                result[s, f"P{p + 1:03}", d] = r
    return result


class PracticeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_matched_boundary_and_unchanged_early_window(self):
        a = periods.extract("stieger", native(self.root, 1))
        b = periods.extract("stieger", native(self.root, 1, late_wave=10, invert=True))
        self.assertEqual(a["coverage"]["ended_before_cutoff"], 1)
        self.assertEqual(a["coverage"]["retained"], 47)
        self.assertEqual(a["coverage"]["recorded"], 48)
        self.assertEqual(a["early"], b["early"])
        self.assertNotEqual(a["late"]["x"], b["late"]["x"])
        self.assertGreater(b["late"]["markers"]["all_central_beta_db"], 5)
        self.assertNotEqual(a["coverage"]["cursor_pct"], b["coverage"]["cursor_pct"])
        self.assertEqual(a["y"], b["y"])

    def test_short_trials_never_fall_back_to_cue(self):
        from test_replication import stieger_mat

        f = stieger_mat(self.root, 1, 1)
        row = periods.extract("stieger", f)
        self.assertEqual(row["coverage"]["reason"], "no_matched_trials")
        self.assertNotIn("late", row)

    def test_first_visit_fit_independent_of_test_labels(self):
        args = ("stieger", "P001", 1)
        record = synthetic(1)[args]
        a = practice.visit(*args, "late", record)
        record["y"][24:] = 3 - record["y"][24:]
        b = practice.visit(*args, "late", record)
        np.testing.assert_array_equal(a.early_weight, b.early_weight)
        np.testing.assert_array_equal(a.prefix_centered, b.prefix_centered)
        self.assertAlmostEqual(a.row["personal_bacc"] + b.row["personal_bacc"], 100)

    def test_heldout_and_selection(self):
        data = synthetic()
        with self.assertRaisesRegex(ValueError, "Unexpected follow-up"):
            practice.analyze(data, [], False)
        tables = practice.analyze(data, [], True)
        rows = tables["Visits"]
        visits = [r for r in rows if r["dataset"] == "stieger" and r["phase"] == "late"]
        for row in rows:
            self.assertNotEqual(row["dataset"], row["donor_dataset"])
            if row["session"] in readers.VALIDATION:
                self.assertEqual(row["source"], 5)
                self.assertNotIn("personal_bacc", row)
                self.assertNotIn("selected_donor", row)
        self.assertTrue(
            any(
                "candidate_gain_pp" in r and r["candidate_gain_pp"] is not None
                for r in visits
            )
        )
        follow = [
            r
            for r in tables["Changes"]
            if r["phase"] == "late" and r["period"] == "S5–follow-up"
        ]
        self.assertEqual(len(follow), 12)
        self.assertTrue(all(r["n_targets"] == 2 for r in follow))
        self.assertEqual(follow[1]["late_cursor_pct"], 4)
        self.assertTrue(all(r["n"] <= 12 for r in tables["Tests"]))

    def test_translation_keeps_contrast_geometry(self):
        args = ("stieger", "P001", 1)
        record = synthetic(1)[args]
        a = practice.visit(*args, "late", record)
        record["late"]["x"] += np.arange(28)
        b = practice.visit(*args, "late", record)
        np.testing.assert_allclose(a.axis, b.axis, atol=1e-12)
        np.testing.assert_allclose(a.prefix_centered, b.prefix_centered, atol=1e-12)
        self.assertAlmostEqual(a.row["block_cosine"], b.row["block_cosine"])

    def test_separate_intervals_and_holm_family(self):
        rows = [
            {"participant": p, "session": d, "cursor_pct": v}
            for p in range(5)
            for d, v in [(1, 40), (3, 70), (5, 60)]
        ]
        a = evidence.stages(rows)
        self.assertEqual(len(a), 8)
        self.assertEqual(a[0]["estimate"], 30)
        self.assertEqual(a[4]["estimate"], -10)
        self.assertEqual(a[4]["family_size"], 8)
        with self.assertRaises(ValueError):
            evidence.stages(rows + [rows[0]])

    def test_identity_permutation_excludes_self_and_groups_repeats(self):
        # Four perpendicular axes. Exactly one of 24 assignments matches every identity.
        records = {}
        for i, axis in enumerate(np.eye(4)):
            for day in (5, 7, 9):
                records["stieger", i, day, "late"] = SimpleNamespace(axis=axis)
        records.pop(("stieger", 1, 9, "late"))
        row = practice.identity(records, "stieger", 5, [7, 9], 42)
        self.assertEqual(row["n"], 4)
        self.assertAlmostEqual(row["estimate"], 1)
        self.assertAlmostEqual(row["peer"], 0)
        self.assertAlmostEqual(row["p"], 1 / 24)
        self.assertEqual(row["permutations"], 24)

    def test_no_donor_fallback_or_future_fit(self):
        args = ("stieger", "P001", 1)
        example = synthetic(1)[args]
        v = practice.visit(*args, "late", example)
        _, selected = practice.references([v])
        self.assertIsNone(selected)
        with patch.object(practice, "fit", side_effect=AssertionError):
            follow = practice.visit("stieger", "P001", 9, "late", example)
        self.assertIsNone(follow.weight)

    def test_end_to_end_and_resume(self):
        datasets = self.root / "public"
        for site in ("openbmi", "bnci2a"):
            matlab(datasets, site, 1)
        st = self.root / "Stieger"
        st.mkdir()
        for d in (1, 3, 5):
            native(st, d)
        for d in (6, 7, 11):
            (st / f"S1_Session_{d}.mat").write_text("not authorized")
        out = self.root / "study.zip"
        args = ["--phases", str(datasets), str(st), "--output", str(out)]
        cli.main(args)
        with ZipFile(out) as z:
            self.assertEqual(tuple(z.namelist()), cli.FILES)
            self.assertIn(b"Late minus early", z.read("Study.html"))
            self.assertNotIn(str(self.root).encode(), z.read("Study.html"))
        with patch.object(periods, "extract", side_effect=AssertionError):
            cli.main(args)
        native(st, 7)
        (st / "S1_Session_11.mat").unlink()
        cli.main([*args, "--validate-stieger"])
        with ZipFile(out) as z:
            self.assertIn(b"Temporal validation", z.read("Study.html"))
        # No re-extraction, even with insufficient participants for donor selection.
        with patch.object(periods, "extract", side_effect=AssertionError):
            cli.main([*args, "--robustness"])
        with ZipFile(out) as z:
            self.assertIn(b"Post hoc checks", z.read("Study.html"))
            self.assertIn(b"random groups", z.read("Study.html"))
