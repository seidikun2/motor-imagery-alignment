"""Signal quality checks. All recordings and reports here are artificial."""

import unittest
from contextlib import chdir
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
from pptx import Presentation
from scipy.stats import rankdata, spearmanr

from mi_alignment.extensive import balanced, pipeline, quality
from mi_alignment.extensive import quality_stats as qs
from mi_alignment.extensive import representation as rep


def example(root, n=13):
    """Build the public study's cache and replay sheets with uneven follow-up."""
    cache = root / "extensive.parts"
    cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    visits, coverage = [], []
    y = np.tile([1, 2], 50)
    first = np.arange(100) < 50
    for i in range(n):
        person = rng.standard_normal(28) / 8
        person[0] += rng.random()
        for day in [5, 7, 9] if i == 0 else [5, 7]:
            identity = dict(dataset="stieger", participant=f"P{i + 1:03}", session=day)
            token = f"{1000 + len(visits):064x}"
            x = rng.normal(size=(100, 28)) + (y == 1)[:, None] * person
            peak = rng.uniform(40, 150, 100)
            if day == 7 and i in (0, 1):
                peak[50:70] = 201
            row = dict(
                **identity,
                source=5,
                left_n=50,
                right_n=50,
                retained=len(y),
                beta_laplacian_db=person[0],
                beta_snr_db=rng.normal(),
                artifact_pct=rng.integers(10),
                eeg_ptp_uv=np.median(peak[first]),
                agreement=rep.hand_metrics(x, y, first)["agreement"],
                split_bacc=rep.score_halves(x, y, first),
            )
            visit = dict(token=token, row=row)
            visits.append(visit)
            coverage.append(dict(**identity, input_key=token))
            np.savez(
                cache / f"{token}.npz",
                metadata=pipeline.dump(visit),
                y=y,
                x=x,
                first=first,
                eeg_ptp_uv=peak,
            )
    rows = pipeline.classical(cache, visits)
    cohort = dict(dataset="stieger", replay_visits=n + 1, replay_participants=n)
    stream = BytesIO()
    with pd.ExcelWriter(stream, engine="xlsxwriter") as book:
        for name, records in [
            ("Visits", rows),
            ("Coverage", coverage),
            ("Cohorts", [cohort]),
        ]:
            pd.DataFrame(records).to_excel(
                book, sheet_name=name, startrow=1, index=False
            )
    report = root / "extensive.zip"
    with ZipFile(report, "w") as archive:
        archive.writestr("Results.xlsx", stream.getvalue())
    return report, cache


class Statistics(unittest.TestCase):
    def test_tied_ranks_and_collinear_adjustment(self):
        z = np.repeat(np.arange(8), 4)
        x, y = np.random.default_rng(72).normal(size=(2, len(z))) + z
        data = np.column_stack([x, y, z, z, np.ones_like(z)])
        rho, q, xy = qs.partial(data)
        self.assertAlmostEqual(qs.partial(data[:, :2])[0], spearmanr(x, y).statistic)
        design = np.column_stack([np.ones(len(z)), rankdata(z)])
        ranks = rankdata(data[:, :2], axis=0)
        residual = ranks - design @ np.linalg.lstsq(design, ranks, rcond=None)[0]
        self.assertAlmostEqual(rho, np.corrcoef(residual.T)[0, 1])
        self.assertEqual(q.shape[1], 2)
        self.assertEqual(qs.permute(rho, q, xy, 99), qs.permute(rho, q, xy, 99))
        self.assertIsNone(qs.partial(data[:, [0, 1, 0]])[0])

    def test_label_reversal_preserves_identity_and_refits_every_reference(self):
        rng = np.random.default_rng(17)

        def unit(n):
            x = rng.normal(size=(n, 4, 28))
            return x / np.linalg.norm(x, axis=2, keepdims=True)

        s = unit(6)
        visits = [unit(n) for n in (1, 3, 2, 4, 3, 1)]
        original = balanced.geometry(s, visits)
        signs = rng.choice([-1, 1], (8, 6))
        end = np.stack([a.mean(axis=0) for a in visits])
        computed = qs.simultaneous_flips(s, end, signs)
        for flip, observed in zip(signs, computed, strict=True):
            rows = balanced.geometry(
                s * flip[:, None, None],
                [v * f for v, f in zip(visits, flip, strict=True)],
            )
            np.testing.assert_allclose(rows["self_cos"], original["self_cos"])
            self.assertAlmostEqual(observed, rows["shared_cos"].mean())
        result = qs.orientation(s, end, original["shared_cos"].mean())
        self.assertTrue(result["exact"])
        self.assertEqual(result["permutations"], 32)
        self.assertGreaterEqual(result["p"], 1 / 32)


class QualityWorkflow(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.report, self.cache = example(self.root)
        self.visits, _ = quality.load(self.report)

    def test_default_command_creates_one_separate_report(self):
        work = self.root / "project"
        results = work / "results"
        results.mkdir(parents=True)
        original = self.report.read_bytes()
        self.report.rename(results / self.report.name)
        self.cache.rename(results / self.cache.name)
        with chdir(work):
            quality.main([])
        self.assertEqual((results / self.report.name).read_bytes(), original)
        with ZipFile(results / "quality.zip") as archive:
            self.assertEqual(
                set(archive.namelist()), {"Study.html", "Results.xlsx", "Figures.pptx"}
            )
            self.assertEqual(
                len(Presentation(BytesIO(archive.read("Figures.pptx"))).slides), 6
            )
            self.assertIn(
                b"Paired change after trial selection", archive.read("Study.html")
            )

    def test_same_subjects_visits_and_donors_in_both_trial_analyses(self):
        tables = quality.analyse(self.visits, self.cache, draws=49)
        counts = tables["Cohorts"][0]
        self.assertEqual((counts["people"], counts["visits"]), (13, 14))
        self.assertEqual((counts["balanced_n"], counts["balanced_visits"]), (12, 12))
        people = pd.DataFrame(tables["Participants"])
        self.assertEqual(
            people.groupby("design").size().to_dict(),
            {"Archive": 13, "Same visits": 12, "Balanced": 12},
        )
        self.assertEqual(
            people.loc[people.participant == "P001", "visits"].tolist(), [2, 1, 1]
        )
        self.assertEqual(
            people.loc[people.participant == "P002", "design"].tolist(), ["Archive"]
        )
        self.assertEqual(len(tables["Geometry"]), 6)
        self.assertTrue(
            all(
                r["family_size"] == 12
                for r in tables["Geometry"] + tables["Associations"]
            )
        )
        self.assertTrue(all(r["lo"] is not None for r in tables["Geometry"]))
        original, matched = tables["Geometry"][:3], tables["Geometry"][3:]
        for start, end in zip(original, matched, strict=True):
            self.assertAlmostEqual(end["change"], end["estimate"] - start["estimate"])
            self.assertLess(end["change_lo"], end["change_hi"])
        audit = [r for r in tables["Eligibility"] if r["participant"] == "P001"]
        self.assertEqual([r["used"] for r in audit], [True, False, True])

    def test_summary_does_not_need_trials_or_claim_balanced_results(self):
        self.cache.rename(self.root / "elsewhere")
        quality.main(["--report", str(self.report), "--summary-only"])
        with ZipFile(self.root / "quality-summary.zip") as archive:
            self.assertEqual(
                len(Presentation(BytesIO(archive.read("Figures.pptx"))).slides), 3
            )
            self.assertIn(b"Archive only", archive.read("Study.html"))
            with pd.ExcelFile(BytesIO(archive.read("Results.xlsx"))) as book:
                self.assertNotIn("Geometry", book.sheet_names)
                self.assertEqual(len(pd.read_excel(book, "Participants", header=1)), 13)
        with self.assertRaisesRegex(ValueError, "Missing extensive.parts"):
            quality.run(self.report, self.cache, self.root / "quality.zip")

    def test_reject_unknown_input_cache_mismatch_and_overwrite(self):
        with self.assertRaisesRegex(ValueError, "MI-12"):
            quality.load(self.root / "MI-12" / "results.zip")
        with self.assertRaisesRegex(ValueError, "separate output"):
            quality.run(self.report, self.cache, self.report)
        row = next(self.visits.itertuples(index=False))
        with self.assertRaisesRegex(ValueError, "disagree"):
            quality.cached(self.cache, row._replace(participant="P500"))
        with self.assertRaisesRegex(ValueError, "split disagrees"):
            quality.cached(self.cache, row._replace(agreement=0.99))
        with self.assertRaisesRegex(ValueError, "Missing source"):
            quality.people(self.visits[self.visits.session != 5])
