"""Synthetic historical reports only. No weights or recordings are required."""

import json
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd

from mi_alignment.comparison.encoders import archived


class ArchivedEncoders(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.results = self.root / "results"
        self.results.mkdir()

    def read(self):
        tables = archived(self.results, self.root / "models")
        for frame in tables.values():
            self.assertNotIn("PRIVATE", frame.to_csv(index=False))
            self.assertNotIn("participant", frame.columns)
        return tables

    def test_public_costs_are_medians_of_scored_bundles(self):
        output = BytesIO()
        tables = {
            "D Comparisons": [
                "dataset size contrast reference n unit estimate lo hi p_holm",
                ["stieger", "tiny", "Frozen", "Beta", 3, "pp", -6, -8, -3, 0.04],
            ],
            "D Settings": [
                "size parameter value",
                ["tiny", "depth", 12],
                ["tiny", "source", "PRIVATE"],
            ],
            "D Runtime": [
                "dataset size participant status train_seconds test_seconds epochs",
                *[
                    ["stieger", "tiny", f"PRIVATE{i}", "Scored", i, i + 1, 3]
                    for i in [3, 5, 90]
                ],
                ["stieger", "tiny", "PRIVATE", "failed", 600, 700, 0],
            ],
        }
        with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
            for name, (fields, *rows) in tables.items():
                pd.DataFrame(rows, columns=fields.split()).to_excel(
                    writer, sheet_name=name, startrow=1, index=False
                )
        with ZipFile(self.results / "extensive.zip", "w") as archive:
            archive.writestr("Results.xlsx", output.getvalue())
        tables = self.read()
        effect = tables["encoder_effects"].iloc[0]
        self.assertEqual((effect.estimate_pp, effect.p_holm), (-6, 0.04))
        cost = tables["encoder_costs"].iloc[0]
        self.assertEqual(
            (cost.depth, cost.people, cost.train_s, cost.test_s, cost.epochs),
            (12, 3, 5, 6, 3),
        )

    def review(self):
        with ZipFile(self.results / "MI12-round4-review.zip", "w") as archive:
            archive.writestr(
                "coverage.json",
                json.dumps({"people": 5, "fit_errors": 1, "private": "PRIVATE"}),
            )
            archive.writestr(
                "aggregate.csv",
                "contrast,experiment,window,model,reference,people,days,unit,estimate,lo,hi\n"
                "paired,LOSO,start250,tiny-pretrained,OAS-TS-LR,5,21,pp,2,-1,4\n"
                "paired,LOSO,start250,PRIVATE,OAS-TS-LR,5,21,pp,2,-1,4\n"
                "paired,LOSO,start250,base-pretrained,OAS-TS-LR,1,7,pp,2,-1,4\n",
            )

    def test_fallback_is_already_in_pp(self):
        self.assertEqual(self.read(), {})
        self.review()
        tables = self.read()
        self.assertEqual(tables["encoder_effects"].estimate_pp.tolist(), [2])
        self.assertFalse(tables["encoder_coverage"].complete.item())
        self.assertNotIn("encoder_costs", tables)

    def test_original_fractions_are_converted_once_and_runs_are_never_combined(self):
        self.review()
        run = self.root / "models/results/MI-12-round4/20260101"
        run.mkdir(parents=True)
        block = {
            "status": {"encoder_parameters": 1234, "source": "PRIVATE"},
            "cost": {"seconds": 99, "ms_per_trial": 7},
            "load_s": 3,
            "errors": 1,
        }
        summary = {
            "config": {
                "dataset": "MI-12",
                "seeds": [42],
                "channels": ["PRIVATE"],
                "layer": 3,
            },
            "blocks": {"start250/tiny-pretrained": block},
            "quality": {},
            "failures": {},
            "completed": 1,
            "total": 1,
        }
        with ZipFile(run / "report.zip", "w") as archive:
            archive.writestr("summary.json", json.dumps(summary))
            fields = "experiment,window,model,n,n_days,score,ci_low,ci_high"
            row = "LOSO,start250,tiny-pretrained,5,21"
            archive.writestr("group.csv", f"{fields}\n{row},.54,.50,.58\n")
            archive.writestr(
                "paired.csv", f"{fields},comparator\n{row},.02,-.01,.04,OAS-TS-LR\n"
            )
            archive.writestr(
                "timing.csv", f"{fields},reference\n{row},-.03,-.05,-.01,cue\n"
            )
        tables = self.read()
        effects = tables["encoder_effects"]
        self.assertEqual(effects.estimate_pp.tolist(), [2, -3])
        self.assertEqual(effects.lo_pp.tolist(), [-1, -5])
        self.assertTrue(effects.p_holm.isna().all())
        self.assertEqual(tables["encoder_accuracy"].bacc_pct.item(), 54)
        self.assertEqual(tables["encoder_costs"].encoder_parameters.item(), 1234)
        self.assertEqual(tables["encoder_costs"].ms_per_trial.item(), 7)
        self.assertFalse(tables["encoder_coverage"].complete.item())
