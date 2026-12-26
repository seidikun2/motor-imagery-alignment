"""Synthetic Round 4 test folds. No EEG, checkpoints or private identifiers."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mi_alignment.comparison import rescore


class Rescoring(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name) / "run"
        self.run.mkdir()
        (self.run.parent / "cache").mkdir()
        self.train, self.bar = (1, 2, "Trn1"), (1, 2, "BarTrn1")
        folds = [
            ("LOSO", [], [self.train]),
            ("Previous_to_Trn", [], [self.train]),
            ("Trn_to_Bar", [], [self.bar]),
        ]
        selection = [(k, [0, 1, 4, 5]) for k in (self.train, self.bar)]
        (self.run / "folds.json").write_text(
            json.dumps({"folds": folds, "selection": {"start250": selection}})
        )
        self.rows = [
            {
                "person": 1,
                "day": 2,
                "experiment": name,
                "fold": i,
                "prediction": [0, 0, 0, 0],
                "score": 0.5,
            }
            for i, (name, _, _) in enumerate(folds)
        ]
        self.blocks, self.manifest = {}, []

    def add(self, model, errors=(), window="start250"):
        block = f"{window}/{model}"
        path = f"{'run' if errors else 'cache'}/{len(self.manifest)}.json"
        payload = {"records": self.rows, "errors": errors}
        (self.run.parent / path).write_text(json.dumps(payload))
        self.blocks[block] = {"results": len(self.rows), "errors": len(errors)}
        self.manifest.append({"block": block, "path": path})

    def load(self):
        summary = {"config": {"dataset": "MI-12"}, "blocks": self.blocks}
        (self.run / "summary.json").write_text(json.dumps(summary))
        (self.run / "manifest.jsonl").write_text(
            "\n".join(map(json.dumps, self.manifest))
        )
        return rescore.load(self.run)

    def test_test_folds_and_seeds_remain_separate(self):
        models = ["PSD-LR", "OAS-TS-LR"]
        for size in ("xtiny", "tiny", "small", "base"):
            models.extend(
                f"{size}-{kind}" for kind in ("pretrained", "random-42", "random-43")
            )
        for model in models:
            self.add(model)
        self.add("tiny-random-44", window="cue")
        data, issues = self.load()
        self.assertEqual(issues, [])
        self.assertEqual(set(data[self.bar]), {f"Trn_to_Bar/{m}" for m in models})
        self.assertEqual(
            set(data[self.train]),
            {f"{test}/{m}" for m in models for test in ("Previous_to_Trn", "LOSO")},
        )
        prediction = rescore.validate(data[self.train]["LOSO/PSD-LR"], [1, 0, 0, 0])
        np.testing.assert_array_equal(prediction, np.zeros(4))

    def test_validate_checks_binary_labels_count_and_bacc_not_accuracy(self):
        y = [0, 0, 0, 1]
        for pred, score in [([0] * 4, 0.75), ([0] * 3, 0.5), ([0, 0, 0, 1.1], 1)]:
            with self.assertRaises(ValueError):
                rescore.validate((pred, score), y)
        with self.assertRaises(ValueError):
            rescore.validate(([0] * 4, 1.0), [0] * 4)

    def test_damaged_blocks_do_not_affect_other_models_or_expose_errors(self):
        self.add("PSD-LR", errors=[{"stage": "fit", "fold": 0, "error": "PRIVATE"}])
        self.add("base-pretrained")
        self.blocks["start250/base-pretrained"]["results"] += 1
        self.add("tiny-pretrained")
        self.manifest[-1]["path"] = "../PRIVATE/file.json"
        self.add("small-pretrained")
        self.manifest.append(self.manifest[-1])
        self.add("xtiny-pretrained")
        self.manifest.pop()
        self.rows.append(self.rows[0])
        self.add("OAS-TS-LR")
        data, issues = self.load()
        self.assertEqual(
            set(data[self.train]), {"LOSO/PSD-LR", "Previous_to_Trn/PSD-LR"}
        )
        self.assertEqual(len(issues), 6)
        self.assertNotIn("PRIVATE", json.dumps(issues))
        for row in issues:
            self.assertEqual(set(row), {"dataset", "reason"})
            self.assertEqual(row["dataset"], "MI-12")

    def test_missing_local_manifest_never_uses_aggregate_results(self):
        (self.run / "aggregate.csv").touch()
        data, issues = rescore.load(self.run)
        self.assertEqual(data, {})
        self.assertTrue(issues)
