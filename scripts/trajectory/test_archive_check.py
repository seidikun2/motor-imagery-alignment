"""Synthetic calibration archives and independent paired replay checks."""

import gzip
import json
import tempfile
import unittest
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import archive_check
import calibration as cal
import numpy as np
import prospective
from threadpoolctl import threadpool_limits


def visit(seed):
    task = np.random.default_rng(seed).normal(size=(26, 14, 200))
    data = {"y": np.arange(26) % 2, "position": np.arange(26) + 2}
    return cal.prepare(data, {"task": task}, {"sfreq_hz": 200})


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(threadpool_limits(limits=1))
        earlier = {
            "dataset": prospective.TRAIN,
            "person": "demo",
            "day": 1,
            "token": "a" * 64,
        }
        cls.stamp = dict(earlier, dataset=prospective.BAR, day=2, token="b" * 64)
        cls.source, cls.target = (visit(1), earlier), visit(2)
        cls.row = prospective.replay(
            cls.source, cls.target, cls.stamp, lambda *_: ({}, {})
        )
        cls.row["scores"]["eegnet"] = [0.1] * len(cls.row["ids"])

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / "calibration.parts").mkdir()
        self.ledger = {
            "run": {"code": {"study.py": "c" * 64}, "models": ["eegnet"]},
            "inputs": [
                dict(self.source[1], status="checked", eligibility="source_only"),
                dict(self.stamp, status="checked", eligibility="paired"),
            ],
            "blocks": [deepcopy(self.row)],
        }

    def write(
        self, name="1", pipeline="calibration-v1", bad_hash=False, paired=1, **changes
    ):
        raw = json.dumps(self.ledger).encode()
        identifier = sha256(raw).hexdigest()
        ledger = self.root / "calibration.parts" / f"private-{identifier[:12]}.json.gz"
        ledger.write_bytes(gzip.compress(raw))
        run = {"analysis_id": identifier, "pipeline": pipeline}
        coverage = {
            "dataset": prospective.BAR,
            "paired_blocks": paired,
            "test_trials": len(self.row["ids"]),
        }
        tables = json.dumps({"run": [run], "coverage": [coverage]}).encode()
        files = {"tables.json": sha256(tables).hexdigest()}
        index = dict(self.ledger["run"], analysis_id=identifier, files=files)
        index.update(changes)
        with ZipFile(self.root / f"calibration-{name}.zip", "w") as archive:
            archive.writestr("manifest.json", json.dumps(index))
            archive.writestr("tables.json", tables + (b" " if bad_hash else b""))
        return identifier, ledger

    def reject(self, reason):
        issues = []
        self.assertEqual(archive_check.load(self.root, issues), (None, {}))
        self.assertEqual(issues, [{"dataset": "calibration", "reason": reason}])

    def test_latest_intact_pair_and_optional_predictions(self):
        self.write()
        self.ledger["blocks"].append({"scores": {}})
        expected, _ = self.write("2")
        self.write("3", pipeline="validation-v1")
        self.write("4", bad_hash=True)
        issues = []
        actual, pairs = archive_check.load(self.root, issues)
        self.assertEqual(actual, expected)
        self.assertEqual(len(issues), 2)
        key = self.stamp["token"], self.source[1]["token"]
        self.assertEqual(pairs, {key: self.row})
        archive_check.check(pairs[key], self.source, self.target, self.stamp)

    def test_missing_corrupt_or_unrelated_ledger(self):
        self.reject("missing_archive")
        _, path = self.write()
        path.unlink()
        self.reject("missing_ledger")
        for data in (b"demo", gzip.compress(b"{}"), gzip.compress(b"demo")[:-4]):
            path.write_bytes(data)
            self.reject("invalid_ledger")
        self.write(models=[])
        self.reject("invalid_ledger")

    def test_missing_pair_despite_complete_archive_hashes(self):
        self.write(paired=2)
        self.reject("invalid_ledger")
        self.ledger["blocks"][0]["scores"] = {}
        self.ledger["inputs"][1]["eligibility"] = "full_day_only"
        self.write()
        self.reject("invalid_ledger")

    def test_invalid_inputs_and_ambiguous_pairs(self):
        original = deepcopy(self.ledger)
        for mutation in (
            lambda x: x["inputs"][0].update(person="other"),
            lambda x: x["inputs"][0].update(dataset=prospective.BAR),
            lambda x: x["inputs"][1].update(status="failed"),
            lambda x: x["inputs"].append(x["inputs"][1]),
            lambda x: x["inputs"].append(dict(x["inputs"][1], token="new")),
            lambda x: x["blocks"].append(x["blocks"][0]),
            lambda x: x["blocks"][0].update(source_token="unknown"),
            lambda x: x["blocks"][0].update(source_y=[2] * 20),
            lambda x: x["blocks"][0]["scores"].update(eegnet=[0]),
            lambda x: x.update(inputs={}),
            lambda x: x.update(blocks=[]),
        ):
            self.ledger = deepcopy(original)
            mutation(self.ledger)
            self.write()
            self.reject("invalid_ledger")

    def test_replay_detects_balanced_relabelling_and_score_substitution(self):
        for field, altered in (
            ("source_y", [1 - y for y in self.row["source_y"]]),
            ("source_ids", [i + 100 for i in self.row["source_ids"]]),
            ("source_token", "different"),
            ("token", "different"),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                row = dict(self.row, **{field: altered})
                archive_check.check(row, self.source, self.target, self.stamp)
        for method in ("order", "refit", "align", "intercept", "center", "fixed"):
            row = deepcopy(self.row)
            row["scores"][method][0] += 0.1
            if method == "fixed":
                row["from_start"]["score"][cal.PREFIX] += 0.1
            prospective.verify(row)
            with self.subTest(method=method), self.assertRaises(ValueError):
                archive_check.check(row, self.source, self.target, self.stamp)

    def test_replay_checks_first_trial_and_held_out_labels(self):
        row = deepcopy(self.row)
        row["from_start"]["score"][0] += 1
        with self.assertRaises(ValueError):
            archive_check.check(row, self.source, self.target, self.stamp)
        row = deepcopy(self.row)
        row["truth"][0] ^= 1
        row["from_start"]["truth"][cal.PREFIX] ^= 1
        prospective.verify(row)
        with self.assertRaises(ValueError):
            archive_check.check(row, self.source, self.target, self.stamp)
