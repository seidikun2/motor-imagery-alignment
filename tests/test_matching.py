"""Offline checks for source profiles, disjoint donors and future replay."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_practice import synthetic

from mi_alignment.paper import matching as report
from mi_alignment.replication import matching, practice, prospective


class MatchingTests(unittest.TestCase):
    def setUp(self):
        self.data, self.records = {}, {}
        for key, visit in synthetic(6).items():
            site, person, day = key
            source, targets, _ = prospective.DESIGNS[site]
            if day != source and day not in targets:
                continue
            x, y = visit["late"]["x"], visit["y"]
            self.data[key] = x, y, visit["train"]
            self.records[key] = prospective.split(visit)
            if day in targets:
                a, b, _ = self.data[site, person, source]
                margin = (x[16:] - x[:16].mean(0)) @ practice.fit(a, b)
                self.records[key]["full_bacc"] = practice.bacc(margin, y[16:])

    def test_default_report_priority_and_existing_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaisesRegex(ValueError, "No longitudinal report"):
                report.default_report(folder)
            for name in ("longitudinal-local", "longitudinal-partial", "longitudinal"):
                path = folder / f"{name}.zip"
                path.touch()
                self.assertEqual(report.default_report(folder), path)
            with self.assertRaisesRegex(ValueError, "already exists"):
                report.run(path, path)

    def test_prefix_labels_only_affect_supervised_methods(self):
        source = self.data["stieger", "P001", 5]
        target = self.data["stieger", "P001", 7]
        before = list(matching.calibration(source, target))
        self.assertEqual(
            [(r["prefix"], r["first_trial"]) for r in before],
            [(16, 17), (8, 33), (16, 33), (32, 33)],
        )
        self.assertIn("rotation", before[0])
        target[1][:32] = 1
        after = list(matching.calibration(source, target))
        for a, b in zip(before[1:], after[1:], strict=True):
            for name in ("raw", "centred", "coral"):
                self.assertEqual(a[name], b[name])
            self.assertNotIn("rotation", b)
            self.assertAlmostEqual(a["raw_auc"], a["centred_auc"])

    @patch.object(matching, "BOOT", 100)
    def test_pairs_exclude_self_and_replay_matches_report(self):
        people, high, pairs, changes = matching.evaluate(
            "stieger", self.records, self.data
        )
        self.assertTrue(all(person[3] == 2 for person in people))
        summary = matching.summaries(high, pairs, changes, 42)
        for i, group in enumerate(matching.GROUPS):
            mask = (high == i)[:, None] & (high == i)[None, :]
            np.fill_diagonal(mask, False)
            self.assertAlmostEqual(
                summary["Cosine", group, group][0], pairs[mask, 0].mean()
            )
        self.records["stieger", "P001", 7]["full_bacc"] += 1
        with self.assertRaisesRegex(ValueError, "Replay mismatch"):
            matching.evaluate("stieger", self.records, self.data)

    @patch.object(matching, "RANDOM", 20)
    def test_held_out_choice_is_blind_to_local_outcomes(self):
        items, pools = [], []
        for site in ("stieger", "openbmi", "bnci2a"):
            people, *_ = matching.evaluate(site, self.records, self.data)
            items.extend(people)
            pools.extend(
                matching.pool_scores(site, people, self.data, self.records, 42)
            )
        for row in pools:
            self.assertNotIn(row["person"], row["source_ids"].split())

        def choices():
            rows = matching.held_out(items, pools, self.records, self.data)
            return [r["selected"] for r in rows if r["site"] == "stieger"]

        before = choices()
        for row in pools:
            if row["site"] == "stieger":
                row["bacc"] = 0
        for person in items:
            if person[0] == "stieger":
                person[6:8] = [100, 0]
        self.assertEqual(choices(), before)
