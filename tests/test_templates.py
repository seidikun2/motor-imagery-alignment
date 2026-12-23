"""Offline checks for paired effects, unseen-cohort transfer and event alignment."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from test_practice import synthetic

from mi_alignment.replication import (
    cohorts,
    effects,
    matching,
    prospective,
    readers,
    templates,
)


class RankTests(unittest.TestCase):
    def test_paired_visits_before_people_and_practical_thresholds(self):
        rows = [
            {"dataset": s, "participant": p, "centred": 60, "alt": x}
            for s, p, x in [("A", 1, 60), ("A", 1, 70), ("A", 2, 55), ("A", 3, None), ("B", 1, 70)]
        ]
        names = ["centred", "alt"]
        people = list(effects.paired(rows, names))
        best, control = effects.rank(people, names, "check")
        self.assertEqual((best["n"], best["visits"], best["rank"]), (3, 4, 1))
        self.assertEqual((best["gain_ge_5"], best["loss_ge_5"], best["gain_ge_10"]), (2, 1, 1))
        self.assertAlmostEqual(best["gain_pp"], 10 / 3)
        self.assertEqual(best["equal_site_pp"], 5)
        self.assertEqual(control["gain_pp"], 0)
        self.assertEqual(best["permutations"], 8)
        self.assertEqual(best["p"], 0.75)
        with self.assertRaisesRegex(ValueError, "Average"):
            effects.rank(people + people, names, "wrong")

    def test_disjoint_intervals_and_slope_on_common_followups(self):
        data = [
            {
                "participant": p,
                "dataset": "X",
                "target": d,
                "visit_beta": d * 2,
                "visit_mu": 0,
                "shared_cos": 0.2,
                "residual_advantage": 0.1,
                "late_bacc": 80,
                "cursor": None,
            }
            for p in (1, 2)
            for d in (7, 9, 11, 13)
            if not (p == 1 and d == 13)
        ]
        slopes = list(templates.longitudinal(data))
        self.assertEqual(len(slopes), 2)
        for r in slopes:
            self.assertEqual(r["visits"], "7 9 11")
            self.assertAlmostEqual(r["visit_beta"], 2)
            self.assertNotIn("cursor", r)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.data = {}
        self.records = {}
        for k, r in synthetic(5).items():
            if k[0] != "stieger":
                self.data[k] = r["late"]["x"], r["y"], r["train"]
                self.records[k] = prospective.split(r)
                if k[2] == 2:
                    self.records[k]["source"] = 1
        self.keys = sorted(k for k in self.data if k[0] == "openbmi" and k[2] == 1)

    def visit(self):
        return next(templates.replay_site(self.keys, self.data, self.records, "openbmi", {}))

    def test_replay_reproduces_earlier_rotation_and_matching_suffix(self):
        train = self.keys[0]
        visit = self.visit()
        self.assertNotIn(visit["participant"], visit["expert_ids"].split())
        self.assertEqual(visit["pca3_dims"], visit["peer3_dims"])
        self.assertGreaterEqual(visit["pca90_variance_pct"], 90)
        for row in matching.calibration(self.data[train], self.data[(*train[:2], 2)]):
            if row["prefix"] == 8:
                continue
            tag = f"full_{row['prefix']}_{row['first_trial'] - 1}_"
            for new, old in [
                ("centred", "centred"),
                ("own_half", "half"),
                ("own_full", "rotation"),
            ]:
                self.assertAlmostEqual(visit[tag + new], row[old])

    def test_test_labels_can_only_reverse_accuracy(self):
        first = self.visit()
        _x, y, _a = self.data[(*self.keys[0][:2], 2)]
        y[16:] = 3 - y[16:]
        changed = self.visit()
        self.assertEqual(first["expert_ids"], changed["expert_ids"])
        for method in (
            "centred",
            "shared",
            "personal_rbf",
            "residual",
            "pca90_16_16_expert_half",
            "full_16_16_peers_full",
            "peer3_16_16_own_full",
        ):
            self.assertAlmostEqual(first[method] + changed[method], 100)
        y[:16] = 1
        missing = self.visit()
        self.assertIn("full_16_16_excluded", missing)
        self.assertEqual(missing["centred"], changed["centred"])

    def test_frozen_models_do_not_read_local_or_new_sources(self):
        foreign = [k for k in self.data if k[0] == "bnci2a" and k[2] == 1]
        # Only the external training visits are present in this lookup.
        models = templates.frozen(
            "openbmi", foreign + self.keys + [("new", "X", 1)], {k: self.data[k] for k in foreign}
        )
        self.assertEqual(set(models), {"frozen_linear", "frozen_rbf"})
        self.assertEqual(models["frozen_rbf"].shape_fit_, (240, 28))

    def test_parallel_classifier_full_turn_is_template_invariant(self):
        x, y, _ = self.data[self.keys[0]]
        source = np.eye(28)[0]
        refs = dict(zip(templates.REFERENCES, np.eye(28)[:3], strict=True))
        scores = dict(templates.turn(x[16:], source, source, x[:16], y[:16], refs))
        for name in ("peers_full", "expert_full"):
            np.testing.assert_allclose(scores[name], scores["own_full"], atol=1e-12)

    def test_residual_identity_in_a_known_orthogonal_basis(self):
        axes = np.eye(5)
        r = templates.geometry(axes[0], axes[1:], axes[0])
        self.assertEqual(r["shared_cos"], 0)
        self.assertEqual(r["residual_advantage"], 1)


class AccessTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.eeg = np.random.default_rng(42).normal(size=(1250 * 40, 7))
        self.cues = 500 + 1250 * np.arange(40)
        self.labels = np.tile([1, 2], 20)

    def test_window_boundaries_and_pre_exclusion_split(self):
        stops = self.cues + 750
        stops[0] -= 1
        run = cohorts.Run(self.eeg, readers.COMMON, 250, self.cues, self.labels, stops)
        (x, y, early), markers = cohorts.extract([run])
        self.assertEqual((x.shape, early.sum(), y[0]), ((39, 28), 19, 2))
        self.assertEqual(markers["recorded"], 40)
        run.channels = ["x"] * 7
        with self.assertRaisesRegex(ValueError, "montage"):
            list(run.trials())

    def test_manifest_no_backdating_or_partial_updates(self):
        root = self.folder
        header = "dataset\tparticipant\tvisit\trole\trun\tfile\n"
        rows = []
        for i in range(4):
            for day, role in [(1, "train"), (2, "test")]:
                name = f"{i}-{day}.npz"
                np.savez(
                    root / name,
                    eeg=self.eeg,
                    channels=readers.COMMON,
                    fs=250,
                    cues=self.cues,
                    labels=self.labels,
                )
                rows.append(f"new\tP{i}\t{day}\t{role}\t1\t{name}\n")
        manifest = root / "visits.tsv"
        manifest.write_text(header + "".join(rows).replace("1\ttrain", "3\ttrain"))
        records, data = {}, {}
        with self.assertRaisesRegex(ValueError, "precede"):
            cohorts.append(cohorts.manifest(root), records, data)
        self.assertFalse(records or data)
        manifest.write_text(header + "".join(rows))
        self.assertEqual(cohorts.append(cohorts.manifest(root), records, data), 4)
        self.assertEqual(records["new", "P0", 2]["source"], 1)

    def test_gdf_event_codes_first_sample_and_montage(self):
        import mne

        names = [f"X{i}" for i in range(35)]
        signals = np.broadcast_to(np.arange(35.0)[:, None], (35, 11000))
        raw = mne.io.RawArray(
            signals, mne.create_info(names, 250, "eeg"), first_samp=50, verbose=False
        )
        raw.set_annotations(mne.Annotations(np.arange(40) + 1, 0, ["769", "770"] * 20))
        with patch.object(mne.io, "read_raw_gdf", return_value=raw):
            _, run = cohorts._gdf(self.folder / "recording.gdf")
        np.testing.assert_array_equal(run.cues[:2], [250, 500])
        np.testing.assert_array_equal(run.labels[:2], [2, 1])
        np.testing.assert_array_equal(run.eeg[0], [6, 28, 7, 23, 24, 11, 22])

    def test_three_sessions_ignore_rest_and_order_by_time(self):
        with ZipFile(self.folder / "01.zip", "w") as z:
            for d in range(1, 4):
                for run in ("rest", "4", "1", "2", "3"):
                    z.writestr(f"01/01_session_{d}/{run}.gdf", run)

        def fake(path):
            n = int(path.read_text())
            return 5 - n, n

        with patch.object(cohorts, "_gdf", fake):
            days = list(cohorts.farabbi(self.folder))
        self.assertEqual([k[-1] for k, v in days], ["train", "test", "test"])
        self.assertEqual(days[0][1], [4, 3, 2, 1])
