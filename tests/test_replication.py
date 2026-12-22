"""Small MATLAB fixtures. These files contain no actual EEG recordings."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from scipy.io import savemat
from threadpoolctl import threadpool_limits

from mi_alignment import data, replay, stieger
from mi_alignment.replication import __main__ as cli
from mi_alignment.replication import (
    analysis,
    catalog,
    history,
    inference,
    readers,
    report,
)
from mi_alignment.report import csv_bytes, read_csv


def setUpModule():
    limiter = threadpool_limits(limits=1)
    unittest.addModuleCleanup(limiter.restore_original_limits)


def matlab(root, dataset, person, n=40):
    rng = np.random.default_rng(person)
    folder = root / catalog.FOLDERS[dataset]
    folder.mkdir(exist_ok=True, parents=True)
    names = [*readers.COMMON, "O1", "O2"]
    files = []
    for phase, (name, _) in enumerate(catalog.links(dataset, person)):
        path = folder / name
        files.append(path)
        if dataset == "openbmi":
            obj = {
                "fs": 1000,
                "x": rng.normal(size=(n * 4000, len(names))).astype("f"),
                "chan": np.array(names, object),
                "t": np.arange(n) * 4000 + 2000,
                "class": np.array([[1.0, "right"], [2.0, "left"]], object),
                "y_dec": np.tile([1, 2], n // 2),
            }
            savemat(path, {"EEG_MI_train": obj, "EEG_MI_test": "unlabelled"})
        else:
            a = dataset == "bnci2a"
            blocks = []
            for _ in range(1 if a else 3 - phase):
                labs = ["left hand", "right hand"] + (["feet", "tongue"] if a else [])
                blocks.append(
                    {
                        "X": rng.normal(size=(1500 * n, 25 if a else 6)).astype("f"),
                        "fs": 250,
                        "trial": 1 + np.arange(n) * 1500,
                        "y": np.tile(np.arange(1, len(labs) + 1), n // len(labs)),
                        "classes": np.array(labs, object),
                        "artifacts": np.ones(n),
                    }
                )
            savemat(path, {"data": np.array([{"trial": []}, *blocks], object)})
    return files


def stieger_mat(root, person, day):
    rng = np.random.default_rng([person, day])
    names = [*readers.COMMON, "O1", "O2"]
    n = 36
    clock, signals = np.empty(n, object), np.empty(n, object)
    trials = np.empty(
        n,
        dtype=[
            (k, "f8")
            for k in ("runnumber", "tasknumber", "targetnumber", "artifact", "result")
        ],
    )
    for i in range(n):
        signals[i] = rng.normal(size=(len(names), 4001)).astype("f")
        signals[i][:, 4000] = np.nan
        clock[i] = np.arange(4001) - 2000
        trials[i] = 1 + i // 6, 1, 1 + i % 2, 1, rng.integers(2)
    root.mkdir(exist_ok=True, parents=True)
    path = root / f"S{person}_Session_{day}.mat"
    savemat(
        path,
        {
            "BCI": {
                "SRATE": 1000,
                "TrialData": trials,
                "time": clock,
                "data": signals,
                "chaninfo": {"label": np.array(names, object)},
            }
        },
    )
    return path


class Files(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "EEG externo"
        self.root.mkdir()

    def test_openbmi_uses_labelled_phase_and_no_future_trial(self):
        files = matlab(self.root, "openbmi", 1)
        visits = list(readers.visits(self.root, "openbmi", 1, files))
        self.assertEqual(visits[0].x.shape, (40, 9, 4000))
        self.assertEqual(visits[0].labels[:2].tolist(), [1, 2])
        a, b = [analysis.extract(v, bridge=True) for v in visits]
        source = analysis.source_fit(a)
        before = analysis.predict(source, b.covariance)
        for cov in b.covariance.values():
            cov[-1] *= 2
        after = analysis.predict(source, b.covariance)
        for k in before:
            np.testing.assert_allclose(
                before[k][1]["translation"].margin[:-1],
                after[k][1]["translation"].margin[:-1],
            )
            self.assertEqual(before[k][2]["prediction_disagreements"], 0)
        self.assertIn("posterior_mu_db", a.summary)
        self.assertEqual(b.common.shape, (40, 7, 7))

    def test_2a_all_targets_before_restricting_the_suffix(self):
        paths = matlab(self.root, "bnci2a", 1)
        v = readers.bnci(paths[0], "bnci2a", 1)[0]
        self.assertEqual(v.labels[:4].tolist(), [2, 1, 3, 4])
        self.assertEqual(v.x.shape, (40, 22, 1000))
        self.assertEqual(v.cue, 500)
        out = analysis.participant(self.root, 1, dataset="bnci2a", files=paths)
        self.assertEqual({r["n_test"] for r in out["scores"]}, {12})
        self.assertEqual(len(out["local"]["labels"]), 24)
        self.assertNotIn("posterior_mu_db", out["visits"][0])
        self.assertEqual(out["paired"][0]["threshold_disagreements"], 0)

    def test_2b_feedback_is_a_separate_condition(self):
        paths = matlab(self.root, "bnci2b", 1)
        out = analysis.participant(self.root, 1, dataset="bnci2b", files=paths)
        self.assertEqual(
            [(r["source"], r["target"]) for r in out["paired"]],
            [(1, 2), (3, 4), (3, 5)],
        )
        self.assertIsNone(out["local"])
        rows = inference.participants(
            [dict(r, participant="P001", dataset="bnci2b") for r in out["paired"]]
        )
        self.assertEqual([r["n_pairs"] for r in rows], [1, 2])
        self.assertEqual(rows[1]["dataset"], "bnci2b_feedback")

    def test_ma_has_no_baseline_and_no_reserved_day(self):
        with patch.object(
            data, "read_day", side_effect=lambda root, p, d: data.simulate(p, d)
        ) as read:
            out = analysis.participant(
                self.root, 1, dataset="ma2022", files={1: [], 3: [], 4: []}
            )
        self.assertEqual([c.args[2] for c in read.call_args_list], [1, 3, 4])
        self.assertNotIn("central_beta_db", out["paired"][0])
        self.assertIsNone(out["local"])

    def test_validation_requires_opt_in_and_the_source_stays_at_s5(self):
        for d in (3, 5, 7, 11):
            stieger_mat(self.root, 1, d)
        (self.root / "S1_Session_6.mat").write_bytes(b"forbidden")
        args = SimpleNamespace(
            stieger=self.root, bridge_stieger=True, validate_stieger=False
        )
        old = Path.is_file
        checked = []
        with patch.object(
            Path, "is_file", lambda path: checked.append(path.name) or old(path)
        ):
            files = cli._stieger_inventory(args, [])[1]
        self.assertEqual(set(files), {3, 5})
        self.assertTrue(all(k.endswith(("_3.mat", "_5.mat")) for k in checked))
        with self.assertRaises(ValueError):
            stieger.session_path(self.root, 1, 7, longitudinal=True)
        args.validate_stieger = True
        files = cli._stieger_inventory(args, [])[1]
        self.assertEqual(set(files), {3, 5, 7, 11})
        with (
            patch.object(analysis, "source_fit", wraps=analysis.source_fit) as fit,
            patch.object(replay, "load_contexts", wraps=replay.load_contexts) as load,
        ):
            out = analysis.stieger_participant(self.root, 1, files=files)
        self.assertEqual(fit.call_count, 1)
        self.assertEqual([a.args[2] for a in load.call_args_list], [3, 5])
        self.assertEqual(
            [(r["source"], r["target"]) for r in out["paired"]], [(5, 7), (5, 11)]
        )
        self.assertIn("delta_late_cursor_pct", out["paired"][0])
        self.assertEqual(len(out["local"]["direction"]), 28)
        with self.assertRaises(ValueError):
            readers.heldout(self.root / "S1_Session_6.mat", 6, readers.COMMON)

    def test_download_list_and_skip_nested_openbmi_sessions(self):
        guide = (
            Path(__file__).resolve().parents[1] / "docs" / "downloads.md"
        ).read_text()
        urls = [
            url
            for site in catalog.PUBLIC
            for person in range(1, catalog.COUNTS[site] + 1)
            for _, url in catalog.links(site, person)
        ]
        self.assertEqual(len(set(urls)), 144)
        self.assertTrue(all(guide.count(f"({url})") == 1 for url in urls))
        (name, _), (wanted, url) = catalog.links("openbmi", 1)
        path = self.root / "OpenBMI" / "session1" / "s1" / name
        path.parent.mkdir(parents=True)
        path.write_bytes(b"already here")
        with (
            patch.object(catalog, "COUNTS", {"openbmi": 1}),
            patch.object(
                catalog, "download", side_effect=lambda u, p: p.touch()
            ) as fetch,
            redirect_stdout(io.StringIO()),
        ):
            pairs, missing = catalog.inventory(self.root, "openbmi", True)
        fetch.assert_called_once_with(url, self.root / "OpenBMI" / wanted)
        self.assertFalse(missing)
        self.assertEqual(pairs[1][0], path)

    def test_stieger_window_matches_development_protocol(self):
        trials = replay.demo(5).x[:3]
        w = analysis._window(trials, 1000, 2000, (5, 35), rate=200)
        np.testing.assert_allclose(
            w, np.stack([replay.causal_window(x) for x in trials])
        )
        session = replay.demo(5)
        session.runs = session.runs[::-1]
        with self.assertRaisesRegex(ValueError, "run order"):
            analysis._temporal_features(5, session)

    def test_download_size_type_and_atomicity(self):
        payload = io.BytesIO()
        savemat(payload, {"data": np.zeros(1)})
        name, url = next(catalog.links("bnci2a", 1))
        dest = self.root / name

        def fetch(content, size):
            stream = io.BytesIO(content)
            stream.status = 200
            stream.headers = {"Content-Length": str(size)}
            stream.geturl = lambda: url
            with patch.object(catalog, "urlopen", return_value=stream):
                catalog.download(url, dest)

        blob = payload.getvalue()
        for content in [b"<html>", blob[:-5]]:
            with self.assertRaises(ValueError):
                fetch(content, len(blob))
            self.assertFalse(dest.exists())
        fetch(blob, len(blob))
        self.assertEqual(dest.read_bytes(), blob)
        with self.assertRaises(FileExistsError):
            fetch(blob, len(blob))

    def test_download_failure_keeps_complete_pairs(self):
        matlab(self.root, "bnci2b", 2)
        with (
            patch.object(
                catalog, "download", side_effect=OSError("interrupted")
            ) as fetch,
            patch.object(catalog.time, "sleep"),
            redirect_stdout(io.StringIO()),
        ):
            pairs, missing = catalog.inventory(self.root, "bnci2b", True)
        self.assertEqual(list(pairs), [2])
        self.assertEqual(len(missing), 8)
        self.assertEqual(fetch.call_count, 2)

    def test_resume_failed_people_and_verify_archive(self):
        files = matlab(self.root, "bnci2b", 1)
        other = matlab(self.root, "bnci2b", 2)
        ok = other[1].read_bytes()
        other[1].write_bytes(b"invalid")
        output = self.root.parent / "results"
        args = [str(self.root), "--output", str(output)]
        with (
            patch.object(catalog, "COUNTS", {"bnci2b": 2}),
            patch.object(history, "reuse", side_effect=lambda folder: ({}, {})),
            patch.object(report, "figures", return_value={}),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
            patch.object(
                analysis, "participant", wraps=analysis.participant
            ) as compute,
        ):
            with self.assertRaises(SystemExit):
                cli.main(args)
            self.assertTrue(list(output.glob("partial-*.zip")))
            self.assertFalse((output / "report.zip").exists())
            other[1].write_bytes(ok)
            cli.main(args)
            self.assertEqual([c.args[1] for c in compute.call_args_list], [1, 2, 2])
            cli.main(args)
            self.assertEqual(compute.call_count, 3)
            files[0].touch()
            cli.main(args)
            self.assertEqual(compute.call_count, 4)
            self.assertTrue(list(output.glob("report-*.zip")))
        path = output / "report.zip"
        self.assertTrue(
            report.verify(path)["partial"]
        )  # Only the complementary dataset.
        with ZipFile(path) as z:
            self.assertEqual(len(read_csv(z, "participants.csv")), 4)
            for name in z.namelist():
                self.assertNotIn(str(self.root).encode(), z.read(name))
                self.assertNotIn(b'"labels"', z.read(name))
        with ZipFile(path, "a") as z:
            z.writestr("extra", "bad")
        with self.assertRaises(ValueError):
            report.verify(path)

    def test_reject_simulated_zip_and_legacy_tolerance(self):
        with ZipFile(self.root / "mechanisms.zip", "w") as z:
            z.writestr(
                "manifest.json", json.dumps({"mode": "mechanisms", "simulated": True})
            )
        with self.assertRaisesRegex(ValueError, "complete, real"):
            history.reuse(self.root)

        def row(n, slope):
            return [{"n": n, "slope_per_session": slope}]

        self.assertTrue(
            history._same_table(row(3, 0.1), csv_bytes(row(3, 0.1 + 1e-14)))
        )
        self.assertFalse(history._same_table(row(3, 0.1), csv_bytes(row(2, 0.1))))
        self.assertFalse(history._same_table(row(3, 0.1), csv_bytes(row(3, 0.2))))


class Inference(unittest.TestCase):
    def test_equal_person_weight_and_separate_holm_families(self):
        rows = []
        for i in range(1, 6):
            for site in ("openbmi", "stieger", "stieger_validation"):
                for _ in range(i):
                    rows.append(
                        {
                            "dataset": site,
                            "condition": "main",
                            "participant": f"P{i:03}",
                            "central_beta_db": float(i),
                            "target_pct": 40.0 + i,
                            "beta_removed": i,
                            "translation_gain": 2 * i,
                        }
                    )
        results = inference.estimates(inference.participants(rows))
        main = [r for r in results if r["contrast"] == "beta_removed"]
        self.assertEqual(len(main), 3)
        for r in main:
            self.assertEqual((r["estimate"], r["n"]), (3, 5))
            if r["dataset"] == "stieger":
                self.assertIsNone(r["p_holm"])
            else:
                size = 6 if r["dataset"] == "openbmi" else 3
                self.assertEqual(r["family_size"], size)
                self.assertTrue(r["exact"])
                self.assertGreaterEqual(r["p_holm"], r["p"])

    def test_no_target_site_or_self_in_collective(self):
        def person(direction):
            return {
                "direction": [0.8 * direction, 0.6],
                "test": [[1, 0], [-1, 0]],
                "labels": [2, 1],
            }

        sites = {
            "openbmi": {"P001": person(1), "P002": person(-1), "P003": person(-1)},
            "bnci2a": {"P001": person(-1)},
        }
        rows = analysis.across_sites(sites)
        for r in rows:
            if r["dataset"] == "openbmi" and r["participant"] == "P001":
                self.assertEqual(r["donors"], 1 if r["scope"] == "cross_dataset" else 2)
                self.assertEqual(r["external_bacc"], 0)
                self.assertEqual(r["personal_bacc"], 100)

    def test_lateralization_matches_stieger_sign_and_units(self):
        s = replay.demo(3)
        v = readers.Visit(3, s.x, s.labels, s.channels, 1000, 2000, len(s.x))
        values = analysis.physiology(v)
        for r in replay.markers(s, 3):
            if (r["baseline"], r["block"], r["hand"]) == ("primary", "all", "right"):
                self.assertAlmostEqual(
                    values[f"{r['roi']}_{r['band']}_db"], r["L_balanced_db"]
                )
        self.assertGreater(values["central_beta_db"], 0)

    def test_reml_slope_with_unobserved_even_visits(self):
        rows = []
        for i, slope in enumerate([1.0, 2.0, 3.0, 4.0]):
            for d in (1, 3, 5):
                rows.append(
                    {
                        "participant": str(i),
                        "session": d,
                        "cursor_pct": i * 8 + slope * (d - 1),
                    }
                )
        result = inference.longitudinal(rows)[0]
        self.assertAlmostEqual(result["estimate"], 2.5)
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["visits"], 12)
        self.assertLess(result["lo"], 2.5)
        self.assertGreater(result["hi"], 2.5)
