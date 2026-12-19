import tempfile
import unittest
from pathlib import Path

import edfio
import numpy as np
from numpy.testing import assert_allclose
from threadpoolctl import threadpool_limits

from mi_alignment.data import CHANNELS, KEEP, Unavailable, read_day, simulate
from mi_alignment.model import (
    calibrate,
    coordinates,
    decoder,
    direction,
    evaluate,
    features,
    rotate,
)
from mi_alignment.protocol import PRIMARY, paired, participant, people, summarize


def setUpModule():
    limiter = threadpool_limits(limits=1)
    unittest.addModuleCleanup(limiter.restore_original_limits)


class Geometry(unittest.TestCase):
    def test_target_to_source(self):
        u, v, w = np.eye(3)
        v = 0.6 * u + 0.8 * v
        x = np.random.default_rng(42).normal(size=(12, 3))
        assert_allclose(rotate(u[None], u, v), v[None])
        assert_allclose(rotate(x, u, u), x)
        assert_allclose(rotate(x, u, v) @ w, x @ w)
        assert_allclose(rotate(x, u, v) @ rotate(x, u, v).T, x @ x.T, atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(rotate(np.eye(3), u, v)), 1)
        with self.assertRaises(Unavailable):
            rotate(x, u, -u)

    def test_translation_and_orientation(self):
        x = np.array([[-2.0, 0], [-1, 0], [1, 0], [2, 0]])
        y = np.array([1, 1, 2, 2])
        fixed = decoder(x, y)
        assert_allclose(direction(x, y), [1, 0])
        for method in ("identity", "translation", "rotation"):
            target = x if method == "identity" else x + 10
            fit = calibrate(x, y, target, y, method, fixed)
            self.assertIs(fit[0], fixed)
            assert_allclose(target + fit[1], x)
            self.assertEqual(evaluate(fit, x, y, target, y)["ba_pct"], 100)
        t = x[:, ::-1] + 10
        fit = calibrate(x, y, t, y, "rotation", fixed)
        scores = evaluate(fit, x, y, t, y)
        self.assertAlmostEqual(scores["cos_after"], 1)
        self.assertEqual(scores["ba_pct"], 100)
        self.assertNotIn("ba_pct", evaluate(fit, x, y, t, y * 0 + 1))
        for a, b in [(x * 1e-13, y), (x, np.array([1, 1, 2, 1])), (-x, y)]:
            with self.assertRaises(Unavailable):
                calibrate(x, y, a, b, "rotation", fixed)


class Protocol(unittest.TestCase):
    def test_suffix_independence(self):
        source = simulate(1, 1)
        target = simulate(1, 2)

        def run(changed):
            params = []

            def capture(a, labels, t, y, method, fixed):
                fit = calibrate(a, labels, t, y, method, fixed)
                clf, offset, plane = fit
                params.extend(
                    [
                        a.copy(),
                        t.copy(),
                        clf.coef_,
                        clf.intercept_,
                        offset,
                        *(plane or ()),
                    ]
                )
                self.assertIn(len(t), [8, 16, 32])
                return fit

            def load(p, d):
                if d == 1:
                    return source
                x, y, n = target
                x, y = x.copy(), y.copy()
                if changed:
                    x[32:] *= 3
                    y[32:] = 3 - y[32:]
                return x, y, n

            from unittest.mock import patch

            with patch("mi_alignment.protocol.calibrate", capture):
                rows = list(participant(1, load))
            for r in rows:
                self.assertEqual(
                    r["test_start"], r["budget"] if r["suffix"] == "own" else 32
                )
                self.assertEqual(r["test_left"] + r["test_right"], 64 - r["test_start"])
            return params, rows

        a, rows = run(False)
        b, changed = run(True)
        self.assertTrue(a)
        self.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            assert_allclose(x, y, atol=1e-12)
        self.assertNotEqual(rows, changed)
        self.assertEqual(rows, run(False)[1])

    def test_order_and_rank(self):
        days = []

        def load(p, d):
            days.append(d)
            if d == 3:
                raise Unavailable("missing_edf")
            x, _y, n = simulate(p, d)
            return x[:10], np.tile([1, 2], 5), n

        rows = list(participant(1, load))
        self.assertEqual(days, [1, 2, 3, 4])
        self.assertTrue(
            all(r["reason"] == "missing_edf" for r in rows if r["session"] == 3)
        )
        self.assertTrue(
            all(
                r["reason"] == "rank_below_k"
                for r in rows
                if r["k"] == "16" and r["session"] != 3
            )
        )

    def test_pairing(self):
        rows = []
        for p, d, left, right in [
            (1, 2, 60, 50),
            (1, 3, 70, 50),
            (2, 2, 50, 80),
            (2, 3, 99, None),
        ]:
            for m, score in zip(("rotation", "translation"), (left, right)):
                if score is not None:
                    rows.append(
                        {
                            "participant": p,
                            "session": d,
                            "budget": 16,
                            "suffix": "own",
                            "k": "8",
                            "method": m,
                            "ba_pct": score,
                        }
                    )
        self.assertEqual(people(paired(rows, "8", 16, "own")[PRIMARY]), {1: 15, 2: -30})
        results = list(summarize(rows, 2))
        r = next(r for r in results if r["days"] and r["contrast"] == PRIMARY)
        self.assertEqual((r["estimate"], r["days"], r["worse_people"]), (-7.5, 3, 1))
        self.assertEqual(results, list(summarize(rows, 2)))

    def test_negative_and_artifact_controls(self):
        def score(p, mode):
            x, y, n = simulate(p, 1, mode)
            transform, z, *_ = coordinates(features(x, n)[0])
            fit = calibrate(z, y, z[:0], y[:0], "identity", decoder(z, y))
            x, t, n = simulate(p, 2, mode)
            return evaluate(fit, z, y, transform(features(x, n)[0]), t)["ba_pct"]

        self.assertLess(abs(np.mean([score(p, "noise") for p in range(6)]) - 50), 10)
        self.assertGreater(score(1, "artifact"), 90)


class Reader(unittest.TestCase):
    def test_edf_and_sidecars(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "sub-001/ses-01/eeg"
            folder.mkdir(parents=True)
            stem = str(folder / "sub-001_ses-01_task-motorimagery_")
            signals = [
                edfio.EdfSignal(
                    np.arange(4000, dtype=float) + i,
                    250,
                    label=c,
                    physical_dimension="uV",
                )
                for i, c in enumerate(CHANNELS)
            ]
            edfio.Edf(signals).write(stem + "eeg.edf")
            Path(stem + "channels.tsv").write_text(
                "name\tstatus\n" + "".join(c + "\tgood\n" for c in CHANNELS)
            )
            events = Path(stem + "events.tsv")
            events.write_text(
                "onset\tduration\ttrial_type\tvalue\n0\t4\tright_hand\t2\n4\t4\tleft_hand\t1\n8\t4\tleft_hand\t1\n12\t4\tright_hand\t2\n"
            )
            x, y, n = read_day(root, 1, 1)
            self.assertEqual(n, KEEP)
            assert_allclose(y, [2, 1, 1, 2])
            assert_allclose(x[:, 0, 0], [0, 1000, 2000, 3000], atol=0.04)
            import zipfile

            from mi_alignment.data import SHARED_CHANNELS, check_figshare

            flat = Path(root) / "figshare"
            flat.mkdir()
            (flat / SHARED_CHANNELS).write_text(Path(stem + "channels.tsv").read_text())
            (flat / events.name).write_text(events.read_text())
            edf = Path(stem + "eeg.edf")
            with zipfile.ZipFile(flat / "edf_files.zip", "w") as archive:
                archive.write(edf, "edf_files/" + edf.name)
            check_figshare(flat)
            for extracted in (False, True):
                if extracted:
                    (flat / edf.name).write_bytes(edf.read_bytes())
                signals, labels, names = read_day(flat, 1, 1)
                assert_allclose(signals, x)
                assert_allclose(labels, y)
                self.assertEqual(names, n)
            events.write_text(events.read_text().replace("12\t", "14\t"))
            with self.assertRaises(Unavailable):
                read_day(root, 1, 1)
            with self.assertRaises(ValueError):
                read_day(root, 1, 5)


class Archive(unittest.TestCase):
    def test_roundtrip(self):
        import time
        import zipfile

        from mi_alignment.report import save, verify

        rows = list(participant(1, simulate))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "report.zip"
            result = save(path, rows, True, 1, time.monotonic(), False, "fixture")
            self.assertEqual(result, verify(path))
            with zipfile.ZipFile(path) as archive:
                self.assertEqual(
                    set(archive.namelist()),
                    {
                        "sessions.csv",
                        "contrasts.csv",
                        "overview.png",
                        "manifest.json",
                        "README.md",
                    },
                )
                self.assertIn(b"SIMULATION", archive.read("README.md"))
            self.assertEqual(int(result["days"]), 3)
            self.assertEqual(list(Path(root).iterdir()), [path])
            with self.assertRaises(FileExistsError):
                save(path, rows, True, 1, time.monotonic(), False, "fixture")
            self.assertEqual(result, verify(path))

    def test_real_layout_with_simulated_signals(self):
        from functools import partial

        with tempfile.TemporaryDirectory() as root:
            rng = np.random.default_rng(42)
            for d in (1, 2):
                folder = Path(root) / f"sub-001/ses-{d:02}/eeg"
                folder.mkdir(parents=True)
                stem = str(folder / f"sub-001_ses-{d:02}_task-motorimagery_")
                signals = [
                    edfio.EdfSignal(
                        rng.normal(size=40000), 250, label=c, physical_dimension="uV"
                    )
                    for c in CHANNELS
                ]
                edfio.Edf(signals).write(stem + "eeg.edf")
                Path(stem + "channels.tsv").write_text(
                    "name\tstatus\n" + "".join(c + "\tgood\n" for c in CHANNELS)
                )
                Path(stem + "events.tsv").write_text(
                    "onset\tduration\tvalue\n"
                    + "".join(f"{i * 4}\t4\t{1 + i % 2}\n" for i in range(40))
                )
            rows = list(participant(1, partial(read_day, root)))
            valid = [r for r in rows if r["session"] == 2]
            self.assertEqual(len(valid), 96)
            self.assertTrue(all(r["full_dim"] == 435 and "ba_pct" in r for r in valid))
            self.assertTrue(
                all(r["reason"] == "missing_edf" for r in rows if r["session"] != 2)
            )
