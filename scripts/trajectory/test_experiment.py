"""Synthetic records for earlier-day calibration and the EEGNet checkpoint."""

import runpy
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

import activation
import calibration as cal
import capacity
import experiment
import native
import numpy as np
import prospective
from threadpoolctl import threadpool_limits


def block(day, n=24, site=prospective.TRAIN):
    seed = day + (100 if site == prospective.BAR else 0)
    task = np.random.default_rng(seed).normal(size=(n, 5, 200))
    # Gaps make confusing the retained index with the original cue index visible.
    i = np.arange(n)
    data = {"y": (i // 2) % 2, "position": i + i // 5 + 2}
    x = cal.prepare(data, {"task": task}, {"sfreq_hz": 200})
    stamp = {
        "dataset": site,
        "person": "demo",
        "day": day,
        "token": str(seed),
        "rate": 200,
    }
    return experiment.Block(stamp, x)


class Historical(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(threadpool_limits(limits=1))
        cls.history = [block(i, 40) for i in range(1, 5)]
        cls.short = block(5, 16)
        cls.target = block(6, 40, prospective.BAR)
        cls.feedback = block(4, site=prospective.BAR)

    def test_visit_and_cache_checks(self):
        b = self.target
        for field, altered in (
            ("y", np.full_like(b.x["y"], 2)),
            ("position", b.x["position"][::-1]),
            ("day_pos", b.x["day_pos"][::-1].astype(np.uint32)),
            ("day_y", 1 - b.x["day_y"]),
            ("day_cov", b.x["day_cov"][::-1]),
            ("strict", b.x["strict"][:-1]),
            ("digests", b.x["digests"][:-1]),
            ("digests", np.repeat(b.x["digests"][0], len(b.x["y"]))),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                experiment.Block(b.stamp, dict(b.x, **{field: altered}))
        for change in (
            {"person": "other"},
            {"day": 6},
            {"day": 7},
            {"rate": 250},
            {"dataset": prospective.BAR},
            {"token": b.stamp["token"]},
        ):
            src = deepcopy(self.history[0])
            src.stamp.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                experiment.earlier([src], b)
        for invalid in (self.history[::-1], [self.history[0], *self.history]):
            with self.assertRaises(ValueError):
                experiment.earlier(invalid, b)

    def test_nested_histories_and_common_test_positions(self):
        b = self.target
        pool = experiment.earlier([*self.history, self.short], b)
        self.assertEqual(len(pool), 80)
        self.assertIs(pool[0][0], self.history[-1])
        neural = Mock(side_effect=lambda x, y: {"eegnet12": np.zeros(len(x) - len(y))})
        row = experiment.evaluate(pool, b, neural=neural)
        self.assertFalse(row["failures"])
        self.assertEqual(neural.call_count, 2)
        main = row["variants"]["h10"]
        self.assertEqual(main["test"], b.x["position"][8:].tolist())
        self.assertEqual(row["prefix_span"], 1 + b.x["position"][7])
        recent = self.history[-1]
        ids = cal.source_indices(recent.x)
        frozen = activation.fit(recent.features[ids], recent.x["y"][ids])
        np.testing.assert_allclose(
            main["scores"]["fixed"], frozen.decision_function(b.features[8:])
        )
        self.assertEqual(row["h10_fixed"], main["metrics"]["fixed"]["bacc"])
        for n in (10, 20, 40, 80):
            entry = row["variants"][f"h{n}"]
            for key in ("test", "truth", "prefix", "prefix_y"):
                self.assertEqual(entry[key], main[key])
            self.assertEqual(sum(len(s["ids"]) for s in entry["source"]), 2 * n)
            for s in entry["source"]:
                self.assertEqual(s["ids"], sorted(set(s["ids"])))
                self.assertEqual(2 * sum(s["truth"]), len(s["ids"]))
            if n > 10:
                spread = row["variants"][f"spread{n}"]
                self.assertEqual(spread["test"], main["test"])
                self.assertEqual(sum(len(s["ids"]) for s in spread["source"]), 20)
                for i in (0, -1):
                    self.assertEqual(
                        spread["source"][i]["day"], entry["source"][i]["day"]
                    )
        for call, n in zip(neural.call_args_list, (10, 40), strict=True):
            x, y = call.args
            selected = experiment.select(pool, n)
            np.testing.assert_array_equal(
                x, np.vstack([*(s.x["eeg"][i] for s, i in selected), b.x["eeg"]])
            )
            np.testing.assert_array_equal(
                y, np.concatenate([*(s.x["y"][i] for s, i in selected), b.x["y"][:8]])
            )
        for n in (12, 16, 32):
            entry = row["variants"][f"p{n}"]
            self.assertEqual(entry["source"], main["source"])
            self.assertEqual(entry["test"], b.x["position"][n:].tolist())
            self.assertEqual(entry["truth"], b.x["y"][n:].tolist())
            np.testing.assert_allclose(
                entry["scores"]["fixed"], frozen.decision_function(b.features[n:])
            )
            for method in ("order", "joint", "refit", "fixed", "center", "align"):
                scores = dict(zip(main["test"], main["scores"][method], strict=True))
                pred = np.array([scores[i] > 0 for i in entry["test"]])
                truth = np.array(entry["truth"])
                bacc = 50 * sum((pred[truth == k] == k).mean() for k in (0, 1))
                self.assertAlmostEqual(row[f"p{n}_reference_{method}"], bacc)

    def test_suffix_relabelling_cannot_change_predictions(self):
        b = self.target
        pool = experiment.earlier(self.history[-1:], b)
        first = experiment.evaluate(pool, b)["variants"]["h10"]
        other = deepcopy(b)
        other.x["y"][8:] ^= 1
        other.x["day_y"][8:] ^= 1
        second = experiment.evaluate(pool, other)["variants"]["h10"]
        self.assertNotEqual(first["truth"], second["truth"])
        self.assertEqual(first["scores"], second["scores"])
        damaged = deepcopy(b)
        damaged.x["eeg"] = damaged.x["eeg"][:-1]
        net = Mock()
        row = experiment.evaluate(pool, damaged, neural=net)
        net.assert_not_called()
        self.assertIn("eegnet_ValueError", row["failures"])
        self.assertEqual(first["scores"], row["variants"]["h10"]["scores"])

    def test_repeated_epochs_exclude_only_affected_comparisons(self):
        old, recent = self.history[-2:]
        # A duplicate in the full day remains detectable after range screening.
        x = deepcopy(self.target.x)
        x["digests"][0] = recent.digests[0]
        for key in ("y", "cov", "bank", "eeg", "strict", "position"):
            x[key] = x[key][1:]
        screened = experiment.Block(self.target.stamp, x)
        with self.assertRaisesRegex(native.Rejected, "repeated_epoch"):
            experiment.earlier([recent], screened)
        for duplicate in (recent.digests[0], self.target.digests[-1]):
            x = deepcopy(old.x)
            x["digests"][0] = duplicate
            source = experiment.Block(old.stamp, x)
            pool = experiment.earlier([source, recent], self.target)
            row = experiment.evaluate(pool, self.target)
            self.assertIn("h20", row["variants"])
            self.assertNotIn("h40", row["variants"])
            self.assertNotIn("spread40", row["variants"])
            self.assertEqual(row["failures"], ["h40_repeated_epoch_across_days"])

    def test_context_needs_distinct_earlier_training_and_feedback(self):
        b = self.target
        row = experiment.same_context(b, self.history, [self.feedback])
        self.assertEqual(row["context_day"], 4)
        self.assertEqual(set(row), {"context_day", "train_cosine", "bar_cosine"})
        with self.assertRaises(ValueError):
            experiment.same_context(b, self.history, [b])
        with self.assertRaises(ValueError):
            experiment.same_context(b, self.history[::-1], [self.feedback])
        duplicate = deepcopy(self.feedback)
        duplicate.digests[0] = self.history[-1].digests[0]
        self.assertEqual(experiment.same_context(b, self.history, [duplicate]), {})


class Network(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.counts = Counter()
        path = Path(cal.__file__).with_name("__main__.py")
        checkpoint = runpy.run_path(str(path))["checkpoint"]
        self.predict = capacity.predictor(self.root, "test", checkpoint, self.counts)
        self.x = np.random.default_rng(42).normal(size=(12, 5, 200)).astype("float32")
        self.y = np.arange(8) % 2
        self.scores = {"eegnet12": np.arange(4.0), "eegnet60": -np.arange(4.0)}

    @patch.object(capacity, "train")
    def test_cache_key_and_accounting(self, train):
        train.return_value = {}, self.scores
        self.predict(self.x, self.y)
        self.predict(np.asfortranarray(self.x), self.y.copy())
        self.predict(self.x, 1 - self.y)
        self.predict(self.x[::-1], self.y)
        self.assertEqual(train.call_count, 3)
        self.assertEqual(
            self.counts, {"network_requests": 4, "network_fits": 3, "network_reused": 1}
        )

    @patch.object(capacity, "train")
    def test_invalid_cached_scores_are_recomputed_and_invalid_fits_never_saved(
        self, train
    ):
        train.return_value = {}, {"eegnet12": np.zeros(4)}
        with self.assertRaises(ValueError):
            self.predict(self.x, self.y)
        self.assertFalse(list(self.root.iterdir()))
        train.return_value = {}, self.scores
        self.predict(self.x, self.y)
        (path,) = self.root.glob("*.npz")
        with np.load(path, allow_pickle=False) as archive:
            data = dict(archive)
        data["eegnet60"][0] = np.nan
        np.savez_compressed(path, **data)
        out = self.predict(self.x, self.y)
        np.testing.assert_array_equal(out["eegnet60"], self.scores["eegnet60"])
        self.assertEqual(self.counts["network_fits"], 2)
        self.assertEqual(self.counts["network_reused"], 0)

    @patch.object(capacity, "train")
    def test_invalid_arrays_rejected_before_cache_lookup(self, train):
        x, y = self.x, self.y
        for epochs, labels in (
            (x[:, 0], y),
            (x[:, :0], y),
            (x[:, :, :-1], y),
            (np.full(x.shape, np.nan), y),
            (np.full(x.shape, 1e100), y),
            (x, y[:, None]),
            (x, y + 1),
            (x, y * 0),
            (x[:8], y),
        ):
            with self.assertRaises(ValueError):
                self.predict(epochs, labels)
        train.assert_not_called()
        self.assertEqual(self.counts["network_fits"], 0)
