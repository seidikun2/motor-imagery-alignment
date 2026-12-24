"""Synthetic physiology controls, with no access to real recordings."""

import json
import unittest

import numpy as np

from mi_alignment.extensive.physiology import measure
from mi_alignment.replication import periods

CHANNELS = ("C4", "FC1", "C3", "C1", "C5", "FC3", "CP3", "FC4", "C6", "C2", "CP4")


def session(fs=250):
    rng = np.random.default_rng(843)
    y = np.tile([1, 1, 1, 2, 3, 4, 2], 4)
    first = np.arange(len(y)) < len(y) // 2
    x = rng.normal(size=(len(y), len(CHANNELS), 5 * fs))
    t = np.arange(fs) / fs
    base = slice(fs // 2, fs // 2 + fs)
    x[:, [0, 2], base] += 4 * (np.sin(20 * np.pi * t) + np.sin(40 * np.pi * t))
    # The task reproduces baseline except for contralateral suppression.
    x[:, :, -fs:] = x[:, :, base]
    x[y == 1, 2, -fs:] *= 0.5
    x[y == 2, 0, -fs:] *= 0.5
    return x, y, first


class PhysiologyTests(unittest.TestCase):
    def test_matches_archived_balanced_contrast(self):
        for fs in (250, 500, 1000):
            x, y, first = session(fs)
            x[y == 2, 2, -fs:] *= 2
            summary, trials, learned = measure(x, fs, CHANNELS, y, first)
            json.dumps([summary, learned], allow_nan=False)
            for vector in trials.values():
                self.assertEqual(vector.shape, y.shape)
                self.assertTrue(np.isfinite(vector).all())
            x = x[:, [2, 0]]
            baseline = periods._power(x[:, :, fs // 2 : fs // 2 + fs], fs)
            db = 10 * np.log10(periods._power(x[:, :, -fs:], fs) / baseline)
            for i, name in enumerate(("mu", "beta")):
                diff = db[:, 1, i] - db[:, 0, i]
                expected = (
                    diff[first & (y == 1)].mean() - diff[first & (y == 2)].mean()
                ) / 2
                self.assertAlmostEqual(summary[f"{name}_db"], expected)
                np.testing.assert_allclose(
                    trials[f"{name}_asymmetry_db"], diff, atol=1e-12
                )
                signed = np.select([y == 1, y == 2], [diff, -diff])
                np.testing.assert_allclose(trials[f"{name}_db"], signed, atol=1e-12)
                np.testing.assert_array_equal(trials["hand"], y <= 2)

    def test_hand_and_hemisphere_are_distinct(self):
        x, y, first = session()
        result, trials, _ = measure(x, 250, CHANNELS, y, first)
        for band in ("mu", "beta"):
            for field in ("contra", "right_c3", "left_c4"):
                self.assertAlmostEqual(
                    result[f"{band}_{field}_db"], 10 * np.log10(0.25)
                )
            for field in ("ipsi", "right_c4", "left_c3", "split_gap"):
                self.assertAlmostEqual(result[f"{band}_{field}_db"], 0)
            self.assertGreater(result[f"{band}_snr_db"], 10)
            self.assertIn(f"{band}_laplacian_db", result)
            np.testing.assert_allclose(
                trials[f"{band}_periodic_db"] + trials[f"{band}_aperiodic_db"],
                trials[f"{band}_db"],
            )

    def test_freeze_peaks_at_source_and_ignore_later_trials(self):
        x, y, first = session()
        s, _, source = measure(x, 250, CHANNELS, y, first)
        self.assertEqual(source, {"mu_peak_hz": 10, "beta_peak_hz": 20})
        t = np.arange(250) / 250
        x[~first, :, 125:375] += 1000 * np.sin(52 * np.pi * t)
        x[(~first) & (y == 1), 2, -250:] *= 2
        h, _, current = measure(x, 250, CHANNELS, y, first)
        self.assertEqual(current, source)
        self.assertAlmostEqual(h["beta_snr_db"], s["beta_snr_db"])
        self.assertGreater(h["beta_split_gap_db"], 1)
        x[first, :, 125:375] += 1000 * np.sin(52 * np.pi * t)
        self.assertEqual(measure(x, 250, CHANNELS, y, first)[2]["beta_peak_hz"], 26)
        frozen = measure(
            x, 250, CHANNELS, y, first, individual=json.loads(json.dumps(source))
        )
        self.assertEqual(frozen[2], source)
        self.assertEqual(frozen[0]["beta_peak_hz"], 20)

    def test_optional_montage_and_auxiliary_flags(self):
        x, y, first = session()
        aux = x[:, 1:2].copy()
        x[0, 1] = 0.0
        x[1, 1, -20] = 500.0
        s, tr, _ = measure(x[:, :3], 250, CHANNELS[:3], y, first, aux=aux)
        self.assertNotIn("beta_laplacian_db", s)
        self.assertEqual(tr["artifact"].sum(), 2)
        self.assertAlmostEqual(s["beta_db"], s["beta_clean_db"])
        np.testing.assert_allclose(tr["aux_rms_uv"], aux[:, 0, -250:].std(axis=-1))
        self.assertNotIn("aux_rms_uv", measure(x, 250, CHANNELS, y, first)[1])
        with self.assertRaises(ValueError):
            measure(x, 250, CHANNELS, y, first, aux=aux[:-1])

    def test_hand_blind_asymmetry_and_broadband_control(self):
        x, y, first = session()
        names = (*CHANNELS, "O1", "O2")
        x = np.concatenate([x, x[:, [2, 0]]], axis=1)
        a, trials, learned = measure(x, 250, names, y, first)
        reversed_hands = np.where(y <= 2, 3 - y, y)
        b, other, _ = measure(x, 250, names, reversed_hands, first, individual=learned)
        for band in ("mu", "beta"):
            key = f"{band}_asymmetry_db"
            np.testing.assert_array_equal(trials[key], other[key])
            self.assertAlmostEqual(a[f"{band}_db"], -b[f"{band}_db"])
            self.assertAlmostEqual(a[f"{band}_db"], a[f"{band}_posterior_db"])
            # Scaling the entire spectrum also scales its fitted background.
            self.assertAlmostEqual(a[f"{band}_periodic_db"], 0)

    def test_rejects_missing_hands_and_incomplete_input(self):
        x, y, first = session()
        with self.assertRaises(ValueError):
            measure(x[:, :, :-1], 250, CHANNELS, y, first)
        with self.assertRaises(ValueError):
            measure(x, 250, CHANNELS, y, first & (y == 1))
        with self.assertRaises(ValueError):
            measure(x, 250, CHANNELS, y, first, individual={"mu_peak_hz": 29})
