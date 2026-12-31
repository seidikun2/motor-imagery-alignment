"""Synthetic series only. Verify time boundaries and participant weighting."""

import unittest

import numpy as np
import pandas as pd
import profiles


def series(n, number=1, task="training"):
    generator = np.random.default_rng(number)
    return pd.DataFrame(
        dict(
            dataset=task,
            person=f"synthetic-{number}",
            series=number,
            day=np.arange(n) * 3,
            refit=generator.uniform(20, 80, n),
            svm=60.0,
            **{name: generator.normal(size=n) for name in profiles.MARKERS},
        )
    )


class Profiles(unittest.TestCase):
    def test_disjoint_cuts_and_common_frozen_clock(self):
        x = series(18)
        x["refit"] = np.r_[np.nan, 40 + np.arange(8), np.nan, 70 - np.arange(8)]
        x["frozen_side"] = np.r_[np.zeros(10), 50 + np.arange(8)]
        x["frozen_phase"] = x.frozen_side
        x.loc[10, "frozen_phase"] = np.nan
        x["svm"] = x.refit + 8
        x.loc[10:11, "svm"] = np.nan
        before = profiles.summarize(x.sample(frac=1, random_state=5))["profiles"]
        row = before.iloc[0]
        self.assertNotIn("person", before.columns)
        self.assertEqual(
            (row.profile, row.early_slope, row.later_slope), ("rising", 1, -1)
        )
        self.assertEqual((row.later_change_pp, row.frozen_side_change_pp), (-4, 4))
        self.assertEqual((row.later_gain_pp, row.later_gain_n), (8, 6))
        self.assertTrue(np.isnan(row.frozen_phase_change_pp))
        x.loc[10:, "refit"] = 20
        after = profiles.summarize(x)["profiles"]
        early = ["profile", "early_bacc", "early_slope", "early_lo", "early_hi"]
        pd.testing.assert_frame_equal(before[early], after[early])

    def test_short_and_inconclusive_profiles_stay_in_groups(self):
        x = series(7).assign(refit=np.arange(7))
        y = series(16, 2).assign(refit=55, svm=63)
        z = series(8, 3).assign(refit=75 - np.arange(8))
        tables = profiles.summarize(pd.concat([x, y, z]))
        counts = tables["profile_groups"].set_index("profile")
        self.assertEqual(set(counts.index), {"insufficient", "inconclusive", "falling"})
        self.assertEqual(counts.loc["insufficient", "n_later"], 0)
        self.assertEqual(counts.loc["inconclusive", "n_change"], 1)
        self.assertEqual(counts.loc["inconclusive", "later_gain_pp"], 8)
        self.assertTrue(np.isnan(counts.loc["falling", "later_bacc"]))

    def test_predictions_precede_outcome_and_future_markers(self):
        x = series(36)
        before = profiles._forecasts(x)
        self.assertEqual(before.origin.tolist(), [20, 28])
        self.assertTrue(before[["extended", "history"]].notna().all().all())
        x.loc[20:, profiles.MARKERS] = np.nan
        x.loc[20:23, "refit"] = 15
        x.loc[24:27, "refit"] = 95
        after = profiles._forecasts(x)
        self.assertEqual(after.target[0], 80)
        for model in ["history", "extended"]:
            self.assertAlmostEqual(before[model][0], after[model][0])
            self.assertTrue(np.isnan(after[model][1]))
        row = profiles.summarize(x)["profiles"].iloc[0]
        self.assertEqual(
            (row.eligible_forecasts, row.missing_markers, row.forecasts), (2, 1, 1)
        )
        self.assertAlmostEqual(
            row.history_minus_extended,
            abs(80 - before.history[0]) - abs(80 - before.extended[0]),
        )

    def test_marker_support_and_signed_geometry(self):
        x = series(28)
        x.loc[8:11, "crossnobis"] = -2
        x.loc[12:15, "crossnobis"] = -3
        x.loc[::2, profiles.MARKERS] = np.nan
        row = profiles.summarize(x)["profiles"].iloc[0]
        self.assertEqual(row.forecasts, 1)
        self.assertEqual((row.crossnobis_change, row.crossnobis_change_n), (-1, 4))
        x.loc[13, "crossnobis"] = np.nan
        row = profiles.summarize(x)["profiles"].iloc[0]
        self.assertEqual(row.forecasts, 0)
        self.assertTrue(np.isnan(row.crossnobis_change))

    def test_denominators_for_unavailable_train_and_test_markers(self):
        x, y = series(28), series(28, 2)
        x.loc[:4, "mu_db"] = np.nan
        y.loc[12:16, "repeat"] = np.nan
        tables = profiles.summarize(pd.concat([x, y, series(28, 3)]))
        forecast = (
            tables["profile_effects"]
            .set_index("contrast")
            .loc["history_minus_extended"]
        )
        self.assertEqual(forecast.eligible_forecasts, 3)
        self.assertEqual(forecast.forecasts, 1)
        self.assertEqual(forecast.missing_markers, 1)
        self.assertEqual(forecast.insufficient_history, 1)
        self.assertEqual(forecast.blocks, 8)
        self.assertEqual(forecast.n, 1)

    def test_population_is_weighted_by_person(self):
        rows = []
        for i in [1, 2, 3]:
            x = series(15 + i, i)
            x["refit"] = np.r_[40 + i * np.arange(8), 45 + (4 - i) * np.arange(7 + i)]
            x["svm"] = x.refit + i
            x["frozen_side"] = 60
            rows.append(x)
        tables = profiles.summarize(pd.concat(rows))
        effects = tables["profile_effects"].set_index("contrast")
        self.assertAlmostEqual(effects.loc["slope_persistence", "estimate"], -1)
        self.assertEqual(effects.loc["later_change_pp", "estimate"], 8)
        self.assertEqual(effects.loc["later_change_pp", "blocks"], 24)
        self.assertEqual(effects.loc["later_change_pp", "family_size"], 6)
        self.assertEqual(effects.loc["history_minus_extended", "n"], 0)
        self.assertEqual(tables["profile_groups"].later_gain_pp.iloc[0], 2)

    def test_within_person_associations_exclude_early_and_time_only(self):
        x = series(20)
        x.loc[8:, "mu_db"] = -x.refit.shift(-1)[8:]
        x.loc[8:, "beta_db"] = np.arange(12)
        x.loc[8:, "crossnobis"] = x.refit.shift(-1)[8:]
        row = profiles.summarize(x)["profiles"].iloc[0]
        self.assertAlmostEqual(row.within_mu_refit, -1)
        self.assertAlmostEqual(row.within_crossnobis_refit, 1)
        self.assertEqual(row.within_mu_refit_n, 11)
        self.assertTrue(np.isnan(row.within_beta_refit))

    def test_missing_fields_and_invalid_keys(self):
        x = series(9)[["dataset", "person", "day", "series", "refit"]]
        other = x.assign(dataset="feedback", refit=np.nan)
        tables = profiles.summarize(pd.concat([x, other]))
        self.assertEqual(sorted(tables["profiles"].blocks), [0, 9])
        for bad in [
            pd.concat([x, x]),
            x.assign(series=[1] * 8 + [2]),
            pd.concat([x, x.assign(person="different")]),
            x.assign(refit=101),
            x.assign(mu_db=np.inf),
        ]:
            with self.assertRaises(ValueError):
                profiles.summarize(bad)
