"""Exploratory trajectories on the ordinal clock of blocks with refit BACC.

The first eight blocks define a profile. Its nominal Sen interval is a
descriptive screen, sensitive to serial dependence. No label denotes stability.
All population inference uses one value or one pair per person and task.
"""

import numpy as np
import pandas as pd
from scipy.stats import rankdata, theilslopes
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mi_alignment.replay_stats import estimate, holm

WIDTH = 8
HALF = WIDTH // 2
MIN_TRAIN = 5
MARKERS = ["mu_db", "beta_db", "repeat", "cosine", "crossnobis", "dispersion"]
FROZEN = ["frozen_side", "frozen_phase", "frozen_command"]
CHANGES = {
    "later_change_pp": ("refit", "pp"),
    **{f"{name}_change_pp": (name, "pp") for name in FROZEN},
    "crossnobis_change": ("crossnobis", "squared distance/feature"),
    "dispersion_change": ("dispersion", "variance/feature"),
}
WITHIN = {
    "within_mu_refit": ("mu_db", "refit"),
    "within_beta_refit": ("beta_db", "refit"),
    "within_mu_crossnobis": ("mu_db", "crossnobis"),
    "within_beta_crossnobis": ("beta_db", "crossnobis"),
    "within_crossnobis_refit": ("crossnobis", "refit"),
    "within_dispersion_refit": ("dispersion", "refit"),
}


def _change(values, minimum=HALF):
    """Compare two fixed halves. Never move a boundary to replace missing data."""
    first, last = values.iloc[:HALF], values.iloc[HALF:WIDTH]
    if len(values) < WIDTH or min(first.count(), last.count()) < minimum:
        return np.nan
    return last.mean() - first.mean()


def _forecasts(blocks):
    """Predict an entirely future change from eight previous blocks.

    Fit expanding personal ridge models on rolling examples with completed
    outcomes. Test outcomes are disjoint. Both models lose the same examples
    when any marker has fewer than four valid observations in the input.
    """
    columns = ["origin", "target", "history", "extended", "missing_markers"]
    start = 2 * WIDTH + MIN_TRAIN - 1
    if len(blocks) < start + WIDTH:
        return pd.DataFrame(columns=columns, dtype=float)
    examples = []
    for t in range(WIDTH, len(blocks) - WIDTH + 1):
        past = blocks.iloc[t - WIDTH : t]
        y = past.refit
        markers = past[MARKERS]
        means = markers.mean().where(markers.count() >= HALF)
        target = _change(blocks.refit.iloc[t : t + WIDTH])
        examples.append((t, target, y.mean(), y.std(), theilslopes(y).slope, *means))
    data = np.asarray(examples, float)
    origins, targets, features = data[:, 0], data[:, 1], data[:, 2:]
    valid = np.isfinite(features).all(axis=1)
    rows = []
    for i in range(start - WIDTH, len(data), WIDTH):
        train = valid & (origins + WIDTH <= origins[i])
        predictions = [np.nan, np.nan]
        if valid[i] and train.sum() >= MIN_TRAIN:
            for j, x in enumerate((features[:, :3], features)):
                fit = make_pipeline(StandardScaler(), Ridge(alpha=1))
                fit.fit(x[train], targets[train])
                predictions[j] = fit.predict(x[i : i + 1])[0]
        rows.append((origins[i], targets[i], *predictions, not valid[i]))
    return pd.DataFrame(rows, columns=columns)


def _within(later, pair, *, lag=1):
    """Relate a marker to the next eligible block to avoid reusing its labels."""
    values = later[list(pair)].copy()
    values[pair[1]] = values[pair[1]].shift(-lag)
    values = values.dropna()
    n = len(values)
    if n < WIDTH:
        return np.nan, n
    ranks = rankdata(values, axis=0)
    design = np.column_stack((np.ones(n), np.arange(n)))
    residual = ranks - design @ np.linalg.lstsq(design, ranks, rcond=None)[0]
    if (np.ptp(residual, axis=0) < 1e-10).any():
        return np.nan, n
    return np.corrcoef(residual.T)[0, 1], n


def _person(dataset, group):
    blocks = group.dropna(subset=["refit"]).sort_values("day")
    early, later = blocks.refit.iloc[:WIDTH], blocks.iloc[WIDTH:]
    gain = later.svm - later.refit
    row = {
        "dataset": dataset,
        "series": int(group.series.iloc[0]),
        "blocks": len(blocks),
        "early_n": len(early),
        "later_n": len(later),
        "early_bacc": early.mean(),
        "later_bacc": later.refit.mean(),
        "early_sd": early.std(),
        "later_sd": later.refit.std(),
        "early_slope": np.nan,
        "early_lo": np.nan,
        "early_hi": np.nan,
        "later_slope": np.nan,
        "profile": "insufficient",
        "later_gain_pp": gain.mean(),
        "later_gain_n": gain.count(),
    }
    if len(early) == WIDTH:
        fit = theilslopes(early)
        label = "inconclusive"
        if fit.low_slope > 0:
            label = "rising"
        elif fit.high_slope < 0:
            label = "falling"
        row.update(
            early_slope=fit.slope,
            early_lo=fit.low_slope,
            early_hi=fit.high_slope,
            profile=label,
        )
    if len(later) >= WIDTH:
        row["later_slope"] = theilslopes(later.refit).slope
    for key, (name, _) in CHANGES.items():
        minimum = HALF // 2 if name in MARKERS else HALF
        row[key] = _change(later[name], minimum)
        row[key + "_n"] = later[name].iloc[:WIDTH].count()
    for key, pair in WITHIN.items():
        row[key], row[key + "_n"] = _within(later, pair)
    future = _forecasts(blocks)
    missing = int(future.missing_markers.sum())
    scored = future.history.count()
    row.update(
        eligible_forecasts=len(future),
        missing_markers=missing,
        insufficient_history=len(future) - scored - missing,
        forecasts=scored,
        history_mae=(future.history - future.target).abs().mean(),
        extended_mae=(future.extended - future.target).abs().mean(),
    )
    row["history_minus_extended"] = row["history_mae"] - row["extended_mae"]
    return row


def _effects(group):
    matched = group.loc[group.later_slope.notna()]
    prediction = [
        estimate("level_persistence", matched.early_bacc, "rho", y=matched.later_bacc),
        estimate(
            "slope_persistence", matched.early_slope, "rho", y=matched.later_slope
        ),
    ]
    for row in prediction:
        row["blocks"] = matched.blocks.sum()
    gain = estimate("history_minus_extended", group.history_minus_extended, "pp")
    gain.update(
        blocks=WIDTH * group.forecasts.sum(),
        eligible_forecasts=group.eligible_forecasts.sum(),
        missing_markers=group.missing_markers.sum(),
        insufficient_history=group.insufficient_history.sum(),
        forecasts=group.forecasts.sum(),
        history_mae=group.history_mae.mean(),
        extended_mae=group.extended_mae.mean(),
    )
    prediction.append(gain)
    rows = holm(prediction, "trajectory")
    for family, plan in [
        ("evolution", {k: unit for k, (_, unit) in CHANGES.items()}),
        ("within", dict.fromkeys(WITHIN, "rho")),
    ]:
        tests = []
        for key, unit in plan.items():
            effect = estimate(key, group[key], unit)
            effect["blocks"] = group.loc[group[key].notna(), key + "_n"].sum()
            tests.append(effect)
        rows.extend(holm(tests, family))
    return rows


def summarize(frame):
    """Return private series, equal-person effects and descriptive initial strata."""
    keys = ["dataset", "person", "day", "series"]
    scores = ["refit", "svm", *FROZEN]
    if frame.empty:
        return {
            k: pd.DataFrame() for k in ("profiles", "profile_effects", "profile_groups")
        }
    if not set(keys) <= set(frame) or frame[keys].isna().any().any():
        raise ValueError("Missing trajectory keys")
    data = frame.reindex(columns=[*keys, *scores, *MARKERS]).copy()
    numeric = ["day", "series", *scores, *MARKERS]
    data[numeric] = data[numeric].astype(float)
    if (
        np.isinf(data[numeric]).any().any()
        or ((data[scores] < 0) | (data[scores] > 100)).any().any()
    ):
        raise ValueError("Invalid trajectory measurement")
    if data.duplicated(keys[:3]).any():
        raise ValueError("Duplicate participant day")
    ids = data[["dataset", "person", "series"]].drop_duplicates()
    if (ids.series % 1 != 0).any() or any(
        ids.duplicated(["dataset", k]).any() for k in ("person", "series")
    ):
        raise ValueError("Invalid local series")
    people = pd.DataFrame(
        _person(dataset, group)
        for (dataset, _), group in data.groupby(["dataset", "series"])
    )
    effects = pd.DataFrame(
        dict(dataset=dataset, **effect)
        for dataset, group in people.groupby("dataset")
        for effect in _effects(group)
    )
    means = [
        "early_bacc",
        "early_slope",
        "later_bacc",
        "later_slope",
        "later_gain_pp",
        *CHANGES,
        "history_mae",
        "extended_mae",
    ]
    groups = people.groupby(["dataset", "profile"], as_index=False).agg(
        n=("series", "size"),
        n_later=("later_bacc", "count"),
        n_slope=("later_slope", "count"),
        n_gain=("later_gain_pp", "count"),
        n_change=("later_change_pp", "count"),
        **{
            f"n_{name}": (key, "count")
            for key, (name, _) in CHANGES.items()
            if name != "refit"
        },
        n_forecast=("history_mae", "count"),
        **{k: (k, "mean") for k in means},
    )
    return {"profiles": people, "profile_effects": effects, "profile_groups": groups}
