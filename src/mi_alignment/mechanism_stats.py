"""One vote per person, aligned by ID. Fixed contrasts for S3/S5 mechanisms."""

from collections import defaultdict

import numpy as np

from . import replay_stats as stats
from .mechanisms import K

PRIMARY = ("forecast", "central_vs_posterior", "coral_increment")
SECONDARY = (
    "cosine",
    "mu_removed",
    "beta_removed",
    "central_omission",
    "add_correlations",
    "translation_gain",
    "coral_auc",
    "rbf_beyond_threshold",
)
# Each pair is first minus second, with both representations translated.
FEATURE_PAIRS = {
    "central_vs_posterior": ("erd_central_both", "erd_posterior_both"),
    "mu_removed": ("bank", "bank_no_mu"),
    "beta_removed": ("bank", "bank_no_beta"),
    "central_omission": ("omit_posterior", "omit_central"),
    "add_correlations": ("power_correlation", "power"),
    "central_mu": ("erd_central_mu", "erd_posterior_mu"),
    "central_beta": ("erd_central_beta", "erd_posterior_beta"),
    "alternate_baseline": ("erd_central_alternate", "erd_posterior_alternate"),
    "motor_bands_vs_flanks": ("mu_beta", "flanks"),
}
SOURCE = {
    "forecast": "forecast_pct",
    "cosine": "cosine_s3",
    "unadapted": "unadapted_all",
    "mu_s3": "central_mu_db",
    "beta_s3": "central_beta_db",
    "posterior_mu_s3": "posterior_mu_db",
    "posterior_beta_s3": "posterior_beta_db",
}


def _indexed(records, keys):
    result = {}
    for r in records:
        key = tuple(r[k] for k in keys)
        if key in result:
            raise ValueError(f"duplicate observation: {key}")
        result[key] = r
    return result


def paired(tables):
    """Construct all differences within person, never subtract group averages."""
    scores = _indexed(
        tables["alignment"], ("participant", "model", "budget", "first_trial", "method")
    )
    features = _indexed(
        tables["ablations"], ("participant", "representation", "method")
    )
    sources = _indexed(tables["forecast"], ("participant",))
    result = []
    for (pid,), src in sources.items():

        def score(
            method, model="logistic16", budget=K, first=K + 1, metric="bacc", pid=pid
        ):
            record = scores.get((pid, model, budget, first, method))
            return None if record is None else record[metric]

        def diff(x, y):
            return None if x is None or y is None else x - y

        r = dict(src)
        r["raw_pct"] = score("raw")
        r["target_pct"] = score("translation")
        r["coral_pct"] = score("coral")
        r["translation_gain"] = r["target_pct"] - r["raw_pct"]
        for region in ("central", "posterior"):
            value = features[pid, "omit_" + region, "translation"]["bacc"]
            r["drop_" + region] = r["target_pct"] - value
        r["coral_increment"] = diff(r["coral_pct"], r["target_pct"])
        r["coral_auc"] = diff(
            score("coral", metric="auc"), score("translation", metric="auc")
        )
        r["threshold_gain"] = score("threshold") - r["raw_pct"]
        r["rbf_beyond_threshold"] = score("translation", "rbf_full") - score(
            "threshold", "rbf_full"
        )
        r["rbf_threshold_gain"] = score("threshold", "rbf_full") - score(
            "raw", "rbf_full"
        )
        r["gap_reduction"] = score("raw", metric="gap") - score(
            "translation", metric="gap"
        )
        r["coral_increment_32"] = diff(
            score("coral", budget=32, first=33),
            score("translation", budget=32, first=33),
        )
        for method in ("translation", "coral"):
            r[method + "_32_vs_16"] = diff(
                score(method, budget=32, first=33), score(method, budget=K, first=33)
            )
        for label, (left, right) in FEATURE_PAIRS.items():
            a = features[pid, left, "translation"]
            b = features[pid, right, "translation"]
            if a["n_test"] != b["n_test"] or a["first_trial"] != b["first_trial"]:
                raise ValueError("unmatched evaluation suffix")
            r[label] = a["bacc"] - b["bacc"]
        result.append(r)

    # Descriptive benchmark, using no S5 outcomes from any person.
    available = [r for r in result if r.get("forecast_pct") is not None]
    for row in available:
        others = [r["forecast_pct"] for r in available if r is not row]
        row["error_pp"] = row["forecast_pct"] - row["target_pct"]
        row["abs_error_pp"] = abs(row["error_pp"])
        if others:
            row["peers_forecast_pct"] = float(np.mean(others))
            row["peers_abs_error_pp"] = abs(
                row["peers_forecast_pct"] - row["target_pct"]
            )
    return result


def contrasts(rows):
    """Three primary and eight secondary tests. The remaining CIs are descriptive."""
    estimates = []

    def column(key):
        return [r.get(key) for r in rows]

    def add(label, x, y=None, unit="pp"):
        # Use the very same bootstrap draws for the two equivalent linear scores.
        index = (
            (PRIMARY + SECONDARY).index("translation_gain")
            if label == "threshold_gain"
            else len(estimates)
        )
        seed = stats.SEED + index
        # Ties in accuracy may differ by a few ulps after taking differences.
        if y is not None:
            unit = "rho"
            y = np.round(np.asarray(y, float), 10)
            if label.split("_vs_")[0] in ("forecast", "unadapted"):
                x = np.round(np.asarray(x, float), 10)
        if label in PRIMARY or label in SECONDARY:
            rec = stats.estimate(label, x, unit, seed=seed, y=y)
        else:
            rec = dict(
                contrast=label,
                seed=seed,
                unit=unit,
                family="descriptive",
                p=None,
                p_holm=None,
                **stats.descriptive(x, seed=seed, y=y),
            )
        estimates.append(rec)

    for label in (*PRIMARY, *SECONDARY):
        if label in SOURCE:
            add(label, column(SOURCE[label]), column("target_pct"))
        else:
            add(label, column(label))
    stats.holm(estimates[: len(PRIMARY)], "primary")
    stats.holm(estimates[len(PRIMARY) :], "secondary")
    for name, key in SOURCE.items():
        if name not in PRIMARY + SECONDARY:
            add(name, column(key), column("target_pct"))
        add(name + "_vs_gain", column(key), column("translation_gain"))
    for name in (
        *FEATURE_PAIRS,
        "drop_central",
        "drop_posterior",
        "threshold_gain",
        "rbf_threshold_gain",
        "gap_reduction",
        "coral_increment_32",
        "translation_32_vs_16",
        "coral_32_vs_16",
        "error_pp",
        "abs_error_pp",
    ):
        if name not in PRIMARY + SECONDARY:
            add(name, column(name))
    return estimates


def groups(tables):
    """Absolute performance and class imbalance, by model and evaluation suffix."""
    for kind, keys in [
        ("alignment", ("model", "method", "budget", "first_trial")),
        ("ablations", ("representation", "method", "first_trial")),
    ]:
        groups = defaultdict(list)
        for r in tables[kind]:
            groups[tuple(r[k] for k in keys)].append(r)
        for key, rows in groups.items():
            out = dict(
                table=kind,
                **dict(zip(keys, key, strict=True)),
                n=len(rows),
                one_class=sum(r["classes"] == 1 for r in rows),
            )
            for field in ("bacc", "auc", "gap", "right", "left"):
                out[field] = np.mean([r[field] for r in rows])
            yield out
