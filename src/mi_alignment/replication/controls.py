"""Late-window controls for feature content, pooling and donor selection."""

from collections import defaultdict

import numpy as np
from pyriemann.utils.tangentspace import untangent_space

from .. import replay
from .. import replay_stats as stats
from ..data import Unavailable
from . import forecast, practice
from .readers import COMMON, VALIDATION

DRAWS = 10_000
SEED = 832700
COLUMNS = ("covariance_gain_pp", "pooling_gain_pp", "selection_gain_pp")


def log_variances(x):
    """Recover log(diag(C)), which is generally different from diag(log(C))."""
    cov = untangent_space(np.asarray(x), np.eye(len(COMMON)), metric="riemann")
    return np.log(np.diagonal(cov, axis1=1, axis2=2))


def random_references(pool, seed, draws):
    """One uniformly sampled pool per draw, shared by every recipient and visit."""
    k = sum(v.row["selected_donor"] for v in pool)
    if k < 3 or k == len(pool):
        return None
    rng = np.random.default_rng(seed)
    ids = rng.permuted(
        np.broadcast_to(np.arange(len(pool)), (draws, len(pool))), axis=1
    )
    weights = np.array([v.weight for v in pool])
    means = weights[ids[:, :k]].mean(axis=1)
    norms = np.linalg.norm(means, axis=1)
    if np.any(norms < 1e-12):
        raise ValueError("Degenerate random donor direction")
    return means / norms[:, None]


def random_scores(visit, personal, test, directions):
    """BACC for each matched mixture. Distractor labels never enter hand recalls."""
    x = visit.prefix_centered[test]
    y = visit.y[test]
    w = practice.WEIGHT
    scores = x @ ((1 - w) * personal[:, None] + w * directions.T)
    return 50 * ((scores[y == 1] > 0).mean(0) + (scores[y == 2] <= 0).mean(0))


def variance_score(x, visit, test, source):
    """Fit the same personal classifier with only seven log variances."""
    if source is None:
        weight = practice.fit(x[visit.first], visit.y[visit.first])
    else:
        weight = source
    centered = x[test] - x[: replay.K].mean(axis=0)
    return practice.bacc(centered @ weight, visit.y[test])


def cohort(records, data, site, follow, seed, draws):
    donor = practice.DONORS[site]
    pool = [
        v
        for (s, _, d, k), v in sorted(records.items())
        if (s, d, k) == (donor, 1, "late")
    ]
    directions = random_references(pool, seed, draws)
    days = VALIDATION if follow else (1,)
    period = "S5–follow-up" if follow else "S1"
    print(f"Controls · {site} · {period}", flush=True)
    by_person = defaultdict(list)
    for (s, p, d, k), v in sorted(records.items()):
        if (
            s == site
            and k == "late"
            and d in days
            and v.row.get("personal_matched_bacc") is not None
        ):
            by_person[p].append((d, v))

    def features(p, d):
        return log_variances(data[site, p, d]["late"]["x"])

    people, distribution = [], []
    for p, visits in by_person.items():
        variance, random = [], []
        source = records[site, p, 5, "late"] if follow else None
        try:
            weight = practice.fit(features(p, 5), source.y) if follow else None
            for day, v in visits:
                test = slice(replay.K, None) if follow else ~v.first
                variance.append(variance_score(features(p, day), v, test, weight))
        except Unavailable:
            # Never average the feature comparison over a different set of visits.
            variance = []
        if directions is not None:
            for _, v in visits:
                test = slice(replay.K, None) if follow else ~v.first
                personal = source.weight if follow else v.early_weight
                random.append(random_scores(v, personal, test, directions))
            distribution.append(np.mean(random, axis=0))
        rows = [v.row for _, v in visits]
        full = practice.average(rows, "personal_matched_bacc")
        diag = float(np.mean(variance)) if variance else None
        all_pool = practice.average(rows, "neutral_mix_bacc")
        selected = practice.average(rows, "candidate_mix_bacc")
        matched = float(distribution[-1].mean()) if random else None
        people.append(
            {
                "dataset": site,
                "period": period,
                "participant": p,
                "visits": len(visits),
                "variance_bacc": diag,
                "full_bacc": full,
                "all_bacc": all_pool,
                "selected_bacc": selected,
                "random_bacc": matched,
                "covariance_gain_pp": practice.difference(full, diag),
                "pooling_gain_pp": practice.difference(all_pool, full),
                "selection_gain_pp": practice.difference(selected, matched),
            }
        )
    ref = {
        "dataset": site,
        "period": period,
        "n": len(people),
        "donor": donor,
        "pool": len(pool),
        "selected": sum(v.row["selected_donor"] for v in pool),
        "seed": seed,
        "draws": 0,
    }
    if distribution:
        values = np.mean(distribution, axis=0)
        ref.update(
            draws=draws,
            random_bacc=values.mean(),
            selected_bacc=practice.average(people, "selected_bacc"),
            random_p025=np.percentile(values, 2.5),
            random_p975=np.percentile(values, 97.5),
        )
    return people, ref


def run(records, data, tables, *, draws=DRAWS):
    """Retain original tests and keep all post hoc analyses in separate sheets."""
    people = forecast.trajectories(tables["Visits"], tables["Coverage"])
    tables["Context"] = forecast.context(tables["Changes"])
    tables["Sensitivity"] = forecast.sensitivity(people)
    tables["Prediction"], tables["Forecasts"] = forecast.predict(people)
    individuals, refs, effects = [], [], []
    groups = [(s, False) for s in practice.SITES] + [("stieger", True)]
    for i, (site, follow) in enumerate(groups):
        rows, ref = cohort(records, data, site, follow, SEED + i, draws)
        individuals.extend(rows)
        refs.append(ref)
        for j, key in enumerate(COLUMNS):
            test = stats.estimate(
                key, [r[key] for r in rows], "pp", seed=SEED + 10 * j + 100 + i
            )
            effects.append(dict(dataset=site, period=ref["period"], **test))
    for k in COLUMNS:
        stats.holm([r for r in effects if r["contrast"] == k], k)
    tables.update(Controls=effects, Scores=individuals, Pools=refs)
