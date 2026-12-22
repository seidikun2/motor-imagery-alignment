"""Frozen cross-session decoding and physiology from disjoint blocks."""

from collections import defaultdict

import numpy as np
from pyriemann.utils.tangentspace import untangent_space
from sklearn.svm import SVC

from .. import replay, transfer
from .. import replay_stats as stats
from . import practice, readers

# Source, test visits, and complete matched visits for physiological slopes.
DESIGNS = {
    "stieger": (5, readers.VALIDATION, (3, 5, 7, 9, 11)),
    "openbmi": (1, (2,), (1, 2)),
    "bnci2a": (1, (2,), (1, 2)),
    "zhou": (1, tuple(range(2, 8)), tuple(range(1, 8))),
}
PRIMARY = ("full_minus_variance_pp", "beta_vs_separation", "pooled_minus_full_pp")
SECONDARY = ("augmented_minus_variance_pp", "rbf_minus_full_pp")


def features(x):
    """The augmented representation keeps every variance feature unchanged."""
    cov = untangent_space(x, np.eye(len(readers.COMMON)), metric="riemann")
    diag = np.diagonal(cov, axis1=1, axis2=2)
    i, j = np.triu_indices(len(readers.COMMON), k=1)
    correlations = cov[:, i, j] / np.sqrt(diag[:, i] * diag[:, j])
    return {
        "full": x,
        "variance": np.log(diag),
        "augmented": np.column_stack((np.log(diag), correlations)),
    }


def train(record):
    y = np.asarray(record["y"])
    X = features(np.asarray(record["late"]["x"]))
    weights = {k: practice.fit(v, y) for k, v in X.items()}
    hands = np.isin(y, (1, 2))
    x = X["full"][hands]
    svm = SVC(C=1, gamma="scale", kernel="rbf", class_weight="balanced")
    svm.fit(x - x.mean(0), y[hands] == 1)
    return weights, svm


def score(record, model, donor):
    """Only the first 16 unlabelled target trials enter calibration."""
    weights, svm = model
    y = np.asarray(record["y"])[replay.K :]
    X = features(np.asarray(record["late"]["x"]))
    X = {k: a[replay.K :] - a[: replay.K].mean(0) for k, a in X.items()}
    margins = {k: X[k] @ w for k, w in weights.items()}
    margins["rbf"] = svm.decision_function(X["full"])
    margins["external"] = X["full"] @ donor
    w = practice.WEIGHT
    margins["pooled"] = (1 - w) * margins["full"] + w * margins["external"]
    return {f"{k}_bacc": practice.bacc(v, y) for k, v in margins.items()}


def split(record):
    """Measure ERD/ERS on the first half and geometry only on the second."""
    y = np.asarray(record["y"])
    test = ~np.asarray(record["train"], bool)
    x = np.asarray(record["late"]["x"])
    right, left = [x[test & (y == h)] for h in (1, 2)]
    diff = right.mean(0) - left.mean(0)
    scatter = np.mean([a.var(0, ddof=1).sum() for a in (right, left)])
    markers = record["late"]["markers"]
    return {
        "beta_db": markers["early_runs_central_beta_db"],
        "mu_db": markers["early_runs_central_mu_db"],
        "separation": np.linalg.norm(diff) / np.sqrt(scatter) if scatter > 0 else None,
        "right_n": len(right),
        "left_n": len(left),
        "late_hits_pct": record["coverage"].get("late_cursor_pct"),
    }


def donors(data):
    groups = defaultdict(list)
    for (site, _, day), record in sorted(data.items()):
        if site in ("openbmi", "stieger") and day == 1:
            groups[site].append(
                practice.fit(np.asarray(record["late"]["x"]), np.asarray(record["y"]))
            )
    return {s: transfer._unit(np.mean(group, axis=0)) for s, group in groups.items()}


def summarize(site, data, reference):
    source, targets, common = DESIGNS[site]
    individuals, visits = [], []
    for pid in sorted({p for s, p, _ in data if s == site}):
        days = {d: r for (s, p, d), r in data.items() if s == site and p == pid}
        model = train(days[source]) if source in days else None
        rows = {}
        for d, record in sorted(days.items()):
            row = dict(dataset=site, participant=pid, session=d, **split(record))
            if d in targets and model is not None:
                row.update(score(record, model, reference))
                row["source"] = source
            visits.append(row)
            rows[d] = row
        scored = [r for r in rows.values() if r.get("full_bacc") is not None]
        person = {"dataset": site, "participant": pid, "n_test_visits": len(scored)}
        if scored:
            for k in ("variance", "full", "augmented", "rbf", "pooled", "external"):
                key = k + "_bacc"
                person[key] = np.mean([r[key] for r in scored])
            for k in (*PRIMARY, *SECONDARY):
                if k.endswith("_pp"):
                    a, b = k[:-3].split("_minus_")
                    person[k] = practice.difference(
                        person[a + "_bacc"], person[b + "_bacc"]
                    )
        if all(d in rows and rows[d]["separation"] is not None for d in common):
            time = np.asarray(common) - np.mean(common)
            for k in ("beta_db", "mu_db", "separation"):
                values = np.asarray([rows[d][k] for d in common])
                person[k + "_slope"] = (values @ time) / (time @ time)
        individuals.append(person)
    tests = []
    seed = 937100 + 10 * list(DESIGNS).index(site)
    for j, k in enumerate((*PRIMARY, *SECONDARY)):
        if k == "beta_vs_separation":
            x = [r.get("beta_db_slope") for r in individuals]
            y = [r.get("separation_slope") for r in individuals]
            result = stats.estimate(k, x, "rho", y=y, seed=seed + j)
        else:
            result = stats.estimate(
                k, [r.get(k) for r in individuals], "pp", seed=seed + j
            )
        tests.append(dict(dataset=site, **result))
    stats.holm(tests[:3], site + "_primary")
    stats.holm(tests[3:], site + "_secondary")
    return tests, individuals, visits
