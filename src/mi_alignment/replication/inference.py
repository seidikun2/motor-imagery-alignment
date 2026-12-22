"""One vote per participant and condition. No pooling different recording sites."""

from collections import defaultdict

import numpy as np
from scipy.optimize import minimize_scalar

from .. import replay_stats as stats
from .catalog import PRIMARY

SEED = 910112
EFFECTS = ("beta_removed", "beta_performance", "translation_gain")
TEMPORAL = "stieger_validation"
ORDER = ("stieger", TEMPORAL, *PRIMARY, "bnci2b", "bnci2b_feedback", "ma2022")


def _aggregate(rows, fields):
    people = defaultdict(list)
    for r in rows:
        people[r["participant"]].append(r)
    result = []
    for person, group in sorted(people.items()):
        row = {"participant": person, "n_pairs": len(group)}
        for key in fields:
            v = [float(r[key]) for r in group if r.get(key) not in (None, "")]
            row[key] = np.mean(v) if v else None
        result.append(row)
    return result


def participants(pairs):
    groups = defaultdict(list)
    for r in pairs:
        k = r["dataset"] + ("_feedback" if r["condition"] == "feedback" else "")
        groups[k].append(r)
    out = []
    for site in ORDER:
        if not groups[site]:
            continue
        rows = _aggregate(
            groups[site],
            [
                "beta_removed",
                "translation_gain",
                "raw_pct",
                "target_pct",
                "threshold_pct",
                "bank",
                "bank_no_beta",
                "beta",
                "mu",
                "central_beta_db",
                "central_mu_db",
                "posterior_beta_db",
                "posterior_mu_db",
                "cosine",
                "delta_late_cursor_pct",
                "delta_early_central_mu_db",
                "delta_early_central_beta_db",
            ],
        )
        out.extend(dict(dataset=site, **r) for r in rows)
    return out


def performance(scores):
    """Report unweighted participant means, with separate feedback conditions."""
    groups = defaultdict(list)
    for r in scores:
        site = r["dataset"]
        if site == "bnci2b" and int(r["source"]) == 3:
            site += "_feedback"
        groups[(site, r["model"], r["method"])].append(r)
    rows = []
    fields = ("bacc", "auc", "right", "left")
    for (site, model, method), group in sorted(groups.items()):
        people = _aggregate(group, fields)
        row = {"dataset": site, "model": model, "method": method, "n": len(people)}
        for key in fields:
            row[key] = np.mean([p[key] for p in people])
        rows.append(row)
    return rows


def _describe(key, x, unit, seed, y=None):
    return {
        "contrast": key,
        "unit": unit,
        "family": "descriptive",
        "p": None,
        "p_holm": None,
        "seed": seed,
        **stats.descriptive(x, seed=seed, y=y),
    }


def estimates(people):
    results = []
    for offset, site in enumerate(ORDER):
        group = [r for r in people if r["dataset"] == site]

        def col(key, group=group):
            return np.asarray([r[key] for r in group], float)

        for i, k in enumerate(
            (*EFFECTS, "mu_performance", "posterior_beta_performance", "cosine")
        ):
            seed = SEED + offset * 10 + i
            assoc = k.endswith("_performance")
            key = {
                "beta_performance": "central_beta_db",
                "mu_performance": "central_mu_db",
                "posterior_beta_performance": "posterior_beta_db",
            }.get(k, k)
            x = col(key)
            y = np.round(col("target_pct"), 10) if assoc else None
            unit = "rho" if assoc else ("cos" if k == "cosine" else "pp")
            if k in EFFECTS and (site in PRIMARY or site == TEMPORAL):
                rec = stats.estimate(k, x, unit, seed=seed, y=y)
            elif group:
                rec = _describe(k, x, unit, seed, y)
            else:
                continue
            results.append(dict(dataset=site, **rec))
        if site == TEMPORAL and group:
            for j, band in enumerate(("mu", "beta")):
                rec = _describe(
                    f"delta_{band}_cursor",
                    col(f"delta_early_central_{band}_db"),
                    "rho",
                    SEED + 90 + j,
                    y=col("delta_late_cursor_pct"),
                )
                results.append(dict(dataset=site, **rec))
    # Keep a family of six even with an unavailable external endpoint.
    for family, sites in (("external", PRIMARY), ("temporal", (TEMPORAL,))):
        stats.holm(
            [r for r in results if r["dataset"] in sites and r["contrast"] in EFFECTS],
            family,
        )
    return [r for r in results if r["n"]]


def transfer_estimates(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["trained_on"], r["dataset"])].append(r)
    out = []
    for src, dst in sorted(groups):
        subjects = groups[src, dst]
        for key in ("external_bacc", "gain"):
            x = [r[key] - (50 if key == "external_bacc" else 0) for r in subjects]
            seed = SEED + 100 + len(out)
            if (
                src in PRIMARY
                and dst in PRIMARY
                and src != dst
                and key == "external_bacc"
            ):
                rec = stats.estimate("external_minus_chance", x, "pp", seed=seed)
            else:
                rec = _describe(
                    "external_minus_chance"
                    if key == "external_bacc"
                    else "hybrid_minus_personal",
                    x,
                    "pp",
                    seed,
                )
            out.append(dict(trained_on=src, dataset=dst, **rec))
    stats.holm([r for r in out if r.get("family") != "descriptive"], "cross_dataset")
    return out


def random_intercept(x, y, ids):
    """Gaussian REML with a common slope and independent random intercepts.

    Profile out the residual variance. Each covariance block is proportional
    to I + lambda 11'. Its inverse and determinant are available analytically.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    group, ix = np.unique(ids, return_inverse=True)
    n, p = x.shape
    if len(group) < 3 or n <= p or np.linalg.matrix_rank(x) < p:
        return None
    sizes = np.bincount(ix)
    z = np.column_stack((x, y))
    sums = np.zeros((len(group), p + 1))
    np.add.at(sums, ix, z)
    cross = z.T @ z

    def fit(ratio):
        factor = ratio / (1 + sizes * ratio)
        q = cross - sums.T @ (sums * factor[:, None])
        info = q[:p, :p]
        beta = np.linalg.solve(info, q[:p, p])
        residual = (q[p, p] - q[p, :p] @ beta) / (n - p)
        if residual <= 1e-12:
            return np.inf, None
        obj = (
            np.log1p(sizes * ratio).sum()
            + np.linalg.slogdet(info)[1]
            + (n - p) * np.log(residual)
        )
        return obj, (beta, np.sqrt(residual * np.diag(np.linalg.inv(info))), ratio)

    result = minimize_scalar(
        lambda t: fit(np.expm1(t))[0], method="bounded", bounds=(0, 16)
    )
    return min((fit(0), fit(np.expm1(result.x))), key=lambda v: v[0])[1]


def longitudinal(rows):
    """Use every available development visit, keeping actual session numbers."""
    results = []
    if not rows:
        return results
    plans = [
        (k, None)
        for k in (
            "cursor_pct",
            "bacc_pca16_pct",
            "separation",
            "block_cosine",
            "early_mu_lateral",
            "early_beta_lateral",
        )
    ]
    plans += [
        ("late_cursor_pct", k) for k in ("early_mu_lateral", "early_beta_lateral")
    ]
    for outcome, marker in plans:
        groups = defaultdict(list)
        for r in rows:
            if r.get(outcome) not in (None, "") and (
                not marker or r.get(marker) not in (None, "")
            ):
                groups[r["participant"]].append(r)
        x, y, ids = [], [], []
        for person, visits in groups.items():
            if len(visits) < 2:
                continue
            mean = np.mean([float(r[marker]) for r in visits]) if marker else None
            for r in visits:
                design = [1, int(r["session"]) - 1]
                if marker:
                    design.extend([mean, float(r[marker]) - mean])
                x.append(design)
                y.append(float(r[outcome]))
                ids.append(person)
        if len(set(ids)) < 3:
            continue
        fit = random_intercept(x, y, ids)
        if fit is None:
            continue
        beta, se, ratio = fit
        j = -1
        results.append(
            {
                "outcome": outcome,
                "predictor": marker or "session",
                "n": len(set(ids)),
                "visits": len(y),
                "estimate": beta[j],
                "se": se[j],
                "lo": beta[j] - 1.96 * se[j],
                "hi": beta[j] + 1.96 * se[j],
                "intercept_variance_ratio": ratio,
            }
        )
    return results
