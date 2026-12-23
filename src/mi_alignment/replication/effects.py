"""Paired effects on the BACC percentage scale. A participant contributes once."""

from collections import defaultdict

import numpy as np
from scipy.stats import rankdata

from .. import replay_stats as stats

SEED = 714350
MARKERS = ("agreement", "beta", "mu")


def by(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return dict(sorted(groups.items()))


def mean(rows, field):
    return float(np.mean([r[field] for r in rows]))


def paired(rows, fields):
    """Match complete visits first, then average per person, including partial follow-up."""
    for site, people in by(rows, "dataset").items():
        for pid, visits in by(people, "participant").items():
            complete = [v for v in visits if all(v.get(k) is not None for k in fields)]
            if complete:
                yield dict(
                    dataset=site,
                    participant=pid,
                    visits=len(complete),
                    **{k: mean(complete, k) for k in fields},
                )


def _rho(x, y):
    if np.ptp(x) and np.ptp(y):
        return np.corrcoef(rankdata(x), rankdata(y))[0, 1]


def _sign_flips(v):
    """Reuse the same participant signs for all methods. Include ties in both tails."""
    n = len(v)
    exact = 2**n <= stats.PERMUTATIONS
    size = 2**n if exact else stats.PERMUTATIONS
    rng = np.random.default_rng(SEED + 1)
    count = np.zeros(v.shape[1], int)
    for start in range(0, size, 1024):
        end = min(start + 1024, size)
        if exact:
            bits = np.arange(start, end)[:, None] >> np.arange(n) & 1
        else:
            bits = rng.integers(2, size=(end - start, n))
        count += (abs((2 * bits - 1) @ v) >= abs(v.sum(0)) - 1e-10).sum(0)
    return (count + int(not exact)) / (size + int(not exact)), size


def rank(rows, methods, block, reference="centred"):
    """Keep the cohort sizes and paired predictions fixed in each bootstrap."""
    if not rows:
        return []
    ids = [(r["dataset"], r["participant"]) for r in rows]
    if len(set(ids)) != len(rows):
        raise ValueError("Average repeated visits before ranking")
    scores = np.array([[r[k] for k in methods] for r in rows], float)
    if not np.isfinite(scores).all():
        raise ValueError("Use the same complete participants for every strategy")
    base = methods.index(reference)
    delta = scores - scores[:, [base]]
    delta[abs(delta) < 1e-10] = 0
    p, draw_count = _sign_flips(delta)
    sites = np.array([s for s, _ in ids])
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(sites == s) for s in sorted(set(sites))]
    draws = sum(
        rng.multinomial(len(i), np.full(len(i), 1 / len(i)), stats.BOOTSTRAPS) @ delta[i]
        for i in groups
    ) / len(rows)
    # Equal ranks receive the same best attainable position.
    positions = rankdata(-draws, axis=1, method="min")
    order = rankdata(-delta.mean(0), method="min")
    results = []
    for j, k in enumerate(methods):
        v = delta[:, j]
        site_means = [v[i].mean() for i in groups]
        lo, hi = np.percentile(draws[:, j], [2.5, 97.5])
        rlo, rhi = np.percentile(positions[:, j], [2.5, 97.5], method="nearest")
        record = {
            "block": block,
            "dataset": sites[0] if len(groups) == 1 else "Combined",
            "rank": int(order[j]),
            "method": k,
            "reference": reference,
            "n": len(v),
            "visits": sum(r["visits"] for r in rows),
            "bacc": scores[:, j].mean(),
            "gain_pp": v.mean(),
            "lo": lo,
            "hi": hi,
            "median_pp": np.median(v),
            "dz": v.mean() / v.std(ddof=1) if len(v) > 1 and v.std() > 1e-10 else None,
            "rank_low": int(rlo),
            "rank_high": int(rhi),
            "equal_site_pp": np.mean(site_means),
            "positive_sites": sum(a > 1e-10 for a in site_means),
            "sites": len(groups),
            "positive": int((v > 0).sum()),
            "ties": int((v == 0).sum()),
        }
        for cut in (2, 5, 10):
            record[f"gain_ge_{cut}"] = int((v >= cut - 1e-10).sum())
            record[f"loss_ge_{cut}"] = int((v <= -cut + 1e-10).sum())
        if len(groups) == 1:
            for marker in MARKERS:
                x = [row[marker] for row in rows]
                record[marker + "_rho"] = _rho(x, scores[:, j])
                record[marker + "_gain_rho"] = _rho(x, v)
        if k != reference:
            record.update(p=p[j], seed=SEED + 1, permutations=draw_count)
        results.append(record)
    stats.holm(
        [r for r in results if r["method"] != reference], block + " / " + results[0]["dataset"]
    )
    return sorted(results, key=lambda r: r["rank"])


def associations(rows, endpoints, family):
    """Two-sided participant rank tests. Every endpoint has a named Holm family."""
    tests = []
    for site, group in by(rows, "dataset").items():
        for x, y in endpoints:
            r = stats.estimate(
                f"{x} vs {y}",
                [g.get(x) for g in group],
                "rho",
                y=[g.get(y) for g in group],
                seed=SEED + 500 + len(tests),
            )
            tests.append(dict(dataset=site, marker=x, outcome=y, **r))
    stats.holm(tests, family)
    for r in tests:
        if r["estimate"] is not None:
            r["abs_rho"] = abs(r["estimate"])
    return sorted(tests, key=lambda r: -r.get("abs_rho", -1))


def compare(tables, rows, methods, block):
    if not rows:
        return
    tables.setdefault("Participants", []).extend(dict(block=block, **r) for r in rows)
    sites = by(rows, "dataset")
    if len(sites) > 1:
        tables.setdefault("Rankings", []).extend(rank(rows, methods, block))
    for group in sites.values():
        tables.setdefault("By cohort", []).extend(rank(group, methods, block))


def contrasts(tables, rows, labels, name, unit="pp"):
    """Test named differences directly. No inference from differences in rank."""
    groups = by(rows, "dataset")
    if len(groups) > 1:
        groups["Combined"] = rows
    for site, people in groups.items():
        tests = []
        for label in labels:
            v = np.array([p[label] for p in people])
            r = stats.estimate(label, v, unit, seed=SEED + 800 + len(tests))
            tests.append(dict(dataset=site, block=name, **r))
        tables.setdefault("Contrasts", []).extend(stats.holm(tests, name + " / " + site))
