"""Exploratory checks of the Stieger beta association and incremental prediction."""

from collections import defaultdict

import numpy as np

from .. import replay_stats as stats
from .readers import VALIDATION

BETA = "early_runs_central_beta_db"
EARLY = "early_cursor_pct"
LATE = "late_cursor_pct"
SEED = 832600


def trajectories(rows, coverage):
    """Match the early behavioral summary from all attempts, before EEG selection."""
    lookup = {
        (r["participant"], r["session"]): r.get(EARLY)
        for r in coverage
        if r["dataset"] == "stieger"
    }
    people = defaultdict(dict)
    for r in rows:
        if r["dataset"] == "stieger" and r["phase"] == "late":
            p, day = r["participant"], r["session"]
            if day in people[p]:
                raise ValueError("Duplicate Stieger visit")
            people[p][day] = dict(r, early_cursor_pct=lookup.get((p, day)))
    return people


def sensitivity(people):
    """Rerank paired changes. Require every specified visit for fixed contrasts."""
    checks = []
    for start, label, days in [
        (5, "available", VALIDATION),
        (5, "common", [7, 9, 11]),
        (5, "S7", [7]),
        (5, "S9", [9]),
        (5, "S11", [11]),
        (7, "S9", [9]),
        (7, "S11", [11]),
        (9, "S11", [11]),
    ]:
        x, y = [], []
        for group in people.values():
            targets = [group[d] for d in days if d in group]
            if start not in group or not targets:
                continue
            if label != "available" and len(targets) != len(days):
                continue
            pair = [group[start], *targets]
            values = np.asarray([[r.get(BETA), r.get(LATE)] for r in pair], float)
            if np.isfinite(values).all():
                a, b = (values[1:].mean(0) - values[0]).round(10)
                x.append(a)
                y.append(b)
        seed = 921151 if label == "available" else SEED + len(checks)
        checks.append(
            dict(
                period=f"S{start} to {label}",
                seed=seed,
                **stats.descriptive(x, seed=seed, y=y),
            )
        )
    return checks


def _fit(train, counts, query):
    """Weighted least squares in each resample, excluding all copies of the recipient."""
    x, y = train[:, :-1], train[:, -1]
    normal = np.einsum("bn,ni,nj->bij", counts, x, x)
    rhs = counts @ (x * y[:, None])
    slopes = np.linalg.pinv(normal, hermitian=True) @ rhs[..., None]
    return np.clip(query[:, : x.shape[1]] @ slopes[..., 0].T + query[:, -1:], 0, 100)


def predict(people):
    """Use S3 to S5 changes from other people to forecast the last three runs."""

    def complete(r):
        return np.isfinite(
            np.array([r.get(k) for k in (EARLY, BETA, LATE)], float)
        ).all()

    train, cases = {}, {}
    for p, visits in sorted(people.items()):
        if any(day not in visits or not complete(visits[day]) for day in (3, 5)):
            continue

        def delta(day, base, visits=visits):
            return [visits[day][k] - visits[base][k] for k in (EARLY, BETA)]

        train[p] = [1, *delta(5, 3), visits[5][LATE] - visits[3][LATE]]
        cases[p] = [
            (d, [1, *delta(d, 5), visits[5][LATE]], visits[d][EARLY], visits[d][LATE])
            for d in VALIDATION
            if d in visits and complete(visits[d])
        ]
    n = len(train)
    if n < 5 or sum(bool(v) for v in cases.values()) < 3:
        return [], []
    # Row zero gives the original sample. All other rows refit on bootstrap draws.
    rng = np.random.default_rng(SEED)
    counts = np.vstack(
        [np.ones(n), rng.multinomial(n, np.full(n, 1 / n), stats.BOOTSTRAPS)]
    )
    data = np.asarray(list(train.values()))
    scores = np.zeros((len(counts), 4))
    weight = np.zeros(len(counts))
    forecasts = []
    for i, (p, items) in enumerate(cases.items()):
        if not items:
            continue
        days, q, early, actual = map(np.asarray, zip(*items, strict=True))
        others = counts.copy()
        others[:, i] = 0
        cursor = _fit(data[:, [0, 1, 3]], others, q)
        beta = _fit(data, others, q)
        for j, d in enumerate(days):
            forecasts.append(
                {
                    "participant": p,
                    "session": int(d),
                    "n_train": n - 1,
                    "observed_pct": actual[j],
                    "s5_pct": q[j, -1],
                    "current_pct": early[j],
                    "cursor_pct": cursor[j, 0],
                    "cursor_beta_pct": beta[j, 0],
                }
            )
        w = counts[:, i]
        for j, prediction in enumerate((q[:, -1:], early[:, None], cursor, beta)):
            scores[:, j] += w * np.abs(prediction - actual[:, None]).mean(0)
        weight += w
    keep = (weight > 0) & (counts.max(axis=1) < n)
    mae = scores[keep] / weight[keep, None]
    result = []
    for key, values in zip(
        (
            "S5",
            "Current early",
            "Cursor change",
            "Cursor + beta",
            "Gain vs. current early",
            "Gain from beta",
        ),
        (*mae.T, mae[:, 1] - mae[:, 3], mae[:, 2] - mae[:, 3]),
        strict=True,
    ):
        lo, hi = np.percentile(values[1:], [2.5, 97.5])
        result.append(
            {
                "model": key,
                "n": int(weight[0]),
                "visits": len(forecasts),
                "estimate": values[0],
                "lo": lo,
                "hi": hi,
                "unit": "pp",
                "seed": SEED,
                "boot_valid": len(values) - 1,
            }
        )
    return result, forecasts


def context(changes):
    """Describe potential spatial, timing and representational alternatives."""
    group = {
        (r["participant"], r["phase"]): r
        for r in changes
        if r["period"] == "S5–follow-up"
    }
    ids = sorted(p for p, k in group if k == "late")

    def values(field, phase="late"):
        return [group.get((p, phase), {}).get(field) for p in ids]

    x, y = values(BETA), values(LATE)
    checks = [
        ("Change in early-run central beta", x, None, "dB"),
        ("Change in late-run cursor", y, None, "pp"),
        ("Posterior beta vs. cursor", values("early_runs_posterior_beta_db"), y, "rho"),
        ("Pre-control beta vs. cursor", values(BETA, "early"), y, "rho"),
        ("Central beta vs. all attempts", x, values("hits_all_pct"), "rho"),
        ("Central beta vs. hand distance", x, values("hand_distance"), "rho"),
        ("Central beta vs. block cosine", x, values("block_cosine"), "rho"),
        ("Hand distance vs. late cursor", values("hand_distance"), y, "rho"),
        (
            "Within-hand variance vs. late cursor",
            values("within_hand_variance"),
            y,
            "rho",
        ),
    ]
    return [
        dict(contrast=label, unit=unit, seed=i, **stats.descriptive(a, seed=i, y=b))
        for i, (label, a, b, unit) in enumerate(checks, 384787)
    ]
