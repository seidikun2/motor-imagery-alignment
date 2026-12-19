"""Fixed development splits and participant-level paired inference."""

from collections import defaultdict

import numpy as np

from .data import SEED, Unavailable
from .model import calibrate, contrast, coordinates, counts, decoder, evaluate, features

DIMS = ("full", "4", "8", "16")
BUDGETS = (8, 16, 32)
METHODS = ("identity", "translation", "rotation", "target_lr")
SUFFIXES = ("own", "common32")
PRIMARY = "rotation_minus_translation"


def describe(y, key):
    left, right = counts(y)
    return {
        key + "_left": left,
        key + "_right": right,
        key + "_switches": int(np.count_nonzero(np.diff(y))),
        key + "_single_block_per_class": bool(
            left and right and np.count_nonzero(np.diff(y)) == 1
        ),
    }


def split(y, power, budget, suffix):
    start = budget if suffix == "own" else 32
    test = y[start:]
    info = dict(
        test_start=start, **describe(y[:budget], "prefix"), **describe(test, "test")
    )
    if min(counts(test)):
        for name, values in power.items():
            value = contrast(values[start:], test)
            if np.isfinite(value):
                info[name] = value
    return info


def participant(person, load, *, prepared_hz=None):
    base = {"participant": f"P{person:03}"}
    source_error = ""
    representations = {}
    try:
        x, labels, names = load(person, 1)
        base.update(describe(labels, "source"))
        cov, _ = features(x, names, prepared_hz=prepared_hz)
        transform, z, pca, rank, pr = coordinates(cov)
        base.update(rank=rank, participation_ratio=pr, full_dim=z.shape[1])
        for k in DIMS:
            if k != "full" and int(k) > rank:
                continue
            width = z.shape[1] if k == "full" else int(k)
            a = z if k == "full" else pca.transform(z)[:, :width]
            retained = (
                1.0 if k == "full" else pca.explained_variance_ratio_[:width].sum()
            )
            representations[k] = a, decoder(a, labels), retained
    except Unavailable as exc:
        source_error = "source_" + str(exc)

    for day in (2, 3, 4):
        meta = dict(base, session=day)
        error = source_error
        if not error:
            try:
                x, y, target_names = load(person, day)
                meta.update(describe(y, "target"))
                if names != target_names:
                    raise Unavailable("channel_mismatch")
                c, power = features(x, names, prepared_hz=prepared_hz)
                target = transform(c)
                projected = pca.transform(target)
                splits = {
                    (b, s): split(y, power, b, s) for b in BUDGETS for s in SUFFIXES
                }
            except Unavailable as exc:
                error = str(exc)
        for k in DIMS:
            problem = error or ("rank_below_k" if k not in representations else "")
            if not problem:
                source, fixed, retained = representations[k]
                t = target if k == "full" else projected[:, : int(k)]
            for b in BUDGETS:
                for method in METHODS:
                    reason = problem
                    if not reason:
                        if len(y) < b:
                            reason = "short_prefix"
                        else:
                            try:
                                fit = calibrate(
                                    source, labels, t[:b], y[:b], method, fixed
                                )
                            except Unavailable as exc:
                                reason = str(exc)
                    for suffix in SUFFIXES:
                        row = dict(
                            meta,
                            k=k,
                            budget=b,
                            suffix=suffix,
                            method=method,
                            reason=reason,
                        )
                        if not error:
                            row.update(splits[b, suffix])
                        if not problem:
                            row["retained"] = retained
                        if not reason:
                            start = row["test_start"]
                            if start >= len(y):
                                row["reason"] = "empty_test"
                            else:
                                row.update(
                                    evaluate(fit, source, labels, t[start:], y[start:])
                                )
                        yield row


def paired(rows, k, b, suffix):
    """Keys are participant-day pairs. Subtract before averaging."""
    cells = defaultdict(dict)
    for r in rows:
        if (
            int(r["budget"]) == b
            and r["suffix"] == suffix
            and r.get("ba_pct", "") != ""
        ):
            cells[r["participant"], r["session"]][r["k"], r["method"]] = float(
                r["ba_pct"]
            )
    specs = {m: [(1, k, m)] for m in METHODS}
    specs[PRIMARY] = [(1, k, "rotation"), (-1, k, "translation")]
    specs["rotation_minus_identity"] = [(1, k, "rotation"), (-1, k, "identity")]
    if k != "full":
        specs["identity_minus_full"] = [(1, k, "identity"), (-1, "full", "identity")]
        specs["rotation_gain_minus_full_gain"] = specs[PRIMARY] + [
            (-1, "full", "rotation"),
            (1, "full", "translation"),
        ]
    specs["rotation_minus_target_lr"] = [(1, k, "rotation"), (-1, k, "target_lr")]
    return {
        name: {
            key: sum(w * cell[d, m] for w, d, m in terms)
            for key, cell in cells.items()
            if all((d, m) in cell for _, d, m in terms)
        }
        for name, terms in specs.items()
    }


def people(pairs):
    groups = defaultdict(list)
    for (p, _), v in pairs.items():
        groups[p].append(v)
    return {p: np.mean(v) for p, v in sorted(groups.items())}


def summarize(rows, n):
    for k in DIMS:
        for b in BUDGETS:
            for suffix in SUFFIXES:
                comparisons = paired(rows, k, b, suffix)
                if suffix == "common32" and b != 16:
                    reference = paired(rows, k, 16, suffix)
                    for metric in (*METHODS, PRIMARY):
                        current, other = comparisons[metric], reference[metric]
                        comparisons[metric + "_minus_budget16"] = {
                            key: current[key] - other[key]
                            for key in current
                            if key in other
                        }
                for name, pairs in comparisons.items():
                    values = np.array(list(people(pairs).values()))
                    result = {
                        "k": k,
                        "budget": b,
                        "suffix": suffix,
                        "contrast": name,
                        "unit": "percent" if name in METHODS else "pp",
                        "participants": len(values),
                        "days": len(pairs),
                        "possible_participants": n,
                        "possible_days": n * 3,
                    }
                    if len(values):
                        draws = (
                            np.random.default_rng(SEED)
                            .choice(values, (2000, len(values)))
                            .mean(1)
                        )
                        lo, hi = np.percentile(draws, [2.5, 97.5])
                        result.update(estimate=values.mean(), ci_low=lo, ci_high=hi)
                        if name not in METHODS:
                            result.update(
                                worse_people=int(sum(values < 0)),
                                worse_days=sum(v < 0 for v in pairs.values()),
                            )
                    yield result
