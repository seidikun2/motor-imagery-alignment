"""Participant-level inference for the S3/S5 study. No trial-level p-values."""

from collections import defaultdict
from itertools import product
from math import factorial

import numpy as np
from scipy.stats import permutation_test, rankdata

from .replay import BANDS, K

SEED = 731125
BOOTSTRAPS = 10_000
PERMUTATIONS = 49_999
REGIONS = ("central", "posterior")


def _rank_unit(x):
    ranks = rankdata(x, axis=-1)
    ranks -= ranks.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(ranks, axis=-1, keepdims=True)
    return np.divide(ranks, norm, out=np.full_like(ranks, np.nan), where=norm > 0)


def _interval(values, *, seed=SEED, paired_y=None):
    """Resample subjects with replacement. Rerank after drawing paired indices."""
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(BOOTSTRAPS // 500):
        index = rng.integers(len(values), size=(500, len(values)))
        x = values[index]
        if paired_y is None:
            estimates.append(x.mean(axis=1))
        else:
            estimates.append(
                np.sum(_rank_unit(x) * _rank_unit(paired_y[index]), axis=1)
            )
    v = np.concatenate(estimates)
    valid = v[np.isfinite(v)]
    if paired_y is not None:
        valid = np.clip(valid, -1, 1)
    result = {"boot_valid": len(valid)}
    if len(valid):
        result["lo"], result["hi"] = np.percentile(valid, [2.5, 97.5])
    return result


def _finite_pairs(values, y):
    x = np.asarray(values, dtype=float)
    if y is None:
        return x[np.isfinite(x)], None
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    return x[ok], y[ok]


def estimate(name, values, unit, *, y=None, seed=SEED):
    """Mean of within-person differences or Spearman rho. Two-sided absolute null."""
    x, y = _finite_pairs(values, y)
    correlation = y is not None
    n = len(x)
    result = {
        "contrast": name,
        "n": n,
        "unit": unit,
        "seed": seed,
        "test": "spearman_permutation" if correlation else "paired_sign_flip",
        "estimate": None,
        "lo": None,
        "hi": None,
        "p": None,
        "p_holm": None,
    }
    if n < 3:
        return dict(result, reason="n_below_3")
    if correlation:
        if np.ptp(x) == 0 or np.ptp(y) == 0:
            return dict(result, reason="constant_ranks")
        u, v = _rank_unit(x), _rank_unit(y)
        result["estimate"] = np.clip(np.sum(u * v), -1, 1)

        # Permuting just one set of subject ranks enumerates n! assignments.
        def statistic(z, axis):
            return np.abs(np.sum(z * v, axis=axis))

        permutation_type = "pairings"
        total = factorial(n)
    else:
        u = x
        result["estimate"] = x.mean()

        def statistic(z, axis):
            return np.abs(np.mean(z, axis=axis))

        permutation_type = "samples"
        total = 2**n
    result.update(_interval(x, seed=seed, paired_y=y))
    # scipy enumerates small samples, otherwise includes the observed statistic
    # in the Monte Carlo p-value. Absolute statistic counts both tails once.
    test = permutation_test(
        (u,),
        statistic,
        permutation_type=permutation_type,
        n_resamples=PERMUTATIONS,
        batch=512,
        alternative="greater",
        random_state=np.random.default_rng(seed + 1000),
    )
    return dict(
        result,
        p=test.pvalue,
        exact=total <= PERMUTATIONS,
        permutations=len(test.null_distribution),
    )


def holm(rows, family):
    """Keep the original family size even if one of its tests is unavailable."""
    for r in rows:
        r.update(family=family, family_size=len(rows))
    running = 0.0
    valid = sorted((r for r in rows if r["p"] is not None), key=lambda r: r["p"])
    for i, r in enumerate(valid):
        running = max(running, (len(rows) - i) * r["p"])
        r["p_holm"] = min(1.0, running)
    return rows


def indicators(tables):
    """One row per participant. L is already balanced across both hands."""
    by_id = {}
    for r in tables["visits"]:
        person = r["participant"]
        person_row = by_id.setdefault(person, {"participant": person})
        person_row[f"cursor{r['session']}"] = r.get("late_cursor_pct")
    for r in tables["physiology"]:
        if (r["baseline"], r["block"], r["hand"]) == ("primary", "early", "right"):
            key = f"L_{r['roi']}_{r['band']}_{r['session']}"
            by_id[r["participant"]][key] = r["L_balanced_db"]
    for r in tables["geometry"]:
        by_id[r["participant"]]["cos_right_left"] = r["cos_right_left"]
    for r in tables["readout"]:
        if r["omit_four"]:
            v = r["fraction_reduced"]
            suffix = "_beta" if r["band"] == "beta" else ""
            by_id[r["participant"]][r["roi"] + suffix + "_reduction_pct"] = (
                None if v is None else 100 * v
            )
    for r in tables["replay"]:
        if (r["mode"], r["model"], r["first_trial"]) == ("causal", "logistic16", K + 1):
            by_id[r["participant"]].update(
                unchanged=r["unchanged"], shifted=r["shifted"], gain_pp=r["delta_pp"]
            )
    for r in by_id.values():
        r["delta_cursor_pp"] = (
            None
            if r["cursor5"] is None or r["cursor3"] is None
            else r["cursor5"] - r["cursor3"]
        )
        for region in REGIONS:
            for band in BANDS:
                key = f"L_{region}_{band}"
                r["delta_" + key] = r[key + "_5"] - r[key + "_3"]
    return list(by_id.values())


def tests(rows):
    def column(key):
        return [r.get(key) for r in rows]

    primary = [
        estimate(
            "mu_cursor",
            column("delta_L_central_mu"),
            "rho",
            y=column("delta_cursor_pp"),
        ),
        estimate(
            "mu_readout", column("central_reduction_pct"), "percent", seed=SEED + 1
        ),
        estimate("translation", column("gain_pp"), "pp", seed=SEED + 2),
    ]
    secondary = []
    for region in REGIONS:
        for band in BANDS:
            name = f"delta_L_{region}_{band}"
            secondary.append(
                estimate(name, column(name), "dB", seed=SEED + 3 + len(secondary))
            )
    return holm(primary, "primary") + holm(secondary, "lateralization")


def cosine_summary(values):
    """Descriptive median with a participant bootstrap. Zero is neither sign."""
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    result = {
        "n": len(x),
        "positive": int((x > 0).sum()),
        "negative": int((x < 0).sum()),
        "median": np.median(x) if len(x) else None,
        "lo": None,
        "hi": None,
    }
    if len(x) >= 3:
        samples = np.random.default_rng(SEED + 7).choice(x, (BOOTSTRAPS, len(x)))
        result["lo"], result["hi"] = np.percentile(
            np.median(samples, axis=1), [2.5, 97.5]
        )
    return result


def descriptive(values, *, seed, y=None):
    """Context rows for forest plots. No extra hypothesis tests."""
    x, y = _finite_pairs(values, y)
    result = {"n": len(x), "estimate": None, "lo": None, "hi": None}
    if len(x) < 3 or (y is not None and (np.ptp(x) == 0 or np.ptp(y) == 0)):
        return result
    result.update(_interval(x, seed=seed, paired_y=y))
    result["estimate"] = (
        np.mean(x) if y is None else np.clip(_rank_unit(x) @ _rank_unit(y), -1, 1)
    )
    return result


def context(rows, stats):
    """Same early EEG, late cursor and four-sensor exclusion in all four rows."""

    def column(key):
        return [r.get(key) for r in rows]

    result = []
    main = {r["contrast"]: r for r in stats}
    for i, (region, band) in enumerate(product(REGIONS, BANDS)):
        primary = (region, band) == ("central", "mu")
        if primary:
            corr = main["mu_cursor"]
            reduction = main["mu_readout"]
        else:
            corr = descriptive(
                column(f"delta_L_{region}_{band}"),
                y=column("delta_cursor_pp"),
                seed=SEED + 7 + i,
            )
            suffix = "_beta" if band == "beta" else ""
            reduction = descriptive(
                column(region + suffix + "_reduction_pct"), seed=SEED + 10 + i
            )
        for measure, estimate_row in (("cursor", corr), ("readout", reduction)):
            result.append(
                {
                    "measure": measure,
                    "roi": region,
                    "band": band,
                    "primary": primary,
                    **{key: estimate_row[key] for key in ("n", "estimate", "lo", "hi")},
                }
            )
    return result


def cohort(rows):
    """Only participants with a valid score on a shared suffix enter each row."""
    groups = defaultdict(list)
    for r in rows:
        key = (r["mode"], r["model"], r["first_trial"])
        groups[key].append(r)
    for (mode, model, first), all_rows in groups.items():
        g = [r for r in all_rows if "delta_pp" in r]
        result = {
            "mode": mode,
            "model": model,
            "first_trial": first,
            "n_people": len(g),
            "missing": len(all_rows) - len(g),
        }
        if g:
            gains = np.array([r["delta_pp"] for r in g])
            result.update(
                unchanged=np.mean([r["unchanged"] for r in g]),
                shifted=np.mean([r["shifted"] for r in g]),
                mean_delta_pp=gains.mean(),
                median_delta_pp=np.median(gains),
                improved=(gains > 1e-10).sum(),
                worse=(gains < -1e-10).sum(),
                tied=(abs(gains) <= 1e-10).sum(),
            )
            if len(g) >= 3:
                result.update(_interval(gains, seed=SEED + 2))
        yield result
