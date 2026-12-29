"""Exploratory reanalysis of archived scores. No EEG or model fitting.

Run python stability.py DIRECTORY_WITH_THE_ZIPS
Requires numpy, pandas, scipy, statsmodels, openpyxl.
"""

import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests

ROOT = Path(sys.argv[1])
OUT = Path("estimates")
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(20260703)
RESULTS, SERIES, OBSERVATIONS = [], [], []
TASKS = {"Trn1": "MI-12 training", "BarTrn1": "MI-12 bar"}
NAMES = {
    "bnci2a": "BCI IV 2a",
    "stieger": "Stieger",
    "zhou": "Zhou",
    "openbmi": "OpenBMI",
}


def read(archive, *sheets):
    (filename,) = ROOT.rglob(archive + ".zip")
    with ZipFile(filename) as z:
        data = BytesIO(z.read("Results.xlsx"))
    return pd.read_excel(data, sheet_name=list(sheets), header=1)


def estimate(family, site, contrast, endpoint, delta, visits, ref=None):
    """Two-sided participant sign flips. Intervals are pointwise."""
    d = np.asarray(delta, float)
    n = len(d)
    assert np.isfinite(d).all() and n > 2
    bootstrap = RNG.choice(d, (10000, n)).mean(1)
    lo, hi = np.quantile(bootstrap, [0.025, 0.975])
    obs = abs(d.sum()) - 1e-10
    if n <= 15:
        signs = 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1) - 1
        p = (np.abs(signs @ d) >= obs).mean()
    else:
        signs = RNG.integers(0, 2, (49999, n), dtype=np.int8) * 2 - 1
        p = (1 + np.sum(np.abs(signs @ d) >= obs)) / 50000
    RESULTS.append(
        {
            "family": family,
            "cohort": site,
            "contrast": contrast,
            "endpoint": endpoint,
            "people": n,
            "visits": int(visits),
            "reference_mean": np.nan if ref is None else np.mean(ref),
            "value_mean": np.nan if ref is None else np.mean(ref + d),
            "estimate": d.mean(),
            "lo": lo,
            "hi": hi,
            "median": np.median(d),
            "p": p,
            "positive": (d > 1e-9).sum(),
            "negative": (d < -1e-9).sum(),
            "plus10": (d >= 10 - 1e-9).sum()
            if endpoint not in ("mu", "beta")
            else np.nan,
            "minus10": (d <= -10 + 1e-9).sum()
            if endpoint not in ("mu", "beta")
            else np.nan,
        }
    )


def longitudinal(site, metric, frame, field, window=2, family="Time"):
    """Disjoint means of early and late visits, plus fluctuation between visits."""
    summaries = []
    for person, g in frame.sort_values("day").groupby("person"):
        assert not g.day.duplicated().any()
        v = g[field].to_numpy(dtype=float)
        k = window or max(2, len(v) // 5)
        assert np.isfinite(v).all() and len(v) >= 2 * k
        row = {
            "cohort": site,
            "measure": metric,
            "index": len(summaries) + 1,
            "days": len(v),
            "k": k,
            "early": v[:k].mean(),
            "late": v[-k:].mean(),
            "avg_step": np.abs(np.diff(v)).mean(),
            "low": np.quantile(v, 0.25),
            "mean": v.mean(),
            "observed_min": v.min(),
        }
        summaries.append(row)
        if family == "Time":
            OBSERVATIONS.append(row)
    x = pd.DataFrame(summaries)
    estimate(
        family, site, metric, "late minus early", x.late - x.early, len(frame), x.early
    )
    RESULTS[-1]["step"] = x.avg_step.mean()
    RESULTS[-1]["min_k"] = x.k.min()
    RESULTS[-1]["max_k"] = x.k.max()


def compare(site, method, g, a, b, family="Strategies"):
    """Select matched visits before calculating participant statistics."""
    g = g.dropna(subset=[a, b]).sort_values(["person", "day"])
    assert not g.duplicated(["person", "day"]).any()
    assert g.groupby("person").size().min() >= 3
    grouped = g.groupby("person")[[a, b]]
    levels = {
        "mean": grouped.mean(),
        "Q25": grouped.quantile(0.25),
        "step": grouped.diff().abs().groupby(g.person).mean(),
    }
    for key, table in levels.items():
        estimate(family, site, method, key, table[a] - table[b], len(g), table[b])


def study_changes(hands, legs):
    for code, g in hands.groupby("dataset"):
        if code == "stieger":
            # Use exactly the same scheduled sessions for all participants.
            subset = g[g.day.isin([3, 5, 7, 9, 11])]
            wide = subset.pivot(index="person", columns="day", values="cursor_pct")
            assert wide.shape == (41, 5) and not wide.isna().any().any()
            wide.to_csv(OUT / "cursor.csv", index=False)
            for label, field in [
                ("Cursor", "cursor_pct"),
                ("Coverage", "coverage_pct"),
                ("Hits/all", "hits_all_pct"),
            ]:
                longitudinal("Stieger", label, subset, field)
            for label, v in [
                ("Any", (wide > 70).any(axis=1)),
                ("Every", (wide > 70).all(axis=1)),
                ("Every final 3", (wide[[7, 9, 11]] > 70).all(axis=1)),
            ]:
                ci = binomtest(v.sum(), len(v)).proportion_ci(method="wilson")
                SERIES.append(
                    {
                        "rule": label,
                        "n": len(v),
                        "above70": v.sum(),
                        "fraction": v.mean(),
                        "lo": ci.low,
                        "hi": ci.high,
                    }
                )
            longitudinal(
                "Stieger",
                "S1 to S3",
                g[g.day.isin([1, 3])],
                "cursor_pct",
                1,
                "Sensitivity",
            )
            # A second period definition including baseline.
            longitudinal(
                "Stieger",
                "Incl. baseline",
                g[g.day % 2 == 1],
                "cursor_pct",
                2,
                "Sensitivity",
            )
            g = subset
        longitudinal(
            NAMES[code],
            "Offline BACC",
            g,
            "split_bacc",
            1 if code in ("bnci2a", "openbmi") else 2,
        )
    for code, g in legs.groupby("task"):
        longitudinal(TASKS[code], "Offline BACC", g, "task_pct", None)
        longitudinal(
            TASKS[code], "No flag", g[~g.flagged], "task_pct", None, "Sensitivity"
        )
        longitudinal(TASKS[code], "5 vs 5", g, "task_pct", 5, "Sensitivity")
    pd.DataFrame(SERIES).to_csv(OUT / "threshold.csv", index=False)
    pd.DataFrame(OBSERVATIONS).to_csv(OUT / "trajectories.csv", index=False)


def recipient_check(p, v):
    """Exploratory profile, defined strictly with source session S5."""
    keys = ["dataset", "person", "source", "day"]
    m = p.merge(
        v[
            keys
            + [
                "split_bacc",
                "beta",
                "agreement",
                "centred",
                "raw",
                "full_16_16_expert_full",
            ]
        ],
        on=keys,
        validate="one_to_one",
    )
    assert len(m) == 123 and np.allclose(m.personal_matched_bacc, m.centred)
    m["positive"] = (m.split_bacc > 50) & (m.agreement > 0) & (m.beta > 0)
    assert m.groupby("person").positive.nunique().max() == 1
    m["selected_all"] = m.candidate_mix_bacc - m.neutral_mix_bacc
    m["selected_personal"] = m.candidate_mix_bacc - m.personal_matched_bacc
    m["center_fixed"] = m.centred - m.raw
    m["rotate_center"] = m.full_16_16_expert_full - m.centred
    interventions = [
        "selected_all",
        "selected_personal",
        "center_fixed",
        "rotate_center",
    ]
    profiles = m.groupby(["person", "positive"])[interventions].mean().reset_index()
    rows = []
    for intervention in interventions:
        y = profiles[intervention].values
        mask = profiles.positive.values
        good, other = y[mask], y[~mask]
        obs = good.mean() - other.mean()
        diffs = RNG.choice(good, (10000, len(good))).mean(1) - RNG.choice(
            other, (10000, len(other))
        ).mean(1)
        low, high = np.quantile(diffs, [0.025, 0.975])
        permuted = RNG.permuted(np.broadcast_to(y, (49999, len(y))), axis=1)
        values = permuted[:, mask].mean(1) - permuted[:, ~mask].mean(1)
        rows.append(
            {
                "method": intervention,
                "n_positive": len(good),
                "n_other": len(other),
                "positive": good.mean(),
                "other": other.mean(),
                "difference": obs,
                "lo": low,
                "hi": high,
                "p": (1 + np.sum(abs(values) >= abs(obs) - 1e-10)) / 50000,
            }
        )
    tab = pd.DataFrame(rows)
    tab["p_holm"] = multipletests(tab.p, method="holm")[1]
    tab.to_csv(OUT / "profiles.csv", index=False)


def constant_predictions(transfer):
    """Bound single-class predictions from unrounded binary BACC and class counts."""
    rows, limits = [], []
    for code, g in transfer.groupby("task"):
        clean = g.copy()
        coprime = np.gcd(g.left_test, g.right_test) == 1
        for model in ["fixed_pct", "recent_pct", "aligned_pct"]:
            half = np.isclose(g[model], 50, rtol=0, atol=1e-8)
            # Verify consistency with integer confusion matrices for every score.
            for left, right, target in zip(
                g.left_test, g.right_test, g[model], strict=True
            ):
                rates = (
                    np.add.outer(
                        np.arange(left + 1) / left, np.arange(right + 1) / right
                    )
                    * 50
                )
                possible = np.argwhere(np.abs(rates - target) < 1e-8)
                assert len(possible) > 0
                if np.gcd(left, right) == 1 and abs(target - 50) < 1e-8:
                    assert possible.tolist() == [[0, right], [left, 0]]
            clean[model] = 100 * half
            rows.append(
                {
                    "task": code,
                    "model": model,
                    "all_visits": len(g),
                    "constant_lower_bound": int((half & coprime).sum()),
                    "constant_upper_bound": int(half.sum()),
                    "unambiguous_visits": int(coprime.sum()),
                    "people_unambiguous": g[coprime].person.nunique(),
                    "constant_pct_unambiguous": 100 * half[coprime].mean(),
                }
            )
        # Worst-case assignments for all tests where counts leave ambiguity.
        prob = clean[["aligned_pct", "recent_pct"]]
        lower = prob.mul(coprime, axis=0).groupby(g.person).mean()
        upper = prob.groupby(g.person).mean()
        worst = upper.aligned_pct - lower.recent_pct
        best = lower.aligned_pct - upper.recent_pct
        raw = g[coprime].groupby("person")[["aligned_pct", "recent_pct"]].mean()
        limits.append(
            {
                "task": code,
                "tests": len(g),
                "people": len(raw),
                "min_delta_pp": best.mean(),
                "max_delta_pp": worst.mean(),
                "at_least_improving": int((worst < -1e-10).sum()),
                "subset_bacc_delta_pp": (raw.aligned_pct - raw.recent_pct).mean(),
            }
        )
        # The class counts define the subset independently of decoder predictions.
        matched = clean[coprime].groupby("person")[["recent_pct", "aligned_pct"]].mean()
        matched.reset_index(drop=True).to_csv(
            OUT / (code + "_responses.csv"), index=False
        )
        estimate(
            "Constant",
            TASKS[code],
            "Center vs recent",
            "constant rate",
            matched.aligned_pct - matched.recent_pct,
            coprime.sum(),
            matched.recent_pct,
        )
    pd.DataFrame(limits).to_csv(OUT / "bounds.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "constant.csv", index=False)


def checks(legs, transfer):
    """Check possible contributions from coarse scores and within-block timing."""
    constant_predictions(transfer)
    flags = []
    for code, g in transfer.groupby("task"):
        for col in ["fixed_pct", "recent_pct", "aligned_pct"]:
            count = g[col].eq(50)
            flags.append(
                {
                    "task": code,
                    "model": col,
                    "n": len(g),
                    "exact50": count.sum(),
                    "pct": 100 * count.mean(),
                    "median_test": (g.left_test + g.right_test).median(),
                }
            )
    pd.DataFrame(flags).to_csv(OUT / "resolution.csv", index=False)
    for code, g in legs.groupby("task"):
        for band in ("mu", "beta"):
            a, b = "early_" + band + "_db", "late_" + band + "_db"
            match = g.dropna(subset=[a, b])
            z = match.groupby("person")[[a, b]].mean()
            estimate(
                "Within block",
                TASKS[code],
                "Late vs first six",
                band,
                z[b] - z[a],
                len(match),
                z[a],
            )


def strategies():
    p = read("practice-robustness", "Visits")["Visits"].rename(
        columns={"session": "day", "participant": "person"}
    )
    p = p.query("phase=='late' and dataset=='stieger' and day in [7,9,11]")
    assert (p.source == 5).all() and len(p) == 123
    compare(
        "Stieger",
        "All donors vs personal",
        p,
        "neutral_mix_bacc",
        "personal_matched_bacc",
    )
    compare("Stieger", "Selected vs all", p, "candidate_mix_bacc", "neutral_mix_bacc")
    compare(
        "Stieger",
        "Selected vs personal",
        p,
        "candidate_mix_bacc",
        "personal_matched_bacc",
    )
    v = read("templates-farabbi", "Visits")["Visits"].rename(
        columns={"target": "day", "participant": "person"}
    )
    recipient_check(p, v)
    for code in ("stieger", "zhou"):
        site = NAMES[code]
        g = v[v.dataset == code]
        if code == "stieger":
            g = g[g.day.isin([7, 9, 11])]
        compare(site, "Center vs fixed", g, "centred", "raw")
        for space in ("full", "pca90", "pca3", "peer3"):
            prefix = space + "_16_16_"
            for angle in ("full", "half"):
                primary = space == "full" and angle == "full"
                family = "Strategies" if primary else "Rotation sensitivity"
                selected = prefix + "expert_" + angle
                for title, control in [
                    ("Selected vs center", "centred"),
                    ("Selected vs peers", "peers_" + angle),
                ]:
                    compare(
                        site,
                        f"{space} {angle} / {title}",
                        g,
                        selected,
                        prefix + control,
                        family,
                    )
    for code, g in read("mi12-relative", "Transfer")["Transfer"].groupby("task"):
        assert (g.day > g.recent_day).all() and (g.day > g.fixed_day).all()
        compare(TASKS[code], "Recent vs first", g, "recent_pct", "fixed_pct")
        compare(TASKS[code], "Center vs recent", g, "aligned_pct", "recent_pct")


def modulation(hands, legs, trials):
    """Average sides equally. This is a power contrast, never a detection score."""
    out = []
    keys = ["person", "task", "day"]
    for band in ("mu", "beta"):
        for code, g in hands.groupby("dataset"):
            change = (g[band + "_ipsi_db"] + g[band + "_contra_db"]) / 2
            values = change.groupby(g.person).mean()
            estimate("Power", NAMES[code], "Task vs pre-cue", band, values, len(g))
        valid = trials[trials.phase == "late"]
        means = valid.groupby(keys + ["leg"])[band + "_db"].agg(["mean", "count"])
        pair = means["mean"].where(means["count"] >= 2).unstack("leg").dropna()
        pair = pair.rename(columns={0: "left", 1: "right"})
        pair["both"] = (pair.left + pair.right) / 2
        stat = "late_" + band + "_db"
        v = legs.set_index(keys)
        assert np.allclose(v[stat], pair.both.reindex(v.index), equal_nan=True)
        for task, rows in pair.join(v.flagged).reset_index().groupby("task"):
            avg = rows.groupby("person")[["left", "right", "both"]].mean()
            estimate("Power", TASKS[task], "Task vs pre-cue", band, avg.both, len(rows))
            estimate(
                "Side",
                TASKS[task],
                "Right minus left",
                band,
                avg.right - avg.left,
                len(rows),
                avg.left,
            )
            clean = rows[~rows.flagged]
            estimate(
                "Sensitivity",
                TASKS[task],
                "Power without flag",
                band,
                clean.groupby("person").both.mean(),
                len(clean),
            )
            for idx, a in enumerate(avg.itertuples(), 1):
                out.append(
                    {
                        "task": task,
                        "index": idx,
                        "band": band,
                        "left": a.left,
                        "right": a.right,
                    }
                )
    pd.DataFrame(out).to_csv(OUT / "leg_power.csv", index=False)


def sampling_reference(legs):
    """Illustration only. Fair independent guesses, actual trial counts and order."""
    rows = []
    rng = np.random.default_rng(108)
    for code, g in legs.groupby("task"):
        steps = []
        for _, z in g.sort_values("day").groupby("person"):
            a, b = z.late_left.to_numpy(int), z.late_right.to_numpy(int)
            score = 50 * (
                rng.binomial(a, 0.5, size=(5000, len(a))) / a
                + rng.binomial(b, 0.5, size=(5000, len(b))) / b
            )
            steps.append(np.abs(np.diff(score, axis=1)).mean())
        rows.append(
            {
                "task": code,
                "blocks": len(g),
                "trials": int((g.late_left + g.late_right).sum()),
                "median_trials": (g.late_left + g.late_right).median(),
                "step": np.mean(steps),
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "sampling.csv", index=False)


def check_predictions(legs, trials):
    """Validate the count rule where direct predictions are available."""
    z = trials[trials.phase == "late"]
    keys = ["person", "day", "task"]
    n = z.groupby(keys).task_pred.nunique().rename("categories")
    matched = legs.join(n, on=keys, validate="one_to_one")
    assert len(matched) == len(n) and not matched.categories.isna().any()
    unambiguous = np.gcd(matched.late_left, matched.late_right) == 1
    half = np.isclose(matched.task_pct, 50, atol=1e-8, rtol=0)
    single = matched.categories == 1
    assert (single[unambiguous] == half[unambiguous]).all() and (half[single]).all()
    matched.assign(
        identifiable=unambiguous, constant=single, known_constant=single & unambiguous
    ).groupby("task").agg(
        all_tests=("day", "size"),
        subset=("identifiable", "sum"),
        observed_constant=("constant", "sum"),
        subset_constant=("known_constant", "sum"),
    ).to_csv(OUT / "validation.csv")


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions for source validation.")
    hands = read("extensive", "Visits")["Visits"].rename(
        columns={"session": "day", "participant": "person"}
    )
    m = read("mi12-within", "Blocks", "Trials")
    legs = m["Blocks"].query("status=='OK'")
    check_predictions(legs, m["Trials"])
    sampling_reference(legs)
    study_changes(hands, legs)
    strategies()
    modulation(hands, legs, m["Trials"])
    checks(legs, read("mi12-relative", "Transfer")["Transfer"])
    stats = pd.DataFrame(RESULTS)
    stats["p_holm"] = stats.groupby("family").p.transform(
        lambda p: multipletests(p, method="holm")[1]
    )
    stats["family_size"] = stats.groupby("family").p.transform("size")
    stats.to_csv(OUT / "effects.csv", index=False)


if __name__ == "__main__":
    main()
