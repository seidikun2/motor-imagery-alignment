"""One observation per person. Every difference is computed inside one test set."""

from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, theilslopes

from mi_alignment.extensive.quality_stats import partial
from mi_alignment.replay_stats import estimate, holm

# Each family is fixed before scoring. A missing member retains its Holm slot.
FAMILIES = {
    "classifier": [
        ("svm", "power"),
        ("lda", "power"),
        ("oas", "power"),
        ("selected", "power"),
    ],
    "representation": [
        ("oas", "diagonal"),
        ("beta_oas", "oas"),
        ("beta", "power"),
        ("mu", "power"),
        ("dynamics", "power"),
        ("relative", "power"),
        ("robust", "power"),
    ],
    "neural": [
        ("eegnex", "pool_power"),
        ("conformer", "pool_power"),
        ("eegnex", "pool_oas"),
        ("conformer", "pool_oas"),
        ("cbramod", "power"),
        ("cbramod", "cbramod_random"),
    ],
    "calibration": [
        ("more_power", "power"),
        ("more_oas", "oas"),
        ("pool_power", "power"),
        ("pool_oas", "oas"),
    ],
    "transfer": [
        ("previous", "oas"),
        ("shift", "previous"),
        ("ea", "previous"),
        ("fixed", "previous"),
        ("history", "previous"),
        ("prior_power", "power"),
    ],
    "peers": [("peers", "previous"), ("peers_ea", "peers")],
    "timing": [("start0", "power"), ("start500", "power"), ("cue", "power")],
    "control": [
        ("order", "chance"),
        ("aux", "chance"),
        ("emg", "chance"),
        ("high", "chance"),
        ("power", "chance"),
    ],
}
SIZES = ("xtiny", "tiny", "small", "base")
MARKERS = (
    "beta_laplacian_db",
    "mu_laplacian_db",
    "beta_lateral_db",
    "mu_lateral_db",
    "beta_central_db",
    "mu_central_db",
    "beta_task_db",
    "mu_task_db",
    "previous_cosine",
    "centroid_gap",
    "dispersion",
    "effective_rank",
)


def contrasts(mi):
    yield from FAMILIES.items()
    if mi:
        for design in ("Previous_to_Trn", "Trn_to_Bar", "LOSO"):
            prefix = design + "/"
            pairs = [
                (prefix + size + "-pretrained", prefix + size + "-random")
                for size in SIZES
            ]
            pairs += [
                (prefix + size + "-pretrained", prefix + "PSD-LR") for size in SIZES
            ]
            pairs += [
                (prefix + size + "-pretrained", prefix + "tiny-pretrained")
                for size in ("xtiny", "small", "base")
            ]
            pairs += [
                (prefix + size + "-pretrained", prefix + "OAS-TS-LR") for size in SIZES
            ]
            yield design, pairs


def panel(rows, metric="bacc"):
    # Nested scores share a single original test index vector by construction.
    values = []
    for r in rows:
        if not r["ids"] or sorted(set(r["ids"])) != r["ids"]:
            raise ValueError("Nonunique or unordered test IDs")
        values.append(
            dict(
                person=r["person"],
                day=r["day"],
                **{name: s[metric] for name, s in r["scores"].items() if metric in s},
            )
        )
    return (
        pd.DataFrame(values)
        .set_index(["person", "day"], verify_integrity=True)
        .sort_index()
    )


def effects(matrix, mi, *, infer=True):
    data = matrix.assign(chance=50.0)
    for family, pairs in contrasts(mi):
        tests = []
        for a, b in pairs:
            matched = data.reindex(columns=[a, b]).dropna()
            means = matched.groupby(level=0).mean()
            delta = means[a] - means[b]
            shared = family in ("peers", "LOSO")
            if infer and not shared:
                test = estimate(a, delta, "pp")
            else:
                test = {
                    "contrast": a,
                    "p": None,
                    "n": len(delta),
                    "unit": "pp",
                    "estimate": None,
                    "test": "shared_training" if shared else "descriptive",
                }
            if len(delta):
                test.update(
                    estimate=delta.mean(),
                    median=delta.median(),
                    bacc=means[a].mean(),
                    reference_bacc=means[b].mean(),
                    gain_10_pct=100 * (delta >= 10).mean(),
                    loss_10_pct=100 * (delta <= -10).mean(),
                    positive_pct=100 * (delta > 0).mean(),
                )
            tests.append(dict(test, reference=b, visits=len(matched)))
        yield from (t for t in holm(tests, family) if t["n"])


def rho(x, y):
    if len(x) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0:
        return spearmanr(x, y).statistic
    return np.nan


def profile(data):
    """Participant trajectories stay local. Days can be unequally spaced."""
    values = []
    for p, g in data.groupby(level=0):
        record = {"person": p, "visits": len(g)}
        for name in g.columns:
            v = g[name].dropna()
            if v.empty:
                continue
            record[name] = v.mean()
            if len(v) >= 3:
                record[name + "_slope"] = theilslopes(
                    v.values, v.index.get_level_values("day").to_numpy()
                ).slope
        values.append(record)
    return pd.DataFrame(values).set_index("person")


def associations(data):
    """Separate participant means, individual repeat measures and temporal trends."""
    for target in ("power", "next_power", *[k for k in data if k.endswith("_gain")]):
        for analysis in ("between", "within"):
            tests = []
            for marker in MARKERS:
                pair = data.reindex(columns=[marker, target]).dropna()
                if analysis == "between":
                    means = pair.groupby(level=0).mean()
                    test = estimate(marker, means[marker], "rho", y=means[target])
                    visits = len(pair)
                else:
                    coefficients = [
                        (rho(g[marker].to_numpy(), g[target].to_numpy()), len(g))
                        for _, g in pair.groupby(level=0)
                    ]
                    per_person = [r for r, n in coefficients if np.isfinite(r)]
                    test = estimate(marker, per_person, "mean rho")
                    visits = sum(n for r, n in coefficients if np.isfinite(r))
                tests.append(
                    dict(test, target=target, analysis=analysis, visits=visits)
                )
            yield from (t for t in holm(tests, analysis + "_" + target) if t["n"] >= 3)
    trends = []
    for name in (*MARKERS, "power", "oas", "split_cosine"):
        v = data.reindex(columns=[name]).dropna()
        slopes = [
            theilslopes(
                g[name].values, g.index.get_level_values("day").to_numpy()
            ).slope
            for _, g in v.groupby(level=0)
            if len(g) >= 3
        ]
        trends.append(
            dict(
                estimate(name, slopes, "per visit index"),
                target="day",
                analysis="trend",
                visits=sum(len(g) for _, g in v.groupby(level=0) if len(g) >= 3),
            )
        )
    yield from (t for t in holm(trends, "trend") if t["n"] >= 3)


def summarize(rows, mi):
    matrix = panel(rows)
    markers = (
        pd.DataFrame(
            [dict(person=r["person"], day=r["day"], **r["markers"]) for r in rows]
        )
        .set_index(["person", "day"])
        .sort_index()
        .astype(float)
    )
    data = markers.join(
        matrix.reindex(columns=["power", "oas", "ea", "previous", "selected", "svm"])
    )
    data["oas_gain"] = data.oas - data.power
    data["ea_gain"] = data.ea - data.previous
    data["next_power"] = data.groupby(level=0).power.shift(-1)
    for a, b in (
        ("eegnex", "pool_power"),
        ("conformer", "pool_power"),
        ("cbramod", "cbramod_random"),
        ("Previous_to_Trn/tiny-pretrained", "Previous_to_Trn/tiny-random"),
        ("Trn_to_Bar/tiny-pretrained", "Trn_to_Bar/tiny-random"),
    ):
        if a in matrix and b in matrix:
            data[a + "_gain"] = matrix[a] - matrix[b]
    profiles = profile(data)
    tables = {
        "profiles": strata(data),
        "followup": pd.DataFrame(followup(data)),
        "effects": pd.DataFrame(effects(matrix, mi)),
        "associations": pd.DataFrame(associations(data)),
    }
    extra = []

    def sensitivity(label, m):
        extra.extend(dict(t, sample=label) for t in effects(m, mi, infer=False))

    if mi:
        sensitivity("order_balanced", panel(rows, "order_balanced"))
        unflagged = [r for r in rows if r["report_known"] and not r["reported"]]
        if unflagged:
            sensitivity("no_report", panel(unflagged))
    sensitivity("first_eligible", matrix.groupby(level=0).head(1))
    tables["sensitivity"] = pd.DataFrame(extra)
    accuracy = []
    costs = defaultdict(list)
    for r in rows:
        for model, s in r["scores"].items():
            if "fit_ms" in s:
                costs[model].append(
                    {
                        k: s.get(k)
                        for k in (
                            "parameters",
                            "extract_ms",
                            "fit_ms",
                            "predict_us",
                            "support",
                            "features",
                            "train_n",
                        )
                    }
                )
    for model in matrix:
        v = matrix[model].dropna()
        means = v.groupby(level=0).mean()
        cost = pd.DataFrame(costs[model], dtype=float).median().to_dict()
        accuracy.append(
            dict(
                model=model,
                people=len(means),
                visits=len(v),
                bacc=means.mean(),
                median_bacc=means.median(),
                **cost,
            )
        )
    tables["accuracy"] = pd.DataFrame(accuracy)
    selected = pd.Series(
        [r["choice"] for r in rows if "selected" in r["scores"]], dtype=str
    )
    tables["choices"] = (
        selected.value_counts().rename_axis("model").reset_index(name="visits")
    )
    summary = []
    for key in markers:
        scores = markers[key].dropna()
        per_person = scores.groupby(level=0).mean()
        if len(per_person):
            summary.append(
                {
                    "marker": key,
                    "people": len(per_person),
                    "visits": len(scores),
                    "mean": per_person.mean(),
                    "q25": per_person.quantile(0.25),
                    "median": per_person.median(),
                    "q75": per_person.quantile(0.75),
                }
            )
    tables["physiology"] = pd.DataFrame(summary)
    return tables, profiles


def strata(data):
    """History-only strata are descriptive. A person may change strata between visits."""
    values = data.copy()
    prior = values.groupby(level=0)[["power", "split_cosine"]].transform(
        lambda x: x.shift().expanding(min_periods=1).mean()
    )
    values = values[prior.notna().all(axis=1)].copy()
    values["prior_bacc"] = np.where(
        prior.loc[values.index, "power"] > 50, "above 50%", "at or below 50%"
    )
    values["prior_cosine"] = np.where(
        prior.loc[values.index, "split_cosine"] > 0, "positive", "nonpositive"
    )
    values["selected_gain"] = values.selected - values.power
    output = []
    for (bacc, cos), part in values.groupby(["prior_bacc", "prior_cosine"]):
        for name in (
            "power",
            "oas_gain",
            "ea_gain",
            "selected_gain",
            "mu_lateral_db",
            "beta_lateral_db",
            "beta_central_db",
        ):
            if name in part:
                column = part[name].dropna()
                per_person = column.groupby(level=0).mean()
                if len(per_person) >= 3:
                    output.append(
                        {
                            "prior_bacc": bacc,
                            "prior_cosine": cos,
                            "metric": name,
                            "people": len(per_person),
                            "visits": len(column),
                            "mean": per_person.mean(),
                            "median": per_person.median(),
                        }
                    )
    return pd.DataFrame(output)


def followup(data):
    """Does physiology or repeatability precede next-visit BACC beyond current BACC and time?"""
    tests = []
    for marker in (
        "beta_laplacian_db",
        "mu_laplacian_db",
        "beta_lateral_db",
        "beta_central_db",
        "mu_lateral_db",
        "mu_central_db",
        "split_cosine",
    ):
        pairs = data.reindex(columns=[marker, "next_power", "power"]).dropna()
        correlations = []
        visits = 0
        for _, g in pairs.groupby(level=0):
            if len(g) < 6:
                continue
            values = np.column_stack([g.to_numpy(), g.index.get_level_values("day")])
            r, _, _ = partial(values)
            if r is not None:
                visits += len(g)
                correlations.append(r)
        tests.append(
            dict(estimate(marker, correlations, "mean partial rho"), pairs=visits)
        )
    return holm(tests, "next_visit")


def focus(tables, site):
    """Display three fixed questions without re-ranking the tests by outcome."""
    effects = tables["effects"]
    rows = []
    for contrast, ref in (("ea", "previous"), ("selected", "power")):
        if not effects.empty:
            rows.extend(
                effects[
                    (effects.contrast == contrast) & (effects.reference == ref)
                ].to_dict("records")
            )
    marker = "beta_central_db" if site.startswith("mi12") else "beta_laplacian_db"
    if site in ("zuo", "imu"):
        marker = "split_cosine"
    tests = tables["followup"]
    rows.extend(
        tests[tests.contrast == marker]
        .assign(reference="next_power")
        .to_dict("records")
    )
    return pd.DataFrame(rows).reindex(
        columns=[
            "contrast",
            "reference",
            "unit",
            "estimate",
            "lo",
            "hi",
            "p_holm",
            "n",
            "visits",
            "pairs",
            "median",
            "gain_10_pct",
            "loss_10_pct",
            "family",
            "reason",
        ]
    )
