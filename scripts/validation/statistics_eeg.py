"""Prespecified comparisons. One observation per participant after matching blocks."""

import numpy as np
import pandas as pd
from native import CHANNELS
from scipy.stats import spearmanr

from mi_alignment.replay_stats import estimate, holm


def verify(row):
    """Independently recover both class recalls on a common ordered test set."""
    train, test = row["train_ids"], row["ids"]
    y = np.asarray(row["truth"])
    pairs = row["kind"] == "phase"
    if (
        len(train) != row["train_n"]
        or len(test) != row["test_n"]
        or len(y) != len(test) * (2 if pairs else 1)
        or set(y) != {0, 1}
        or np.any(np.diff(train + test) <= 0)
        or (pairs and not np.array_equal(y, np.repeat([0, 1], len(test))))
    ):
        raise ValueError("Invalid trial order or classes")
    if row["scores"].keys() != row["predictions"].keys():
        raise ValueError("Missing predictions")
    for model, metrics in row["scores"].items():
        pred = np.asarray(row["predictions"][model])
        if pred.ndim != 2 or pred.shape[1] != len(y) or not np.isin(pred, [0, 1]).all():
            raise ValueError("Prediction shape or label error")
        a, b = [100 * np.mean(pred[:, y == k] == k) for k in (0, 1)]
        if not np.allclose(
            [a, b, (a + b) / 2],
            [metrics[k] for k in ("recall0", "recall1", "bacc")],
            atol=1e-8,
            rtol=0,
        ):
            raise ValueError("Recall mismatch")
    if "cue_ids" in row:
        ids = row["cue_ids"]
        if ids != [i for i in test if i in set(ids)]:
            raise ValueError("Cue trials are not a subset of the held-out pairs")
        for period in ("fixation", "cue", "task"):
            calls = row[period + "_calls"]
            if len(calls) != len(ids) or not np.isclose(
                100 * np.mean(calls), row[period + "_positive_pct"]
            ):
                raise ValueError("Incorrect cue denominator")
            if period != "cue":
                pred = row["predictions"]["motor"][0]
                offset = len(test) if period == "task" else 0
                if calls != [pred[offset + test.index(i)] for i in ids]:
                    raise ValueError("Different decoder applied across phases")


def compare(g, method, ref, unit="pp", *, descriptive=False):
    cols = g.reindex(columns=[method, ref]).dropna()
    group = cols.groupby(g.person).mean()
    change = group[method] - group[ref]
    if descriptive:
        # Recipients share training donors, so sign flips are inappropriate.
        test = {
            "contrast": method,
            "n": len(change),
            "unit": unit,
            "estimate": change.mean() if len(change) else None,
            "test": "descriptive_shared_donors",
            "lo": None,
            "hi": None,
            "p": None,
            "p_holm": None,
        }
    else:
        test = estimate(method, change.to_numpy(), unit)
    test.update(
        reference=ref,
        blocks=len(cols),
        mean=group[method].mean(),
        reference_mean=group[ref].mean(),
        median=change.median(),
        gain10=int((change >= 10).sum()) if unit == "pp" else None,
        loss10=int((change <= -10).sum()) if unit == "pp" else None,
    )
    if len(change) and pd.isna(test["estimate"]):
        test["descriptive_mean"] = change.mean()
    return test


def plan(kind, sample, period):
    if kind == "public":
        if sample == "all":
            yield (
                "pretraining",
                [
                    ("cb", "cb_random"),
                    ("cb", "oas"),
                    ("cb_cos", "cb_random_cos", "cosine"),
                    ("cb_cos", "oas_cos", "cosine"),
                ],
            )
        if period == "later":
            yield (
                "donors",
                [
                    ("high", "unselected"),
                    ("high", "random"),
                    ("high", "oas"),
                    ("high_cos", "unselected_cos", "cosine"),
                ],
            )
        return
    if sample == "processed":
        yield "preprocessing", [("motor", "cache")]
        return
    yield "decoding", [("motor", "chance")]
    if sample == "all":
        controls = ["high", "slow"] + (["order"] if kind == "side" else [])
        yield (
            "controls",
            [(k, "chance") for k in controls] + [("motor", k) for k in controls],
        )
    if kind == "phase":
        yield "transfer", [("motor", "previous"), ("previous", "chance")]
        yield (
            "power",
            [("mu_change_db", "zero", "dB"), ("beta_change_db", "zero", "dB")],
        )
        if sample != "strict":
            yield (
                "timing",
                [
                    ("task_positive_pct", "fixation_positive_pct"),
                    ("task_positive_pct", "cue_positive_pct"),
                    ("cue_positive_pct", "fixation_positive_pct"),
                ],
            )


def correlations(rows, kind):
    """Early biomarkers vs later BACC. Separate first-block and within-person estimates."""
    names = {
        "side": ("mu_lateral_db", "beta_lateral_db", "repeat_cosine"),
        "phase": ("mu_change_db", "beta_change_db"),
        "public": ("mu_lateral_db", "beta_lateral_db"),
    }[kind]
    frame = pd.DataFrame(
        [
            dict(
                person=r["person"],
                day=r["day"],
                **r["markers"],
                **{m: s["bacc"] for m, s in r["scores"].items()},
            )
            for r in rows
        ]
    ).sort_values(["person", "day"])
    first = frame.drop_duplicates("person")
    across, within = [], []
    for model in ["oas", "cb"] if kind == "public" else ["motor"]:
        for name in names:
            pair = first.reindex(columns=[name, model]).dropna()
            test = estimate(
                name, pair[name].to_numpy(float), "rho", y=pair[model].to_numpy(float)
            )
            across.append(dict(test, outcome=model, blocks=len(pair)))
            if kind == "public":
                continue
            values = []
            n = 0
            for _, group in frame.groupby("person"):
                x = group[[name, model]].dropna()
                if len(x) >= 8 and x.nunique().min() > 1:
                    values.append(spearmanr(x[name], x[model]).statistic)
                    n += len(x)
            test = estimate(name, np.asarray(values), "mean rho")
            within.append(dict(test, outcome=model, blocks=n))
    yield from holm(across, "first_block")
    yield from holm(within, "within_person")


def summaries(rows):
    buckets = {}
    for r in rows:
        verify(r)
        period = (
            ("first" if r["first"] else "later") if r["kind"] == "public" else "all"
        )
        samples = [r["sample"]]
        if r["sample"] == "all":
            if r.get("muscle") == "negative":
                samples.append("no_report")
            if (r.get("early_waveform_r") or 0) >= 0.8:
                samples.append("concordant")
            if period == "later":
                samples.append("profile_" + r["profile"])
        for sample in samples:
            buckets.setdefault((r["dataset"], r["kind"], sample, period), []).append(r)
    performance, effects, links, power, profiles = [], [], [], [], []
    for (site, kind, sample, period), items in buckets.items():
        key = {"dataset": site, "kind": kind, "sample": sample, "period": period}
        scores = []
        blocks = []
        for r in items:
            out = {"person": r["person"], "chance": 50.0, "zero": 0.0}
            for m, s in r["scores"].items():
                out[m] = s["bacc"]
                out[m + "_cos"] = s.get("split_cosine")
                scores.append(
                    dict(
                        person=r["person"],
                        model=m,
                        train_n=r["source_n"] if m == "previous" else r["train_n"],
                        current_n=r["train_n"],
                        test_n=r["test_n"],
                        **s,
                    )
                )
            out.update(
                {
                    k: v
                    for k, v in r.items()
                    if k.endswith(("_change_db", "_positive_pct"))
                }
            )
            blocks.append(out)
        table = pd.DataFrame(blocks)
        if scores:
            for model, d in pd.DataFrame(scores).groupby("model"):
                means = d.groupby("person").mean(numeric_only=True)
                performance.append(
                    dict(
                        **key,
                        model=model,
                        n=len(means),
                        blocks=len(d),
                        tests=int(d.test_n.sum()),
                        **means.mean().to_dict(),
                    )
                )
        for family, pairs in plan(kind, sample, period):
            tests = [
                compare(table, *pair, descriptive=family == "donors") for pair in pairs
            ]
            effects.extend(dict(**key, **test) for test in holm(tests, family))
        if kind == "phase" and sample == "all":
            by_person = (
                pd.DataFrame(
                    [
                        dict(
                            person=r["person"],
                            **{
                                f"{b}_{c}": v
                                for b in ("mu", "beta")
                                for c, v in zip(
                                    CHANNELS, r[b + "_by_channel"], strict=True
                                )
                            },
                        )
                        for r in items
                    ]
                )
                .groupby("person")
                .mean()
            )
            for c in CHANNELS:
                power.append(
                    dict(
                        dataset=site,
                        channel=c,
                        n=len(by_person),
                        **{
                            b + "_db": by_person[b + "_" + c].mean()
                            for b in ("mu", "beta")
                        },
                    )
                )
        if kind == "public" and period == "later" and sample.startswith("profile_"):
            profiles.append(
                dict(
                    **key,
                    n=len({r["person"] for r in items}),
                    blocks=len(items),
                    **{
                        k: np.median(list({r["person"]: r[k] for r in items}.values()))
                        for k in ("pool", "donors", "donor_trials", "dimension")
                    },
                )
            )
        if sample == "all" and period != "later":
            links.extend(dict(**key, **r) for r in correlations(items, kind))
    return {
        "performance": performance,
        "effects": effects,
        "associations": links,
        "physiology": power,
        "profiles": profiles,
    }
