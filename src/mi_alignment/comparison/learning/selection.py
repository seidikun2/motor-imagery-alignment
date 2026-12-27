"""Chronological decoder selection and matched label budgets within one task."""

from collections import defaultdict

import numpy as np
import pandas as pd

from ... import replay_stats
from .. import decoding, neural
from ..features import balanced

FEATURES = ("power", "oas", "diagonal")
PANELS = {
    "six": FEATURES,
    "six_net": (*FEATURES, "cbramod"),
    "pool": ("pool_power", "pool_oas"),
    "pool_net": ("pool_power", "pool_oas", "eegnex", "conformer"),
}
KEYS = {
    "label_budget": ["feature", "budget", "contrast", "reference"],
    "decoder_selection": ["panel", "contrast", "reference"],
}


def _fit(v, feature, sources):
    try:
        return decoding.fit(v, feature, sources)
    except decoding.ERRORS:
        return {}


def _scores(v, row, past):
    """Reuse stored predictions. Only missing classical fits can be rebuilt."""
    values = row["scores"].copy()
    for feature in FEATURES:
        if feature not in values:
            values[feature] = _fit(v, feature, [(v, v.train)])
    pool = neural.pool(v, past)
    labels = sum(len(idx) for _, idx in pool)
    if labels >= 24:
        for name in PANELS["pool"]:
            if name not in values:
                values[name] = _fit(v, name.removeprefix("pool_"), pool)
    for panel, expected in (("six_net", 6), ("pool_net", labels)):
        for name in PANELS[panel]:
            if values.get(name, {}).get("train_n", expected) != expected:
                raise ValueError("Incompatible training budget")
    return values


def _pairs(feature, budget, scores):
    """Reweight the same predictions. Keep conventional scores on those visits too."""
    keys = list(scores)
    for metric in ("bacc", "order_balanced"):
        if not all(np.isfinite(s.get(metric, np.nan)) for s in scores.values()):
            continue
        for model in keys[1:]:
            yield {
                "feature": feature,
                "budget": budget,
                "contrast": model,
                "reference": keys[0],
                "sample": "all" if metric == "bacc" else metric,
                "bacc": scores[model][metric],
                "reference_bacc": scores[keys[0]][metric],
            }


def _budgets(v, prev, scores):
    """Hold total labels fixed, then hold current labels fixed on a separate row."""
    old = np.r_[prev.early, prev.test]
    for budget, new, prior in ((6, 2, 1), (12, 3, 3)):
        k = budget // 2
        mixed = [(v, balanced(v.y, v.early, new)), (prev, balanced(prev.y, old, prior))]
        enough = np.bincount(v.y[v.early], minlength=2).min() >= k
        for feature in FEATURES:
            combo = _fit(v, feature, mixed)
            six = scores[feature]
            if budget == 12:
                yield from _pairs(feature, budget, {"current6": six, "mixed": combo})
            if enough:
                current = (
                    six
                    if k == 3
                    else _fit(v, feature, [(v, balanced(v.y, v.early, k))])
                )
                previous = _fit(v, feature, [(prev, balanced(prev.y, old, k))])
                yield from _pairs(
                    feature,
                    budget,
                    {"current": current, "mixed": combo, "previous": previous},
                )


def _profiles(v):
    """Use only the six labeled calibration trials for both profiles."""
    spans = np.ptp(v.x["_epochs"][v.train].astype(float), axis=-1)
    q25, median, q75 = np.percentile(
        20 * np.log10(np.maximum(spans, 1e-12)), (25, 50, 75)
    )
    quality = np.array([median, q75 - q25])
    regions = ("lateral", "central") if "beta_central_db" in v.markers else ("lateral",)
    physiology = np.array(
        [
            v.markers.get(f"{band}_{r}_db", np.nan)
            for r in regions
            for band in ("mu", "beta")
        ],
        float,
    )
    return quality, physiology


def _weight(weights, previous, current, scale):
    """Reweight comparable visits, preserving their total influence."""
    ids = [
        i
        for i, x in enumerate(previous)
        if x.shape == current.shape and np.isfinite(x).all()
    ]
    if len(ids) < 2 or not np.isfinite(current).all():
        return False
    diff = (np.stack([previous[i] for i in ids]) - current) / scale
    adjusted = weights[ids] / (1 + np.mean(diff**2, axis=1))
    weights[ids] = adjusted * (weights[ids].sum() / adjusted.sum())
    return True


def _choose(history, current):
    """Choose from past scores alone, adding quality, then physiology similarity."""
    profiles, scores = zip(*history, strict=True)
    weights = np.ones(len(history))
    choices = {"history": np.mean(scores, axis=0).argmax()}
    used = {}
    for i, (name, scale) in enumerate((("quality", 6), ("physiology", 1))):
        used[name] = _weight(weights, [p[i] for p in profiles], current[i], scale)
        choices[name] = np.average(scores, axis=0, weights=weights).argmax()
    return choices, used


def _policies(v, scores, histories):
    profile = _profiles(v)
    for panel, models in PANELS.items():
        history = histories[panel]
        values = np.array([scores.get(m, {}).get("bacc", np.nan) for m in models])
        if not np.isfinite(values).all():
            continue
        if history:
            choices, used = _choose(history, profile)
            chosen = {rule: models[idx] for rule, idx in choices.items()}
            pairs = [
                ("physiology", "history"),
                ("quality", "history"),
                ("physiology", "quality"),
            ]
            pairs += [(a, b) for a in ("history", "physiology") for b in models]
            if panel.endswith("_net"):
                extra = models[len(PANELS[panel.removesuffix("_net")]) :]
                pairs += [(a, b) for a in extra for b in models[:2]]
            # Reweight outcomes only. Eligibility for a parity check cannot change history.
            for metric in ("bacc", "order_balanced"):
                if not all(np.isfinite(scores[m].get(metric, np.nan)) for m in models):
                    continue
                for a, b in pairs:
                    model = chosen.get(a, a)
                    ref = chosen.get(b, b)
                    yield {
                        "panel": panel,
                        "contrast": a,
                        "reference": b,
                        "sample": "all" if metric == "bacc" else metric,
                        "bacc": scores[model][metric],
                        "reference_bacc": scores[ref][metric],
                        "quality": used["quality"],
                        "used": used["physiology"],
                        "switch": model != ref,
                        "chosen": chosen,
                    }
        history.append((profile, values))


def _test(keys, labels, matched, sample):
    delta = matched.estimate
    effect = replay_stats.estimate(matched.contrast.iloc[0], delta, "pp")
    effect.update(
        dict(zip(keys, labels, strict=True)), sample=sample, visits=matched.visits.sum()
    )
    if "budget" in keys:
        budget = effect["budget"]
        new = 0 if effect["contrast"] == "previous" else (4 if budget == 6 else 6)
        effect.update(
            current_labels=new,
            previous_labels=budget - new,
            reference_labels=6 if effect["reference"] == "current6" else budget,
        )
    if len(delta) >= 3:
        effect.update(
            median=delta.median(),
            bacc=matched.bacc.mean(),
            reference_bacc=matched.reference_bacc.mean(),
            gain_10_n=(delta >= 10).sum(),
            loss_10_n=(delta <= -10).sum(),
            gain_10_pct=100 * (delta >= 10).mean(),
            loss_10_pct=100 * (delta <= -10).mean(),
        )
        if "panel" in keys:
            effect.update(
                profile_visits=matched.profile_visits.sum(),
                quality_visits=matched.quality_visits.sum(),
                profile_people=(matched.profile_visits > 0).sum(),
            )
            # A fallback that never used the additional inputs cannot test their value.
            if (effect["reference"] == "quality" and not effect["profile_visits"]) or (
                effect["reference"] == "history" and not effect["quality_visits"]
            ):
                effect.update(p=None, lo=None, hi=None, reason="fallback_only")
            if effect["reference"] in ("history", "quality"):
                switched = (matched.switches > 0).sum()
                effect.update(
                    switch_people=switched,
                    switch_pct=100 * matched.switches.sum() / matched.visits.sum(),
                )
                if not switched and not effect.get("reason"):
                    effect.update(p=None, lo=None, hi=None, reason="identical_choices")
    return effect


def _aggregate(records, keys):
    """Average visits inside each participant before paired inference."""
    if not records:
        return pd.DataFrame(), pd.DataFrame()
    df = pd.DataFrame(records)
    parts = [df]
    unflagged = df[(df["sample"] == "all") & df.unflagged]
    if len(unflagged) and not df.unflagged.all():
        parts.append(unflagged.assign(sample="no_report"))
    if df["sample"].eq("order_balanced").any():
        indices = ["person", "day", *keys]
        matched = df[df["sample"] == "order_balanced"][indices]
        original = df[df["sample"] == "all"].merge(matched, on=indices, validate="1:1")
        parts.append(original.assign(sample="order_matched"))
    people = (
        pd.concat(parts, ignore_index=True)
        .groupby(["person", "sample", *keys], as_index=False)
        .agg(
            bacc=("bacc", "mean"),
            reference_bacc=("reference_bacc", "mean"),
            visits=("bacc", "size"),
            profile_visits=("used", "sum"),
            quality_visits=("quality", "sum"),
            switches=("switch", "sum"),
        )
    )
    people["estimate"] = people.bacc - people.reference_bacc
    tests = []
    for sample, part in people.groupby("sample"):
        families = part.groupby("panel") if "panel" in keys else [("budget", part)]
        for family, group in families:
            rows = [
                _test(keys, labels, matched, sample)
                for labels, matched in group.groupby(keys)
            ]
            if family == "budget":
                rows.extend({"p": None} for _ in range(5 * len(FEATURES) - len(rows)))
            tests.extend(r for r in replay_stats.holm(rows, family) if "n" in r)
    return pd.DataFrame(tests), people


def summarize(visits, rows):
    """Pair archived scores by participant, visit and exact held-out trial order."""
    lookup = {(r["person"], r["day"]): r for r in rows}
    keys = {(v.person, v.day) for v in visits}
    if keys != lookup.keys() or len(keys) != len(visits) or len(keys) != len(rows):
        raise ValueError("Mismatched or duplicate visits")
    records = {name: [] for name in KEYS}
    decisions = []
    prior = defaultdict(list)
    histories = defaultdict(lambda: defaultdict(list))
    unflagged = defaultdict(lambda: True)
    for r in rows:
        unflagged[r["person"]] &= bool(
            r.get("report_known") and not r.get("reported", True)
        )

    for v in sorted(visits, key=lambda x: (x.person, x.day)):
        row = lookup[v.person, v.day]
        if (
            not np.array_equal(v.test, row["ids"])
            or np.any(np.diff(np.r_[v.early, v.test]) <= 0)
            or not np.array_equal(v.train, balanced(v.y, v.early, 3))
        ):
            raise ValueError("Invalid trial order or calibration")
        past = prior[v.person]
        scores = _scores(v, row, past)
        base = {"person": v.person, "day": v.day, "unflagged": unflagged[v.person]}
        if past:
            for pair in _budgets(v, past[-1], scores):
                records["label_budget"].append(
                    {**base, **pair, "quality": False, "used": False, "switch": False}
                )
        for pair in _policies(v, scores, histories[v.person]):
            chosen = pair.pop("chosen")
            if (pair["sample"], pair["contrast"], pair["reference"]) == (
                "all",
                "physiology",
                "quality",
            ):
                decisions.append(
                    {**base, **chosen, "panel": pair["panel"], "used": pair["used"]}
                )
            records["decoder_selection"].append({**base, **pair})
        past.append(v)

    tables, local = {}, []
    for name, keys in KEYS.items():
        tables[name], people = _aggregate(records[name], keys)
        if not people.empty:
            local.append(people.assign(table=name))
    if decisions:
        choices = pd.DataFrame(decisions)
        tables["private_choices"] = choices
        long = choices.melt(
            id_vars=["person", "panel"],
            value_vars=["history", "quality", "physiology"],
            var_name="rule",
            value_name="model",
        )
        tables["choices"] = long.groupby(
            ["panel", "rule", "model"], as_index=False
        ).agg(visits=("person", "size"), people=("person", "nunique"))
    return tables, pd.concat(local, ignore_index=True) if local else pd.DataFrame()
