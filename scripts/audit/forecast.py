"""Reproduce the two forecasting analyses from archived visit tables.

Run python forecast.py INPUT_DIRECTORY. Only aggregate outputs are saved.
"""

import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

OUT = Path.cwd()
SITES = {
    "stieger": ("Stieger", [7, 9, 11]),
    "openbmi": ("OpenBMI", [2]),
    "bnci2a": ("BCI IV 2a", [2]),
    "zhou": ("Zhou", [6, 7]),
}
TASKS = {"BarTrn1": "MI-12 bar", "Trn1": "MI-12 training"}
EXTRA = {
    "Performance": [],
    "Physiology": ["mu", "beta"],
    "Cosine": ["cosine"],
    "Combined": ["mu", "beta", "cosine"],
}
KEY = ["task", "person", "day"]


def load(root, archive, sheets):
    (filename,) = root.rglob(archive + ".zip")
    with ZipFile(filename) as z:
        return pd.read_excel(
            BytesIO(z.read("Results.xlsx")), sheet_name=sheets, header=1
        )


def statistics(x, rng, y=None):
    """Sign flips for participant effects or permutations for Spearman correlations."""
    x = np.asarray(x, float)
    n = len(x)
    ix = rng.integers(n, size=(10000, n))
    if y is None:
        estimate = x.mean()
        boots = x[ix].mean(1)
        if n <= 15:
            signs = 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1) - 1
            offset = 0
        else:
            signs = rng.integers(0, 2, (49999, n), dtype=np.int8) * 2 - 1
            offset = 1
        null = signs @ x / n
    else:

        def ranks(z):
            r = rankdata(z, axis=-1)
            r -= r.mean(axis=-1, keepdims=True)
            with np.errstate(invalid="ignore"):
                return r / np.linalg.norm(r, axis=-1, keepdims=True)

        y = np.asarray(y, float)
        a, b = ranks(x), ranks(y)
        estimate = a @ b
        boots = (ranks(x[ix]) * ranks(y[ix])).sum(1)
        # Large batches give more stable estimates close to a correction threshold.
        exceed = 0
        limit = abs(estimate) - 1e-10
        for size in [25000] * 79 + [24999]:
            null = rng.permuted(np.broadcast_to(b, (size, n)), axis=1) @ a
            exceed += np.count_nonzero(np.abs(null) >= limit)
        lo, hi = np.nanquantile(boots, [0.025, 0.975])
        return {"estimate": estimate, "lo": lo, "hi": hi, "p": (1 + exceed) / 2000000}
    assert np.isfinite(estimate)
    lo, hi = np.nanquantile(boots, [0.025, 0.975])
    p = (offset + (np.abs(null) >= abs(estimate) - 1e-10).sum()) / (len(null) + offset)
    return {"estimate": estimate, "lo": lo, "hi": hi, "p": p}


def hand_rows(data):
    """Keep initial predictors distinct from later outcomes."""
    rows = []
    for site, (name, follow) in SITES.items():
        d = (
            data.loc[data.dataset.eq(site)]
            .drop(columns=["bacc"])
            .rename(
                columns={
                    "agreement": "cosine",
                    "split_bacc": "bacc",
                    "cursor_pct": "cursor",
                }
            )
            .copy()
        )
        assert not d.duplicated(["participant", "session"]).any()
        for band in ["mu", "beta"]:
            d[band] = (d[band + "_db"] + d[band + "_second_db"]) / 2
        features = ["bacc", "mu", "beta", "cosine"]
        outcomes = ["bacc", "cosine", "beta"] + (
            ["cursor"] if site == "stieger" else []
        )
        first = d[d.session == 1].set_index("participant")[features]
        future = d[d.session.isin(follow)].groupby("participant")[outcomes]
        assert future.count().eq(len(follow)).all().all()
        f = first.join(future.mean().add_prefix("future_"), how="outer").sort_index()
        assert not f.isna().any().any()
        rows.append(f.assign(dataset=name, visits=len(follow)))
    return pd.concat(rows, ignore_index=True).rename(columns={"future_bacc": "target"})


def correlations(h, rng):
    rows = []
    for site, z in h.groupby("dataset", sort=False):
        pairs = [
            (p, out)
            for out in (
                ["target", "future_cursor"] if site == "Stieger" else ["target"]
            )
            for p in ["bacc", "mu", "beta", "cosine"]
        ]
        for x, y in pairs + [("cosine", "future_beta"), ("beta", "future_cosine")]:
            rows.append(
                dict(
                    dataset=site,
                    people=len(z),
                    predictor=x,
                    outcome="future_bacc" if y == "target" else y,
                    **statistics(z[x], rng, z[y]),
                )
            )
    return pd.DataFrame(rows)


def leg_rows(blocks, trials):
    """Pair adjacent eligible blocks before removing missing predictors."""
    d = blocks[blocks.status == "OK"].copy().sort_values(KEY)
    assert not d.duplicated(KEY).any()
    assert not trials.duplicated(KEY + ["trial"]).any()
    assert d.groupby("person").flagged.nunique().max() == 1
    # Recreate archived BACC, then score the same predictions with equal parity weights.
    t = trials[trials.phase == "late"].copy()
    assert t.task_pred.isin([0, 1]).all() and t.leg.isin([0, 1]).all()
    t["correct"] = t.leg.eq(t.task_pred) * 100
    t["odd"] = t.trial % 2
    raw = t.groupby(KEY + ["leg"]).correct.mean().groupby(level=KEY).mean()
    cell = t.groupby(KEY + ["leg", "odd"]).correct.mean().unstack(["leg", "odd"])
    d = d.set_index(KEY)
    assert d.index.equals(raw.index)
    np.testing.assert_allclose(d.task_pct, raw, rtol=0, atol=1e-8)
    d["parity"] = cell.dropna().mean(axis=1)
    d = d.reset_index().rename(columns={"task_pct": "bacc"})
    for band in ["mu", "beta"]:
        d[band] = -d["early_" + band + "_db"]
    groups = d.groupby(["task", "person"])
    d["history"] = groups.bacc.transform(lambda x: x.expanding().mean())
    d["target"] = groups.bacc.shift(-1)
    d["future_parity"] = groups.parity.shift(-1)
    d["next_day"] = groups.day.shift(-1)
    d["dataset"] = d.task.map(TASKS)
    return d.dropna(subset=["target", "mu", "beta", "cosine", "bacc", "history"])


def predict(train, test, history):
    """Forecast later BACC. These regressions never predict trial labels."""
    result = pd.DataFrame(index=test.index)
    result["Mean"] = test.history if "history" in history else train.target.mean()
    for model, extra in EXTRA.items():
        cols = history + extra
        fit = make_pipeline(StandardScaler(), Ridge(alpha=10))
        x = train[cols].to_numpy()
        fit.fit(x, train.target.to_numpy())
        result[model] = fit.predict(test[cols].to_numpy()).clip(0, 100)
    return result


def forecast_hands(h):
    rows = []
    for name in h.dataset.unique():
        test = h[h.dataset == name]
        train = h[h.dataset != name]
        pred = predict(train, test, ["bacc"])
        rows.append(pred.assign(dataset=name, person=test.index, target=test.target))
    return pd.concat(rows)


def forecast_legs(d):
    rows = []
    for _, g in d.groupby(["task", "person"]):
        assert g.day.is_monotonic_increasing and (g.day < g.next_day).all()
        for j in range(8, len(g)):
            train, test = g.iloc[:j], g.iloc[j : j + 1]
            assert train.next_day.max() <= test.day.iloc[0]
            preds = predict(train, test, ["bacc", "history"])
            rows.append(
                test[["dataset", "person", "flagged", "target", "future_parity"]].join(
                    preds
                )
            )
    return pd.concat(rows)


def evaluate(hands, legs, rng):
    summaries, results = [], []

    def compare(df, label="Main", target="target"):
        for name, g in df.groupby("dataset", sort=False):
            scores = g[["Mean", *EXTRA]].sub(g[target], axis=0).abs()
            by_person = scores.groupby(g.person).mean()
            base = {
                "sample": label,
                "dataset": name,
                "people": len(by_person),
                "forecasts": len(g),
            }
            summaries.append(dict(**base, **by_person.mean().to_dict()))
            comparisons = [("Performance", "Combined")]
            if label == "Main":
                comparisons += [
                    ("Performance", "Physiology"),
                    ("Performance", "Cosine"),
                    ("Mean", "Combined"),
                ]
            for ref, full in comparisons:
                delta = by_person[ref] - by_person[full]
                results.append(
                    dict(
                        **base,
                        reference=ref,
                        model=full,
                        improved=int((delta > 0).sum()),
                        **statistics(delta, rng),
                    )
                )

    compare(hands)
    compare(legs)
    compare(legs[~legs.flagged], "No reported use")
    matched = legs.dropna(subset=["future_parity"])
    compare(matched, "All cells present")
    compare(matched, "Equal parity", "future_parity")
    result = pd.DataFrame(results)
    result["family"] = np.where(result["sample"] == "Main", "Forecast", "Sensitivity")
    return pd.DataFrame(summaries), result


def main(root):
    rng = np.random.default_rng(20260705)
    h = hand_rows(load(root, "extensive", ["Visits"])["Visits"])
    data = load(root, "mi12-within", ["Blocks", "Trials"])
    d = leg_rows(data["Blocks"], data["Trials"])
    associations = correlations(h, rng)
    associations["family"] = "Associations"
    summary, effects = evaluate(forecast_hands(h), forecast_legs(d), rng)
    for frame in [effects, associations]:
        frame["p_holm"] = frame.groupby("family").p.transform(
            lambda p: multipletests(p, method="holm")[1]
        )
    summary.to_csv(OUT / "errors.csv", index=False)
    effects.to_csv(OUT / "effect.csv", index=False)
    associations.to_csv(OUT / "associations.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print(
        effects.query("model=='Combined' and reference=='Performance'")
        .round(4)
        .to_string(index=False)
    )
    print(
        associations.query("predictor in ['beta','cosine']")
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
