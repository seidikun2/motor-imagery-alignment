"""Participant-level comparisons from common trial ledgers for calibration-v1."""

from collections import Counter

import calibration as cal
import native
import numpy as np
import pandas as pd
from prospective import BAR, TRAIN, verify
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statistics_eeg import compare

import results
from mi_alignment.replay_stats import holm

# Each family retains its original size if a comparator is unavailable.
FAMILIES = {
    "alignment": [("align", "center")],
    "calibration": [
        ("align", "fixed"),
        ("refit", "intercept"),
        ("refit", "align"),
        ("refit", "order"),
        ("fixed", "chance"),
    ],
    "models": [
        ("fbcsp", "refit"),
        ("eegnet", "refit"),
        ("cb", "refit"),
        ("cb", "cb_random"),
    ],
    "ranking": [
        ("align_auc", "center_auc", "AUC"),
        ("refit_auc", "intercept_auc", "AUC"),
    ],
    "geometry": [("cosine", "zero", "cosine"), ("aligned_cosine", "cosine", "cosine")],
    "sensitivity": [
        ("strict_align", "strict_center"),
        ("negative_align", "negative_center"),
    ],
    "forecast": [
        ("history_error", "extended_error", "pp"),
        ("history_error", "snr_error", "pp"),
        ("reliability_error", "extended_error", "pp"),
    ],
}
FEATURES = ["mu_snr_db", "mu_db", "beta_db", "repeat"]


def forecasts(g):
    """Lag predictors before forming complete transitions. Never bridge missing values."""
    out = []
    for person, history in g.groupby("person"):
        days = history.sort_values("day")
        if days.day.duplicated().any():
            raise ValueError("Duplicate day in participant history")
        previous = days.reindex(columns=["refit", *FEATURES]).shift()
        full = pd.concat(
            [previous, days.refit.rename("target"), days.day], axis=1
        ).dropna()
        for i in range(5, len(full)):
            day = full.iloc[i]
            row = {"person": person, "day": day.day}
            for label, cols in (
                ("history_error", ["refit"]),
                ("snr_error", ["refit", "mu_snr_db"]),
                ("reliability_error", ["refit", "repeat"]),
                ("extended_error", ["refit", *FEATURES]),
            ):
                x = full[cols].to_numpy()
                fit = make_pipeline(StandardScaler(), Ridge(alpha=1)).fit(
                    x[:i], full.target.iloc[:i]
                )
                row[label] = abs(day.target - fit.predict(x[i : i + 1])[0])
            out.append(row)
    return pd.DataFrame(
        out,
        columns=[
            "person",
            "day",
            "history_error",
            "snr_error",
            "reliability_error",
            "extended_error",
        ],
    )


def measurements(rows):
    scores, blocks, powers = [], [], []
    for row in rows:
        verify(row)
        keys = {name: row[name] for name in ("dataset", "person", "day")}
        stream = row["from_start"]
        scores.append(
            {
                **keys,
                "model": "from_start",
                "tests": len(stream["ids"]),
                **cal.metrics(stream["truth"], stream["score"]),
            }
        )
        if not row["scores"]:
            continue
        block = {
            **keys,
            "chance": 50.0,
            "zero": 0.0,
            "source_span": row["source_ids"][-1] + 1,
            "prefix_span": row["prefix"][-1] + 1,
            "test_n": len(row["ids"]),
            "calibration_s": row.get("calibration_s"),
        }
        for name, z in row["scores"].items():
            values = cal.metrics(row["truth"], z)
            scores.append({**keys, "model": name, "tests": len(row["ids"]), **values})
            block[name] = values["bacc"]
            block[name + "_auc"] = values["auc"]
        mask = np.asarray(row["strict"], bool)
        for name in ("align", "center"):
            if row["muscle"] == "negative":
                block["negative_" + name] = block[name]
            y = np.asarray(row["truth"])[mask]
            if row["strict_training"] and cal.enough(y):
                block["strict_" + name] = cal.metrics(
                    y, np.asarray(row["scores"][name])[mask]
                )["bacc"]
        for key, value in row["markers"].items():
            if isinstance(value, list):
                side, band = key.split("_")
                for channel, db in zip(native.CHANNELS, value, strict=True):
                    powers.append(
                        {
                            **keys,
                            "band": band,
                            "side": side,
                            "channel": channel,
                            "db": db,
                        }
                    )
            else:
                block[key] = value
        if not np.allclose(
            [block["center_auc"], block["intercept_auc"]],
            block["fixed_auc"],
            atol=1e-10,
            rtol=0,
        ):
            raise ValueError("Intercept adjustment changed within-block ranking")
        blocks.append(block)
    return pd.DataFrame(scores), pd.DataFrame(blocks), pd.DataFrame(powers)


def effects(blocks):
    estimates, individuals = [], []
    for site, group in blocks.groupby("dataset"):
        history = forecasts(group)
        g = group.merge(history, on=["person", "day"], how="left", validate="1:1")
        for family, pairs in FAMILIES.items():
            tests = []
            for pair in pairs:
                model, ref = pair[:2]
                result = compare(g, *pair)
                if result["n"] == 0:
                    continue
                diffs = g[model] - g[ref]
                per_person = diffs.dropna().groupby(g.person).mean()
                result.update(
                    dataset=site,
                    positive=int((per_person > 0).sum()),
                    negative=int((per_person < 0).sum()),
                    primary=site == BAR and family == "alignment",
                )
                tests.append(result)
                if family == "alignment":
                    for rank, delta in enumerate(
                        per_person.sort_values(ascending=False), 1
                    ):
                        individuals.append(
                            {
                                "dataset": site,
                                "rank": rank,
                                "align_minus_center_pp": delta,
                            }
                        )
            padding = [{"p": None} for _ in range(len(pairs) - len(tests))]
            holm(tests + padding, family)
            estimates.extend(tests)
    return pd.DataFrame(estimates), pd.DataFrame(individuals)


def summary(rows, records, counts, issues):
    tables = results.tables([], records, counts, issues)
    coverage = tables.pop("coverage").set_index("dataset")[
        ["found", "checked", "features_reused"]
    ]
    detail = []
    for site in counts:
        items = [r for r in rows if r["dataset"] == site]
        matched = [r for r in items if r["scores"]]
        eligibility = Counter(
            r.get("eligibility") for r in records if r["dataset"] == site
        )
        detail.append(
            {
                "dataset": site,
                "people": len({r["person"] for r in matched}),
                "full_day_blocks": len(items),
                "paired_blocks": len(matched),
                "test_trials": sum(len(r["truth"]) for r in matched),
                "no_earlier_source": eligibility["no_earlier_source"],
                "too_few_valid": eligibility["too_few_valid_trials"],
                "fbcsp_blocks": sum("fbcsp" in r["scores"] for r in matched),
                "eegnet_parameters": next(
                    (
                        r["eegnet_parameters"]
                        for r in matched
                        if "eegnet" in r["scores"]
                    ),
                    None,
                ),
                "eegnet_blocks": sum("eegnet" in r["scores"] for r in matched),
                "cb_blocks": sum("cb" in r["scores"] for r in matched),
                "models_reused": counts[site]["models_reused"],
            }
        )
    tables["coverage"] = coverage.reset_index().merge(
        pd.DataFrame(detail), on="dataset"
    )
    scores, blocks, power = measurements(rows)
    if not scores.empty:
        keys = ["dataset", "model"]
        per = scores.groupby([*keys, "person"]).mean(numeric_only=True)
        tables["performance"] = (
            per.groupby(keys)[["bacc", "auc", "recall0", "recall1", "constant"]]
            .mean()
            .join(
                scores.groupby(keys).agg(
                    n=("person", "nunique"),
                    blocks=("day", "size"),
                    tests=("tests", "sum"),
                )
            )
            .reset_index()
        )
    if not blocks.empty:
        tables["effects"], tables["individual"] = effects(blocks)
        blocks["calibration_s"] = pd.to_numeric(blocks["calibration_s"])
        tables["budgets"] = (
            blocks.groupby("dataset")
            .agg(
                median_source_span=("source_span", "median"),
                median_prefix_span=("prefix_span", "median"),
                max_prefix_span=("prefix_span", "max"),
                median_test_trials=("test_n", "median"),
                median_calibration_s=("calibration_s", "median"),
            )
            .reset_index()
        )
    if not power.empty:
        keys = ["dataset", "side", "band", "channel"]
        per = power.groupby([*keys, "person"]).db.mean()
        tables["physiology"] = (
            per.groupby(keys)
            .agg(["mean", "count"])
            .rename(columns={"mean": "change_db", "count": "n"})
            .reset_index()
        )
    return tables


def publish(root, identity, rows, records, counts, issues, questions):
    from calibration_figures import render

    data = summary(rows, records, counts, issues)
    data["questions"] = questions
    print(data["coverage"].to_string(index=False), flush=True)
    for problem in issues:
        print(problem["dataset"], problem["reason"], flush=True)
    results.archive(
        root,
        data,
        identity,
        rows,
        records,
        render,
        stem="calibration",
        pipeline="calibration-v1",
        scope="Q1–5, Q9",
        methods="Calibration.md",
    )
    tested = set(data["coverage"].query("paired_blocks>0").dataset)
    missing = (set(identity["tasks"]) & {TRAIN, BAR}) - tested
    if missing or not tested:
        print(
            "Incomplete calibration. Inspect coverage, status and issues.", flush=True
        )
        return 2
    return 0
