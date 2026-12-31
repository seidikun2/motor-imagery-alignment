"""One private record, equal weighting of days and participants, fixed test families."""

import sys
from collections import Counter
from pathlib import Path

import archive_check
import experiment
import numpy as np
import pandas as pd
import profiles
from quality import DATASET, WAP_FIELDS
from statistics_eeg import compare

import results
from mi_alignment.replay_stats import _interval, estimate, holm

DECODERS = ("refit", "svm", "fbcsp", "eegnet12", "eegnet60")
SESSION_MODELS = (
    *DECODERS,
    *(f"prefix{n}" for n in experiment.PREFIXES),
    "frozen_side",
    "phase",
    "paired_side",
    "command",
    "miss",
    "wrong",
    "fixation_calls",
    "task_calls",
    "frozen_phase",
    "frozen_command",
    "recorded_pct",
    "all_opportunities_pct",
    "strict_refit",
    "absolute_refit",
    "negative_refit",
    "no_review_refit",
)
HISTORICAL = (
    *DECODERS,
    "archived_eegnet",
    "cb",
    "cb_random",
    "h10_center",
    "h10_align",
    "h10_fixed",
    "local_phase",
    "local_command",
    "local_side",
    "frozen_side",
    "frozen_phase",
    "frozen_command",
    *(f"h{n}_refit" for n in experiment.HISTORY[1:]),
)
KEYS = ["dataset", "person", "day"]


def _plan(session):
    plans = {
        "models": [
            ("refit", "chance"),
            ("svm", "refit"),
            ("fbcsp", "refit"),
            ("eegnet60", "refit"),
            ("eegnet60", "eegnet12"),
        ],
        "controls": [("joint", "order"), ("order", "chance")],
    }
    if session:
        plans["calibration"] = [("refit", f"prefix{n}") for n in experiment.PREFIXES]
        plans["control"] = [("phase", "chance"), ("refit", "frozen_side")]
        return plans
    plans["history"] = [
        (f"h{n}_refit", ref)
        for n in experiment.HISTORY[1:]
        for ref in ("refit", f"spread{n}_refit")
    ]
    plans["adaptation"] = [
        ("h10_align", "h10_center"),
        ("h10_align", "h10_fixed"),
        ("refit", "h10_fixed"),
    ]
    plans["calibration"] = [
        (f"p{n}_{m}", f"p{n}_reference_{m}")
        for n in experiment.PREFIXES[1:]
        for m in ("refit", "align", "center")
    ]
    plans["capacity"] = [
        ("h40_eegnet60", "h40_eegnet12"),
        ("h40_eegnet60", "h40_refit"),
        ("h40_fbcsp", "h40_refit"),
        ("h40_svm", "h40_refit"),
        ("cb", "cb_random"),
        ("cb", "refit"),
    ]
    plans["control"] = [
        ("local_side", "frozen_side"),
        ("local_phase", "frozen_phase"),
        ("local_command", "frozen_command"),
    ]
    plans["controls"] += [
        (key + "_joint", key + "_order") for key in ("parity", "strict", "negative")
    ]
    plans["context"] = [("bar_cosine", "train_cosine")]
    return plans


def _performance(site, g, model):
    rows = g if model not in g else g.dropna(subset=[model])
    if model not in rows:
        rows = g.iloc[:0].assign(**{model: np.nan})
    person = rows.groupby(["person", "day"])[model].mean().groupby(level=0).mean()
    denom = "tests"
    if model == "all_opportunities_pct":
        denom = "raw_opportunities"
    elif model == "recorded_pct":
        denom = None
    elif model in (
        "phase",
        "command",
        "miss",
        "wrong",
        "paired_side",
        "fixation_calls",
        "task_calls",
        "frozen_phase",
        "frozen_command",
        "local_phase",
        "local_command",
        "local_side",
    ) or (site != DATASET and model == "frozen_side"):
        denom = "phase_pairs"
    tests = rows[denom].sum() if denom and denom in rows else None
    return {
        "dataset": site,
        "model": model,
        "n": len(person),
        "blocks": len(rows),
        "dates": rows.groupby(["person", "day"]).ngroups,
        "tests": tests,
        "mean": person.mean(),
        **(
            _interval(person.to_numpy())
            if len(person) >= 3
            else {"lo": None, "hi": None}
        ),
    }


def _effects(site, g):
    g = g.assign(chance=50.0)
    for family, plan in _plan(site == DATASET).items():
        tests = []
        for method, ref in plan:
            matched = g.reindex(columns=["person", "day", method, ref]).dropna()
            if site != DATASET and family == "control" and "control_day" in g:
                matched = matched.loc[matched.day > g.loc[matched.index, "control_day"]]
            dates = matched.groupby(["person", "day"], as_index=False)[
                [method, ref]
            ].mean()
            row = compare(dates, method, ref, "cosine" if family == "context" else "pp")
            count = "tests"
            prefix = method.split("_", 1)[0]
            if method == "phase" or method.startswith("local_"):
                count = "phase_pairs"
            elif prefix in ("p12", "p16", "p32"):
                count = prefix + "_tests"
            elif prefix in ("negative", "strict", "parity"):
                count = prefix + "_n"
            trial_n = (
                4 * len(matched)
                if family == "context"
                else int(g.loc[matched.index, count].sum())
                if count in g
                else 0
            )
            row.update(
                dataset=site, dates=len(dates), blocks=len(matched), tests=trial_n
            )
            tests.append(row)
        yield from holm(tests, family)


def _same_day(frame):
    """Trn-only measures and held-out BarTrn decoding on the same eligible dates."""
    rows = []
    for a, b in [
        (m, "refit") for m in ("mu_db", "beta_db", "crossnobis", "dispersion", "repeat")
    ] + [("refit", "recorded_pct")]:
        values = []
        blocks = 0
        matched = frame.reindex(columns=[*KEYS, a, b]).dropna()
        days = matched.groupby(KEYS, as_index=False)[[a, b]].mean()
        for _, group in days.groupby("person"):
            r, n = profiles._within(group, (a, b), lag=0)
            if np.isfinite(r):
                values.append(r)
                blocks += n
        effect = estimate(a, values, "rho")
        effect.update(reference=b, blocks=blocks, dataset=DATASET)
        rows.append(effect)
    return pd.DataFrame(holm(rows, "same_day"))


def _qc(records):
    """Export a closed set of nonidentifying fields, including excluded recordings."""
    fields = [
        "series",
        "visit",
        "run",
        "task",
        "selected_run",
        "status",
        "pair",
        "bar",
        "selected",
        "retention_bacc",
        "native_status",
        "complete",
        "raw_cues",
        "left",
        "right",
        "valid",
        "common_windows",
        "left_retained",
        "right_retained",
        "fixation_pairs",
        "cue_pairs",
        "strict_retained",
        "samples_at_limits",
        "samples_outside_limits",
        "header",
        "channels",
        "sfreq_hz",
        *("wap_" + k for k in WAP_FIELDS),
    ]
    rows = records[records.dataset == DATASET].reindex(columns=fields)
    if rows.empty:
        return {}
    rows = rows.copy()
    rows["tested"] = rows.pair.eq("tested")
    # Define thirds before exclusions, so recent quality loss remains visible.
    n = rows.groupby("series").visit.transform("max")
    rows["third"] = ((rows.visit - 1) * 3 / n).fillna(-1).astype(int) + 1
    rows["checked"] = rows.status.eq("checked")
    rows["bar_block"] = rows.task.str.startswith("BarTrn")
    rows["tested_raw"] = rows.raw_cues.where(rows.tested)
    rows["tested_kept"] = (rows.left_retained + rows.right_retained).where(rows.tested)
    rows["bar_p95_uv"] = rows.wap_task_max_ptp_p95_uv.where(rows.bar_block)
    rows["absolute_retained_pct"] = (
        100 * rows.wap_absolute_kept / rows.raw_cues.where(rows.raw_cues > 0)
    ).where(rows.bar_block)
    rows["strict_retained_pct"] = (
        100 * rows.strict_retained / rows.raw_cues.where(rows.raw_cues > 0)
    ).where(rows.bar_block)
    rows["unknown_cues"] = rows.raw_cues.isna()
    rows["screened_bar"] = (
        rows.pair.isin(["tested", "insufficient_bar_per_side"])
        & rows.retention_bacc.notna()
    )
    summary = rows.groupby(["series", "third"], as_index=False).agg(
        files=("task", "size"),
        checked=("checked", "sum"),
        unknown_cues=("unknown_cues", "sum"),
        screened_bar=("screened_bar", "sum"),
        bar_blocks=("bar_block", "sum"),
        tested=("tested", "sum"),
        bar_amplitude_n=("bar_p95_uv", "count"),
        bar_p95_uv=("bar_p95_uv", "median"),
        bar_absolute_median_pct=("absolute_retained_pct", "median"),
        bar_strict_median_pct=("strict_retained_pct", "median"),
        tested_raw=("tested_raw", "sum"),
        tested_kept=("tested_kept", "sum"),
    )
    summary.loc[summary.tested == 0, ["tested_raw", "tested_kept"]] = np.nan
    return {"mi12_qc": rows, "qc_over_time": summary}


def tables(rows, records, counts, issues):
    coverage, status = [], []
    for site, events in counts.items():
        inputs = [r for r in records if r["dataset"] == site]
        selected = [r for r in rows if r["dataset"] == site and "refit" in r]
        coverage.append(
            {
                "dataset": site,
                "found": len(inputs),
                "checked": sum(r["status"] == "checked" for r in inputs),
                "people": len({r["person"] for r in selected}),
                "blocks": len(selected),
                "dates": len({(r["person"], r["day"]) for r in selected}),
                "tests": sum(r["tests"] for r in selected),
                **{
                    name: events[name]
                    for name in (
                        "reused",
                        "wap_reused",
                        "phase_reused",
                        "network_requests",
                        "network_fits",
                        "network_reused",
                    )
                },
            }
        )
        for field in (
            "status",
            "pair",
            "eligibility",
            "phase_error",
            "muscle_report",
            "wap_status",
            "native_status",
            "matched_ledger",
        ):
            values = Counter(r[field] for r in inputs if field in r)
            status.extend(
                {"dataset": site, "field": field, "value": str(k), "blocks": v}
                for k, v in sorted(values.items())
            )
        for key, n in events.items():
            if key not in coverage[-1]:
                status.append(
                    {"dataset": site, "field": "model", "value": key, "blocks": n}
                )
    data = {
        "coverage": pd.DataFrame(coverage),
        "status": pd.DataFrame(status),
        "issues": pd.DataFrame(issues),
    }
    if records:
        inputs = pd.DataFrame(records)
        inputs["series"] = inputs.groupby("dataset").person.transform(
            lambda s: pd.factorize(s, sort=True)[0] + 1
        )
        inputs["visit"] = (
            inputs.day.where(inputs.day >= 0)
            .groupby([inputs.dataset, inputs.person])
            .rank(method="dense")
        )
        data.update(_qc(inputs))
        relaxed = (
            inputs[
                inputs.dataset.eq(DATASET)
                & inputs.pair.isin(["tested", "insufficient_bar_per_side"])
            ].dropna(subset=["retention_bacc"])
            if "retention_bacc" in inputs
            else pd.DataFrame()
        )
        if not relaxed.empty:
            relaxed = relaxed.assign(
                tests=relaxed.left_retained + relaxed.right_retained
            )
            data["retention_check"] = pd.DataFrame(
                [_performance(DATASET, relaxed, "retention_bacc")]
            )
    if rows:
        index = inputs[[*KEYS, "series", "visit"]].drop_duplicates()
        frame = pd.DataFrame(rows).merge(index, on=KEYS, validate="m:1")
        frame = frame.sort_values(KEYS, kind="stable")
        effects, performance = [], []
        for site, g in frame.groupby("dataset"):
            models = SESSION_MODELS if site == DATASET else HISTORICAL
            performance.extend(
                _performance(site, g, m)
                for m in models
                if (m in g and g[m].notna().any())
                or (site == DATASET and m.endswith("_refit"))
            )
            effects.extend(_effects(site, g))
        data["performance"] = pd.DataFrame(performance)
        for key, control in (("effects", False), ("controls", True)):
            data[key] = pd.DataFrame(
                [r for r in effects if (r["family"] == "controls") == control]
            )
        # Average repeated eligible BarTrn blocks first. Every date contributes once.
        if "refit" in frame:
            days = (
                frame.dropna(subset=["refit"])
                .groupby(KEYS, as_index=False)
                .mean(numeric_only=True)
            )
            if len(days):
                if "phase_pairs" in days:
                    days["phase_pairs"] = (
                        frame.dropna(subset=["refit"])
                        .groupby(KEYS)["phase_pairs"]
                        .sum(min_count=1)
                        .to_numpy()
                    )
                days = days.rename(
                    columns={
                        "train_n": "mean_trials_per_fit",
                        "training_pairs": "mean_pairs_per_fit",
                    }
                )
                days["block"] = days.groupby(["dataset", "person"]).cumcount() + 1
                days["series"] = days.series.astype(int)
                data.update(profiles.summarize(days))
                main = frame[frame.dataset == DATASET]
                if not main.empty:
                    data["same_day"] = _same_day(main)
                fields = [
                    "dataset",
                    "series",
                    "visit",
                    "block",
                    "mean_trials_per_fit",
                    "mean_pairs_per_fit",
                    "previous_trn_cosine",
                    "gap_days",
                    "phase_pairs",
                    *DECODERS,
                    *profiles.MARKERS,
                    "mu_right_minus_left_db",
                    "beta_right_minus_left_db",
                    "frozen_side",
                    "phase",
                    "command",
                    "frozen_phase",
                    "frozen_command",
                    "recorded_pct",
                ]
                data["trajectories"] = days.reindex(columns=fields).dropna(
                    axis=1, how="all"
                )
        public = frame.select_dtypes(include="number").drop(
            columns=["person", "day", "control_day", "context_day"], errors="ignore"
        )
        data["blocks"] = pd.concat([frame[["dataset"]], public], axis=1)
    return {key: v for key, v in data.items() if not v.empty}


def publish(root, identity, rows, records, counts, issues, render):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audit"))
    from questions import trajectory_questions

    data = {
        "questions": trajectory_questions(),
        **tables(rows, records, counts, issues),
    }
    primary = DATASET in counts
    success = any(
        "refit" in row and (not primary or row["dataset"] == DATASET) for row in rows
    )
    archive = results.archive(
        root,
        data,
        identity,
        rows,
        records,
        render,
        stem="trajectory",
        pipeline="trajectory-v1",
        scope="Q1–Q5, Q8–Q9",
        methods="../trajectory/Methods.md",
    )
    archive_check.confirm(archive)
    if not success:
        print(
            "No eligible primary tests. Check coverage, status, mi12_qc and issues in Results.xlsx."
        )
        return 2
    return 0
