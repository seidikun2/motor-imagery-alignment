"""Archived UBM probes. Preserve the original pairing, intervals and test families."""

import json
import re
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pandas as pd

_SITES = {
    "stieger": "S5 to S7+",
    "openbmi": "S1 to S2+",
    "bnci2a": "S1 to S2+",
    "zhou": "S1 to S2+",
}
_DESIGNS = ("LOSO", "Previous_to_Trn", "Trn_to_Bar")
_WINDOWS = ("cue", "start0", "start250", "start500")
_SIZE = r"(xtiny|tiny|small|base)-"
_MODEL = re.compile(
    rf"(?:PSD-LR|OAS-TS-LR|{_SIZE}(?:pretrained|random-(?:mean|[0-9]{{1,10}})))"
)
_EFFECT = {"estimate": "estimate_pp", "lo": "lo_pp", "hi": "hi_pp"}


def _numbers(frame, columns):
    """Keep only named numeric fields, including when a source has private metadata."""
    return frame.reindex(columns=columns.split()).apply(pd.to_numeric, errors="coerce")


def _public(archive):
    sheets = pd.read_excel(
        BytesIO(archive.read("Results.xlsx")),
        header=1,
        sheet_name=["D Comparisons", "D Runtime", "D Settings"],
    )
    x = sheets["D Comparisons"]
    x = x[
        x.dataset.isin(_SITES)
        & x["size"].isin(["tiny", "xtiny"])
        & x.contrast.isin(["Frozen", "Tuned"])
        & x.reference.isin(["Beta", "Broadband", "Random", "Frozen"])
        & x.unit.eq("pp")
    ]
    effects = (
        _numbers(
            x, "n estimate lo hi p_holm mean reference_mean gain_10pp_pct loss_10pp_pct"
        )
        .rename(
            columns={
                **_EFFECT,
                "n": "people",
                "mean": "bacc_pct",
                "reference_mean": "reference_bacc_pct",
            }
        )
        .assign(
            dataset=x.dataset,
            design=x.dataset.map(_SITES),
            window="Cue +2 to +3 s",
            comparison="paired",
            size=x["size"],
            model=x.contrast,
            reference=x.reference,
        )
    )
    effects = effects[effects.people.ge(3) & effects.estimate_pp.notna()]

    # Each time includes all five probes, including block-3 adaptation during training.
    runtime = sheets["D Runtime"]
    scored = runtime[runtime.status.eq("Scored")].drop_duplicates(
        ["dataset", "size", "participant"]
    )
    keys = ["dataset", "size"]
    timing = _numbers(scored, "train_seconds test_seconds epochs").groupby(
        [scored[k] for k in keys]
    )
    costs = timing.median().rename(
        columns={"train_seconds": "train_s", "test_seconds": "test_s"}
    )
    costs["people"] = timing.size()
    settings = sheets["D Settings"]
    settings = settings[
        settings.parameter.isin(
            ["depth", "width", "features", "layer", "encoder_parameters"]
        )
    ]
    specs = settings.pivot(index="size", columns="parameter", values="value").apply(
        pd.to_numeric, errors="coerce"
    )
    costs = (
        effects[keys]
        .drop_duplicates()
        .merge(costs.reset_index(), on=keys)
        .merge(specs, on="size", how="left")
    )
    costs["scope"] = "Median per person, five probes"
    return {"effects": effects, "costs": costs}


def _raw(archive, summary):
    """Original Round 4 stores fractions. Its review extract already uses percent and pp."""
    config = summary["config"]
    if config["dataset"] != "MI-12":
        raise ValueError("Unexpected dataset")
    frames = []
    for kind in ("group", "paired", "timing"):
        with archive.open(f"{kind}.csv") as stream:
            frames.append(
                pd.read_csv(stream)
                .assign(contrast=kind)
                .rename(columns={"comparator": "reference"})
            )
    data = pd.concat(frames, ignore_index=True).rename(
        columns={
            "score": "estimate",
            "ci_low": "lo",
            "ci_high": "hi",
            "n": "people",
            "n_days": "days",
        }
    )
    data[list(_EFFECT)] = _numbers(data, "estimate lo hi") * 100
    data["unit"] = data.contrast.map(
        {"group": "percent", "paired": "pp", "timing": "pp"}
    )
    blocks = summary["blocks"]
    summary.update(
        failed_models=len(summary["failures"]),
        fit_errors=sum(b["errors"] for b in blocks.values()),
        read_errors=sum(q["session_errors"] for q in summary["quality"].values()),
        seeds=len(config["seeds"]),
        channels=len(config["channels"]),
        layer=config["layer"],
    )
    costs = []
    for key, block in blocks.items():
        window, _, model = key.partition("/")
        if window in _WINDOWS and _MODEL.fullmatch(model):
            costs.append(
                {
                    **block["cost"],
                    **block["status"],
                    "window": window,
                    "model": model,
                    "load_s": block["load_s"],
                    "layer": config["layer"] if block["status"] else None,
                }
            )
    costs = pd.DataFrame(costs)
    if not costs.empty:
        numeric = _numbers(
            costs,
            "layer depth width features encoder_parameters load_s extraction_s ms_per_trial seconds",
        )
        costs = numeric.assign(
            dataset="MI-12",
            window=costs.window,
            model=costs.model,
            size=costs.model.str.extract(_SIZE, expand=False),
            scope="All designs per model and window",
        )
    return data, costs


def _round4(archive):
    if "aggregate.csv" in archive.namelist():
        summary = json.loads(archive.read("coverage.json"))
        with archive.open("aggregate.csv") as stream:
            x = pd.read_csv(stream, keep_default_na=False)
        costs = pd.DataFrame()
    else:
        summary = json.loads(archive.read("summary.json"))
        x, costs = _raw(archive, summary)

    coverage = _numbers(
        pd.DataFrame([summary]),
        "people common_trials completed total failed_models fit_errors read_errors seeds channels layer",
    )
    coverage = coverage.rename(columns={"fit_errors": "evaluation_errors"})
    coverage["dataset"] = "MI-12"
    errors = coverage[["evaluation_errors", "failed_models", "read_errors"]]
    coverage["complete"] = coverage.completed.eq(coverage.total) & errors.eq(0).all(
        axis=1
    )
    x = x[
        x.experiment.isin(_DESIGNS)
        & x.window.isin(_WINDOWS)
        & x.model.str.fullmatch(_MODEL, na=False)
    ]
    rows = _numbers(x, "people days estimate lo hi").assign(
        dataset="MI-12",
        design=x.experiment,
        window=x.window,
        model=x.model,
        size=x.model.str.extract(_SIZE, expand=False),
    )
    valid = rows.people.ge(3) & rows.estimate.notna()
    group = valid & x.contrast.eq("group") & x.unit.eq("percent")
    paired = x.contrast.eq("paired") & x.reference.str.fullmatch(_MODEL, na=False)
    timing = x.contrast.eq("timing") & x.reference.isin(["cue", "start0"])
    keep = valid & (paired | timing) & x.unit.eq("pp")
    effects = (
        rows[keep]
        .rename(columns=_EFFECT)
        .assign(comparison=x.contrast, reference=x.reference, p_holm=float("nan"))
    )
    accuracy = rows[group].rename(
        columns={"estimate": "bacc_pct", "lo": "lo_pct", "hi": "hi_pct"}
    )
    return {
        "effects": effects,
        "accuracy": accuracy,
        "costs": costs,
        "coverage": coverage,
    }


def archived(results: Path, foundation: Path) -> dict[str, pd.DataFrame]:
    """Select one Round 4 run by paired coverage. Never pool runs or refit models."""
    other = foundation / "results"
    candidates = sorted((other / "MI-12-round4").glob("*/report.zip"), reverse=True)
    candidates.extend(folder / "MI12-round4-review.zip" for folder in (results, other))
    public, best, rank = {}, {}, (0, 0)
    for path in [results / "extensive.zip", *candidates]:
        try:
            with ZipFile(path) as archive:
                if path.name == "extensive.zip":
                    public = _public(archive)
                    continue
                run = _round4(archive)
            effects = run["effects"]
            paired = effects[effects.comparison.eq("paired")]
            score = (len(paired), paired.days.sum())
            if score > rank:
                best, rank = run, score
        except (OSError, BadZipFile, ValueError, KeyError, TypeError, AttributeError):
            continue
    tables = {}
    for key in ("effects", "accuracy", "costs", "coverage"):
        frames = [
            run[key] for run in (public, best) if key in run and not run[key].empty
        ]
        if frames:
            table = pd.concat(frames, ignore_index=True)
            fields = "dataset design window comparison size model reference scope people days"
            first = [field for field in fields.split() if field in table]
            tables[f"encoder_{key}"] = table[
                first + [c for c in table if c not in first]
            ]
    return tables
