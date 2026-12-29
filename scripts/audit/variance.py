"""Training PCA evidence, with a separate optional diagnostic on local EEG.

Use the same dataset and path arguments as --study. The diagnostic uses all
retained early trials (at least three per class), no classifier or test data.
"""

import hashlib
import os
import sys
from copy import copy
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

SCOPE = "diagnostic_early"
PROFILE = "OAS 8-30 Hz"
SOURCE = "Local comparison inputs"
COLUMNS = [
    "dataset",
    "task",
    "scope",
    "session",
    "profile",
    "features",
    "k",
    "median_k",
    "people",
    "visits",
    "mean_pct",
    "median_pct",
    "q25_pct",
    "q75_pct",
    "source",
]


def _summary(
    dataset,
    task,
    scope,
    session,
    profile,
    features,
    source,
    people,
    pct,
    *,
    k=None,
    adaptive=None,
):
    """Normalize per fit upstream. Average visits within people before aggregation."""
    values = np.asarray(pct, float)
    if (
        pd.isna(people).any()
        or not np.isfinite(values).all()
        or np.any(np.diff(values, axis=1) < -1e-8)
        or values.min() < 0
        or values.max() > 100 + 1e-8
    ):
        raise ValueError("Invalid cumulative variance percentages")
    m = pd.DataFrame(values, index=np.asarray(people)).groupby(level=0).mean()
    if k is None:
        k = np.arange(1, values.shape[1] + 1)
    return pd.DataFrame(
        {
            "dataset": dataset,
            "task": task,
            "scope": scope,
            "session": session,
            "profile": profile,
            "features": features,
            "k": k,
            "median_k": k if adaptive is None else np.median(adaptive),
            "people": len(m),
            "visits": len(values),
            "mean_pct": m.mean(),
            "median_pct": m.median(),
            "q25_pct": m.quantile(0.25),
            "q75_pct": m.quantile(0.75),
            "source": source,
        },
        columns=COLUMNS,
    )


def _cumulative(eigenvalues):
    """Use numeric component order so variance_10 follows variance_9."""
    a = np.asarray(eigenvalues, float)
    total = a.sum(axis=1, keepdims=True)
    if (
        not np.isfinite(a).all()
        or np.any(a < 0)
        or np.any(total <= 0)
        or np.any(np.diff(a, axis=1) > 0)
    ):
        raise ValueError("Expected complete descending eigenvalues with positive total")
    curve = np.minimum(100.0, 100 * np.cumsum(a, axis=1) / total)
    curve[:, -1] = 100
    return curve


def _geometry(g):
    from tables import SITES

    if g.duplicated(["dataset", "participant", "session", "task", "phase"]).any():
        raise ValueError("Repeated geometry fit")
    cols = [f"variance_{j}" for j in range(1, 29)]
    for (site, task, phase), d in g.groupby(["dataset", "task", "phase"]):
        eig = d[cols].to_numpy(float)
        curve = _cumulative(eig)
        # Check every archived spectrum against the independently stored ratio.
        ratio = eig.sum(axis=1) ** 2 / (eig**2).sum(axis=1)
        if not np.allclose(ratio, d.participation_ratio, atol=1e-8, rtol=0):
            raise ValueError("Eigenvalues disagree with archived participation ratio")
        yield _summary(
            SITES[site],
            task,
            "first_half",
            "all",
            phase,
            28,
            "extensive / B Geometry",
            d.participant,
            curve,
        )


def _templates(visits):
    from tables import SITES

    # Every target visit repeats the same source PCA. Keep each fit only once.
    keys = ["dataset", "participant", "source"]
    cols = [
        "full_dims",
        "pca3_dims",
        "pca3_variance_pct",
        "pca90_dims",
        "pca90_variance_pct",
    ]
    x = visits[keys + cols].drop_duplicates()
    if (
        x.duplicated(keys).any()
        or not x.full_dims.eq(28).all()
        or not x.pca3_dims.eq(3).all()
        or not x.pca90_dims.between(2, 28).all()
        or not x.pca90_variance_pct.ge(90 - 1e-8).all()
    ):
        raise ValueError("Conflicting or invalid source PCA")
    for (site, day), d in x.groupby(["dataset", "source"]):
        for model in ("pca3", "pca90"):
            yield _summary(
                SITES[site],
                "Hands",
                "source_session",
                f"S{day}",
                model.upper(),
                28,
                "templates-farabbi / Visits",
                d.participant,
                d[[model + "_variance_pct"]],
                k=[3 if model == "pca3" else np.nan],
                adaptive=d[model + "_dims"],
            )


def _stieger(root):
    """PCA of standardized, training-referenced tangents, one fit per source."""
    from mi_alignment.study import PIPELINES

    with ZipFile(root / "report.zip") as z:
        base = pd.read_csv(z.open("stieger/visits.csv"))
    with ZipFile(root / "overnight.zip") as z:
        within = pd.read_csv(z.open("within.csv"))
        transfer = pd.read_csv(
            z.open("transfer.csv"),
            usecols=[
                "participant",
                "source",
                "task",
                "profile",
                "k",
                "retained",
                "full_dim",
            ],
            low_memory=False,
        )

    channels = base.sensors.str.split().str.len()
    if channels.nunique() != 1:
        raise ValueError("Inconsistent Stieger channel counts")
    n = int(channels.iloc[0])
    width = n * (n + 1) // 2
    visits = base.melt(
        id_vars=["participant", "session"],
        value_vars=["retained_pca4", "retained_pca8", "retained_pca16"],
        var_name="k",
        value_name="retained",
    )
    visits["k"] = visits.k.str.removeprefix("retained_pca")
    visits["profile"] = "5-35"
    visits["archive"] = "report / stieger/visits.csv"
    within["archive"] = "overnight / within.csv"
    early = pd.concat([visits, within], ignore_index=True).assign(task="LR")
    transfer = transfer.rename(columns={"source": "session"})
    # LR-to-2D uses the same LR source. Targets, budgets and classifiers never
    # create extra training sets.
    transfer["task"] = transfer.task.replace({"LR_to_2D_LR": "LR"})
    transfer["archive"] = "overnight / transfer.csv"
    for scope, rows in (("first_3_runs", early), ("source_runs", transfer)):
        d = rows[rows.retained.notna() & rows.k.ne("full")].copy()
        d["k"] = d.k.astype(int)
        keys = ["participant", "session", "task", "profile", "k"]
        x = d.drop_duplicates(keys + ["retained"])
        if x.duplicated(keys).any():
            raise ValueError("Conflicting repeated Stieger PCA fits")
        for (day, task, profile, archive), part in x.groupby(
            ["session", "task", "profile", "archive"]
        ):
            width_all = width * len(PIPELINES[profile])
            if "full_dim" in part and not part.full_dim.eq(width_all).all():
                raise ValueError("Inconsistent Stieger feature dimensions")
            p = part.pivot(index="participant", columns="k", values="retained")
            yield _summary(
                "Stieger",
                task,
                scope,
                f"S{day}",
                profile,
                width_all,
                archive,
                p.index,
                p * 100,
                k=p.columns.to_numpy(),
            )


def archived(root):
    """Return only cumulative values recoverable from the staged exports."""
    from tables import read

    parts = [
        *_geometry(read(root, "extensive", "B Geometry")),
        *_templates(read(root, "templates-farabbi", "Visits")),
        *_stieger(root),
    ]
    return pd.concat(parts).sort_values(
        ["scope", "dataset", "task", "profile", "session", "k"], ignore_index=True
    )


def _design(site):
    if site.startswith("mi12_"):
        return "Legs", 105
    return ("Legs", 45) if site in ("zuo", "imu") else ("Hands", 28)


def _early(data):
    """Single-second task epochs at 200 Hz, QC fitted on early data exclusively."""
    from mi_alignment.comparison import features

    first = np.asarray(data["first"])
    if (
        first.dtype != bool
        or first.ndim != 1
        or first.all()
        or first.sum() < 6
        or np.any(first[1:] & ~first[:-1])
    ):
        raise ValueError("Invalid acquisition split")
    signals = {
        name: data[name][first]
        for name in ("eeg", "cue", "start0", "start500")
        if name in data
    }
    y = data["y"][first]
    if not np.isin(y, (0, 1)).all() or signals["eeg"].shape[-1] != 200:
        raise ValueError("Invalid early trial data")
    keep, _, _ = features.quality(signals, np.ones(len(y), bool))
    if min(np.bincount(y[keep], minlength=2)) < 3:
        raise ValueError("Insufficient calibration data")
    epochs = np.ascontiguousarray(signals["eeg"][keep], dtype=float)
    x = features.tangent(features.covariance(features.spatial(epochs)))
    # Unscaled, centered tangent coordinates. A short block contributes
    # structural zeros past its rank, never unobserved positive eigenvalues.
    s = np.linalg.svd(x - x.mean(axis=0), compute_uv=False)
    eigen = np.pad(s**2, (0, x.shape[1] - len(s)))
    return hashlib.sha256(epochs).digest(), _cumulative(eigen[None, :])[0]


def diagnostic(args):
    """Reuse local readers and original splits. Do not pool tasks or participants."""
    from tables import SITES

    from mi_alignment.comparison import sources

    args = copy(args)
    args.models = ()
    jobs, _, _, _ = sources.inventory(args)
    out = []
    for site in args.datasets:
        task, width = _design(site)
        seen, people, curves = set(), [], []
        items = jobs.get(site, [])
        for person, _, _, _, load in items:
            try:
                key, curve = _early(load())
            except sources.ERRORS:
                continue
            if key in seen:
                continue
            if len(curve) != width:
                raise ValueError("Unexpected feature count")
            seen.add(key)
            people.append(person)
            curves.append(curve)
        print(f"{SITES[site]} · {len(curves)}/{len(items)} training blocks")
        if curves:
            out.append(
                _summary(
                    SITES[site],
                    task,
                    SCOPE,
                    "all",
                    PROFILE,
                    width,
                    SOURCE,
                    people,
                    curves,
                )
            )
    if not out:
        raise ValueError("No eligible local training blocks. Check --study inputs.")
    return pd.concat(out, ignore_index=True)


def validate_diagnostic(path: Path) -> pd.DataFrame:
    """Accept only complete monotonic spectra with fixed aggregate fields."""
    from tables import SITES

    x = pd.read_csv(path)
    if (
        list(x.columns) != COLUMNS
        or x.empty
        or not isinstance(x.index, pd.RangeIndex)
        or x.isna().any().any()
        or not x.dataset.isin(SITES.values()).all()
    ):
        raise ValueError("Unexpected spectrum schema or dataset")
    for site, label in SITES.items():
        d = x[x.dataset == label]
        if d.empty:
            continue
        task, n = _design(site)
        expected = {
            "task": task,
            "scope": SCOPE,
            "session": "all",
            "profile": PROFILE,
            "features": n,
            "source": SOURCE,
        }
        if any(not d[key].eq(value).all() for key, value in expected.items()):
            raise ValueError("Invalid diagnostic design")
        k = np.arange(1, n + 1)
        if not (np.array_equal(d.k, k) and np.array_equal(d.median_k, k)):
            raise ValueError("Incomplete or duplicate spectrum")
        counts = d[["people", "visits"]].to_numpy(float)
        pct = d[["mean_pct", "q25_pct", "median_pct", "q75_pct"]].to_numpy(float)
        if (
            not np.isfinite(counts).all()
            or np.any(counts < 1)
            or np.any(counts % 1)
            or np.any(counts[:, 0] > counts[:, 1])
            or np.any(counts != counts[0])
            or not np.isfinite(pct).all()
            or np.any(pct < 0)
            or np.any(pct > 100 + 1e-8)
            or np.any(np.diff(pct, axis=0) < -1e-8)
            or np.any(np.diff(pct[:, 1:], axis=1) < -1e-8)
            or not np.allclose(pct[-1], 100, rtol=0, atol=1e-8)
        ):
            raise ValueError("Invalid counts or cumulative percentages")
    return x


def main():
    from mi_alignment.comparison.__main__ import arguments

    os.umask(0o077)
    args = arguments(sys.argv[1:])
    target = args.results / "variance.csv"
    if target.exists():
        raise SystemExit("Move the previous variance.csv before running again.")
    try:
        with threadpool_limits(limits=1):
            data = diagnostic(args)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    target.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(target, index=False, mode="x")
    print("Saved variance.csv in the selected results directory.")


if __name__ == "__main__":
    main()
