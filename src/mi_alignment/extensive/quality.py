"""Reanalyse a public study without opening raw recordings or training models."""

import argparse
import hashlib
import sys
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .. import replay_stats as stats
from ..replication import practice
from . import balanced, pipeline, quality_report, recordings
from . import quality_stats as qs
from . import representation as rep

ID = list(pipeline.ID)
TAG = "input_key"
MEASURES = [
    "beta_snr_db",
    "artifact_pct",
    "hand_count",
    "eeg_ptp_uv",
    "aux_rms_uv",
    "agreement",
]


def load(path):
    """Only accept the named public study and its original source/future split."""
    payload = recordings.public(path).read_bytes()
    with ZipFile(BytesIO(payload)) as archive:
        sheets = pd.read_excel(
            BytesIO(archive.read("Results.xlsx")),
            header=1,
            sheet_name=["Cohorts", "Visits", "Coverage"],
        )
    for frame in sheets.values():
        if not frame.dataset.isin(recordings.SOURCES).all():
            raise ValueError("Non-public dataset. Use mi_alignment.mi12 for leg imagery.")
    visits = sheets["Visits"]
    if (
        visits.duplicated(ID).any()
        or not visits.participant.str.fullmatch(r"P[0-9]{3}", na=False).all()
    ):
        raise ValueError("Duplicate visit or invalid participant code")
    if not visits.source.eq(visits.dataset.map(recordings.SOURCES)).all():
        raise ValueError("Source session differs from the public study")
    last = visits.dataset.map(dict(stieger=11, openbmi=2, bnci2a=2, zhou=7))
    if not visits.session.isin(range(1, 12)).all() or (visits.session > last).any():
        raise ValueError("Invalid session number")
    follow = visits.bacc.notna()
    for site, block in visits.groupby("dataset"):
        allowed = pipeline.targets(site, block.session)
        if not set(block.loc[block.bacc.notna(), "session"]) <= set(allowed):
            raise ValueError("Ineligible follow-up visit")
        counts = sheets["Cohorts"].loc[sheets["Cohorts"].dataset == site]
        replay = block.dropna(subset=["bacc"])
        if (
            len(counts) != 1
            or int(counts.iloc[0].replay_visits) != len(replay)
            or int(counts.iloc[0].replay_participants) != replay.participant.nunique()
        ):
            raise ValueError("Cohort and visit counts disagree")
    v = visits[follow | visits.session.eq(visits.source)].copy()
    if not follow.any() or not (v[["left_n", "right_n"]] > 0).all().all():
        raise ValueError("Expected complete hand counts and at least one follow-up")
    v["hand_count"] = 2 * v.left_n * v.right_n / (v.left_n + v.right_n)
    for column in (qs.MARKER, "aux_rms_uv", "agreement"):
        if column not in v:
            v[column] = np.nan
    keys = sheets["Coverage"].dropna(subset=[TAG])
    v = v.merge(keys[ID + [TAG]], on=ID, how="left", validate="one_to_one")
    if (
        v[TAG].duplicated().any()
        or not v[TAG].fillna("").str.fullmatch("[a-f0-9]{64}").all()
    ):
        raise ValueError("Missing or repeated recording keys")
    return v.sort_values(ID), hashlib.sha256(payload).hexdigest()


def people(visits):
    """Mean over future visits before ranks. Source and future controls stay separate."""
    src = visits[visits.session == visits.source].set_index("participant")
    targets = visits[visits.bacc.notna()].groupby("participant")
    if not set(targets.groups) <= set(src.index):
        raise ValueError("Missing source visit for a replay participant")
    out = src[[qs.MARKER, "source"]].join(
        src[MEASURES + ["split_bacc"]].add_prefix("source_")
    )
    out = out.join(targets[MEASURES].mean().add_prefix("future_"), how="inner")
    out["visits"] = targets.size()
    for key in qs.OUTCOMES:
        out[key] = targets[key].mean() if key in visits else np.nan
    return out.sort_index()


def cached(cache, r):
    """Cross-check ID, native measurements, class counts and split before reuse."""
    recordings.public(cache / (r.input_key + ".npz"))
    meta, a = pipeline.read(cache, r.input_key)
    row = meta["row"]
    x, y, f = a["x"], a["y"], a["first"]
    if (
        any(row[k] != getattr(r, k) for k in ID)
        or y.shape != (r.retained,)
        or x.shape != (len(y), 28)
        or f.dtype != bool
        or f.shape != y.shape
        or not np.isin(y, [1, 2, 3, 4]).all()
        or not np.isfinite(x).all()
        or not rep.valid(y, f)
        or np.any(f[1:] & ~f[:-1])
        or (y == 1).sum() != r.right_n
        or (y == 2).sum() != r.left_n
        or any(
            not np.isclose(
                np.nan if row.get(k) is None else row[k],
                getattr(r, k),
                equal_nan=True,
                rtol=1e-8,
            )
            for k in (
                qs.MARKER,
                "beta_snr_db",
                "artifact_pct",
                "eeg_ptp_uv",
                "aux_rms_uv",
                "split_bacc",
            )
        )
    ):
        raise ValueError("Study and recording cache disagree")
    metric = rep.hand_metrics(x, y, f)["agreement"]
    if not np.isclose(
        np.nan if metric is None else metric, r.agreement, equal_nan=True, rtol=1e-8
    ):
        raise ValueError("Cached trial split disagrees with the archive")
    seed = [
        stats.SEED,
        list(recordings.SOURCES).index(r.dataset),
        int(r.participant[1:]),
        int(r.session),
    ]
    draws, audit = balanced.sample(x, y, f, a["eeg_ptp_uv"], seed)
    use = np.ones(len(y), bool) if r.session == r.source else ~f
    original = practice.direction(x[use], y[use])
    return original, draws, audit


def trial_data(cache, block, audit, coverage):
    """Retain the same people, follow-ups and donor pool in both trial analyses."""
    arrays = {}
    rows = []
    for r in block.itertuples(index=False):
        original, draws, log = cached(cache, r)
        key = r.participant, r.session
        arrays[key] = (original[None, :], draws)
        log.update(
            dataset=r.dataset, participant=r.participant, session=r.session, used=False
        )
        audit.append(log)
        rows.append(log)
    eligible = block[
        [
            arrays[k][1] is not None
            for k in zip(block.participant, block.session, strict=True)
        ]
    ]
    src = eligible[eligible.session == eligible.source].set_index("participant")
    ends = eligible.dropna(subset=["bacc"]).groupby("participant").session.apply(list)
    ids = sorted(set(src.index) & set(ends.index))
    for log in rows:
        log["used"] = (
            len(ids) >= 3 and log["participant"] in ids and log["status"] == "OK"
        )
    coverage.update(
        balanced_n=len(ids), balanced_visits=sum(len(ends.loc[i]) for i in ids)
    )
    if len(ids) < 3:
        return
    frame = people(eligible[eligible.participant.isin(ids)])
    for j, name in enumerate(("Same visits", "Balanced")):
        source = np.stack([arrays[p, src.at[p, "source"]][j] for p in ids])
        future = [np.stack([arrays[p, d][j] for d in ends.loc[p]]) for p in ids]
        measures = balanced.geometry(source, future)
        yield name, frame.assign(**measures), source, future


def correlations(tables, site, data, design, models, draws):
    tables["Participants"].extend(
        dict(dataset=site, design=design, **r)
        for r in data.reset_index().to_dict("records")
    )
    for key in qs.OUTCOMES:
        for model in models:
            if model == "Quality + auxiliary" and data.source_aux_rms_uv.isna().all():
                continue
            tables["Associations"].append(
                dict(
                    dataset=site,
                    design=design,
                    **qs.association(data, key, model, draws=draws),
                )
            )


def analyse(visits, cache=None, *, draws=stats.PERMUTATIONS):
    tables = {
        key: []
        for key in (
            "Associations",
            "Geometry",
            "Participants",
            "Eligibility",
            "Cohorts",
        )
    }
    for site, block in visits.groupby("dataset", sort=False):
        frame = people(block)
        if frame.empty:
            continue
        print(
            f"{site} · {len(frame)} people · {frame.visits.sum()} later visits",
            flush=True,
        )
        coverage = dict(
            dataset=site,
            people=len(frame),
            visits=int(frame.visits.sum()),
            balanced_n=None,
            balanced_visits=None,
            status="Archive only",
        )
        tables["Cohorts"].append(coverage)
        coverage.update({k: frame[k].mean() for k in qs.OUTCOMES})
        correlations(tables, site, frame, "Archive", qs.MODELS, draws)
        if cache is not None:
            coverage.update(
                status="Too few eligible people", balanced_n=0, balanced_visits=0
            )
            reference = None
            for name, data, source, future in trial_data(
                cache, block, tables["Eligibility"], coverage
            ):
                coverage.update(status="OK")
                correlations(
                    tables,
                    site,
                    data,
                    name,
                    ("Unadjusted", "Quality", "Quality + agreement"),
                    draws,
                )
                rows, reference = qs.geometry_tests(source, future, data, reference)
                tables["Geometry"].extend(
                    dict(dataset=site, design=name, test_family="Mean geometry", **r)
                    for r in rows
                )
    for key, family in (("Associations", "model"), ("Geometry", "test_family")):
        rows = tables[key]
        for design, model in sorted({(r["design"], r[family]) for r in rows}):
            group = [r for r in rows if r["design"] == design and r[family] == model]
            size = len(recordings.SOURCES) * len(qs.OUTCOMES)
            stats.holm(
                group + [{"p": None} for _ in range(size - len(group))],
                f"{design} / {model}",
            )
    return tables


def run(report, cache, output):
    report = recordings.public(report)
    output = recordings.public(output)
    if output.suffix.lower() != ".zip" or output.resolve() == report.resolve():
        raise ValueError("Choose a separate output ZIP")
    if cache is not None:
        cache = recordings.public(cache)
        if not cache.is_dir():
            raise ValueError(
                "Missing extensive.parts. Restore the matching cache or use --summary-only for archive associations."
            )
    visits, digest = load(report)
    with threadpool_limits(limits=1):
        tables = analyse(visits, cache)
    tables["Run"] = [
        dict(
            input_sha256=digest,
            seed=stats.SEED,
            summary_only=cache is None,
            code_sha256=pipeline.source_hash(
                sys.modules[__name__], qs, balanced, quality_report
            ),
        )
    ]
    quality_report.publish(output, tables, summary=cache is None)
    print(f"Saved · {output}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("results/extensive.zip"),
        help="Public study archive",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cache", type=Path, help="Matching extensive.parts directory")
    group.add_argument(
        "--summary-only",
        action="store_true",
        help="Archive associations only. Do not read trial caches.",
    )
    parser.add_argument("--output", type=Path, help="Default next to the study archive")
    args = parser.parse_args(argv)
    folder = args.report.parent
    cache = None if args.summary_only else args.cache or folder / "extensive.parts"
    output = args.output or folder / (
        "quality-summary.zip" if args.summary_only else "quality.zip"
    )
    try:
        run(args.report, cache, output)
    except (ValueError, KeyError, BadZipFile, OSError, EOFError) as exc:
        parser.error(f"{exc}. Check the extensive archive and its matching cache.")


if __name__ == "__main__":
    main()
