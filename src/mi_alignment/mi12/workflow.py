"""Resumable MI-12 extraction. Paths, dates and the identity key stay on the local disk."""

import json
import secrets
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

from .. import checkpoints, mechanisms
from . import analysis, recordings

TASKS = analysis.TASKS
PRIVATE = ["subject", "date", "relpath", "error", "fingerprint", "cache"]


def version(wap, config):
    paths = [
        Path(recordings.__file__),
        Path(mechanisms.__file__),
        *sorted((wap / "wap").glob("*.py")),
    ]
    code = [sha256(p.read_bytes()).hexdigest() for p in paths]
    return checkpoints.digest([checkpoints.software_hash(code), config])


def eligibility(row):
    if row.cohort != "study" or row.type not in TASKS:
        return "Other cohort or block"
    if row.inventory_issue or pd.isna(row.date):
        return "Check identity or date"
    return "Pending"


def inventory(catalog, directory):
    """Use only the WAP study roster. Each identifier is specific to the local cache."""
    key = directory / "private.key"
    if not key.exists():
        key.write_bytes(secrets.token_bytes(32))
    salt = key.read_bytes()
    frame = catalog[["subject", "date", "relpath"]].copy()
    frame["record"] = np.arange(1, len(frame) + 1)
    frame["person"] = frame.subject.map(
        lambda s: "P" + sha256(salt + s.encode()).hexdigest()[:10]
    )
    frame["day"] = (frame.date - frame.groupby("subject").date.transform("min")).dt.days
    frame["task"] = catalog.type.where(catalog.type.isin(TASKS), "Other")
    frame["status"] = catalog.apply(eligibility, axis=1)
    return frame


def process_one(path, config, directory, source_id):
    """Commit a complete feature file atomically. Exceptions are retried on the next run."""
    info = path.stat()
    key = checkpoints.digest([source_id, str(path), info.st_size, info.st_mtime_ns])
    target = directory / f"{key}.npz"
    if target.is_file():
        try:
            with np.load(target, allow_pickle=False) as cache:
                meta = json.loads(cache["meta"].item())
                if meta["status"] == "OK":
                    keys = ["x", "cue", "y"]
                    if meta.get("hf_available"):
                        keys.append("hf")
                    if config.get("_mi12_relative"):
                        keys.append("full_cov")
                    if np.isinf(cache["erd"]).any() or not all(
                        np.isfinite(cache[k]).all() for k in keys
                    ):
                        raise ValueError("Invalid cached EEG features")
                return dict(meta, cache=target)
        except (ValueError, KeyError, BadZipFile, OSError, EOFError):
            pass
    meta, features = recordings.process(path, config)
    with TemporaryDirectory(dir=directory) as tmp:
        part = Path(tmp) / "data.npz"
        np.savez(part, meta=json.dumps(meta), **features)
        part.replace(target)
    return dict(meta, cache=target)


def quarantine(audit):
    """Quarantine both sides of any collision. Never choose a file by its outcome."""
    if "fingerprint" in audit:
        duplicate = audit.fingerprint.notna() & audit.fingerprint.duplicated(keep=False)
        audit.loc[duplicate, "status"] = "Repeated EEG"
    keys = ["person", "day", "task"]
    conflict = audit.duplicated(keys, keep=False)
    audit.loc[conflict & audit.status.eq("OK"), "status"] = (
        "Multiple files for day and task"
    )


def totals(audit):
    """Count original and robust acceptance before file-level quarantine."""
    fields = [
        "timed",
        "integrity_reject",
        "absolute_amplitude_reject",
        "relative_amplitude_reject",
        "absolute_kept",
        "relative_kept",
        "both_kept",
        "task_above_200uv",
        "cue_above_200uv",
        "task_native_flat",
        "cue_native_flat",
        "task_flat",
        "cue_flat",
        "task_bad_or_nonfinite",
        "cue_bad_or_nonfinite",
        "task_relative_outlier",
        "cue_relative_outlier",
    ]
    rows = audit[audit.task.isin(TASKS)].reindex(
        columns=["task", *fields], fill_value=0
    )
    return rows.groupby("task").sum().astype(int).reset_index()


def _preview(index):
    """One file per person and task, selected by date alone before reading EEG."""
    candidates = index[index.status.eq("Pending")].sort_values("day")
    if len(candidates) < 100:
        return index.iloc[:0]
    groups = candidates.groupby(["person", "task"])
    return candidates[groups.cumcount() == groups.day.transform("size") // 2]


def scan(catalog, root, config, directory, source_id, *, continue_after_check=False):
    directory.mkdir(parents=True, exist_ok=True)
    index = inventory(catalog, directory)
    preview = _preview(index) if config.get("_mi12_relative") else index.iloc[:0]
    order = pd.concat([preview, index.drop(preview.index)])
    rows = []
    for i, row in enumerate(order.to_dict("records"), 1):
        if row["status"] == "Pending":
            try:
                row.update(
                    process_one(root / row["relpath"], config, directory, source_id)
                )
            except (
                OSError,
                ValueError,
                RuntimeError,
                EOFError,
                IndexError,
                OverflowError,
                TypeError,
                KeyError,
                AssertionError,
            ) as exc:
                # One malformed GDF must not discard an overnight run. Keep details local.
                row.update(
                    status="Read or QC error",
                    error=f"{type(exc).__name__} {exc}",
                    error_class=type(exc).__name__
                    if type(exc).__module__ == "builtins"
                    else "Other",
                )

        rows.append(row)
        if i == len(preview):
            sample = pd.DataFrame(rows)
            print("Early check before file exclusions", flush=True)
            print(totals(sample).set_index("task").T.to_string(), flush=True)
            # Avoid repeating a whole drive scan in the event of complete signal loss.
            if (
                not sample.status.eq("OK").any()
                and len(sample) >= 10
                and not continue_after_check
            ):
                sample.to_csv(directory / "private-preview.csv", index=False)
                print(sample.status.value_counts().to_string(), flush=True)
                raise ValueError(
                    "No usable files in the early check. Inspect the counts before using --continue-after-check."
                )
        if i == 1 or i % 25 == 0 or i == len(index):
            passed = sum(r["status"] == "OK" for r in rows)
            print(
                f"{i}/{len(index)} files checked · {passed} usable before quarantine",
                flush=True,
            )
    audit = pd.DataFrame(rows).sort_values("record").reset_index(drop=True)
    quarantine(audit)
    audit.to_csv(directory / "private-audit.csv", index=False)
    return audit


def _visit(r, data):
    return analysis.Visit(
        r.person,
        int(r.day),
        r.task,
        data["x"],
        data["y"],
        data["cue"],
        data["erd"],
        data.get("hf"),
        data.get("full_cov"),
    )


def visits(audit):
    for r in audit[audit.status.eq("OK")].itertuples():
        with np.load(r.cache, allow_pickle=False) as data:
            yield _visit(r, data)


def relative_index(report):
    """Match the post-quarantine roster to its local cache, including initial days."""
    directory = report.with_suffix(".parts")
    private = directory / "private-audit.csv"
    if not report.is_file() or not private.is_file():
        raise ValueError(
            "Keep the relative QC ZIP and its matching .parts directory together."
        )
    keys = ["person", "day", "task"]
    link = ["record", *keys]
    with (
        ZipFile(report) as archive,
        pd.ExcelFile(BytesIO(archive.read("Results.xlsx"))) as book,
    ):
        sheets = ["Run", "Audit", "Visits", "Review"]
        if "Baseline" in book.sheet_names:
            sheets.append("Baseline")
        tables = pd.read_excel(book, sheet_name=sheets, header=1)
    run = tables["Run"].iloc[0]
    if run.analysis != "Relative QC sensitivity" or run.covariance != "OAS / trace":
        raise ValueError(
            "Expected the MI-12 relative QC report with trace normalization."
        )
    audit = tables["Audit"].query("status == 'OK'")
    # Visits.status describes across-day transfer eligibility, not signal quality.
    visits = tables["Visits"]
    review = tables["Review"][["person", "flagged"]]
    order = tables["Baseline"].person.tolist() if "Baseline" in tables else []

    local = pd.read_csv(private, usecols=[*link, "status", "fingerprint", "cache"])
    local = local[local.status.eq("OK")]
    index = (
        local.merge(
            audit[[*link, "hf_available", "attention_pairs"]], on=link, validate="1:1"
        )
        .merge(visits, on=keys, validate="1:1")
        .merge(review, on="person", validate="m:1")
    )
    if not (
        0 < len(index) == len(visits) == len(audit) == len(local)
        and index.record.is_unique
        and index.record.notna().all()
        and index.flagged.isin([True, False]).all()
        and index.fingerprint.notna().all()
        and index.fingerprint.is_unique
        and index.cache.notna().all()
    ):
        raise ValueError(
            "The relative report and private audit do not match. Check the original pair."
        )
    index["flagged"] = index.flagged.astype(bool)
    # Keep participant numbers stable across private comparisons without exporting the key.
    ids = dict.fromkeys(order + sorted(index.person.unique()))
    index["person"] = index.person.map(
        {key: f"P{i:02}" for i, key in enumerate(ids, 1)}
    )
    index["cache"] = index.cache.map(lambda name: directory / Path(name).name)
    return index.sort_values(["person", "day", "task"]), run.feature_version


def cached_visit(r):
    """Fail closed on stale, incomplete or incompatible trial arrays."""
    try:
        if r.cache.suffix != ".npz" or r.cache.is_symlink():
            raise ValueError
        with np.load(r.cache, allow_pickle=False) as data:
            meta = json.loads(data["meta"].item())
            v = _visit(r, data)
        markers = analysis._markers(v.x, v.y, v.erd)
        if (
            meta["status"] == "OK"
            and meta["fingerprint"] == r.fingerprint
            and v.full_cov is not None
            and (v.hf is not None) == r.hf_available
            and np.isfinite(v.erd).all(axis=1).sum() == r.attention_pairs
            and analysis._counts(v.y) == (r.left_n, r.right_n)
            and analysis._counts(v.y[analysis.PREFIX :]) == (r.left_test, r.right_test)
            and np.allclose(
                [analysis.agreement(v), *markers.values()],
                [r.agreement, *[getattr(r, k) for k in markers]],
                equal_nan=True,
                atol=1e-8,
                rtol=1e-8,
            )
        ):
            return v
    except (ValueError, KeyError, TypeError, BadZipFile, OSError, EOFError):
        pass
    raise ValueError(
        f"Missing or inconsistent cache for record {r.record}. Check the original .parts directory."
    )


def behavior(config, audit):
    """Only unambiguous date-level matches. These recorded scores never train a model."""
    from wap.behavioral import load_behavioral

    scores, _ = load_behavioral(config)
    if scores.empty:
        return pd.DataFrame(), "No score workbook"
    keys = ["subject", "date"]
    scores = scores[~scores.duplicated(keys, keep=False) & scores.issue.eq("")].copy()
    dates = audit.loc[audit.status.eq("OK"), keys + ["person", "day"]].drop_duplicates()
    match = dates.merge(scores, on=keys, validate="one_to_one")
    out = match[["person", "day"]].copy()
    for task in ("trn", "bartrn"):
        out[task + "_score_pct"] = match["recorded_" + task + "_score"] * 100
    out["tactile"] = match.tactile_condition.where(
        match.tactile_condition.isin(["ON", "OFF", "FAULT"]), "Unknown"
    )
    return out, f"{len(out)} unique participant-days matched"
