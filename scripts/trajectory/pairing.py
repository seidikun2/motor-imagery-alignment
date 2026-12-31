"""Reconstruct MI-12 calibration order and optional recorded scores in memory."""

from io import BytesIO
from math import inf, isfinite
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pandas as pd

from mi_alignment.comparison import mi12


def inventory(root, catalog):
    """Use every Trn and BarTrn in the WAP study roster, including repeats."""
    rows = []
    for r in catalog.itertuples():
        if r.cohort != "study" or r.task not in {"Trn", "BarTrn"}:
            continue
        rows.append(
            {
                "subject": r.subject,
                "date": None if pd.isna(r.date) else r.date.date().isoformat(),
                "task": r.type,
                "path": root / r.relpath,
                "conflict": bool(r.inventory_issue) or pd.isna(r.date),
            }
        )
    return rows


def _time(value):
    return value if value is not None and isfinite(value) else inf


def _last_complete(trains, start):
    """Unknown completeness can change the choice only after the last known complete run."""
    if start == inf:
        return None, "unknown_bar_time"
    prior = []
    for row in trains:
        if row.get("complete") is False:
            continue
        a, b = _time(row.get("start")), _time(row.get("end"))
        if a == inf:
            return None, "unknown_train_time"
        if a > start:
            continue
        if b == inf or b <= a:
            return None, "unknown_train_time"
        if b >= start:
            return None, "train_bar_overlap"
        prior.append(row)
    if not prior:
        return None, "no_prior_complete_train"
    prior.sort(key=lambda r: r["start"])
    last = prior[-1]
    if any(r["end"] >= last["start"] for r in prior[:-1]):
        return None, "ambiguous_train_order"
    if last.get("complete") is not True:
        return None, "unknown_train_completeness"
    return last, "ok"


def select(rows):
    """Select by acquisition times and protocol completeness before signal QC."""
    rows = list(rows)
    if len({(r["subject"], r["date"]) for r in rows}) > 1:
        raise ValueError("Expected one participant and calendar date")
    trains = [r for r in rows if r["task"].startswith("Trn")]
    bars = [r for r in rows if r["task"].startswith("BarTrn")]
    bars.sort(key=lambda r: _time(r.get("start")))
    return [(bar, *_last_complete(trains, _time(bar.get("start")))) for bar in bars]


def _dates(private, codes):
    """Check day offsets against the full roster as in mi12.workflow.inventory."""
    keys = ["person", "day"]
    local = pd.read_csv(
        private,
        usecols=[*keys, "status", "task", "subject", "date"],
        dtype=str,
        keep_default_na=False,
    )
    local["date"] = pd.to_datetime(
        local.date, format="ISO8601", errors="coerce"
    ).dt.normalize()
    local["day"] = pd.to_numeric(local.day, errors="coerce")
    first = local.groupby("subject").date.transform("min")
    ok = local.status.eq("OK")
    dates = local.loc[ok, [*keys, "subject", "date"]].drop_duplicates()
    if (
        dates.isna().any().any()
        or set(dates.subject.str.strip().str.upper()) != set(codes)
        or not local.day[ok].eq((local.date - first).dt.days[ok]).all()
        or dates.duplicated(keys).any()
        or dates.duplicated(["subject", "date"]).any()
    ):
        raise ValueError("Inconsistent private MI-12 date roster")
    # Even rejected bars make a date-level score ambiguous.
    bars = local.loc[local.task.str.startswith("BarTrn")].set_index(keys)
    repeated = bars.index[bars.index.duplicated()]
    return dates.set_index(keys).drop(repeated, errors="ignore").reset_index()


def behavior(results):
    """Return recorded BarTrn percentages by date for a verified local roster.

    The caller must also require exactly one BarTrn in the current WAP inventory.
    """
    results = Path(results)
    codes = mi12.reported_codes(results)
    if not codes:
        return {}
    report = results / "mi12-relative.zip"
    keys = ["person", "day"]
    try:
        dates = _dates(report.with_suffix(".parts") / "private-audit.csv", codes)
        with ZipFile(report) as archive:
            scores = pd.read_excel(
                BytesIO(archive.read("Results.xlsx")),
                sheet_name="Behavior",
                header=1,
                usecols=[*keys, "bartrn_score_pct"],
            )
        scores["day"] = pd.to_numeric(scores.day, errors="coerce")
        pct = pd.to_numeric(scores.bartrn_score_pct, errors="coerce")
        unique = ~scores.duplicated(keys, keep=False)
        matched = dates.merge(
            scores[unique & pct.between(0, 100)], on=keys, validate="1:1"
        )
        return {
            (row.subject, row.date.date().isoformat()): float(row.bartrn_score_pct)
            for row in matched.itertuples()
        }
    except (OSError, EOFError, BadZipFile, KeyError, TypeError, ValueError):
        return {}
