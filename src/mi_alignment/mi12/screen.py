"""Descriptive early screening only. No classification here approves a donor.

Thresholds are operational and unvalidated. High-frequency decoding warrants
inspection, but cannot establish a muscular origin. Retain all participants in
the main estimates and report the effect of known exclusions separately.
"""

import numpy as np
import pandas as pd

KEYS = ["person", "day", "task"]
MEASURES = ["fixed_pct", "fixed_cos", "fixed_cue_pct", "hf_pct", "mu_db", "beta_db"]
COUNTS = ["n_bacc", "n_cos", "n_cue", "n_hf", "n_mu", "n_beta"]
SCORES = ["fixed_pct", "recent_pct", "aligned_pct", "update_pp", "center_pp"]
SUMMARY = ["task", "sample", "n", *SCORES, "update_gains10", "center_gains10"]


def _review(person, days, flagged):
    values = days.reindex(columns=MEASURES).astype(float)
    values = values.where(np.isfinite(values))
    means, counts = values.mean(), values.count()
    bacc = int(values.fixed_pct.gt(50).sum())
    cosine = int(values.fixed_cos.gt(0).sum())
    mu = int(values.mu_db.lt(0).sum())
    beta = int(values.beta_db.lt(0).sum())
    hf = int(values.hf_pct.gt(50).sum())
    complete = counts[MEASURES[:4]].min() == 5
    pending = not complete or max(counts.mu_db, counts.beta_db) < 4
    above = means.fixed_pct > means.fixed_cue_pct and means.fixed_pct > means.hf_pct
    if flagged:
        status = "Flagged exclusion"
    elif pending:
        status = "Pending data"
    elif hf >= 4:
        status = "Check HF"
    elif min(bacc, cosine, max(mu, beta)) >= 4 and above:
        status = "Manual review"
    else:
        status = "Criteria unmet"
    return {
        "person": person,
        "flagged": flagged,
        "status": status,
        "pending": pending,
        "hf_review": hf >= 4,
        "n": len(days),
        "first_day": days.day.min(),
        "cutoff_day": days.day.max() if len(days) == 5 else np.nan,
        **means.to_dict(),
        **dict(zip(COUNTS, counts, strict=True)),
        "bacc_above50": bacc,
        "cos_positive": cosine,
        "mu_suppressed": mu,
        "beta_suppressed": beta,
        "hf_above50": hf,
        "above_controls": above if complete else None,
    }


def _sensitivity(people, flagged):
    if people.duplicated(["person", "task"]).any():
        raise ValueError("Expected one row per person and task")
    for task, group in people.groupby("task"):
        keep = group[~group.person.isin(flagged)]
        for sample, rows in [("All", group), ("Unflagged", keep)]:
            yield {
                "task": task,
                "sample": sample,
                "n": len(rows),
                **rows[SCORES].mean().to_dict(),
                "update_gains10": int(rows.update_pp.ge(10 - 1e-10).sum()),
                "center_gains10": int(rows.center_pp.ge(10 - 1e-10).sum()),
            }


def evaluate(tables, flagged, *, relative=False):
    """Freeze the first five qualifying Trn1 targets before joining physiology."""
    transfer, visits = tables["Transfer"], tables["Visits"]
    valid = transfer.task.eq("Trn1") & transfer.target10.eq(True)
    early = transfer.loc[valid].sort_values(["person", "day"]).groupby("person").head(5)
    early = early.merge(
        visits.reindex(columns=[*KEYS, "mu_db", "beta_db"]),
        how="left",
        on=KEYS,
        validate="one_to_one",
    )
    people = sorted(set(visits.person) | set(early.person))
    tables["Review"] = pd.DataFrame(
        [_review(p, early[early.person == p], p in flagged) for p in people],
        columns=list(_review(None, early.iloc[:0], False)),
    )
    if relative and not tables["Review"].empty:
        review = tables["Review"]
        review.loc[~review.flagged, "status"] = "Calibration pending"
    tables.pop("Without flags", None)
    if flagged:
        tables["Without flags"] = pd.DataFrame(
            _sensitivity(tables["People"], flagged), columns=SUMMARY
        )
