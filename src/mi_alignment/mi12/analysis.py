"""Chronological, within-person replay of left and right leg imagery.

Training uses 10 trials per side from a single earlier Trn1 day. All four
scores use the same target suffix. Only translation uses target features
before scoring, from eight unlabelled trials. Geometry and physiology are
descriptive and never enter the classifiers or the selection of a reference.
"""

from dataclasses import dataclass
from itertools import groupby

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from .. import replay_stats

TASKS = ("BarTrn1", "Trn1")
TRAIN_PER_SIDE = 10
TARGET_PER_SIDE = 6
PREFIX = 8
KEY = [
    "person",
    "day",
    "task",
    "left_n",
    "right_n",
    "left_test",
    "right_test",
    "target10",
]
SCORES = ["fixed_pct", "recent_pct", "aligned_pct", "cue_pct"]
CONTRASTS = ["update_pp", "center_pp"]
MEANS = [*SCORES, *CONTRASTS, "fixed_cos", "recent_cos", "full_cov_pct"]
MARKERS = {"mu": "mu_db", "beta": "beta_db", "separation": "separation"}


@dataclass(frozen=True)
class Visit:
    """One recording in acquisition order. Labels 0/1 mean left/right.

    x and cue contain 105 log-covariance coordinates for 14 EEG channels.
    erd contains medial mu and beta task changes in dB. Unavailable baseline
    measurements are NaN. The day is relative to this person's first date.
    """

    person: str
    day: int
    task: str
    x: np.ndarray
    y: np.ndarray
    cue: np.ndarray
    erd: np.ndarray
    hf: np.ndarray | None = None
    full_cov: np.ndarray | None = None

    def __post_init__(self):
        if (
            not isinstance(self.person, str)
            or not self.person.strip()
            or not isinstance(self.day, (int, np.integer))
            or self.day < 0
            or self.task not in TASKS
        ):
            raise ValueError("Invalid person, day or task")
        if (
            self.y.ndim != 1
            or self.y.dtype.kind not in "iu"
            or not np.isin(self.y, (0, 1)).all()
            or self.x.shape != (len(self.y), 105)
            or self.cue.shape != self.x.shape
            or self.erd.shape != (len(self.y), 2)
            or not np.isfinite(self.x).all()
            or not np.isfinite(self.cue).all()
            or np.isinf(self.erd).any()
            or (
                self.full_cov is not None
                and (
                    self.full_cov.shape != self.x.shape
                    or not np.isfinite(self.full_cov).all()
                )
            )
            or (
                self.hf is not None
                and (
                    self.hf.shape != (len(self.y), 14) or not np.isfinite(self.hf).all()
                )
            )
        ):
            raise ValueError(
                "Expected synchronized EEG features, binary labels and ERD"
            )


def _direction(x, y):
    if min(_counts(y)) < 2:
        return np.full(x.shape[1], np.nan)
    return x[y == 1].mean(axis=0) - x[y == 0].mean(axis=0)


def _counts(y):
    return int((y == 0).sum()), int((y == 1).sum())


def _cosine(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(a @ b / norm, -1, 1)) if norm > 0 else np.nan


def agreement(v):
    """Cosine between the right-minus-left vectors in consecutive halves."""
    mid = len(v.y) // 2
    return _cosine(_direction(v.x[:mid], v.y[:mid]), _direction(v.x[mid:], v.y[mid:]))


def _markers(x, y, erd):
    """Give each side equal weight. Scale centroid distance by pooled scatter."""
    values = dict.fromkeys(MARKERS.values(), np.nan)
    if min(_counts(y)) < 2:
        return values
    scatter = np.mean([x[y == k].var(axis=0, ddof=1).sum() for k in (0, 1)])
    if scatter > 0:
        values["separation"] = np.linalg.norm(_direction(x, y)) / np.sqrt(scatter)
    for band, change in zip(("mu_db", "beta_db"), erd.T, strict=True):
        sides = [change[(y == k) & np.isfinite(change)] for k in (0, 1)]
        if min(map(len, sides)) >= 2:
            values[band] = np.mean([a.mean() for a in sides])
    return values


@dataclass
class _Source:
    task: LogisticRegression
    cue: LogisticRegression
    mean: np.ndarray
    direction: np.ndarray
    hf: LogisticRegression | None
    full_cov: LogisticRegression | None


def _training_rows(v):
    return np.concatenate([np.flatnonzero(v.y == k)[:TRAIN_PER_SIDE] for k in (0, 1)])


def _baseline(first, second):
    """Continuous initial profile frozen before any scored target day."""
    a, b = _training_rows(first), _training_rows(second)
    x, y = first.x[a], first.y[a]
    z, t = second.x[b], second.y[b]
    # The first and last five trials of each class cannot overlap.
    halves = np.split(a.reshape(2, TRAIN_PER_SIDE), 2, axis=1)
    d1, d2 = [
        _direction(first.x[rows.ravel()], first.y[rows.ravel()]) for rows in halves
    ]
    model = _fit(first).task
    return dict(
        person=first.person,
        first_day=first.day,
        second_day=second.day,
        agreement=_cosine(d1, d2),
        between_days_cos=_cosine(_direction(x, y), _direction(z, t)),
        day2_pct=100 * model.score(z, t),
        **_markers(x, y, first.erd[a]),
    )


def fit_decoder(x, y):
    """Use the same fixed readout for within-block and across-day decoding."""
    return LogisticRegression(
        penalty="l2", C=1.0, fit_intercept=True, solver="lbfgs", max_iter=1000
    ).fit(x, y)


def _fit(v):
    rows = _training_rows(v)
    y = v.y[rows]

    def train(x):
        return fit_decoder(x, y)

    x = v.x[rows]
    hf = train(v.hf[rows]) if v.hf is not None else None
    full = train(v.full_cov[rows]) if v.full_cov is not None else None
    return _Source(
        train(x), train(v.cue[rows]), x.mean(axis=0), _direction(x, y), hf, full
    )


def _replay(v, fixed, recent):
    x, y = v.x[PREFIX:], v.y[PREFIX:]
    translated = x - v.x[:PREFIX].mean(axis=0) + recent.mean
    predictions = (
        fixed.task.predict(x),
        recent.task.predict(x),
        recent.task.predict(translated),
        recent.cue.predict(v.cue[PREFIX:]),
    )
    scores = {
        key: 100 * balanced_accuracy_score(y, pred)
        for key, pred in zip(SCORES, predictions, strict=True)
    }
    scores["fixed_cue_pct"] = 100 * balanced_accuracy_score(
        y, fixed.cue.predict(v.cue[PREFIX:])
    )
    scores["hf_pct"] = np.nan
    if fixed.hf is not None and v.hf is not None:
        scores["hf_pct"] = 100 * balanced_accuracy_score(
            y, fixed.hf.predict(v.hf[PREFIX:])
        )
    scores["full_cov_pct"] = np.nan
    if fixed.full_cov is not None and v.full_cov is not None:
        scores["full_cov_pct"] = 100 * balanced_accuracy_score(
            y, fixed.full_cov.predict(v.full_cov[PREFIX:])
        )
    target = _direction(x, y)
    prefix = _markers(v.x[:PREFIX], v.y[:PREFIX], v.erd[:PREFIX])
    return {
        **scores,
        "update_pp": scores["recent_pct"] - scores["fixed_pct"],
        "center_pp": scores["aligned_pct"] - scores["recent_pct"],
        "fixed_cos": _cosine(fixed.direction, target),
        "recent_cos": _cosine(recent.direction, target),
        **{"prefix_" + k: val for k, val in prefix.items()},
    }


def _people(transfer):
    """Relate prefix markers to raw recent BACC on disjoint later trials."""
    rows = []
    for (person, task), group in transfer.groupby(["person", "task"]):
        row = {"person": person, "task": task, "visits": len(group)}
        row.update(group[MEANS].mean().to_dict())
        for name, col in MARKERS.items():
            a, b = group[["prefix_" + col, "recent_pct"]].dropna().to_numpy().T
            row["rho_" + name + "_n"] = len(a)
            row["rho_" + name] = (
                spearmanr(a, b).statistic
                if len(a) >= 5 and np.ptp(a) and np.ptp(b)
                else np.nan
            )
        rows.append(row)
    extra = [f"rho_{m}{suffix}" for m in MARKERS for suffix in ("_n", "")]
    return pd.DataFrame(rows, columns=["person", "task", "visits", *MEANS, *extra])


def _effects(people):
    rows = []
    for task in TASKS:
        for name in CONTRASTS:
            values = people.loc[people.task == task, name].to_numpy(float)
            row = replay_stats.estimate(name, values, "pp")
            if 0 < len(values) < 3:
                row["estimate"] = values.mean()  # Descriptive only.
            row.update(
                task=task,
                gains10=int((values >= 10 - 1e-10).sum()),
                losses10=int((values <= -10 + 1e-10).sum()),
            )
            rows.append(row)
    return pd.DataFrame(replay_stats.holm(rows, "MI-12 replay"))


def analyse(visits):
    """Audit every visit and average paired differences within person and task."""
    audit, transfer, baseline = [], [], []
    ordered = sorted(visits, key=lambda v: (v.person, v.day, v.task))
    for person, recordings in groupby(ordered, key=lambda v: v.person):
        sources, fitted = {}, {}
        seen = set()
        for v in recordings:
            if (v.day, v.task) in seen:
                raise ValueError(
                    "Multiple recordings for the same person, day and task"
                )
            seen.add((v.day, v.task))
            prior = [day for day in sources if day < v.day]
            left, right = _counts(v.y)
            suffix = _counts(v.y[PREFIX:])
            key = {
                "person": person,
                "day": v.day,
                "task": v.task,
                "left_n": left,
                "right_n": right,
                "left_test": suffix[0],
                "right_test": suffix[1],
                "target10": min(left, right) >= TRAIN_PER_SIDE,
            }
            if min(left, right) < TARGET_PER_SIDE:
                status = "Fewer than six trials per side"
            elif len(prior) < 2:
                status = "Fewer than two earlier Trn1 days"
            elif min(suffix) < 3:
                status = "Fewer than three test trials per side"
            else:
                status = "OK"
                for day in (prior[0], prior[-1]):
                    if day not in fitted:
                        fitted[day] = _fit(sources[day])
                transfer.append(
                    {
                        **key,
                        "fixed_day": prior[0],
                        "recent_day": prior[-1],
                        **_replay(v, fitted[prior[0]], fitted[prior[-1]]),
                    }
                )
            balanced = np.nan
            if key["target10"]:
                take = _training_rows(v)
                balanced = _markers(v.x[take], v.y[take], v.erd[take])["separation"]
            audit.append(
                {
                    **key,
                    **_markers(v.x, v.y, v.erd),
                    "agreement": agreement(v),
                    "separation10": balanced,
                    "status": status,
                }
            )
            if v.task == "Trn1" and key["target10"]:
                sources[v.day] = v
                if len(sources) == 2:
                    baseline.append(_baseline(*sources.values()))
    daily = [*KEY, *MARKERS.values(), "agreement", "separation10", "status"]
    paired = [
        *KEY,
        "fixed_day",
        "recent_day",
        *MEANS,
        "fixed_cue_pct",
        "hf_pct",
        *["prefix_" + c for c in MARKERS.values()],
    ]
    scores = pd.DataFrame(transfer, columns=paired)
    people = _people(scores)
    return {
        "Visits": pd.DataFrame(audit, columns=daily),
        "Transfer": scores,
        "Baseline": pd.DataFrame(baseline),
        "People": people,
        "Effects": _effects(people),
    }


def progression(tables):
    """First and last ten common test dates. Compare the same fixed decoder over time."""
    tests, visits = tables["Transfer"], tables["Visits"]
    if tests.empty:
        return pd.DataFrame()
    key = ["person", "day"]
    pair = tests[tests.duplicated(key, keep=False)]
    pair = pair.merge(
        visits[[*key, "task", "mu_db", "beta_db", "separation10", "agreement"]],
        on=[*key, "task"],
        validate="one_to_one",
    )
    scores = tables.get("Behavior")
    if scores is not None and not scores.empty:
        pair = pair.merge(scores, how="left", on=key, validate="many_to_one")
    rows = []
    for (person, task), frame in pair.groupby(["person", "task"]):
        if len(frame) < 20:
            continue
        ordered = frame.sort_values("day")
        for period, group in [
            ("First 10", ordered.head(10)),
            ("Last 10", ordered.tail(10)),
        ]:
            row = {
                "person": person,
                "task": task,
                "period": period,
                "paired_days": len(frame),
                "start_day": group.day.min(),
                "end_day": group.day.max(),
            }
            for col in [
                *SCORES,
                "fixed_cos",
                "fixed_cue_pct",
                "hf_pct",
                "agreement",
                "separation10",
                "mu_db",
                "beta_db",
                task[:-1].lower() + "_score_pct",
            ]:
                if col in group:
                    label = "recorded_pct" if col.endswith("_score_pct") else col
                    row[label] = group[col].mean()
                    row[label + "_n"] = group[col].count()
            rows.append(row)
    return pd.DataFrame(rows)
