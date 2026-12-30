"""Exploratory public-cohort probes. Keep all returned records private."""

from dataclasses import replace
from itertools import groupby

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mi_alignment.comparison import decoding
from mi_alignment.comparison.features import balanced

SEEDS = (42, 43, 44)
CB_RANDOM = tuple(f"cb_random{i}" for i in range(len(SEEDS)))


def _check(v):
    indices = np.r_[v.early, v.test]
    if (
        len(v.early) < 6
        or len(v.test) < 6
        or indices[0] < 0
        or indices[-1] >= len(v.y)
        or np.any(np.diff(indices) <= 0)
        or not np.isin(v.y[indices], [0, 1]).all()
        or not np.array_equal(v.train, balanced(v.y, v.early, 3))
    ):
        raise ValueError("Invalid trial order or calibration")
    balanced(v.y, v.test, 3)


def _finite(value):
    return float(value) if value is not None and np.isfinite(value) else None


def _profile(v):
    """Assess one calibration on a subsequent disjoint calibration, both early."""
    prior = {
        key: _finite(v.markers.get(key)) for key in ("beta_lateral_db", "beta_task_db")
    }
    # Task-only asymmetry has no baseline and cannot establish a motor response.
    beta = prior["beta_lateral_db"]
    prior.update(
        day=int(v.day),
        beta_source="beta_lateral_db" if beta is not None else None,
        beta_ok=beta > 0 if beta is not None else None,
        bacc=None,
        repeat_cosine=None,
        performance_ok=None,
        repeat_ok=None,
        train_ids=v.train.tolist(),
        validation_ids=[],
    )
    try:
        held = balanced(v.y, v.early[v.early > v.train[-1]], 3)
        prior["validation_ids"] = held.tolist()
        result = decoding.fit(replace(v, test=held), "oas", [(v, v.train)])
        prior.update(
            bacc=float(result["bacc"]), performance_ok=bool(result["bacc"] > 50)
        )
        repeat = decoding.cosine(decoding.axis(v, v.train), decoding.axis(v, held))
        if _finite(repeat) is not None:
            prior.update(repeat_cosine=repeat, repeat_ok=repeat > 0)
    except (*decoding.ERRORS, KeyError) as error:
        prior["issue"] = (
            type(error).__name__
            if prior["validation_ids"]
            else "insufficient_early_validation"
        )
    criteria = [prior[k] for k in ("performance_ok", "repeat_ok", "beta_ok")]
    if None in criteria:
        return "unknown", prior, None
    axis = decoding.axis(v, np.r_[v.train, held])
    norm = np.linalg.norm(axis)
    eligible = not v.qc.get("reported") and v.qc.get("donor_ok", True)
    unit = axis / norm if eligible and norm > 0 and np.isfinite(norm) else None
    return ("high" if all(criteria) else "other"), prior, unit


def _basis(rows):
    """Unit right-minus-left axes already cancel each donor's mean."""
    _, s, axes = np.linalg.svd(rows, full_matrices=False)
    tol = s[0] * max(rows.shape) * np.finfo(s.dtype).eps
    return axes[: min(3, np.count_nonzero(s > tol))].T


def _projections(person, profiles):
    """Freeze paired donor draws and untrained projections across follow-ups."""
    pool = [
        p for p, (_, _, unit) in profiles.items() if p != person and unit is not None
    ]
    high = [p for p in pool if profiles[p][0] == "high"]
    n = len(high)
    info = {"pool": len(pool), "donors": n, "donor_trials": 12 * n, "dimension": 0}
    if not n:
        return info, {}
    draws = []
    info["donor_ids"] = {"high": [high]}
    if n < len(pool):
        draws = [
            sorted(np.random.default_rng(seed).choice(pool, n, replace=False).tolist())
            for seed in SEEDS
        ]
        info["donor_ids"]["unselected"] = draws
    bases = [
        _basis(np.stack([profiles[p][2] for p in group])) for group in [high, *draws]
    ]
    k = min(b.shape[1] for b in bases)
    info["dimension"] = k
    random = [
        np.linalg.qr(np.random.default_rng(seed).normal(size=(bases[0].shape[0], k)))[0]
        for seed in SEEDS
    ]
    projections = {"high": [bases[0][:, :k]], "random": random}
    if draws:
        projections["unselected"] = [b[:, :k] for b in bases[1:]]
    return info, projections


def _probe(v, x, basis):
    """Mirror decoding.fit and retain predictions to audit recalls and ties."""
    if np.ndim(x) != 2 or len(x) != len(v.y):
        raise ValueError("Invalid feature matrix")
    train, test = x[v.train], x[v.test]
    if not np.isfinite(train).all() or not np.isfinite(test).all():
        raise ValueError("Nonfinite classifier input")
    if basis is not None:
        train, test = train @ basis, test @ basis
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000))
    pred = probe.fit(train, v.y[v.train]).predict(test)
    y = v.y[v.test]

    def axis(z, labels):
        return z[labels == 1].mean(0) - z[labels == 0].mean(0)

    # Descriptive only. Even the held-out class counts match the six early trials.
    late = balanced(y, np.arange(len(y)), 3)
    cosine = decoding.cosine(axis(train, v.y[v.train]), axis(test[late], y[late]))
    return {
        "bacc": decoding.score(v, pred)["bacc"],
        "recall0": 100 * np.mean(pred[y == 0] == 0),
        "recall1": 100 * np.mean(pred[y == 1] == 1),
        "constant_pct": 100 * int(np.ptp(pred) == 0),
        "split_cosine": _finite(cosine),
    }, pred.tolist()


def _evaluate(v, bases):
    methods = {"oas": [("oas", None)]}
    for name, matrices in bases.items():
        methods[name] = [("oas", b) for b in matrices]
    if "cb" in v.x:
        methods["cb"] = [("cb", None)]
        methods["cb_random"] = [(key, None) for key in CB_RANDOM]
    scores, predictions, issues = {}, {}, []
    for name, jobs in methods.items():
        try:
            if name == "cb_random" and any(
                np.shape(v.x[key]) != np.shape(v.x["cb"]) for key, _ in jobs
            ):
                raise ValueError("Encoder dimensions differ")
            results = [_probe(v, v.x[key], basis) for key, basis in jobs]
        except (*decoding.ERRORS, KeyError) as error:
            issues.append(name + "_" + type(error).__name__)
            continue
        # A failed seed removes the whole control. Seeds never count as people.
        metrics, labels = zip(*results, strict=True)
        predictions[name] = list(labels)
        scores[name] = {}
        for key in metrics[0]:
            values = [m[key] for m in metrics]
            scores[name][key] = None if None in values else float(np.mean(values))
    return {
        "person": v.person,
        "day": int(v.day),
        "train_n": len(v.train),
        "test_n": len(v.test),
        "train_ids": v.train.tolist(),
        "ids": v.test.tolist(),
        "truth": v.y[v.test].tolist(),
        "predictions": predictions,
        "scores": scores,
        "cb_seeds": len(predictions.get("cb_random", ())),
        "issues": issues,
    }


def evaluate(visits, select=True, encoder=None):
    """Yield one private row per eligible block in one cohort and task.

    Turn selection off for cohorts with unverified anatomical side labels.
    First visits contribute only current calibration and optional encoder probes.
    """
    ordered = sorted(visits, key=lambda v: (v.person, v.day))
    if len({(v.person, v.day) for v in ordered}) != len(ordered):
        raise ValueError("Duplicate visit")
    for v in ordered:
        _check(v)
    groups = {p: list(g) for p, g in groupby(ordered, lambda v: v.person)}
    profiles = {p: _profile(g[0]) for p, g in groups.items()} if select else {}
    for person, group in groups.items():
        info, bases = {}, {}
        label, calibration, unit = profiles.get(person, ("unknown", {}, None))
        for i, v in enumerate(group):
            if i == 1 and select:
                info, bases = _projections(person, profiles)
            row = _evaluate(encoder(v) if encoder else v, bases)
            if "high" in bases and "unselected" not in bases:
                row["issues"].append("selection_all_high")
            if not i and select:
                # Retain donor evidence even if this person has no follow-up.
                row.update(
                    calibration_profile=label,
                    calibration=calibration,
                    donor_eligible=unit is not None,
                )
            try:
                markers = decoding.geometry(v, [])
            except (*decoding.ERRORS, KeyError) as error:
                markers = v.markers
                row["issues"].append("geometry_" + type(error).__name__)
            yield {
                **row,
                "first": i == 0,
                "profile": label if i else "unknown",
                "prior": calibration if i else {},
                "markers": {k: _finite(x) for k, x in markers.items()},
                "pool": 0,
                "donors": 0,
                "donor_trials": 0,
                "dimension": 0,
                **info,
            }
