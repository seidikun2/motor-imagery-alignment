"""Chronological replay. A Visit belongs to exactly one dataset and condition."""

from collections import defaultdict
from time import perf_counter

import numpy as np
from pyriemann.utils.base import invsqrtm
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import rescore
from .features import balanced, tangent

# Order breaks ties. Decisions for day d may use earlier days only.
CANDIDATES = ("power", "oas", "relative", "svm", "lda", "dynamics")
ERRORS = (
    ValueError,
    TypeError,
    FloatingPointError,
    np.linalg.LinAlgError,
    RuntimeError,
)


def choose(past):
    """Compare candidates on complete earlier visits. Never condition on today's scores."""
    complete = [s for s in past if all(k in s for k in CANDIDATES)]
    if not complete:
        return None
    return max(CANDIDATES, key=lambda k: np.mean([s[k]["bacc"] for s in complete]))


def axis(v, indices):
    x = v.x["oas"][indices]
    y = v.y[indices]
    return x[y == 1].mean(0) - x[y == 0].mean(0)


def cosine(a, b):
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(a @ b / scale, -1, 1)) if scale else None


def geometry(v, past):
    idx = v.train
    direction = axis(v, idx)
    x = v.x["oas"][idx]
    within = np.mean([x[v.y[idx] == k].var(0, ddof=1).sum() for k in (0, 1)])
    eig = np.linalg.svd(x - x.mean(0), compute_uv=False) ** 2
    stats = dict(
        v.markers,
        centroid_gap=np.linalg.norm(direction),
        dispersion=np.sqrt(within),
        effective_rank=eig.sum() ** 2 / (eig @ eig) if eig.sum() > 0 else None,
        split_cosine=cosine(direction, axis(v, balanced(v.y, v.test, 3))),
    )
    if past:
        prev = past[-1]
        stats["previous_cosine"] = cosine(direction, axis(prev, prev.train))
    return stats


def score(v, pred):
    y = v.y[v.test]
    if pred.shape != y.shape or not np.isin(pred, [0, 1]).all():
        raise ValueError("unmatched_prediction")
    result = {"bacc": 100 * balanced_accuracy_score(y, pred)}
    if "order" in v.x and not np.array_equal(v.cells, v.y):
        cells = v.cells[v.test]
        count = np.bincount(cells, minlength=4)
        if count.min():
            result["order_balanced"] = 100 * np.mean(
                np.bincount(cells, weights=(pred == y)) / count
            )
    return result


def whiten(cov, reference):
    w = invsqrtm(reference.mean(axis=0))
    return tangent(w @ cov @ w.T)


def fit(v, feature, sources, model="lr", align=None):
    """Source trials carry labels. Target alignment reads the first six EEGs, label-blind."""
    started = perf_counter()
    labels = np.concatenate([s.y[idx] for s, idx in sources])
    if align == "ea":
        x = np.vstack([whiten(s.cov[idx], s.cov[idx]) for s, idx in sources])
        target = whiten(v.cov[v.test], v.cov[v.early[:6]])
    else:
        x = np.vstack([s.x[feature][idx] for s, idx in sources])
        target = v.x[feature][v.test]
        if align == "shift":
            target = target - v.x[feature][v.early[:6]].mean(0) + x.mean(0)
    if not np.isfinite(x).all() or not np.isfinite(target).all():
        raise ValueError("Nonfinite classifier input")
    estimator = {
        "lr": LogisticRegression(C=1, max_iter=2000),
        "lda": LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        "svm": SVC(kernel="rbf", C=1, gamma="scale"),
    }[model]
    classifier = make_pipeline(StandardScaler(), estimator).fit(x, labels)
    fitted = perf_counter()
    pred = classifier.predict(target)
    done = perf_counter()
    return dict(
        score(v, pred),
        features=x.shape[1],
        train_n=len(labels),
        fit_ms=(fitted - started) * 1000,
        predict_us=(done - fitted) * 1e6 / len(target),
        support=len(estimator.support_) if model == "svm" else None,
    )


def jobs(v, past, peers, fixed):
    small = [(v, v.train)]
    for feature in v.x:
        if feature.startswith("_"):
            continue
        yield feature, (feature, small)
    for model in ("svm", "lda"):
        yield model, ("power", small, model)
    count = int(np.bincount(v.y[v.early], minlength=2).min())
    if count > 3:
        expanded = [(v, balanced(v.y, v.early, count))]
        for feature in ("power", "oas"):
            yield "more_" + feature, (feature, expanded)
    if past:
        prev = [(past[-1], past[-1].train)]
        yield "previous", ("oas", prev)
        yield "shift", ("oas", prev, "lr", "shift")
        yield "ea", ("oas", prev, "lr", "ea")
        yield "prior_power", ("power", prev)
        if fixed is not None:
            yield "fixed", ("oas", [(fixed, fixed.train)])
    if len(past) >= 3:
        yield "history", ("oas", [(s, balanced(s.y, s.train, 1)) for s in past[-3:]])
    if len(peers) >= 2:
        others = [(s, s.train) for s in peers]
        yield "peers", ("oas", others)
        yield "peers_ea", ("oas", others, "lr", "ea")


def encoders(v, records, scores, issues, seeds):
    """Compute each random seed's score first, then average the complete set."""
    random = defaultdict(dict)
    for key, pair in records.items():
        try:
            pred = rescore.validate(pair, v.y)
            values = score(v, pred[v.test])
            if "-random-" in key:
                stem, seed = key.rsplit("-", 1)
                random[stem][int(seed)] = values
            else:
                scores[key] = values
        except ERRORS as error:
            issues.append("prediction_" + type(error).__name__)
    for key, by_seed in random.items():
        if set(by_seed) == set(seeds) and seeds:
            scores[key] = {
                name: np.mean([s[name] for s in by_seed.values()])
                for name in next(iter(by_seed.values()))
            }
        else:
            issues.append("incomplete_random_seeds")


def participant(visits, initial, predictions, seeds, extras=None):
    """One nested result per test set guarantees a single denominator per contrast."""
    past, results = [], []
    for v in visits:
        if past and (past[-1].person != v.person or past[-1].day >= v.day):
            raise ValueError("invalid_chronology")
        if v.early.max() >= v.test.min():
            raise ValueError("test_overlap")
        peers = [
            s
            for p, s in initial.items()
            if p != v.person and not s.qc["reported"] and s.qc.get("donor_ok", True)
        ]
        choice = choose([r["scores"] for r in results])
        scores, issues = {}, []
        for name, args in jobs(v, past, peers, initial.get(v.person)):
            try:
                scores[name] = fit(v, *args)
            except ERRORS as error:
                issues.append(name + "_" + type(error).__name__)
        if extras:
            extras(v, past, scores, issues)
        if choice in scores:
            scores["selected"] = scores[choice].copy()
        encoders(v, predictions.get((v.person, v.day), {}), scores, issues, seeds)
        results.append(
            {
                "person": v.person,
                "day": v.day,
                "ids": v.test.tolist(),
                "choice": choice,
                "scores": scores,
                "markers": geometry(v, past),
                "issues": issues,
                "reported": v.qc["reported"],
                "report_known": v.qc["report_known"],
            }
        )
        past.append(v)
    return results
