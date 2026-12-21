"""Within-person transfer from S3 to S5. Only the scorer sees target labels."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter
from sklearn.covariance import oas
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from . import model, replay, study
from .data import Unavailable

K = replay.K
DIMS = 16
HANDS = (1, 2)
REGIONS = {"central": ("C3", "C4"), "posterior": ("O1", "O2")}
BANDS = {"low": (5, 8), **replay.BANDS, "high": (30, 35)}
BANK = {
    "bank": tuple(BANDS),
    "bank_no_mu": ("low", "beta", "high"),
    "bank_no_beta": ("low", "mu", "high"),
    "mu_beta": ("mu", "beta"),
    "flanks": ("low", "high"),
    "mu": ("mu",),
    "beta": ("beta",),
}
BASES = {"primary": (500, 1500), "alternate": (1000, 2000)}


def _both(y):
    return np.isin(HANDS, y).all()


def _oas(windows):
    return np.stack([oas(w.T)[0] for w in windows])


def _windows(x, sos=replay.SOS):
    return np.stack([replay.causal_window(trial, sos) for trial in x])


def _tangent(a, b):
    transform, source = model.tangent_coordinates(a)
    return source, transform(b)


def _standardize(a, b):
    scaler = StandardScaler().fit(a)
    return scaler.transform(a), scaler.transform(b)


def _reduce(a, b, *, strict=False):
    pca, rank, _ = model.reduce_space(a)
    if strict and rank < DIMS:
        raise Unavailable("source rank below 16")
    k = min(rank, DIMS)
    return pca.transform(a)[:, :k], pca.transform(b)[:, :k]


def forecast(cov, labels, runs):
    """Fixed S3-only forecast. First 3 runs train, last 3 emulate a new visit."""
    blocks = np.unique(runs)
    if len(blocks) != 6 or (np.diff(runs) < 0).any():
        raise Unavailable("six ordered S3 runs required")
    early = runs < blocks[3]
    y, later = labels[early], labels[~early]
    result = {
        "n_train": len(y),
        "n_late": len(later),
        "forecast_pct": None,
        "cosine_s3": None,
        "n_test": 0,
    }
    if not _both(y) or not _both(later):
        return dict(result, reason="S3 split missing hand")
    try:
        a, b = _reduce(*_tangent(cov[early], cov[~early]), strict=True)
    except Unavailable as exc:
        return dict(result, reason=str(exc))
    decoder = study.classifier("lr", a, y)
    result["unadapted_all"] = study.scores(later, decoder.predict(b), HANDS)["ba_pct"]
    if not _both(later[K:]):
        return dict(result, reason="S3 late suffix missing hand")
    offset = a.mean(0) - b[:K].mean(0)
    predicted = decoder.predict(b[K:] + offset)
    return dict(
        result,
        forecast_pct=study.scores(later[K:], predicted, HANDS)["ba_pct"],
        n_test=len(predicted),
        cosine_s3=replay.contrast_cosine(a, y, b, later),
    )


def _sqrt_cov(x, inverse=False):
    """OAS shrinkage stabilizes covariance at 16 samples in 16 dimensions."""
    c, shrinkage = oas(x)
    v, u = np.linalg.eigh(c)
    if v[-1] <= 0:
        raise Unavailable("zero calibration covariance")
    scale = np.sqrt(np.maximum(v, v[-1] * 1e-10))
    return (u * (1 / scale if inverse else scale)) @ u.T, shrinkage


@dataclass
class Decision:
    margin: np.ndarray
    predicted: np.ndarray


def decide(clf, train, prefix, test, *, linear=True, shape=False):
    """Fit all corrections with the source and the unlabeled prefix only.

    The test array is a stack of independent trials. Its rows never interact.
    The signed score of class 2 is positive for a left decision.
    """
    origin, center = train.mean(0), prefix.mean(0)
    offset = origin - center

    def evaluate(x):
        return Decision(clf.decision_function(x), clf.predict(x))

    raw = evaluate(test)
    shifted = evaluate(test + offset)
    # Match the mean of the decision score. For linear scores the adjustment
    # must equal w·offset. For a nonlinear SVM this is an independent control.
    correction = (
        clf.decision_function(train).mean() - clf.decision_function(prefix).mean()
    )
    margin = raw.margin + correction
    threshold = Decision(margin, np.where(margin > 0, 2, 1))
    error = np.max(abs(margin - shifted.margin))
    different = int((threshold.predicted != shifted.predicted).sum())
    if linear:
        if not np.allclose(margin, shifted.margin, rtol=1e-9, atol=1e-9):
            raise RuntimeError("linear translation and threshold margins disagree")
        if different and np.any(
            abs(margin[threshold.predicted != shifted.predicted]) > 1e-9
        ):
            raise RuntimeError("inconsistent linear threshold correction")
    decisions = {"raw": raw, "threshold": threshold, "translation": shifted}
    info = {
        "score_shift": correction,
        "offset_norm": np.linalg.norm(offset),
        "max_margin_error": error,
        "prediction_disagreements": different,
    }
    if shape:
        try:
            whitening, info["target_shrinkage"] = _sqrt_cov(prefix, inverse=True)
            coloring, info["source_shrinkage"] = _sqrt_cov(train)
            decisions["coral"] = evaluate(
                (test - center) @ whitening @ coloring + origin
            )
        except Unavailable as exc:
            info["coral_missing"] = str(exc)
    return decisions, info


def _score(result, y):
    rates = study.scores(y, result.predicted, HANDS)
    return {
        "bacc": rates["ba_pct"],
        "auc": 100 * roc_auc_score(y == 2, result.margin),
        "right": rates["right"],
        "left": rates["left"],
        "gap": abs(rates["right"] - rates["left"]),
        "classes": rates["predicted_classes"],
    }


def alignment(a, b, labels):
    """Three prespecified classifiers. Freeze each transform before the suffix."""
    pcs, target = _reduce(a, b, strict=True)
    experiments = []
    for name, kind, x, z in (
        ("logistic16", "lr", pcs, target),
        ("logistic_full", "lr", a, b),
        ("rbf_full", "rbf_svm", a, b),
    ):
        clf = study.classifier(kind, x, labels)
        for budget in [K, 32] if name == "logistic16" else [K]:
            if len(z) <= budget:
                continue
            decisions, checks = decide(
                clf,
                x,
                z[:budget],
                z[budget:],
                linear=kind == "lr",
                shape=name == "logistic16",
            )
            experiments.append((name, budget, decisions, checks))
    return experiments


def score_alignment(experiments, y):
    """Also compare 16 vs 32 calibration trials on the same suffix from 33."""
    scores, diagnostics = [], []
    for name, budget, decisions, checks in experiments:
        meta = {"model": name, "budget": budget}
        diagnostics.append(dict(meta, **checks))
        starts = [budget]
        if name == "logistic16" and budget == K:
            starts.append(32)
        for start in starts:
            if not _both(y[start:]):
                if start == K:
                    raise Unavailable("S5 suffix missing hand")
                continue
            for method, r in decisions.items():
                view = Decision(
                    r.margin[start - budget :], r.predicted[start - budget :]
                )
                scores.append(
                    dict(
                        meta,
                        method=method,
                        first_trial=start + 1,
                        n_test=len(view.margin),
                        **_score(view, y[start:]),
                    )
                )
    return scores, diagnostics


def _erd(x, indices):
    """Label-free, trial-local log ratios, shape (trials, channels, bands)."""
    raw = x[:, indices, :]
    active = replay.band_power(raw[:, :, 2750:3750])
    return {
        base: 10 * np.log10(active / replay.band_power(raw[:, :, i:j]))
        for base, (i, j) in BASES.items()
    }


def _relations(w):
    """Raw marginal powers and scale-free pairwise associations, without OAS."""
    centered = w - w.mean(-1, keepdims=True)
    power = np.mean(centered**2, axis=-1)
    if np.any(power <= 0):
        raise Unavailable("empty broadband channel")
    unit = centered / np.sqrt(power[..., None])
    corr = (unit @ unit.transpose(0, 2, 1)) / w.shape[-1]
    i, j = np.triu_indices(w.shape[1], 1)
    return np.log(power), corr[:, i, j]


def representations(source, target, channels, sw, tw):
    """Matched classifier and calibration, different prespecified inputs."""
    for region, names in REGIONS.items():
        ix = [channels.index(c) for c in names]
        erd3, erd5 = _erd(source, ix), _erd(target, ix)
        for label, base, bands in [
            ("both", "primary", [0, 1]),
            ("mu", "primary", [0]),
            ("beta", "primary", [1]),
            ("alternate", "alternate", [0, 1]),
        ]:
            x = erd3[base][:, :, bands].reshape(len(source), -1)
            z = erd5[base][:, :, bands].reshape(len(target), -1)
            yield f"erd_{region}_{label}", _standardize(x, z)
        # Refit OAS after sensor exclusion to avoid carrying omitted channels
        # through the shrinkage estimate or through a full-montage tangent fit.
        kept = [i for i in range(len(channels)) if i not in ix]
        yield f"omit_{region}", _reduce(*_tangent(_oas(sw[:, kept]), _oas(tw[:, kept])))

    pa, ca = _relations(sw)
    pb, cb = _relations(tw)
    for name, x, z in [
        ("power", pa, pb),
        ("correlation", ca, cb),
        ("power_correlation", np.column_stack((pa, ca)), np.column_stack((pb, cb))),
    ]:
        yield name, _reduce(*_standardize(x, z))

    # Fit each band once, concatenate only coordinates from retained bands.
    bank = {}
    for name, freq in BANDS.items():
        sos = np.vstack(
            [
                butter(4, freq, btype="bandpass", fs=replay.FS, output="sos"),
                butter(8, 55, fs=replay.FS, output="sos"),
            ]
        )
        bank[name] = _tangent(_oas(_windows(source, sos)), _oas(_windows(target, sos)))
    for name, bands in BANK.items():
        x, z = (np.column_stack([bank[band][i] for band in bands]) for i in (0, 1))
        yield name, _reduce(x, z)


def ablations(features, labels):
    """Blind S5 predictions for all feature sets. Each has its own S3 fit."""
    out = {}
    for name, (a, b) in features:
        clf = study.classifier("lr", a, labels)
        offset = a.mean(0) - b[:K].mean(0)
        out[name] = (
            a.shape[1],
            [
                Decision(clf.decision_function(x), clf.predict(x))
                for x in (b[K:], b[K:] + offset)
            ],
        )
    return out


def participant(root, person):
    def visit(day):
        return (
            replay.demo(day, person)
            if root is None
            else replay.load_session(root, person, day)
        )

    source = visit(3)
    sw = _windows(source.x)
    cov = _oas(sw)
    # Compute the forecast before even loading the target session.
    prediction = forecast(cov, source.labels, source.runs)
    markers = replay.markers(source, 3)
    for r in markers:
        if r["baseline"] == "primary" and r["block"] == "all" and r["hand"] == "right":
            prediction[f"{r['roi']}_{r['band']}_db"] = r["L_balanced_db"]
    target = visit(5)
    if source.channels != target.channels:
        raise Unavailable("channel mismatch")
    replay.halves(target)
    if len(target.x) <= K:
        raise Unavailable("short S5")
    tw = _windows(target.x)
    a, b = _tangent(cov, _oas(tw))
    experiments = alignment(a, b, source.labels)
    features = representations(source.x, target.x, source.channels, sw, tw)
    ablated = ablations(features, source.labels)

    scores, checks = score_alignment(experiments, target.labels)
    variants = []
    for name, (dimension, decisions) in ablated.items():
        for method, decision in zip(("raw", "translation"), decisions, strict=True):
            variants.append(
                dict(
                    representation=name,
                    method=method,
                    dimension=dimension,
                    first_trial=K + 1,
                    n_test=len(decision.margin),
                    **_score(decision, target.labels[K:]),
                )
            )
    return {
        "forecast": [prediction],
        "alignment": scores,
        "checks": checks,
        "ablations": variants,
        "visits": [
            dict(session=day, **s.counts) for day, s in ((3, source), (5, target))
        ],
    }
