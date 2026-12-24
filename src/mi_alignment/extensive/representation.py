"""Independent-half geometry and strictly chronological hand decoding."""

from itertools import combinations

import numpy as np
from scipy.signal import resample_poly

from ..data import Unavailable
from ..replay import K
from ..replication import periods, practice, templates
from ..transfer import _unit


def windows(epochs):
    """Fixed single-second windows. Restart the causal filters in each one."""
    fs = epochs.fs
    for period, start in (("Pre-cue", 0.5), ("Cue", 2.75), ("Task", 4)):
        i = int(start * fs)
        yield period, periods._features(epochs.x[:, :7, i : i + fs], fs)


def broadband(epochs):
    """The encoder sees only the complete +2 to +3 s epoch, with a common average reference."""
    x = epochs.x[:, :7, 4 * epochs.fs :]
    x = x - x.mean(axis=1, keepdims=True)
    return resample_poly(x, 200, epochs.fs, axis=2).astype(np.float32)


def contrast(x, y):
    return x[y == 1].mean(0) - x[y == 2].mean(0)


def valid(y, first, labels=(1, 2)):
    return all(np.sum((y == c) & b) >= 2 for b in (first, ~first) for c in labels)


def score_halves(x, y, first):
    """Split BACC uses only the source half for fitting and centring."""
    hands = (y <= 2) & first
    w = practice.fit(x[first], y[first])
    return practice.bacc((x[~first] - x[hands].mean(0)) @ w, y[~first])


def hand_metrics(x, y, first):
    a, b = contrast(x[first], y[first]), contrast(x[~first], y[~first])
    variances = [x[~first & (y == c)].var(0, ddof=1).sum() for c in (1, 2)]
    scatter = np.mean(variances)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return {
        "agreement": a @ b / norm if norm else None,
        "cross_distance": a @ b,
        "distance": np.linalg.norm(b),
        "right_scatter": variances[0],
        "left_scatter": variances[1],
        "separation": np.linalg.norm(b) / np.sqrt(scatter) if scatter else None,
    }


def geometry(x, y, first, labels):
    """A-fitted condition axes, signed A × B projections, and all class pairs."""
    if not valid(y, first, labels):
        return {"status": "Insufficient repetitions in one half"}
    blocks = [[x[m & (y == c)] for c in labels] for m in (first, ~first)]
    a, b = [np.stack([g.mean(0) for g in part]) for part in blocks]
    a -= a.mean(0)
    b -= b.mean(0)
    k = len(labels)
    singular, axes = np.linalg.svd(a, full_matrices=False)[1:]
    keep = singular[: k - 1] > max(singular[0] * 1e-10, 1e-14)
    axes = axes[: k - 1][keep]
    cv = ((a @ axes.T) * (b @ axes.T)).sum(0) / (k - 1)
    power = singular[: len(cv)] ** 2 / (k - 1)
    # The participation ratio concerns ALL training trial variance, including noise.
    trials = np.vstack(blocks[0])
    eig = np.linalg.svd(trials - trials.mean(0), compute_uv=False) ** 2
    row = {
        "classes": k,
        "rank_ceiling": k - 1,
        "fitted_axes": len(cv),
        "participation_ratio": eig.sum() ** 2 / (eig @ eig) if eig.sum() else None,
        "cv_trace": cv.sum(),
    }
    for j, value in enumerate(eig, 1):
        row[f"variance_{j}"] = value / (len(trials) - 1)
    for i, (v, q) in enumerate(zip(power, cv, strict=True), 1):
        row[f"train_{i}"], row[f"cv_{i}"] = v, q
        projected = (a @ axes[i - 1]) @ b
        norm = np.linalg.norm(projected)
        row[f"stability_{i}"] = (projected @ axes[i - 1]) / norm if norm else None
    for i, j in combinations(range(k), 2):
        row[f"d2_{labels[i]}_{labels[j]}"] = (a[i] - a[j]) @ (b[i] - b[j])
    # Balance repeats in both halves. Keep task labels local to the geometry audit.
    rng = np.random.default_rng(6194)
    n = min(len(g) for h in blocks for g in h)
    for m in sorted({n, max(2, n // 2)}):
        samples = []
        for _ in range(24):
            ca, cb = [
                np.stack(
                    [g[rng.choice(len(g), m, replace=False)].mean(0) for g in part]
                )
                for part in blocks
            ]
            samples.append(np.sum((ca - ca.mean(0)) * (cb - cb.mean(0))) / (k - 1))
        key = "balanced" if m == n else "half"
        row[key + "_n"] = m
        row[key + "_trace"] = np.mean(samples)
    return row


def probe(x, y, *, normalize):
    """Personal linear probe. Use a single training-derived scale across coordinates."""
    hands = x[y <= 2].astype(float)
    mean = hands.mean(0)
    scale = np.sqrt(np.mean(np.sum((hands - mean) ** 2, axis=1))) if normalize else 1.0
    if not np.isfinite(scale) or scale <= 1e-12:
        raise Unavailable("Constant training features")
    return practice.fit(x / scale, y), mean


def replay(model, x, y, first):
    """Scores for the identical suffix with and without unlabelled centring."""
    weight, origin = model
    if len(x) <= K or not first[:K].all():
        raise Unavailable("Short calibration prefix")
    scores = (x - x[:K].mean(0)) @ weight
    return {
        "bacc": practice.bacc(scores[K:], y[K:]),
        "late_bacc": practice.bacc(scores[~first], y[~first]),
        "frozen_bacc": practice.bacc((x[K:] - origin) @ weight, y[K:]),
    }


def peer_scores(directions, person, x, y, first):
    """Leave this person out of the shared direction, and both out for residuals."""
    if person not in directions or len(directions) < 3:
        return {}
    peers = np.stack([d for p, d in directions.items() if p != person])
    try:
        g = _unit(peers.sum(0))
        future = practice.direction(x[~first], y[~first])
        measures = templates.geometry(directions[person], peers, future)
    except Unavailable:
        return {}
    scores = (x[K:] - x[:K].mean(0)) @ g
    return dict(peer_bacc=practice.bacc(scores, y[K:]), **measures)


def cka(x, y, first, signals):
    """Linear CKA above its exact conditional mean under within-hand permutation.

    For each within-hand block, off-diagonal permutations have expected entry
    -trace / (m * (m-1)) by centring. Cross-hand blocks have expectation zero.
    Both Frobenius norms stay fixed under the permutation.
    """
    use = ~first & (y <= 2)
    groups = y[use]

    def gram(a):
        a = a[use].astype(float).reshape(len(groups), -1)
        for cls in (1, 2):
            a[groups == cls] -= a[groups == cls].mean(0)
        return a @ a.T

    kernel = gram(x)
    out = {}
    for name, signal in signals.items():
        other = gram(signal)
        norm = np.linalg.norm(kernel) * np.linalg.norm(other)
        expected = sum(
            kernel.diagonal()[groups == c].sum()
            * other.diagonal()[groups == c].sum()
            / (np.sum(groups == c) - 1)
            for c in (1, 2)
        )
        out["cka_excess_" + name] = (
            ((kernel * other).sum() - expected) / norm if norm > 0 else None
        )
    return out
