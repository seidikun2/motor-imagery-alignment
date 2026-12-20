"""Epoch features and fixed source coordinates. Observations are rows."""

import numpy as np
from pyriemann.tangentspace import TangentSpace
from scipy.signal import butter, periodogram, sosfiltfilt
from sklearn.covariance import oas
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .data import FS, Unavailable

EPS = 1e-10
FILTER = butter(4, [8, 30], fs=FS, btype="bandpass", output="sos")
WINDOW = slice(125, 875)


def features(x, names, *, prepared_hz=None):
    """(epochs, sensors, samples) in microvolts -> SPD matrices and log power."""
    if prepared_hz is None:
        filtered = sosfiltfilt(FILTER, x, axis=-1, padtype="odd", padlen=27)[
            ..., WINDOW
        ]
        spectral, hz = x[..., WINDOW], FS
    else:
        # The Stieger profile has already cropped, filtered and resampled each epoch.
        filtered = spectral = x
        hz = prepared_hz
    cov = np.stack([oas(epoch.T)[0] for epoch in filtered])
    if np.any(np.trace(cov, axis1=1, axis2=2) <= 0):
        raise Unavailable("zero_epoch")
    power = {}
    for channel in ("C3", "C4"):
        if channel not in names:
            continue
        f, psd = periodogram(spectral[:, names.index(channel)], hz, window="hann")
        for band, lo, hi in (("mu", 8, 13), ("beta", 13, 30)):
            p = psd[:, (f >= lo) & (f < hi)].sum(axis=1) * (f[1] - f[0])
            power[f"{channel}_{band}"] = np.log(
                p, where=p > 0, out=np.full_like(p, np.nan)
            )
    return cov, power


def counts(y):
    return [int(np.sum(y == i)) for i in (1, 2)]


def contrast(x, y):
    return x[y == 2].mean(0) - x[y == 1].mean(0)


def direction(x, y, minimum=1):
    if min(counts(y)) < minimum:
        raise Unavailable("insufficient_class_count")
    v = contrast(x, y)
    norm = np.linalg.norm(v)
    if norm <= EPS:
        raise Unavailable("null_contrast")
    return v / norm


def rotate(x, u, v):
    """Minimal target u -> source v for unit vectors, identity on span(u,v)^perp."""
    c = np.clip(u @ v, -1.0, 1.0)
    w = v - c * u
    s = np.linalg.norm(w)
    if s <= EPS:
        if c < 0:
            raise Unavailable("antiparallel")
        return x
    w = w / s
    a, b = x @ u, x @ w
    return x + np.outer((c - 1) * a - s * b, u) + np.outer(s * a + (c - 1) * b, w)


def decoder(x, y):
    if min(counts(y)) == 0:
        raise Unavailable("single_class_fit")
    return LogisticRegression(C=1, penalty="l2", max_iter=2000).fit(x, y)


def tangent_coordinates(cov):
    tangent = TangentSpace(metric="riemann", tsupdate=False).fit(cov)
    projected = tangent.transform(cov)
    scaler = StandardScaler().fit(projected)

    def transform(c):
        return scaler.transform(tangent.transform(c))

    return transform, scaler.transform(projected)


def reduce_space(z):
    pca = PCA(svd_solver="full", whiten=False).fit(z)
    s = pca.singular_values_
    rank = int(np.sum(s > s[0] * max(z.shape) * np.finfo(float).eps))
    if not rank:
        raise Unavailable("zero_source_rank")
    return pca, rank, 1 / np.sum(pca.explained_variance_ratio_**2)


def coordinates(cov):
    transform, z = tangent_coordinates(cov)
    return transform, z, *reduce_space(z)


def calibrate(source, labels, prefix, y, method, fixed):
    """Return a decoder, target offset, and optional pair of plane vectors."""
    if method == "target_lr":
        return decoder(prefix, y), np.zeros(source.shape[1]), None
    if method == "identity":
        return fixed, np.zeros(source.shape[1]), None
    offset = source.mean(0) - prefix.mean(0)
    plane = None
    if method == "rotation":
        plane = direction(prefix, y, 2), direction(source, labels, 2)
        rotate(prefix[:1], *plane)  # Reject ambiguous calibration before evaluation.
    return fixed, offset, plane


def evaluate(fit, source, labels, test, y):
    clf, offset, plane = fit
    result = {}
    aligned = test + offset
    if plane:
        u, v = plane
        result["angle_deg"] = np.degrees(np.arccos(np.clip(u @ v, -1, 1)))
        aligned = rotate(aligned - source.mean(0), u, v) + source.mean(0)
    if min(counts(y)) == 0:
        return dict(result, reason="single_class_test")
    correct = clf.predict(aligned) == y
    result["ba_pct"] = 50 * sum(correct[y == i].mean() for i in (1, 2))
    try:
        v = direction(source, labels)
        result["cos_before"] = direction(test, y) @ v
        result["cos_after"] = direction(aligned, y) @ v
    except Unavailable as exc:
        result["geometry_reason"] = str(exc)
    return result
