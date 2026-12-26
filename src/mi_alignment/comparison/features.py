"""One-second epochs, in µV at 200 Hz. Never filter across trials."""

from dataclasses import dataclass

import numpy as np
from pyriemann.utils.tangentspace import tangent_space
from scipy.signal import butter, sosfiltfilt, welch
from scipy.stats import median_abs_deviation
from sklearn.covariance import oas


@dataclass
class Visit:
    person: str
    day: int
    y: np.ndarray
    early: np.ndarray
    train: np.ndarray
    test: np.ndarray
    cells: np.ndarray
    x: dict
    clean: np.ndarray
    cov: np.ndarray
    qc: dict
    markers: dict


def balanced(y, idx, count):
    by_class = [idx[y[idx] == k][:count] for k in (0, 1)]
    if min(map(len, by_class)) < count:
        raise ValueError("insufficient_half")
    return np.sort(np.concatenate(by_class))


def bands(eeg):
    f, p = welch(eeg, fs=200, window="hann", nperseg=200)
    return {
        name: np.log(np.maximum(p[..., (f >= lo) & (f < hi)].sum(-1), 1e-24))
        for name, lo, hi in (("mu", 8, 13), ("beta", 13, 30), ("high", 35, 45))
    }


def power(eeg):
    b = bands(eeg)
    return np.hstack((b["mu"], b["beta"]))


def spatial(eeg, low=8, high=30):
    sos = butter(4, (low, high), fs=200, btype="bandpass", output="sos")
    return sosfiltfilt(sos, eeg, axis=-1)


def covariance(filtered):
    cov = np.stack([oas(epoch.T)[0] for epoch in filtered])
    return cov / np.trace(cov, axis1=1, axis2=2)[:, None, None]


def tangent(cov):
    return tangent_space(cov, np.eye(cov.shape[-1]))


def quality(d, early):
    """Fit a relative range screen exclusively on the early half."""
    epochs = [d[k] for k in ("eeg", "cue", "start0", "start500") if k in d]
    spans = np.concatenate([np.ptp(x, axis=2) for x in epochs], axis=1)
    intact = (np.isfinite(spans) & (spans > 0)).all(axis=1)
    keep = intact.copy()
    if (early & intact).sum() >= 6:
        log = np.log10(np.maximum(spans, 1e-30))
        ref = log[early & intact]
        limit = 5 * np.maximum(median_abs_deviation(ref, axis=0, scale="normal"), 0.1)
        keep &= (np.abs(log - np.median(ref, axis=0)) <= limit).all(axis=1)
    ptp = np.maximum(spans.max(axis=1), d.get("ptp_uv", 0))
    repair = d.get("repair", np.zeros(len(early), bool))
    clean = keep & ~repair & (ptp <= 200)
    native = d.get("native_ptp_uv", np.full(len(early), np.nan))
    repeat = d.get("repeated_limit", np.full(len(early), np.nan))
    return (
        keep,
        clean,
        {
            "trials": len(keep),
            "retained": int(keep.sum()),
            "invalid": int((~intact).sum()),
            "excluded_range": int((intact & ~keep).sum()),
            "repaired": int(repair.sum()),
            "above_200": int((ptp > 200).sum()),
            "strict_trials": int(clean.sum()),
            "raw_checked": int(np.isfinite(native).sum()),
            "native_above_200": int((native > 200).sum()),
            "repeated_extrema": int((repeat > 0).sum()),
            "overlap": int(np.sum(d.get("overlap", 0))),
            "reported": bool(d.get("reported", False)),
            "report_known": bool(d.get("report_known", False)),
        },
    )


def physiology(d, indices, spectra, channels):
    """Early, label-signed task asymmetry and reference-relative changes in dB."""
    y = d["y"][indices]
    # Near-midline channels when present. C3/C4 for the hand cohorts.
    pairs = (
        [("FC1", "FC2"), ("C1", "C2"), ("CP1", "CP2")]
        if "C1" in channels
        else [("C3", "C4")]
    )
    left, right = zip(*[(channels.index(a), channels.index(b)) for a, b in pairs])
    central = [channels.index(c) for c in ("FCZ", "CZ", "CPZ") if c in channels]
    pre = bands(d["pre"][indices]) if "pre" in d else {}
    out = {k: d[k] for k in ("mu_laplacian_db", "beta_laplacian_db") if k in d}
    for name in ("mu", "beta"):
        z = spectra[name][indices] * 10 / np.log(10)

        def contrast(mat):
            return mat[:, right].mean(1) - mat[:, left].mean(1)

        def signed(delta):
            return (delta[y == 1].mean() - delta[y == 0].mean()) / 2

        out[name + "_task_db"] = signed(contrast(z))
        if name + "_asymmetry_db" in d:
            out[name + "_lateral_db"] = signed(d[name + "_asymmetry_db"][indices])
            continue
        if "pre_" + name in d:
            pre[name] = d["pre_" + name][indices]
        if name in pre:
            delta = z - pre[name] * 10 / np.log(10)
            valid = np.isfinite(delta).all(axis=1)
            if "repair" in d:
                valid &= ~d["repair"][indices]
            out["reference_trials"] = int(valid.sum())
            if min(np.bincount(y[valid], minlength=2)) >= 2:
                label = (
                    name if d.get("baseline_verified", True) else name + "_unverified"
                )
                out[label + "_lateral_db"] = (
                    contrast(delta)[valid & (y == 1)].mean()
                    - contrast(delta)[valid & (y == 0)].mean()
                ) / 2
                out[label + "_central_db"] = np.mean(
                    [delta[valid & (y == k)][:, central].mean() for k in (0, 1)]
                )
    return out


def prepare(person, day, d):
    """Keep original ledger indices throughout. Missing references do not exclude EEG."""
    y = np.asarray(d["y"], int)
    first = np.asarray(d["first"], bool)
    eeg = np.asarray(d["eeg"], dtype=float)
    channels = list(d["channels"])
    if (
        eeg.shape != (len(y), len(channels), 200)
        or not np.isin(y, [0, 1]).all()
        or first.shape != y.shape
        or np.any(np.diff(first.astype(int)) > 0)
    ):
        raise ValueError("invalid_epochs")
    keep, clean, qc = quality(d, first)
    early = np.flatnonzero(first & keep)
    test = np.flatnonzero(~first & keep)
    cells = y
    if "repair" in d:
        cells = 2 * y + d["position"] % 2
    try:
        train = balanced(y, early, 3)
        balanced(y, test, 3)
    except ValueError:
        return None, qc
    # Inactive rows are placeholders. Only retained rows can enter any analysis.
    eeg = eeg.copy()
    eeg[~keep] = eeg[train[0]]
    b = bands(eeg)
    qc["above_100_abs"] = int((np.abs(eeg[keep]).max(axis=(1, 2)) > 100).sum())
    x = {
        "_epochs": eeg.astype(np.float32),
        **b,
        "power": np.hstack((b["mu"], b["beta"])),
    }
    x["relative"] = np.hstack(
        [v - v.mean(axis=1, keepdims=True) for v in (b["mu"], b["beta"])]
    )
    q1, m, q3 = np.percentile(eeg, [25, 50, 75], axis=-1, keepdims=True)
    if (q3 > q1).all():
        x["robust"] = power((eeg - m) / (q3 - q1))
    filtered = spatial(eeg)
    cov = covariance(filtered)
    x["oas"] = tangent(cov)
    x["diagonal"] = np.log(cov.diagonal(axis1=1, axis2=2))
    x["beta_oas"] = tangent(covariance(spatial(eeg, 13)))
    x["dynamics"] = np.hstack(
        [
            np.log(np.maximum(chunk.var(-1), 1e-24))
            for chunk in np.split(filtered, 4, axis=-1)
        ]
    )
    for key in ("cue", "start0", "start500"):
        if key in d:
            x[key] = power(d[key])
    if "emg" in d:
        x["emg"] = np.asarray(d["emg"]).reshape(len(y), -1)
    if "aux" in d:
        x["aux"] = np.asarray(d["aux"]).reshape(len(y), -1)
    if "position" in d:
        p = d["position"]
        x["order"] = np.column_stack((p, p % 2))
    markers = physiology(d, train, b, channels)
    return Visit(
        person, day, y, early, train, test, cells, x, clean, cov, qc, markers
    ), qc
