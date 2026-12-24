"""Descriptive EEG measures for cued hand imagery, never decoder inputs.

One-second Hann spectra compare +2 to +3 s with −1.5 to −0.5 s from the cue.
Negative task changes indicate suppression. Lateralization is ipsilateral minus
contralateral change, with equal hand weights. A positive contrast alone cannot
distinguish contralateral ERD from ipsilateral ERS. Signed trial measures use
the hand label and are zero for non-hand events. Always mask them with 'hand'.
The *_asymmetry_db trial vectors use C4 change minus C3 change, with no
sign flip by hand. These can enter comparisons that must be blind to labels.

C3/C4 constitute the common comparison. Native sensitivity measures use O1/O2
or C3/C4 minus the mean of four immediate neighbours when available. All
summaries use the first block except explicit second-block and split measures.
The absolute block gap describes repeatability within a visit. The two block
values support estimation of reliability across participants.
"""

import numpy as np
from scipy.signal import periodogram

from ..replay import BANDS

CENTRAL = ("C3", "C4")
SURROUND = (("FC3", "C1", "C5", "CP3"), ("FC4", "C2", "C6", "CP4"))


def _db(power):
    # Finite numerical floor for silent bins in the log-spectrum fit.
    return 10 * np.log10(np.maximum(power, 1e-24))


def _background(psd):
    """Fit a log-linear 1/f background using flanks at 3–6 and 32–45 Hz.

    This is a sensitivity model. The residual is spectral excess over the
    fitted background, without identifying separate oscillatory generators.
    """
    hz = np.arange(46)
    design = np.column_stack((np.ones(46), np.log10(np.maximum(1, hz))))
    flank = ((hz >= 3) & (hz <= 6)) | (hz >= 32)
    coefficients = _db(psd[..., flank]) @ np.linalg.pinv(design[flank]).T
    return 10 ** ((coefficients @ design.T) / 10), -coefficients[..., 1] / 10


def _spectra(x, fs, channels, intervals):
    """Return trial × interval × electrode × Hz arrays without copying whole runs."""

    def windows(names):
        indices = [channels.index(c) for c in names]
        return np.stack([x[:, indices, sl] for sl in intervals], axis=1, dtype=float)

    central = windows(CENTRAL)
    pairs = {"central": central}
    if {"O1", "O2"} <= set(channels):
        pairs["posterior"] = windows(("O1", "O2"))
    if all(set(group) <= set(channels) for group in SURROUND):
        neighbours = [windows(group).mean(axis=2) for group in SURROUND]
        pairs["laplacian"] = central - np.stack(neighbours, axis=2)
    return {
        name: periodogram(pair, fs=fs, window="hann", axis=-1)[1][..., :46]
        for name, pair in pairs.items()
    }


def _checks(x, aux, intervals):
    """Flag flat or >200 µV peak-to-peak channels in either window, retaining trials."""
    span = np.stack([np.ptp(x[:, :, sl], axis=-1) for sl in intervals])
    peak = span.max(axis=(0, 2))
    controls = {
        "eeg_ptp_uv": peak,
        "artifact": (span.min(axis=(0, 2)) <= 0) | (peak > 200),
    }
    if aux is not None:
        aux = np.asarray(aux)
        if (
            aux.ndim != 3
            or aux.shape[::2] != x.shape[::2]
            or not np.isfinite(aux).all()
        ):
            raise ValueError("Expected finite, synchronized auxiliary channels")
        if aux.shape[1]:
            # AC amplitude in the active interval. EOG and EMG are not interchangeable.
            rms = np.std(aux[:, :, intervals[1]], axis=-1, dtype=float)
            controls["aux_rms_uv"] = np.sqrt((rms**2).mean(axis=1))
    return controls


def measure(x, fs, channels, y, first, *, aux=None, individual=None):
    """Measure one visit in microvolts, from −2 s to +3 s, with hand labels 1/2.

    Fit candidate peak bins only in the source first-block pre-cue spectrum.
    Pass the returned JSON dictionary as individual on every follow-up. The
    three-bin bands around these maxima may overlap. The maxima are descriptive,
    including when no clear peak is present. SNR is pooled pre-cue band power
    relative to fitted background in the same band. Absolute dB use 1 µV².
    """
    x, y, first = np.asarray(x), np.asarray(y), np.asarray(first, bool)
    channels = tuple(c.strip().upper() for c in channels)
    if (
        fs < 100
        or int(fs) != fs
        or y.ndim != 1
        or first.shape != y.shape
        or x.shape != (len(y), len(channels), 5 * fs)
        or not set(CENTRAL) <= set(channels)
        or len(set(channels)) != len(channels)
        or not np.isin(y, (1, 2, 3, 4)).all()
        or not np.isfinite(x).all()
        or not np.isin([1, 2], y[first]).all()
    ):
        raise ValueError(
            "Expected finite five-second EEG with C3/C4 and both source hands"
        )
    fs = int(fs)
    intervals = (slice(fs // 2, fs // 2 + fs), slice(4 * fs, 5 * fs))
    pairs = _spectra(x, fs, channels, intervals)
    central = pairs["central"]
    hand = y <= 2
    sign = (y == 1).astype(int) - (y == 2)
    trials = _checks(x, aux, intervals)
    trials["hand"] = hand
    learned = {}
    summary = {}

    def balanced(v, block=first):
        return (v[block & (y == 1)].mean(axis=0) + v[block & (y == 2)].mean(axis=0)) / 2

    def lateral(v):
        return sign * (v[:, 1] - v[:, 0])

    def record(key, values):
        trials[key] = values
        summary[key] = float(balanced(values))

    clean = first & ~trials["artifact"]
    summary["artifact_pct"] = float(100 * trials["artifact"][hand & first].mean())
    summary["eeg_ptp_uv"] = float(np.median(trials["eeg_ptp_uv"][hand & first]))
    if "aux_rms_uv" in trials:
        rms = trials["aux_rms_uv"]
        summary["aux_rms_uv"] = float(balanced(rms))
        summary["aux_right_minus_left_uv"] = float(2 * balanced(sign * rms))

    pooled = balanced(central[:, 0]).mean(axis=0)
    floor, exponent = _background(pooled)
    background, _ = _background(central)
    summary["baseline_exponent"] = float(exponent)
    summary["baseline_offset_db"] = float(_db(floor[1]))
    excess = _db(pooled) - _db(floor)

    def change(level):
        return level[:, 1] - level[:, 0]

    for band, (lo, hi) in BANDS.items():
        key = f"{band}_peak_hz"
        peak = lo + np.argmax(excess[lo:hi]) if individual is None else individual[key]
        if not lo <= peak < hi or int(peak) != peak:
            raise ValueError(f"Invalid source {band} peak")
        summary[key] = learned[key] = int(peak)
        summary[f"{band}_peak_excess_db"] = float(excess[int(peak)])
        bins = slice(lo, hi)
        summary[f"{band}_snr_db"] = float(
            _db(pooled[bins].sum()) - _db(floor[bins].sum())
        )

        def power(psd, region=bins):
            return _db(psd[..., region].sum(axis=-1))

        level = power(central)
        delta = change(level)
        trials[f"{band}_asymmetry_db"] = delta[:, 1] - delta[:, 0]
        contrast = lateral(delta)
        record(f"{band}_db", contrast)
        record(f"{band}_baseline_db", lateral(level[:, 0]))
        record(f"{band}_task_db", lateral(level[:, 1]))
        for label, side in ((1, "right"), (2, "left")):
            mask = first & (y == label)
            for j, channel in enumerate(("c3", "c4")):
                stem = f"{band}_{side}_{channel}"
                summary[f"{stem}_db"] = float(delta[mask, j].mean())
                summary[f"{stem}_baseline_db"] = float(level[mask, 0, j].mean())
        for side, direction in (("ipsi", 1), ("contra", -1)):
            values = np.where(sign == direction, delta[:, 1], delta[:, 0])
            record(f"{band}_{side}_db", np.where(hand, values, 0.0))

        noise = lateral(change(power(background)))
        record(f"{band}_aperiodic_db", noise)
        record(f"{band}_periodic_db", contrast - noise)
        personal = power(central, slice(int(peak) - 1, int(peak) + 2))
        record(f"{band}_individual_db", lateral(change(personal)))
        for name, psd in pairs.items():
            if name != "central":
                record(f"{band}_{name}_db", lateral(change(power(psd))))
        if np.isin([1, 2], y[clean]).all():
            summary[f"{band}_clean_db"] = float(balanced(contrast, clean))
        if np.isin([1, 2], y[~first]).all():
            late = float(balanced(contrast, ~first))
            summary[f"{band}_second_db"] = late
            summary[f"{band}_split_gap_db"] = abs(summary[f"{band}_db"] - late)
    if not np.isfinite(list(summary.values())).all() or not all(
        np.isfinite(v).all() for v in trials.values()
    ):
        raise ValueError("Nonfinite physiology measure")
    return summary, trials, learned
