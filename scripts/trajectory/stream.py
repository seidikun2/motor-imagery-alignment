"""One WAP recording, independent of the historical calibration roster."""

from datetime import datetime
from hashlib import sha256
from pathlib import Path

import native
import numpy as np
from calibration import BANK, PREFIX
from scipy.signal import resample_poly

from mi_alignment.comparison import mi12
from mi_alignment.comparison.features import covariance, tangent
from mi_alignment.comparison.learning import validation


def _recording(path, raw, wap, checks):
    """Count all original cues before checking the header, montage or epochs."""
    rate = float(raw.info["sfreq"])
    checks["sfreq_hz"] = rate if np.isfinite(rate) else None
    date = raw.info.get("meas_date")
    if (
        isinstance(date, datetime)
        and date.tzinfo is not None
        and np.isfinite(rate)
        and rate > 0
    ):
        start = float(date.timestamp() + raw.first_time)
        checks.update(start=start, end=float(start + raw.n_times / rate))
    if not len(raw.annotations):
        raise native.Rejected("no_annotations")
    events, cuts = mi12._timeline(raw)
    cues = [(t, c) for t, c in events if c in (769, 770)]
    left = sum(c == 769 for _, c in cues)
    checks.update(
        raw_cues=len(cues),
        event_digest=sha256(np.asarray(cues, dtype="<i8").tobytes()).hexdigest(),
        left=left,
        right=len(cues) - left,
        complete=len(cues) == 40 and left == 20,
    )
    checks["marker_digest"] = sha256(
        np.asarray([s for s, c in events if c == 781], dtype="<i8").tobytes()
    ).hexdigest()
    if not cues:
        raise native.Rejected("no_cues")
    if not rate.is_integer() or rate < 100:
        raise native.Rejected("sampling_rate")
    if path.suffix.lower() == ".gdf":
        meta = {}
        wap._apply_template(raw, meta)
        checks["channels"] = meta["channel_source"]
        checks.update(validation._header(path, raw))
        if checks["header"] != "matches_mne":
            raise native.Rejected("header_unverified")
    else:
        checks.update(channels="fif_labels", header="not_gdf")
    if not set(native.CHANNELS).issubset(raw.ch_names):
        raise native.Rejected("missing_channel")
    if set(native.CHANNELS).intersection(raw.info["bads"]):
        raise native.Rejected("bad_montage_channel")
    low, high = raw.info.get("highpass"), raw.info.get("lowpass")
    if (low is not None and low > 8) or (high is not None and high < 30):
        raise native.Rejected("insufficient_bandwidth")
    if np.any(np.diff([t for t, _ in cues]) <= 0):
        raise native.Rejected("cue_order")
    return cues, events, cuts


def _epochs(raw, wap, checks, cues, events, cuts):
    fs = int(checks["sfreq_hz"])
    shape = (len(cues), len(native.CHANNELS), fs)
    task, fixation, cue = (np.full(shape, np.nan) for _ in range(3))

    def clear(start, stop):
        return not any(a < stop and b >= start for a, b in cuts)

    def window(sample):
        start = sample - raw.first_samp
        return 1e6 * raw.get_data(
            picks=native.CHANNELS,
            start=start,
            stop=start + fs,
            reject_by_annotation="NaN",
        )

    window_end = np.full(len(cues), np.nan)
    segments = wap._read_segments(raw, (0.25, 1.25), "781")
    for i, (key, row) in enumerate(zip(cues, segments, strict=True)):
        sample, code, info, _, data, reasons, delay = row
        if (sample, code) != key:
            raise native.Rejected("cue_identity")

        # Verify fixation locally, independent of current cue and task signal quality.
        pre = sample + round(mi12.INTERVAL[0] * fs)
        prior = [(t, c) for t, c in events if t < sample]
        previous = max((t for t, c in prior if c != 786), default=-1)
        markers = [t for t, c in prior if c == 786 and t >= previous]
        if (
            len(markers) == 1
            and raw.first_samp <= markers[0] <= pre
            and clear(markers[0], sample)
            and not any(c == 781 and t + round(1.5 * fs) > pre for t, c in prior)
        ):
            fixation[i] = window(pre)

        if delay is None or not np.isfinite(delay) or delay <= 0:
            continue
        mark = sample + round(delay * fs)
        if sample + fs <= mark and clear(sample, sample + fs):
            cue[i] = window(sample)
        start = mark + round(0.25 * fs)
        stop = start + fs
        if (
            reasons
            or data is None
            or data.shape[1] != fs
            or stop > raw.first_samp + raw.n_times
            or not clear(start, stop)
            or [(t, c) for t, c in events if sample <= t < stop] != [key, (mark, 781)]
        ):
            continue
        picks = [info.ch_names.index(c) for c in native.CHANNELS]
        task[i] = 1e6 * data[picks]
        window_end[i] = (stop - raw.first_samp) / fs
    return task, fixation, cue, window_end


def _valid(epochs):
    """Require >0.05 nominal µV per channel before CAR, variation and uniqueness."""
    intact = (np.ptp(epochs, axis=2) > 0.05).all(axis=1)
    return native.screen(epochs, np.zeros_like(intact), intact, return_valid=True)[2]


def _features(checks, cues, task, fixation, cue, window_end):
    fs = int(checks["sfreq_hz"])
    pos = np.flatnonzero(_valid(task))
    n = len(pos)
    checks["valid"] = n
    if not n:
        raise native.Rejected("no_valid_task")
    raw = task[pos]
    # Store this optional source mask separately. All rows remain available for testing.
    train_ok, _ = native.screen(raw, np.arange(n) < PREFIX, np.ones(n, bool))
    car = raw - raw.mean(axis=1, keepdims=True)
    motor = native.band(car, fs, native.BANDS["motor"])
    extrema = (raw == raw.min(-1, keepdims=True)) | (raw == raw.max(-1, keepdims=True))
    strict = (np.ptp(motor, axis=-1).max(1) <= 200) & (extrema.mean(-1).max(1) <= 0.05)
    if checks.get("samples_at_limits") or checks.get("samples_outside_limits"):
        strict[:] = False
    checks.update(train_retained=int(train_ok.sum()), strict_retained=int(strict.sum()))
    out = {
        "y": np.array([c - 769 for _, c in cues])[pos],
        "position": pos,
        "window_end_s": window_end[pos],
        "digests": np.array([sha256(np.ascontiguousarray(e)).hexdigest() for e in raw]),
        "cov": covariance(motor),
        "bank": np.stack([covariance(native.band(car, fs, b)) for b in BANK], axis=1),
        "eeg": resample_poly(motor, 200, fs, axis=-1, padtype="edge").astype("float32"),
        "train_ok": train_ok,
        "strict": strict,
        "ptp": np.ptp(raw, axis=2),
        "mu": np.full(car.shape[:2], np.nan),
        "beta": np.full(car.shape[:2], np.nan),
    }
    for name, epochs in (("fixation", fixation), ("cue", cue)):
        ok = _valid(epochs)[pos]
        checks[name + "_pairs"] = int(ok.sum())
        out[name] = np.full((n, 105), np.nan)
        out[name + "_ptp"] = np.full(car.shape[:2], np.nan)
        if not ok.any():
            continue
        x = epochs[pos[ok]]
        out[name + "_ptp"][ok] = np.ptp(x, axis=2)
        x -= x.mean(axis=1, keepdims=True)
        out[name][ok] = tangent(covariance(native.band(x, fs, native.BANDS["motor"])))
        if name == "fixation":
            for key, limits in (("mu", (8, 13)), ("beta", (13, 30))):
                out[key][ok] = native.db(native.band(car[ok], fs, limits)) - native.db(
                    native.band(x, fs, limits)
                )
    return out


def read(path: Path):
    """Return private checkpoint metadata and arrays in original cue order.

    MNE times are Unix seconds with an exclusive end. Unavailable times and
    unreadable counts are null. A failed signal check preserves the cue census.
    """
    checks = {
        "start": None,
        "end": None,
        "complete": None,
        "raw_cues": None,
        "left": None,
        "right": None,
        "sfreq_hz": None,
        "channels": "unknown",
        "gain": "unverified",
    }
    try:
        from motor_imagery.datasets import wap

        with wap._open(path) as raw:
            cues, events, cuts = _recording(path, raw, wap, checks)
            epochs = _epochs(raw, wap, checks, cues, events, cuts)
        arrays = _features(checks, cues, *epochs)
    except native.Rejected as error:
        return dict(checks, status=str(error)), {}
    except validation.READ_ERRORS as error:
        return dict(checks, status="input_" + type(error).__name__), {}
    return dict(checks, status="ok"), arrays
