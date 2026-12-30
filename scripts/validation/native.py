"""Reconcile local MI-12 epochs with native samples. No signal is inferred from overlaps."""

from hashlib import sha256
from math import gcd

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt
from scipy.stats import median_abs_deviation

from mi_alignment.comparison import mi12
from mi_alignment.comparison.features import covariance, tangent
from mi_alignment.comparison.learning import validation

CHANNELS = list(mi12.CHANNELS)
CENTER = [CHANNELS.index(c) for c in ("FCz", "Cz", "CPz")]
BANDS = {"motor": (8, 30), "high": (35, 45), "slow": (1, 4)}


class Rejected(ValueError):
    """Fixed reason codes suitable for aggregate reports."""


def extract(path, selection, data):
    """Use the verified one-second WAP interval directly, with no later QC window."""
    from motor_imagery.datasets import wap

    keys, y, pos, n, delay, _, _ = mi12.read_window(*selection["start250"])
    checks, ids, task = validation._native(path, keys, y, pos, delay, n)
    header = "matches_mne" if path.suffix.lower() == ".gdf" else "not_gdf"
    if checks["header"] != header:
        raise Rejected("header_unverified")
    if (
        checks["timing"] != "matched"
        or checks["native_cues"] != n
        or checks["matched_trials"] != len(y)
        or checks["order_errors"]
        or not np.array_equal(ids, np.arange(len(y)))
    ):
        raise Rejected("timing_or_identity")
    if checks["bad_channels"]:
        raise Rejected("bad_montage_channel")
    rate = checks["sfreq_hz"]
    if not float(rate).is_integer() or rate < 100:
        raise Rejected("sampling_rate")
    fs = int(rate)
    if task.shape != (len(y), len(CHANNELS), fs):
        raise Rejected("native_shape")
    with wap._open(path) as raw:
        if header == "matches_mne":
            wap._apply_template(raw, {"channel_source": "fif_labels"})
        if not set(CHANNELS).issubset(raw.ch_names) or raw.info["sfreq"] != fs:
            raise Rejected("montage_or_rate")
        events, cuts = mi12._timeline(raw)
        start = raw.first_samp
        stop = start + raw.n_times
        fixation = np.full_like(task, np.nan)
        cue = np.full_like(task, np.nan)
        checks["lowpass_hz"] = float(raw.info["lowpass"] or rate / 2)

        def epoch(t):
            return 1e6 * raw.get_data(
                picks=CHANNELS,
                start=t - start,
                stop=t - start + fs,
                reject_by_annotation="NaN",
            )

        for i, k in enumerate(keys):
            sample = int(k[-1])
            mark = sample + round(delay[i] * fs)
            a = mark + round(0.25 * fs)
            if (
                [(t, c) for t, c in events if sample <= t < a + fs]
                != [(sample, 769 + y[i]), (mark, 781)]
                or a < start
                or a + fs > stop
                or any(l < a + fs and r >= a for l, r in cuts)
            ):
                task[i] = np.nan
                continue
            if sample + fs <= mark and not any(
                l < sample + fs and r >= sample for l, r in cuts
            ):
                cue[i] = epoch(sample)
            pre = sample + round(mi12.INTERVAL[0] * fs)
            if (
                pre >= start
                and mi12._verified(events, cuts, sample, delay[i], fs, stop)
                and not any(
                    t < sample and c == 781 and t + round(1.5 * fs) > pre
                    for t, c in events
                )
            ):
                fixation[i] = epoch(pre)
    checks.update(
        delay_s=float(np.median(delay)),
        cue_overlap=int((delay < 1).sum()),
        gain="unverified",
        feedback="unobserved" if keys[0][2] == "BarTrn1" else "open_loop",
    )
    return checks, {
        "task": task,
        "fixation": fixation,
        "cue": cue,
        "cache": data["eeg"],
    }


def band(x, fs, limits):
    return sosfiltfilt(
        butter(4, limits, btype="bandpass", fs=fs, output="sos"), x, axis=-1
    )


def db(x):
    return 10 * np.log10(np.maximum(np.var(x, axis=-1), 1e-24))


def screen(x, early, eligible, *, return_valid=False):
    """Reject duplicate epochs in order. Fit channel thresholds using early trials only."""
    z = np.ptp(x, axis=2)
    varying = np.ptp(x - x[:, :1], axis=2).max(1) > 0
    valid = eligible & np.isfinite(x).all(axis=(1, 2)) & (z > 0).all(axis=1) & varying
    intact = int(valid.sum())
    seen = set()
    for i in np.flatnonzero(valid):
        token = sha256(np.ascontiguousarray(x[i])).digest()
        if token in seen:
            valid[i] = False
        seen.add(token)
    counts = {
        "invalid": int(eligible.sum() - intact),
        "duplicates": int(intact - valid.sum()),
    }
    log = np.log10(np.maximum(z, 1e-30))
    ref = log[early & valid]
    keep = np.zeros(len(x), bool)
    if len(ref) >= 6:
        limit = 5 * np.maximum(0.1, median_abs_deviation(ref, axis=0, scale="normal"))
        keep = valid & (np.abs(log - np.median(ref, axis=0)) <= limit).all(axis=1)
    counts.update(screened_out=int(valid.sum() - keep.sum()), retained=int(keep.sum()))
    if return_valid:
        return keep, counts, valid
    return keep, counts


def waveform(raw, cached, fs, ids):
    """Compare CAR waveforms on common time samples, independently of nominal gain."""
    if not ids.any():
        return {}
    factor = gcd(200, fs)
    # A jump from a large channel offset to zero produces a bandpass transient.
    x = resample_poly(raw[ids], 200 // factor, fs // factor, axis=-1, padtype="edge")
    a, b = [
        band(z - z.mean(axis=1, keepdims=True), 200, BANDS["motor"])[:, :, 20:-20]
        for z in (x, cached[ids])
    ]
    a -= a.mean(-1, keepdims=True)
    b -= b.mean(-1, keepdims=True)
    u, v = [np.linalg.norm(z, axis=-1) for z in (a, b)]
    ok = (u > 0) & (v > 0)
    if not ok.any():
        return {}
    return {
        "waveform_r": float(np.median((a * b).sum(-1)[ok] / (u[ok] * v[ok]))),
        "native_cache_rms_ratio": float(np.median(u[ok] / v[ok])),
        "relationship_trials": int(ids.sum()),
    }


def transform(data, epochs, checks):
    fs = int(checks["sfreq_hz"])
    y, early = data["y"], data["first"]
    keep = ~data["repair"]
    out = {"y": y, "early": early, "position": data["position"]}
    checks.update(
        trials=len(y),
        repaired=int((~keep).sum()),
        raw_cues=int(data["raw_cues"]),
        muscle_report=("reported" if data["reported"] else "negative")
        if data["report_known"]
        else "unknown",
    )
    task = epochs["task"]
    finite = (
        keep
        & np.isfinite(task).all(axis=(1, 2))
        & np.isfinite(epochs["cache"]).all(axis=(1, 2))
    )
    checks.update(waveform(task, epochs["cache"], fs, finite))
    initial = waveform(task, epochs["cache"], fs, finite & early)
    checks.update(early_waveform_r=initial.get("waveform_r"))
    for name, x in epochs.items():
        rate = 200 if name == "cache" else fs
        mask, counts = screen(x, early, keep)
        out[name + "_ok"] = mask
        checks.update({name + "_" + k: v for k, v in counts.items()})
        valid = (
            finite
            if name in ("task", "cache")
            else keep & np.isfinite(x).all(axis=(1, 2))
        )
        if valid.any():
            checks[name + "_ptp_uv"] = float(np.median(np.ptp(x[valid], axis=2).max(1)))
        if not mask.any():
            out[name + "_strict"] = mask
            continue
        epochs_ok = x[mask]
        repeated = (
            (epochs_ok == epochs_ok.min(-1, keepdims=True))
            | (epochs_ok == epochs_ok.max(-1, keepdims=True))
        ).mean(-1).max(1) > 0.05
        car = epochs_ok - epochs_ok.mean(axis=1, keepdims=True)
        for key, limits in BANDS.items():
            if name == "cache" and key != "motor":
                continue
            filtered = band(car, rate, limits)
            if key == "motor":
                band_range = np.ptp(filtered, axis=-1).max(1)
                checks[name + "_motor_ptp_uv"] = float(np.median(band_range))
                checks[name + "_repeated_extrema"] = int(repeated.sum())
                checks[name + "_above_200"] = int(
                    (np.ptp(epochs_ok, axis=2).max(1) > 200).sum()
                )
                strict = mask.copy()
                strict[mask] = (band_range <= 200) & ~repeated
                if checks.get("samples_outside_limits", 0) or checks.get(
                    "samples_at_limits", 0
                ):
                    strict[:] = False
                out[name + "_strict"] = strict
            features = tangent(covariance(filtered))
            target = np.full((len(y), features.shape[1]), np.nan)
            target[mask] = features
            out[name + "_" + key] = target
        if name != "cache":
            for key, limits in (("mu", (8, 13)), ("beta", (13, 30))):
                powers = np.full((len(y), len(CHANNELS)), np.nan)
                powers[mask] = db(band(car, rate, limits))
                out[name + "_" + key] = powers
    return out


def read(job, *, process=transform):
    """All four cached ledgers must agree before reading the matching recording."""
    _, _, paths, _, load = job
    key, selection, flags, master = load.args[:4]
    if master is None or len(paths) != len(mi12.WINDOWS) + 1:
        raise Rejected("no_verified_recording")
    for path, index in selection.values():
        with np.load(path, allow_pickle=False) as archive:
            if not np.isin(archive["y"][index], (0, 1)).all():
                raise Rejected("invalid_cache_labels")
    data = mi12.session(key, selection, flags, None)
    if any(
        data[k].shape != (len(data["y"]), len(CHANNELS), 200)
        for k in ("eeg", "cue", "start0", "start500")
    ):
        raise Rejected("cache_shape")
    checks, epochs = extract(paths[-1], selection, data)
    fingerprint = sha256(np.ascontiguousarray(epochs["task"])).hexdigest()
    keys, _, _, _, delay, *_ = mi12.read_window(*selection["start250"])
    ledger = keys[0]
    elapsed = np.array([k[-1] - ledger[-1] for k in keys]) / checks["sfreq_hz"]
    data["window_end_s"] = elapsed + delay + 1.25
    features = process(data, epochs, checks)
    return (
        checks,
        features,
        fingerprint,
        sha256(str(ledger[1]).upper().strip().encode()).hexdigest(),
        int(ledger[3]),
    )
