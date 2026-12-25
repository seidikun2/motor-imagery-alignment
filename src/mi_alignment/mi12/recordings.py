"""One local WAP recording at a time. Never use across-visit similarity to screen EEG."""

from collections import Counter
from hashlib import sha256

import numpy as np
from pyriemann.utils.tangentspace import tangent_space
from scipy.signal import butter, periodogram, sosfiltfilt
from scipy.stats import median_abs_deviation

from ..mechanisms import _oas

# Shared sensor labels. Do not equate FCC and FCP in different acquisition maps.
CHANNELS = [
    "FC1",
    "FCz",
    "FC2",
    "C3",
    "C1",
    "Cz",
    "C2",
    "C4",
    "CCP1h",
    "CCP2h",
    "CP1",
    "CPz",
    "CP2",
    "PZ",
]
MEDIAL = [CHANNELS.index(ch) for ch in ("FCz", "Cz", "CPz")]
CUES = (769, 770)
FS = 200
SOS = butter(4, (8, 30), "bandpass", fs=FS, output="sos")


def trials(events, stop, counts, cuts=()):
    """Sample indices on the repaired grid. Keep the class cue as the trial identity."""
    time, code = events[:, 0], events[:, 2]
    cuts = np.asarray(cuts)
    borders = np.isin(code, (768, 800, *CUES))
    for i in np.flatnonzero(np.isin(code, CUES)):
        cue = time[i]
        counts["left_cues" if code[i] == 769 else "right_cues"] += 1
        if np.count_nonzero((time == cue) & np.isin(code, CUES)) != 1:
            counts["ambiguous_cue"] += 1
            continue
        end = min(stop, time[borders & (time > cue)].min(initial=stop))
        markers = time[(code == 781) & (time > cue) & (time < end)]
        if len(markers) != 1:
            counts["no_marker" if not len(markers) else "multiple_markers"] += 1
            continue
        start = markers[0] + FS // 4
        if start + FS > end:
            counts["past_boundary"] += 1
            continue
        if np.any((cuts > cue) & (cuts < start + FS)):
            counts["discontinuity"] += 1
            continue
        if start < cue + FS:
            counts["overlap"] += 1
        prior = time[borders & (time < cue)].max(initial=-1)
        baseline = cue - FS - FS // 10
        cross = time[(code == 786) & (time >= prior) & (time < cue)]
        verified = len(cross) > 0 and cross.max() <= baseline
        verified &= not np.any((cuts > baseline) & (cuts <= cue))
        yield int(code[i] - 769), cue, start, baseline if verified else None


def _covariances(windows):
    return _oas(sosfiltfilt(SOS, np.asarray(windows), axis=-1))


def _project(covariance, *, relative):
    """Dividing by total power removes common gain, but also removes global power."""
    if relative:
        covariance = covariance / np.trace(covariance, axis1=1, axis2=2)[:, None, None]
    return tangent_space(covariance, np.eye(len(CHANNELS)))


def bandpower(epoch):
    hz, psd = periodogram(epoch[MEDIAL], fs=FS, window="hann", axis=-1)
    return np.array(
        [
            psd[:, (hz >= a) & (hz < b)].sum(axis=1).mean()
            for a, b in ((8, 13), (13, 30))
        ]
    )


def high_frequency(native, start):
    """Native sensor power as an artifact probe. Scalp EEG does not identify EMG."""
    data, fs = native
    a = round(start * fs / FS)
    epoch = data[:, a : a + round(fs)]
    epoch = epoch - epoch.mean(axis=0)
    hz, psd = periodogram(epoch, fs=fs, window="hann", axis=-1)
    band = (hz >= 40) & (hz < 90) & (abs(hz - 50) > 2) & (abs(hz - 60) > 2)
    return np.log(np.maximum(psd[:, band].sum(axis=1), 1e-12))


def _windows(eeg, starts, native, phase, counts):
    """Apply integrity checks before either amplitude rule. Never impute a window."""
    data = np.full((len(starts), len(CHANNELS), FS), np.nan)
    for i, start in enumerate(starts):
        if start is None or start < 0 or start + FS > eeg.shape[1]:
            counts[f"{phase}_unavailable"] += 1
            continue
        values = eeg[:, start : start + FS]
        if not np.isfinite(values).all():
            counts[f"{phase}_bad_or_nonfinite"] += 1
            continue
        if native is not None:
            measured, fs = native
            a, b = round(start * fs / FS), round((start + FS) * fs / FS)
            if np.ptp(measured[:, a:b], axis=1).min() <= 0.05:
                counts[f"{phase}_native_flat"] += 1
                continue
        if np.ptp(values, axis=1).min() <= 0.05:
            counts[f"{phase}_flat"] += 1
            continue
        data[i] = values
    return data


def _masks(data, phase, counts):
    """Score identical windows under the absolute and robust recording-level rules."""
    span = np.ptp(data, axis=2)
    valid = np.isfinite(span).all(axis=1)
    absolute = valid & (span.max(axis=1) <= 200)
    robust = valid.copy()
    counts[f"{phase}_above_200uv"] = int((valid & ~absolute).sum())
    if valid.any():
        peaks = span[valid].max(axis=1)
        counts[f"{phase}_max_ptp_p50_uv"] = float(np.median(peaks))
        counts[f"{phase}_max_ptp_p95_uv"] = float(np.percentile(peaks, 95))
        log_span = np.log10(span[valid])
        distance = np.abs(log_span - np.median(log_span, axis=0))
        scale = median_abs_deviation(log_span, axis=0, scale="normal")
        robust[valid] = (distance <= 5 * np.maximum(scale, 0.1)).all(axis=1)
    counts[f"{phase}_relative_outlier"] = int((valid & ~robust).sum())
    return absolute, robust


def extract(
    signal,
    events,
    counts,
    *,
    native=None,
    measured_medial=True,
    use_hf=False,
    relative=False,
):
    """Apply one paired trial mask before computing any features or scores."""
    eeg = signal.get_data(picks=CHANNELS, reject_by_annotation="NaN", units="uV")
    cuts = [
        round((a["onset"] - signal.first_time) * FS)
        for a in signal.annotations
        if a["description"].casefold().startswith(("bad boundary", "edge boundary"))
    ]
    timed = list(trials(events, signal.n_times, counts, cuts))
    counts["timed"] = len(timed)
    if not timed:
        counts.update(left_kept=0, right_kept=0, signal_reject=0)
        counts["status"] = "No timed trials"
        return {}
    labels, cues, starts, baselines = zip(*timed, strict=True)
    labels = np.asarray(labels)
    task = _windows(eeg, starts, native, "task", counts)
    cue = _windows(eeg, cues, native, "cue", counts)
    task_ok = _masks(task, "task", counts)
    cue_ok = _masks(cue, "cue", counts)
    absolute = task_ok[0] & cue_ok[0]
    robust = task_ok[1] & cue_ok[1]
    intact = np.isfinite(task).all(axis=(1, 2)) & np.isfinite(cue).all(axis=(1, 2))
    keep = robust if relative else absolute
    counts.update(
        integrity_reject=int((~intact).sum()),
        absolute_amplitude_reject=int((intact & ~absolute).sum()),
        relative_amplitude_reject=int((intact & ~robust).sum()),
        absolute_kept=int(absolute.sum()),
        relative_kept=int(robust.sum()),
        both_kept=int((absolute & robust).sum()),
        signal_reject=int((~keep).sum()),
        left_kept=int((labels[keep] == 0).sum()),
        right_kept=int((labels[keep] == 1).sum()),
    )
    if min(counts["left_kept"], counts["right_kept"]) < 6:
        counts["status"] = "Too few matched trials"
        return {}

    active, y = task[keep], labels[keep]
    erd = np.full((len(y), 2), np.nan)
    if measured_medial:
        rest = _windows(eeg, baselines, native, "attention", counts)
        baseline_ok = _masks(rest, "attention", counts)[int(relative)]
        for i, j in enumerate(np.flatnonzero(keep)):
            if baseline_ok[j]:
                before, after = bandpower(rest[j]), bandpower(active[i])
                if np.all(before > 0) and np.all(after > 0):
                    erd[i] = 10 * np.log10(after / before)
    counts["attention_pairs"] = int(np.isfinite(erd).all(axis=1).sum())
    covariance = _covariances(active)
    arrays = {
        "x": _project(covariance, relative=relative),
        "cue": _project(_covariances(cue[keep]), relative=relative),
        "y": y,
        "erd": erd,
    }
    if relative:
        # Keep a paired control on the exact same trials without removing total power.
        arrays["full_cov"] = _project(covariance, relative=False)
    if use_hf:
        hf = np.stack(
            [high_frequency(native, start) for start in np.asarray(starts)[keep]]
        )
        global_db = hf.mean(axis=1) * (10 / np.log(10))
        for side, name in enumerate(("left", "right")):
            counts[f"hf_{name}_db"] = float(np.median(global_db[y == side]))
        arrays["hf"] = hf - hf.mean(axis=1, keepdims=True) if relative else hf
    counts["status"] = "OK"
    return arrays


def process(path, config):
    """Use the installed local study's channel mapping, artifact repair and annotations."""
    from wap.data import read_recording, stimulus_events
    from wap.preprocessing import repair_signal

    raw = read_recording(path, config)
    events = stimulus_events(raw, config["stim"], supplement=True).copy()
    # Map events once, including 781, before the WAP reader drops stimulus channels.
    events[:, 0] = np.rint((events[:, 0] - raw.first_samp) * FS / raw.info["sfreq"])
    fingerprint = sha256(raw.get_data(picks="eeg", exclude=[]).tobytes()).hexdigest()
    stats = Counter(
        fingerprint=fingerprint,
        starts=int((events[:, 2] == 768).sum()),
        ends=int((events[:, 2] == 800).sum()),
    )
    repaired = repair_signal(raw, config)
    qc, signal = repaired["qc"], repaired["raw"]
    stats.update(
        interpolated=int(qc.action.eq("interpolated").sum()),
        excluded=int(qc.action.eq("excluded").sum()),
        review=int(qc.amplitude_outlier.sum()),
    )
    if (
        set(signal.ch_names) != set(config["preprocessing"]["expected_channels"])
        or not set(CHANNELS).issubset(signal.ch_names)
        or signal.info["sfreq"] != FS
    ):
        stats["status"] = "Incompatible montage or rate"
        return stats, {}
    measured = set(qc.loc[qc.action.eq("retained"), "channel"])
    stats["medial_repaired"] = sum(CHANNELS[i] not in measured for i in MEDIAL)
    picks = [ch for ch in CHANNELS if ch in measured]
    native = (raw.get_data(picks=picks, units="uV"), raw.info["sfreq"])
    stats["native_hz"] = float(native[1])
    stats["lowpass_hz"] = float(raw.info["lowpass"] or 0)
    use_hf = (
        len(picks) == len(CHANNELS) and native[1] >= 200 and stats["lowpass_hz"] >= 90
    )
    stats["hf_available"] = bool(use_hf)
    arrays = extract(
        signal,
        events,
        stats,
        native=native,
        measured_medial=not stats["medial_repaired"],
        use_hf=use_hf,
        relative=config.get("_mi12_relative", False),
    )
    return stats, arrays
