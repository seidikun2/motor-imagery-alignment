"""One local WAP recording at a time. Never use across-visit similarity to screen EEG."""

from collections import Counter
from hashlib import sha256

import numpy as np
from pyriemann.utils.tangentspace import tangent_space
from scipy.signal import butter, periodogram, sosfiltfilt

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


def features(windows):
    """Log covariance in the fixed identity tangent space, one vector per trial."""
    filtered = sosfiltfilt(SOS, np.asarray(windows), axis=-1)
    return tangent_space(_oas(filtered), np.eye(len(CHANNELS)))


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


def extract(signal, events, counts, *, native=None, measured_medial=True, use_hf=False):
    """Match cue and control. Missing attention removes only the ERD measurement."""
    eeg = signal.get_data(picks=CHANNELS, reject_by_annotation="NaN", units="uV")

    def read(start):
        if start is None or start < 0:
            return None
        values = eeg[:, start : start + FS]
        if values.shape[1] != FS or not np.isfinite(values).all():
            return None
        if native is not None:
            data, fs = native
            a, b = round(start * fs / FS), round((start + FS) * fs / FS)
            if np.ptp(data[:, a:b], axis=1).min() <= 0.05:
                return None
        span = np.ptp(values, axis=-1)
        if span.min() <= 0.05 or span.max() > 200:
            return None
        return values

    labels, active, cues, erd, hf = [], [], [], [], []
    cuts = [
        round((a["onset"] - signal.first_time) * FS)
        for a in signal.annotations
        if a["description"].casefold().startswith(("bad boundary", "edge boundary"))
    ]
    for side, cue, start, baseline in trials(events, signal.n_times, counts, cuts):
        x, control = read(start), read(cue)
        if x is None or control is None:
            counts["signal_reject"] += 1
            continue
        labels.append(side)
        active.append(x)
        cues.append(control)
        if use_hf:
            hf.append(high_frequency(native, start))
        rest = read(baseline)
        change = np.full(2, np.nan)
        if rest is not None and measured_medial:
            before, after = bandpower(rest), bandpower(x)
            if np.all(before > 0) and np.all(after > 0):
                change = 10 * np.log10(after / before)
                counts["attention_pairs"] += 1
        erd.append(change)
    counts.update(left_kept=labels.count(0), right_kept=labels.count(1))
    if min(counts["left_kept"], counts["right_kept"]) < 6:
        counts["status"] = "Too few matched trials"
        return {}
    counts["status"] = "OK"
    arrays = {
        "x": features(active),
        "cue": features(cues),
        "y": np.array(labels),
        "erd": np.array(erd),
    }
    if hf:
        arrays["hf"] = np.array(hf)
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
    )
    return stats, arrays
