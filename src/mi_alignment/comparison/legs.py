"""Public lower-limb EEG. Keep Zuo codes A/B until conflicting side labels are resolved.

Zuo Figshare v3 channel order and event row follow the nm001372 conversion README.
IMU-MI_A uses the 24 Classic Arrow trials labelled in the nm000316 foot EDF sidecar.
Its labels are provisional and the same cue order recurs across participants.
"""

import re
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.io.matlab import MatReadError
from scipy.signal import resample_poly

from ..data import Unavailable, table

CHANNELS = ("FC3", "FCZ", "FC4", "C3", "CZ", "C4", "CP3", "CPZ", "CP4")
_EOG = ("HEOL", "HEOR")
# fmt: off
_ZUO = (
    "FP1", "FP2", "FZ", "F3", "F4", "F7", "F8", "FCZ", "FC3", "FC4", "FT7", "FT8",
    "CZ", "C3", "C4", "T3", "T4", "CPZ", "CP3", "CP4", "TP7", "TP8",
    "PZ", "P3", "P4", "T5", "T6", "OZ", "O1", "O2", "HEOL", "HEOR",
)
# fmt: on
_PATTERNS = {
    "zuo": r"sub-(\d+)_ses-(\d+)_task-mi(?:\.mat|_eeg\.vhdr)",
    "imu": r"sub-(\d+)_ses-(\d+)_task-imagery_acq-foot_run-1_eeg\.edf",
}


def inventory(dataset: str, root: Path):
    """Discover one unambiguous raw file per participant and acquisition session."""
    pattern = re.compile(_PATTERNS[dataset], re.IGNORECASE)
    found = {}
    for path in Path(root).rglob("sub-*"):
        match = pattern.fullmatch(path.name)
        if match:
            person, session = map(int, match.groups())
            key = f"P{person:03}", session
            if key in found:
                raise Unavailable(
                    "Duplicate lower-limb recording. Choose a single release."
                )
            found[key] = path
    for key in sorted(found):
        yield *key, found[key]


def dependencies(path):
    """Files required for one recording and its cache identity."""
    path = Path(path)
    if path.suffix.lower() == ".mat":
        return (path,)
    events = path.with_name(path.stem.removesuffix("_eeg") + "_events.tsv")
    if path.suffix.lower() == ".vhdr":
        return path, events, path.with_suffix(".eeg"), path.with_suffix(".vmrk")
    return path, events


def _zuo_events(samples, codes):
    if len(samples) != 300:
        raise Unavailable("Expected 100 complete Zuo trials")
    onset, end, rest = samples.reshape(-1, 3).T
    start, stop, pause = codes.reshape(-1, 3).T
    if not (
        np.isin(start, [2, 5]).all()
        and (stop == start + 1).all()
        and (pause == 4).all()
        and np.allclose((end - onset) / 500, 4, atol=0.1)
        and np.allclose((rest - end) / 500, 4, atol=0.1)
        and (rest[:-1] < onset[1:]).all()
        and np.flatnonzero(np.diff(onset) > 14 * 500).tolist() == [49]
        and ((start == 2).reshape(2, 50).sum(axis=1) == 25).all()
    ):
        raise Unavailable("Inconsistent Zuo event sequence or block boundary")
    return onset, (start == 5).astype(int)


def _mat(path):
    try:
        arrays = loadmat(path, variable_names=["EEG", "data"])
    except NotImplementedError as exc:
        raise Unavailable("MAT v7.3 requires the converted NEMAR release") from exc
    except (MatReadError, ValueError, OSError) as exc:
        raise Unavailable("Unreadable Zuo MAT recording") from exc
    matrices = [arrays[k] for k in ("EEG", "data") if k in arrays]
    if len(matrices) != 1 or matrices[0].ndim != 2 or not np.isrealobj(matrices[0]):
        raise Unavailable("Expected one raw Zuo matrix named EEG or data")
    x = matrices[0] if matrices[0].shape[0] == 33 else matrices[0].T
    if x.shape[0] != 33 or not np.isin(x[-1], [0, 2, 3, 4, 5, 6]).all():
        raise Unavailable("Invalid Zuo channel count or event row")
    marker = x[-1]
    samples = np.flatnonzero((marker != 0) & np.r_[True, marker[:-1] == 0])
    onset, y = _zuo_events(samples, marker[samples])
    picks = [_ZUO.index(c) for c in CHANNELS + _EOG]
    return np.asarray(x[picks], dtype=float), onset, y


def _bids(dataset, path, fs):
    import mne

    rows = table(dependencies(path)[1])
    try:
        samples = np.array([int(r["sample"]) for r in rows])
        times = np.array([float(r["onset"]) for r in rows])
        labels = [r["trial_type"] for r in rows]
        if dataset == "zuo":
            codes = np.asarray(labels, dtype=int)
        duration = np.array([float(r["duration"]) for r in rows])
    except (ValueError, KeyError) as exc:
        raise Unavailable("Invalid NEMAR event table") from exc
    if not np.allclose(samples, times * fs, rtol=0, atol=0.5):
        raise Unavailable("Mismatched event samples and times")
    if dataset == "zuo":
        # The BIDS value indexes the marker table. Only trial_type carries the original code.
        onset, y = _zuo_events(samples, codes)
        reader, channels = mne.io.read_raw_brainvision, CHANNELS + _EOG
    else:
        if not (
            labels.count("left_foot") == labels.count("right_foot") == 12
            and len(labels) == 24
            and np.allclose(duration, 4)
            and (np.diff(samples) >= 4 * fs).all()
        ):
            raise Unavailable("Expected 24 ordered IMU Classic Arrow foot cues")
        onset, y = samples, (np.array(labels) == "right_foot").astype(int)
        reader, channels = mne.io.read_raw_edf, CHANNELS
    with reader(path, preload=False, verbose=False) as raw:
        names = [name.upper() for name in raw.ch_names]
        if (
            raw.info["sfreq"] != fs
            or not set(channels).issubset(names)
            or len(set(names)) != len(names)
        ):
            raise Unavailable("Unexpected public leg montage or sampling rate")
        if dataset == "zuo":
            markers, _ = mne.events_from_annotations(raw, verbose=False)
            if not np.array_equal(
                markers[:, (0, 2)], np.column_stack((samples, codes - 1))
            ):
                raise Unavailable("Zuo BrainVision markers disagree with BIDS events")
        x = raw.get_data(
            picks=[names.index(c) for c in channels], reject_by_annotation="NaN"
        )
    return x * 1e6, onset, y


def read(dataset, path):
    """Extract independent 1 s windows in µV. Trial membership precedes any QC."""
    path = Path(path)
    if not re.fullmatch(_PATTERNS[dataset], path.name, re.IGNORECASE):
        raise Unavailable("Unexpected lower-limb recording name")
    for item in dependencies(path):
        if not item.is_file():
            raise Unavailable("Missing public leg signal or sidecar")
        with item.open("rb") as stream:
            if stream.read(100).startswith((b"/annex/", b"version https://git-lfs")):
                raise Unavailable(
                    "Fetch NEMAR signal files. Only pointers are present."
                )
    fs = 500 if dataset == "zuo" else 1000
    x, onset, y = (
        _mat(path) if path.suffix.lower() == ".mat" else _bids(dataset, path, fs)
    )
    offsets = {"cue": 0, "eeg": 2}
    if dataset == "zuo":
        offsets["pre"] = -1.5
    if onset[0] + min(offsets.values()) * fs < 0 or onset[-1] + 4 * fs > x.shape[1]:
        raise Unavailable("Public leg windows outside the recording")
    position = np.arange(len(y))
    out = {
        "y": y,
        "first": position < len(y) // 2,
        "channels": CHANNELS,
        "position": position,
        "baseline_verified": False,
    }
    peak = np.zeros(len(y))
    for name, offset in offsets.items():
        samples = onset[:, None] + int(offset * fs) + np.arange(fs)
        epochs = x[:, samples].transpose(1, 0, 2)
        eeg = epochs[:, : len(CHANNELS)]
        if not np.isfinite(eeg).all():
            raise Unavailable("Invalid or annotated EEG samples in public leg windows")
        peak = np.maximum(peak, np.ptp(eeg, axis=2).max(axis=1))
        out[name] = resample_poly(
            eeg - eeg.mean(axis=1, keepdims=True), 200, fs, axis=-1, padtype="mean"
        )
        if name == "eeg" and dataset == "zuo":
            aux = epochs[:, len(CHANNELS) :].var(axis=2)
            if np.isfinite(aux).all() and (aux > 0).all():
                out["aux"] = np.log(aux)
    out["ptp_uv"] = peak
    return out
