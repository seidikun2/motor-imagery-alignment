"""Native MAT conventions. Canonical labels are right 1, left 2 throughout."""

from dataclasses import dataclass

import numpy as np
from scipy.io import loadmat

from .. import data, replay, stieger
from ..data import Unavailable

A_CHANNELS = [
    "FZ",
    "FC3",
    "FC1",
    "FCZ",
    "FC2",
    "FC4",
    "C5",
    "C3",
    "C1",
    "CZ",
    "C2",
    "C4",
    "C6",
    "CP3",
    "CP1",
    "CPZ",
    "CP2",
    "CP4",
    "P1",
    "PZ",
    "P2",
    "POZ",
]
B_CHANNELS = ["C3", "CZ", "C4"]
COMMON = ("FC1", "FC2", "C3", "CZ", "C4", "CP1", "CP2")


@dataclass
class Visit:
    day: int
    x: np.ndarray
    labels: np.ndarray
    channels: list
    fs: int
    cue: int
    recorded: int

    def __post_init__(self):
        if (
            self.x.ndim != 3
            or self.x.shape
            != (len(self.labels), len(self.channels), self.cue + 2 * self.fs)
            or len(set(self.channels)) != len(self.channels)
            or not {"C3", "C4"} <= set(self.channels)
            or not np.isfinite(self.x).all()
        ):
            raise Unavailable("invalid EEG prefix or montage")
        if len(self.labels) == 0 or not np.isin([1, 2], self.labels).all():
            raise Unavailable("insufficient hands")


def _ints(v):
    x = np.asarray(v, dtype=float).reshape(-1)
    if not np.all(np.isfinite(x)) or np.any(x != np.floor(x)):
        raise Unavailable("noninteger indices or labels")
    return x.astype(np.int64)


def _text(x):
    return str(np.asarray(x).item()).strip().upper()


def _cut(x, onsets, y, channels, fs):
    if (
        x.ndim != 2
        or len(onsets) != len(y)
        or x.shape[1] < len(channels)
        or np.any(np.diff(onsets) <= 0)
    ):
        raise Unavailable("invalid continuous samples or chronology")
    kept = []
    for cue, label in zip(onsets, y, strict=True):
        if cue < 2 * fs or cue + 2 * fs > len(x):
            continue
        a = np.asarray(x[cue - 2 * fs : cue + 2 * fs, : len(channels)].T, dtype=float)
        if np.all(np.isfinite(a)) and np.all(np.ptp(a, axis=1) > 0):
            kept.append((a, int(label)))
    return kept


def _visit(day, kept, channels, fs, recorded):
    if not kept:
        raise Unavailable("no eligible trials")
    x, y = zip(*kept, strict=True)
    return Visit(day, np.stack(x), np.asarray(y), channels, fs, 2 * fs, recorded)


def _openbmi_stream(path, *, auxiliary=False):
    # Restrict this protocol to the offline training phase.
    train = loadmat(
        path, variable_names=["EEG_MI_train"], struct_as_record=False, squeeze_me=True
    )["EEG_MI_train"]
    if train.fs != 1000:
        raise Unavailable("unexpected OpenBMI sampling rate")
    names = [_text(s) for s in np.ravel(train.chan)]
    if not set(COMMON) <= set(names) or len(names) != train.x.shape[1]:
        raise Unavailable("unexpected OpenBMI montage")
    classes = getattr(train, "class")
    mapping = {_text(s): float(_text(v)) for v, s in classes}
    if len(classes) != 2 or mapping != {"RIGHT": 1, "LEFT": 2}:
        raise Unavailable("unexpected OpenBMI hand map")
    labels = _ints(train.y_dec)
    # Use t directly as in the MOABB Lee2019 loader.
    onsets = _ints(train.t)
    if not np.isin(labels, (1, 2)).all():
        raise Unavailable("invalid OpenBMI trial label")
    run = train.x, onsets, labels, names, 1000
    if auxiliary:
        emg = getattr(train, "EMG", None)
        if emg is not None and np.shape(emg) != (len(train.x), 4):
            emg = None
        yield (*run, emg)
    else:
        yield run


def _bnci_stream(path, dataset, *, auxiliary=False):
    is_a = dataset == "bnci2a"
    channels = A_CHANNELS if is_a else B_CHANNELS
    fs = 250
    samples_to_cue = fs * (2 if is_a else 3)
    records = loadmat(
        path, variable_names=["data"], struct_as_record=False, squeeze_me=True
    )["data"]
    for run in np.asarray(records, dtype=object).ravel(order="F"):
        indices = _ints(run.trial)
        if not len(indices):
            continue
        if run.fs != fs or run.X.ndim != 2 or run.X.shape[1] != len(channels) + 3:
            raise Unavailable("invalid BNCI montage or sampling rate")
        labels = _ints(run.y)
        if not np.isin(labels, (1, 2, 3, 4) if is_a else (1, 2)).all():
            raise Unavailable("invalid BNCI target")
        if hasattr(run, "classes"):
            names = [_text(s).replace("_", " ") for s in np.ravel(run.classes)]
            if names[:2] != ["LEFT HAND", "RIGHT HAND"]:
                raise Unavailable("unexpected BNCI hand map")
        # BNCI trial starts are one-based. The first two event codes are
        # reversed relative to Stieger. Keep feet and tongue in the stream.
        y = np.where(labels <= 2, 3 - labels, labels)
        result = run.X, indices - 1 + samples_to_cue, y, channels, fs
        if auxiliary:
            yield (*result, run.X[:, -3:])
        else:
            yield result


def continuous(dataset, path):
    """Yield each native run and cue onsets before any exclusion or cropping."""
    if dataset not in ("openbmi", "bnci2a", "bnci2b"):
        raise ValueError("Unsupported continuous dataset")
    stream = (
        _openbmi_stream(path) if dataset == "openbmi" else _bnci_stream(path, dataset)
    )
    for x, cues, y, names, fs in stream:
        if (
            len(set(names)) != len(names)
            or len(cues) != len(y)
            or np.any(np.diff(cues) <= 0)
        ):
            raise Unavailable("invalid montage or chronology")
        yield x, cues, y, names, fs


def openbmi(path, day):
    x, cues, labels, names, fs = next(continuous("openbmi", path))
    return _visit(day, _cut(x, cues, labels, names, fs), names, fs, len(labels))


def bnci(path, dataset, phase):
    """One visit per A file. B files contain three and two visits respectively."""
    is_a = dataset == "bnci2a"
    channels = A_CHANNELS if is_a else B_CHANNELS
    fs = 250
    blocks = [
        (_cut(x, cues, y, names, rate), len(y))
        for x, cues, y, names, rate in continuous(dataset, path)
    ]
    if is_a:
        return [
            _visit(
                phase,
                [a for x, _ in blocks for a in x],
                channels,
                fs,
                sum(n for _, n in blocks),
            )
        ]
    if len(blocks) != (3 if phase == 1 else 2):
        raise Unavailable("expected three T sessions and two E sessions for BCI IV 2b")
    first = 1 if phase == 1 else 4
    return [_visit(first + i, x, channels, fs, n) for i, (x, n) in enumerate(blocks)]


def visits(root, dataset, person, files):
    if dataset == "ma2022":
        for day in files:
            x, y, names = data.read_day(root, person, day)
            yield Visit(day, x[:, :, : 2 * data.FS], 3 - y, names, data.FS, 0, len(y))
    else:
        for phase, path in enumerate(files, 1):
            if dataset == "openbmi":
                yield openbmi(path, phase)
            else:
                yield from bnci(path, dataset, phase)


VALIDATION = (7, 8, 9, 10, 11)


def heldout(path, day, channels):
    """Dedicated S7–11 reader. The development loader cannot open these visits."""
    if day not in VALIDATION or not path.name.endswith(f"_Session_{day}.mat"):
        raise ValueError("outside temporal validation")
    b = loadmat(path, variable_names=["BCI"], struct_as_record=False, squeeze_me=True)[
        "BCI"
    ]
    names = [_text(k) for k in np.ravel(b.chaninfo.label)]
    if (
        b.SRATE != replay.FS
        or len(names) != len(set(names))
        or not set(channels) <= set(names)
    ):
        raise Unavailable("invalid Stieger validation montage or sampling rate")
    picks = [names.index(c) for c in channels]
    kept = []
    recorded = 0

    def entries(seq):
        return np.atleast_1d(seq).ravel(order="F")

    for t, signal, clock in zip(
        entries(b.TrialData), entries(b.data), entries(b.time), strict=True
    ):
        if stieger.optional_scalar(t, "tasknumber") != 1:
            continue
        recorded += 1
        if signal.ndim != 2 or len(signal) != len(names):
            raise Unavailable("invalid validation signal shape")
        if min(signal.shape[1], clock.size) < replay.END:
            continue
        stieger.time_unit(clock.ravel()[: replay.END])
        x = np.asarray(signal[picks, : replay.END], float)
        if not np.all(np.isfinite(x)) or np.any(np.ptp(x, axis=1) == 0):
            continue
        label = stieger.optional_scalar(t, "targetnumber")
        run = stieger.optional_scalar(t, "runnumber")
        if label not in (1, 2) or not run.is_integer():
            raise Unavailable("invalid Stieger validation events")
        kept.append((x, int(label), int(run)))
    if not kept:
        raise Unavailable("no eligible Stieger validation trials")
    x, y, runs = zip(*kept, strict=True)
    info = stieger.cursor_summary(b.TrialData, runs=[])
    info["recorded"] = recorded
    return replay.Session(np.stack(x), np.asarray(y), np.asarray(runs), channels, info)
