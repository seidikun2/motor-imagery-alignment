"""Public recordings only. One visit in memory, with chronological block membership."""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

from .. import stieger
from ..data import Unavailable
from ..replication import catalog, readers, zhou

SOURCES = {"stieger": 5, "openbmi": 1, "bnci2a": 1, "zhou": 1}
NATIVE = (
    *readers.COMMON,
    "FC3",
    "C1",
    "C5",
    "CP3",
    "FC4",
    "C2",
    "C6",
    "CP4",
    "O1",
    "O2",
)
# MOABB Zhou2020 PR #1269 maps both NSsignal layouts to the same first 26 EEG
# columns followed by hEOG and vEOG, per Table 1 and the authors' MI_dataset.py.
# https://github.com/NeuroTechX/moabb/pull/1269
# fmt: off
ZHOU = (
    "F3", "F1", "FZ", "F2", "F4",
    "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6",
    "C5", "C3", "C1", "CZ", "C2", "C4", "C6",
    "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6",
)
# fmt: on
assert tuple(ZHOU[i] for i in zhou.PICKS) == readers.COMMON


def public(path):
    """Keep the leg protocol separate, including through directory aliases."""
    path = Path(path).expanduser()
    for value in (path, path.resolve()):
        if any("mi12" in re.sub("[^a-z0-9]", "", k.lower()) for k in value.parts):
            raise ValueError("This command is reserved for public data. Use mi_alignment.mi12 for MI-12.")
    return path


def inventory(native, root, zhou_dir=None):
    """No generic cohort option or recursive discovery. Six stays out of the S5 replay."""
    native = public(native)
    if not native.is_dir():
        raise ValueError("Stieger directory not found")
    for i in range(1, 63):
        for day in range(1, 12):
            path = public(native / f"S{i}_Session_{day}.mat")
            if path.is_file():
                yield "stieger", i, day, path
    if root:
        for site in catalog.PRIMARY:
            pairs, _ = catalog.inventory(public(root), site, False)
            for i, files in pairs.items():
                for day, path in enumerate(files, 1):
                    yield site, i, day, public(path)
    if zhou_dir is None:
        return
    zhou_dir = public(zhou_dir)
    for i in range(1, 21):
        path = public(zhou_dir / f"S{i:02d}.zip")
        if path.is_file():
            yield "zhou", i, 0, path


@dataclass
class Epochs:
    x: np.ndarray
    fs: int
    names: tuple
    y: np.ndarray
    first: np.ndarray
    counts: dict
    aux: np.ndarray | None = None


class Collector:
    def __init__(self, names, fs):
        self.names = tuple(c for c in NATIVE if c in names)
        if self.names[:7] != readers.COMMON or len(set(names)) != len(names):
            raise Unavailable("Missing or duplicate EEG channels")
        self.pick = [names.index(c) for c in self.names]
        self.fs = fs
        self.counts = Counter()
        self.trials = []

    def add(self, signal, target, first, aux=None):
        self.counts["recorded"] += 1
        if signal is None or signal.shape[1] != 5 * self.fs:
            return
        x = signal[self.pick].astype(float)
        if not np.isfinite(x).all() or np.any(np.ptp(x[:7], axis=1) == 0):
            return
        self.trials.append((x, target, first, aux))

    def finish(self):
        if not self.trials:
            raise Unavailable("No complete trials")
        x, y, first, aux = zip(*self.trials)
        extra = None
        if all(a is not None and np.isfinite(a).all() for a in aux):
            extra = np.stack(aux)
        counts = dict(self.counts, retained=len(y))
        return Epochs(
            np.stack(x),
            self.fs,
            self.names,
            np.array(y, int),
            np.array(first, bool),
            counts,
            extra,
        )


def horizontal_and_2d(path):
    b = loadmat(path, variable_names=["BCI"], squeeze_me=True, struct_as_record=False)[
        "BCI"
    ]
    names = [str(v).strip().upper() for v in np.ravel(b.chaninfo.label)]
    if b.SRATE != 1000:
        raise Unavailable("Stieger sample rate")
    events = np.atleast_1d(b.TrialData).ravel(order="F")
    for task in (1, 3):
        rows = Collector(names, 1000)
        runs = [int(t.runnumber) for t in events if t.tasknumber == task]
        order = sorted(set(runs))
        if task == 3 and len(order) != 6:
            continue
        if len(order) != 6 or runs != sorted(runs):
            raise Unavailable("Expected six chronological runs")
        if task == 1:
            rows.counts.update(stieger.cursor_summary(events, runs=[]))
        for t, eeg, clock in zip(
            events, b.data.ravel(order="F"), b.time.ravel(order="F"), strict=True
        ):
            if t.tasknumber != task:
                continue
            if t.targetnumber not in stieger.CLASSES[stieger.TASKS[task]]:
                raise Unavailable("Unexpected Stieger target")
            signal = None
            try:
                stieger.check_result(t, clock.size, [])
                stieger.time_unit(clock.ravel()[:5000])
                if eeg.shape == (len(names), clock.size) and t.resultind - 1 >= 5000:
                    signal = eeg[:, :5000]
            except Unavailable:
                pass
            rows.add(signal, int(t.targetnumber), t.runnumber < order[3])
        if task == 1 or rows.trials:
            yield task, rows.finish()


def external(site, path):
    runs = list(
        readers._openbmi_stream(path, auxiliary=True)
        if site == "openbmi"
        else readers._bnci_stream(path, site, auxiliary=True)
    )
    if not runs:
        raise Unavailable("No MI recordings")
    rows = Collector(runs[0][3], runs[0][4])
    half = sum(len(r[1]) for r in runs) // 2
    for eeg, cues, labels, names, fs, extra in runs:
        if (
            len(cues) != len(labels)
            or np.any(np.diff(cues) <= 0)
            or names != runs[0][3]
        ):
            raise Unavailable("Invalid cue order or montage")
        for cue, label in zip(cues, labels, strict=True):
            first = rows.counts["recorded"] < half
            if cue < 2 * fs or cue + 3 * fs > len(eeg):
                rows.add(None, label, first)
                continue
            sl = slice(cue - 2 * fs, cue + 3 * fs)
            rows.add(
                eeg[sl].T, label, first, extra[sl].T if extra is not None else None
            )
    return rows.finish()


def zhou_days(path):
    groups = defaultdict(list)
    with ZipFile(path) as archive:
        for name in archive.namelist():
            p = Path(name)
            if (
                p.suffix.lower() == ".npz"
                and not p.name.startswith(".")
                and "__MACOSX" not in p.parts
            ):
                groups[p.parent].append(name)
    if len(groups) != 7:
        raise Unavailable(f"Expected seven Zhou session folders, found {len(groups)}")
    return [sorted(groups[k]) for k in sorted(groups)]


def zhou_visit(path, runs):
    """Infer one scale per NPZ from all shared EEG samples as in MOABB.

    NSsignal lacks a trusted unit field. EEG and EOG use the same multiplier.
    Triggers and mastoids never determine scale.
    """
    rows = Collector(ZHOU, 500)
    units = []
    with ZipFile(path) as archive:
        for index, name in enumerate(runs):
            with np.load(BytesIO(archive.read(name)), allow_pickle=False) as z:
                eeg, events = z["signal"], z["MarkOnSignal"]
                if (
                    z["SampleRate"].item() != 500
                    or eeg.ndim != 2
                    or eeg.shape[1] not in (29, 46)
                ):
                    raise Unavailable("Unexpected Zhou layout")
                if (
                    events.ndim != 2
                    or events.shape[1] != 2
                    or not np.isfinite(events).all()
                ):
                    raise Unavailable("Invalid Zhou events")
                peak = np.nanmax(np.abs(eeg[:, :26]), initial=0.0)
                if not np.isfinite(peak) or peak == 0:
                    raise Unavailable("Cannot infer Zhou recording scale")
                units.append("uV" if peak > 1e-3 else "V")
                multiplier = 1.0 if peak > 1e-3 else 1e6
                prev = -1
                for cue, code in events:
                    if code not in zhou.TARGET:
                        continue
                    if cue != int(cue) or cue <= prev:
                        raise Unavailable("Invalid Zhou chronology")
                    prev = cue = int(cue)
                    first = index < len(runs) // 2
                    if cue < 1000 or cue + 1500 > len(eeg):
                        rows.add(None, zhou.TARGET[code], first)
                        continue
                    cut = eeg[cue - 1000 : cue + 1500, :28].T.astype(float) * multiplier
                    rows.add(cut[:26], zhou.TARGET[code], first, cut[26:28].copy())
    visit = rows.finish()
    if visit.aux is not None and np.any(np.ptp(visit.aux, axis=2) == 0):
        visit.aux = None
    visit.counts.update(
        scale_status="Inferred per NPZ from shared EEG peak",
        source_units_by_run=" ".join(units),
        aux_status="hEOG and vEOG (MOABB Zhou2020)"
        if visit.aux is not None
        else "EOG unavailable (flat or nonfinite)",
    )
    return visit
