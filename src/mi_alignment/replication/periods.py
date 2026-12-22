"""One-second EEG windows on the same recorded trials, in acquisition order."""

from collections import Counter
from pathlib import Path

import numpy as np
from pyriemann.utils.tangentspace import tangent_space
from scipy.io import loadmat
from scipy.signal import butter, periodogram, sosfilt

from .. import checkpoints, mechanisms, replay, stieger
from ..data import Unavailable
from . import catalog, history, input_token, readers, software

SITES = ("stieger", *catalog.PRIMARY)
WINDOWS = {"early": 0.75, "late": 2.0}  # seconds from the target cue
STOP = stieger.ZERO + 3 * replay.FS


def _stieger(path, counts):
    """Stop strictly before the result. Do not select by hit, artifact or noisechan."""
    b = loadmat(path, variable_names=["BCI"], squeeze_me=True, struct_as_record=False)[
        "BCI"
    ]
    labels = [str(x).strip().upper() for x in np.ravel(b.chaninfo.label)]
    if b.SRATE != replay.FS or len(labels) != len(set(labels)):
        raise ValueError("Invalid Stieger rate or montage")
    names = [*readers.COMMON, "O1", "O2"]
    picks = [labels.index(c) for c in names]
    trials = np.atleast_1d(b.TrialData).ravel(order="F")
    for key, value in stieger.cursor_summary(trials, runs=[]).items():
        counts[key] = value
    runs = [
        stieger.optional_scalar(t, "runnumber")
        for t in trials
        if stieger.optional_scalar(t, "tasknumber") == 1
    ]
    order = np.unique(runs)
    if (
        len(order) != 6
        or not all(v.is_integer() for v in runs)
        or np.any(np.diff(runs) < 0)
    ):
        raise Unavailable("need_six_ordered_LR_runs")
    for t, signal, clock in zip(
        trials, b.data.ravel(order="F"), b.time.ravel(order="F"), strict=True
    ):
        if stieger.optional_scalar(t, "tasknumber") != 1:
            continue
        target = stieger.optional_scalar(t, "targetnumber")
        if target not in (1, 2):
            raise ValueError("Invalid horizontal target")
        label = int(target)
        counts["recorded"] += 1
        counts["recorded_" + stieger.EVENTS[label]] += 1
        if signal.shape != (len(labels), clock.size):
            raise ValueError("Invalid Stieger signal shape")
        try:
            stieger.check_result(t, clock.size, [])
            stieger.time_unit(clock.ravel()[:STOP])
        except Unavailable as exc:
            counts[str(exc)] += 1
            continue
        if stieger.optional_scalar(t, "resultind") - 1 < STOP:
            counts["ended_before_cutoff"] += 1
            continue
        yield (
            signal[picks, :STOP],
            label,
            t.runnumber < order[3],
            stieger.optional_scalar(t, "result"),
        )


def _external(site, path, counts):
    # Split by recorded position before dropping any incomplete trials.
    runs = list(readers.continuous(site, path))
    total = sum(len(run[1]) for run in runs)
    for x, cues, y, labels, fs in runs:
        names = [*readers.COMMON]
        if {"O1", "O2"} <= set(labels):
            names += ["O1", "O2"]
        picks = [labels.index(c) for c in names]
        for cue, target in zip(cues, y, strict=True):
            first = counts["recorded"] < total // 2
            counts["recorded"] += 1
            counts["recorded_" + stieger.EVENTS[target]] += 1
            if cue < 2 * fs or cue + 3 * fs > len(x):
                counts["incomplete"] += 1
                continue
            yield x[cue - 2 * fs : cue + 3 * fs, picks].T, target, first, None


def _power(x, fs):
    hz, psd = periodogram(x, fs=fs, window="hann", axis=-1)
    return np.stack(
        [psd[..., (hz >= a) & (hz < b)].sum(-1) for a, b in replay.BANDS.values()],
        axis=-1,
    )


def _features(x, fs):
    """Use a fixed log-covariance chart. Restart filtering inside each window."""
    sos = np.vstack(
        [
            butter(4, replay.BANDS["beta"], fs=fs, btype="bandpass", output="sos"),
            butter(8, 55, fs=fs, output="sos"),
        ]
    )
    data = x[:, : len(readers.COMMON)]
    filtered = sosfilt(sos, data - data.mean(axis=-1, keepdims=True), axis=-1)
    cov = mechanisms._oas(filtered[..., :: fs // 250])
    return tangent_space(cov, np.eye(len(readers.COMMON)), metric="riemann")


def extract(site, path):
    """Return small local features. No single-trial data leave the checkpoint."""
    fs = 250 if site == "bnci2a" else 1000
    counts = Counter(recorded=0, retained=0, ended_before_cutoff=0, invalid_signal=0)
    stream = (
        _stieger(path, counts) if site == "stieger" else _external(site, path, counts)
    )
    rows = []
    for raw, label, train, hit in stream:
        if not np.isfinite(raw).all() or np.any(np.ptp(raw, axis=1) == 0):
            counts["invalid_signal"] += 1
            continue
        counts["retained"] += 1
        counts["retained_" + stieger.EVENTS[label]] += 1
        if hit in (0, 1):
            counts["retained_valid"] += 1
            counts["retained_hits"] += int(hit)
        rows.append((raw, label, train))
    if counts["retained_valid"]:
        counts["retained_hit_pct"] = (
            100 * counts["retained_hits"] / counts["retained_valid"]
        )
    if not rows:
        return {"coverage": dict(counts, reason="no_matched_trials")}
    x, y, first = zip(*rows, strict=True)
    x = np.asarray(x, float)
    first, y = np.asarray(first), np.asarray(y)
    if first.sum() < replay.K or any(
        min(np.sum(y[m] == v) for v in (1, 2)) < 2 for m in (first, ~first)
    ):
        return {"coverage": dict(counts, reason="insufficient_hands_or_prefix")}
    leads = [readers.COMMON.index(k) for k in ("C3", "C4")]
    if x.shape[1] > len(readers.COMMON):
        leads += [-2, -1]
    baseline = _power(x[:, leads, fs // 2 : fs // 2 + fs], fs)
    result = {"y": y.tolist(), "train": first.tolist(), "coverage": dict(counts)}
    for phase, seconds in WINDOWS.items():
        start = 2 * fs + int(seconds * fs)
        active = x[..., start : start + fs]
        power = _power(active[:, leads], fs)
        if np.any(baseline <= 0) or np.any(power <= 0):
            return {"coverage": dict(counts, reason="zero_spectral_power")}
        db = 10 * np.log10(power / baseline)
        markers = {}
        for j, region in enumerate(("central", "posterior")[: len(leads) // 2]):
            asymmetry = db[:, 2 * j + 1] - db[:, 2 * j]
            for k, band in enumerate(replay.BANDS):
                for block, mask in (
                    ("early_runs", first),
                    ("all", np.ones(len(y), bool)),
                ):
                    # Right hand = 1, so contralateral is C3 on right-hand trials.
                    value = (
                        asymmetry[mask & (y == 1), k].mean()
                        - asymmetry[mask & (y == 2), k].mean()
                    ) / 2
                    markers[f"{block}_{region}_{band}_db"] = float(value)
        result[phase] = {"markers": markers, "x": _features(active, fs).tolist()}
    return result


def inventory(root, native, validation):
    """Enumerate eligible dates explicitly. Never discover S6 or implicit follow-ups."""
    for site in catalog.PRIMARY:
        pairs, missing = catalog.inventory(root, site, False)
        if not pairs:
            raise ValueError(f"No {site} pairs in {root}")
        for person in sorted(set(pairs) | set(missing)):
            for day, path in enumerate(pairs.get(person, [None, None]), 1):
                yield site, person, day, path
    days = stieger.LONGITUDINAL_DAYS + (readers.VALIDATION if validation else ())
    for person in range(1, 63):
        for day in days:
            path = native / f"S{person}_Session_{day}.mat"
            yield "stieger", person, day, path if path.is_file() else None


def load(root, native, cache, validation):
    cache.mkdir(parents=True, exist_ok=True)
    version = [software()[1], history.digest(Path(__file__))]
    coverage, data = [], {}
    for site, person, day, path in inventory(root, native, validation):
        pid = f"P{person:03}"
        row = {"dataset": site, "participant": pid, "session": day}
        coverage.append(row)
        if path is None:
            row["reason"] = "missing_visit" if site == "stieger" else "incomplete_pair"
            continue
        print(f"{site} · {pid} · S{day}", flush=True)
        token = input_token(version, site, person, [path])
        try:
            record = checkpoints.part(
                cache,
                path,
                person,
                token,
                False,
                lambda f, _, site=site: extract(site, f),
            )
        except Unavailable as exc:
            row["reason"] = str(exc)
            continue
        if token != input_token(version, site, person, [path]):
            raise ValueError(f"{path.name} changed while loading")
        row.update(record["coverage"])
        if "reason" not in row:
            data[site, pid, day] = record
    for site in SITES:
        if not any(s == site and d == 1 for s, _, d in data):
            raise ValueError(
                f"No usable first visits for {site}. Check timing, paths and coverage."
            )
    if validation and not any(
        s == "stieger" and d in readers.VALIDATION and (s, p, 5) in data
        for s, p, d in data
    ):
        raise ValueError("No complete Stieger S5 and follow-up pairs")
    return data, coverage
