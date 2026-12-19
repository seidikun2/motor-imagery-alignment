"""Offline horizontal-task pilot using original Stieger 2021 MATLAB sessions."""

from collections import Counter
from pathlib import Path
from zlib import error as ZlibError

import numpy as np
from scipy.io import loadmat
from scipy.io.matlab import MatReadError
from scipy.signal import butter, resample_poly, sosfiltfilt

from .data import Unavailable

TITLE = "Stieger2021 LR"
NATIVE_HZ = 1000
OUTPUT_HZ = 200
ZERO = 2 * NATIVE_HZ
CROP = slice(ZERO + 500, ZERO + 2000)
FILTER = butter(4, [5, 35], fs=NATIVE_HZ, btype="bandpass", output="sos")
MONTAGE = "colin27_1005"


def session_path(root, person, day):
    if day not in (1, 2, 3, 4):
        raise ValueError("Outside development sessions")
    return Path(root) / f"S{person}_Session_{day}.mat"


def time_unit(clock):
    """Match the full clock to a -2 s start with 0.001 sample tolerance."""
    expected = np.arange(clock.size) - ZERO
    for scale, unit in ((1, "ms"), (NATIVE_HZ, "s")):
        if np.allclose(clock * scale, expected, rtol=0, atol=0.001):
            return unit
    raise Unavailable("invalid_time_grid")


def optional_scalar(trial, name):
    """MATLAB may encode a missing marker as an empty matrix."""
    values = np.asarray(getattr(trial, name, []))
    if values.size == 0:
        return np.nan
    if values.size != 1:
        raise Unavailable("invalid_" + name)
    return float(values.item())


def check_result(trial, samples, offsets):
    """Convert MATLAB's one-based result marker and test the target-zero hypothesis."""
    marker = optional_scalar(trial, "resultind")
    if np.isnan(marker):
        raise Unavailable("missing_result_index")
    if not marker.is_integer() or not 1 <= marker <= samples:
        raise Unavailable("invalid_result_index")
    index = int(marker) - 1
    duration = optional_scalar(trial, "triallength")
    if np.isfinite(duration):
        offset = (index - ZERO) / NATIVE_HZ - duration
        offsets.append(offset)
        if duration < 0 or abs(offset - 2) > 1 / NATIVE_HZ + 1e-10:
            raise Unavailable("inconsistent_time_origin")
    if index < CROP.stop:
        raise Unavailable("short_window")


def channels(info, montage):
    """Use a stable montage order and map noisechan before dropping non-EEG rows."""
    labels = [str(x).strip().upper() for x in np.ravel(info.label)]
    if len(set(labels)) != len(labels):
        raise Unavailable("duplicate_channels")
    names = [name for name in montage.ch_names if name.upper() in labels]
    picks = [labels.index(name.upper()) for name in names]
    if not {"C3", "C4"}.issubset(names):
        raise Unavailable("missing_central_channels")
    bad = np.asarray(getattr(info, "noisechan", []), dtype=float).ravel()
    if not np.all((bad >= 1) & (bad <= len(labels)) & (bad == np.floor(bad))):
        raise Unavailable("invalid_noisechan")
    flagged = [name for i, name in zip(picks, names) if i + 1 in bad]
    return len(labels), names, picks, flagged


def collect(bci, picks, n_channels, audit):
    """Preserve MATLAB cell order. Count each excluded trial once."""
    if float(bci.SRATE) != NATIVE_HZ:
        raise Unavailable("unexpected_sampling_rate")
    trials = np.atleast_1d(bci.TrialData).ravel(order="F")
    if len(trials) == 1:
        # squeeze_me removes the cell dimension from singleton sessions.
        signals, clocks = [bci.data], [bci.time]
    else:
        signals = np.asarray(bci.data).ravel(order="F")
        clocks = np.asarray(bci.time).ravel(order="F")
    if not len(trials) == len(signals) == len(clocks):
        raise Unavailable("misaligned_trial_arrays")

    epochs, labels, offsets, runs = [], [], [], []
    exclusions, units, flagged = Counter(), Counter(), Counter()
    lr = Counter()
    for trial, signal, clock in zip(trials, signals, clocks, strict=True):
        if trial.tasknumber != 1:
            exclusions["other_task"] += 1
            continue
        if trial.targetnumber not in (1, 2):
            exclusions["invalid_lr_target"] += 1
            continue
        # Original 1 = right, 2 = left. The shared decoder uses 1 = left, 2 = right.
        label = 3 - int(trial.targetnumber)
        hand = "left" if label == 1 else "right"
        lr[hand] += 1
        if trial.artifact != 0:
            exclusions["artifact"] += 1
            flagged[hand] += 1
            continue
        if signal.ndim != 2 or signal.shape != (n_channels, clock.size):
            raise Unavailable("invalid_trial_shape")
        try:
            units[time_unit(clock.ravel())] += 1
            check_result(trial, clock.size, offsets)
        except Unavailable as exc:
            exclusions[str(exc)] += 1
            continue
        segment = signal[picks, CROP]
        if not np.isfinite(segment).all():
            exclusions["nonfinite_window"] += 1
            continue
        epochs.append(segment)
        labels.append(label)
        runs.append(int(trial.runnumber))

    audit.update(
        total=len(trials),
        lr_before_rejection=dict(lr),
        excluded=dict(exclusions),
        artifact_by_hand=dict(flagged),
        left=labels.count(1),
        right=labels.count(2),
        time_units=dict(units),
        run_counts=dict(Counter(runs)),
        run_reversals=int(np.sum(np.diff(runs) < 0)),
    )
    if offsets:
        audit["control_offset_s"] = {
            "n": len(offsets),
            "min": min(offsets),
            "median": float(np.median(offsets)),
            "max": max(offsets),
        }
    if not epochs:
        raise Unavailable("no_eligible_lr_trials")
    return np.stack(epochs).astype(float, copy=False), np.asarray(labels)


def prepare(x, names, bads, montage):
    """Interpolate using sensor geometry only. Filter each cropped trial separately."""
    if bads:
        import mne

        if len(names) - len(bads) < 4:
            raise Unavailable("too_few_good_channels")
        info = mne.create_info(names, NATIVE_HZ, "eeg")
        info.set_montage(montage)
        info["bads"] = bads
        epochs = mne.EpochsArray(x * 1e-6, info, baseline=None, verbose=False)
        epochs.interpolate_bads(method={"eeg": "spline"}, verbose=False)
        x = epochs.get_data(copy=False) * 1e6
    filtered = sosfiltfilt(FILTER, x, axis=-1, padlen=27)
    return resample_poly(filtered, 1, NATIVE_HZ // OUTPUT_HZ, axis=-1)


def read_day(root, person, day, *, audit):
    """Read one session into microvolts, with aggregate diagnostics only."""
    import mne

    path = session_path(root, person, day)
    record = {"participant": f"P{person:03}", "session": day}
    audit.append(record)
    if not path.is_file():
        record["error"] = "missing_mat"
        raise Unavailable("missing_mat")
    try:
        bci = loadmat(
            path, variable_names=["BCI"], squeeze_me=True, struct_as_record=False
        )["BCI"]
    except NotImplementedError as exc:
        record["error"] = "unsupported_mat_version"
        raise Unavailable(record["error"]) from exc
    except (
        MatReadError,
        OSError,
        EOFError,
        ValueError,
        IndexError,
        KeyError,
        TypeError,
        ZlibError,
    ) as exc:
        record["error"] = "invalid_mat_or_missing_BCI"
        raise Unavailable(record["error"]) from exc
    try:
        montage = mne.channels.make_standard_montage(MONTAGE)
        n_channels, names, picks, bads = channels(bci.chaninfo, montage)
        record.update(
            input_channels=n_channels,
            channels=names,
            flagged=bads,
            noisechan_matlab=np.asarray(
                getattr(bci.chaninfo, "noisechan", []), dtype=int
            )
            .ravel()
            .tolist(),
        )
        x, y = collect(bci, picks, n_channels, record)
        del bci
        prepared = prepare(x, names, bads, montage)
        record["interpolated"] = bads
        return prepared, y, [name.upper() for name in names]
    except Unavailable as exc:
        record["error"] = str(exc)
        raise
    except (AttributeError, IndexError, ValueError, TypeError, OverflowError) as exc:
        record["error"] = "invalid_BCI_structure_or_geometry"
        raise Unavailable(record["error"]) from exc
