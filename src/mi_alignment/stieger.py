"""Task-aware offline reader for original Stieger 2021 MATLAB sessions."""

from collections import Counter
from pathlib import Path
from zlib import error as ZlibError

import numpy as np
from scipy.io import loadmat
from scipy.io.matlab import MatReadError
from scipy.signal import butter, resample_poly, sosfiltfilt

from .data import Unavailable

TITLE = "Stieger2021 LR"
# Keep the original target codes until the legacy binary model boundary.
TASKS = {1: "LR", 2: "UD", 3: "2D"}
CLASSES = {"LR": (1, 2), "UD": (3, 4), "2D": (1, 2, 3, 4)}
EVENTS = {1: "right", 2: "left", 3: "both", 4: "rest"}
NATIVE_HZ = 1000
OUTPUT_HZ = 200
ZERO = 2 * NATIVE_HZ
CROP = slice(ZERO + 500, ZERO + 2000)
FILTER = butter(4, [5, 35], fs=NATIVE_HZ, btype="bandpass", output="sos")
MONTAGE = "colin27_1005"
PROFILE_DAYS = (1, 2, 3, 4)
LONGITUDINAL_DAYS = (*PROFILE_DAYS, 5)


def session_path(root, person, day, *, longitudinal=False):
    if day not in (LONGITUDINAL_DAYS if longitudinal else PROFILE_DAYS):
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


def collect(bci, picks, n_channels, audit, task=1):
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
    name = TASKS[task]
    before, after = Counter(), Counter()
    short = unknown = 0
    for trial, signal, clock in zip(trials, signals, clocks, strict=True):
        if optional_scalar(trial, "tasknumber") != task:
            exclusions["other_task"] += 1
            continue
        target = optional_scalar(trial, "targetnumber")
        if target not in CLASSES[name]:
            exclusions[f"invalid_{name.lower()}_target"] += 1
            continue
        label = int(target)
        hand = EVENTS[label]
        before[hand] += 1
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
        duration = optional_scalar(trial, "triallength")
        if not np.isfinite(duration):
            unknown += 1
        elif duration < (CROP.stop - ZERO) / NATIVE_HZ:
            short += 1
        after[hand] += 1
        epochs.append(segment)
        labels.append(label)
        runs.append(int(trial.runnumber))

    audit.update(
        total=len(trials),
        task=name,
        before=dict(before),
        kept=dict(after),
        excluded=dict(exclusions),
        artifact_by_class=dict(flagged),
        kept_duration_below_2s=short,
        kept_duration_unknown=unknown,
        time_units=dict(units),
        run_counts=dict(Counter(runs)),
        run_reversals=int(np.sum(np.diff(runs) < 0)),
    )
    if task == 1:
        audit.update(
            lr_before_rejection=dict(before),
            artifact_by_hand=dict(flagged),
            left=after["left"],
            right=after["right"],
        )
    if offsets:
        audit["control_offset_s"] = {
            "n": len(offsets),
            "min": min(offsets),
            "median": float(np.median(offsets)),
            "max": max(offsets),
        }
    if not epochs:
        raise Unavailable(f"no_eligible_{name.lower()}_trials")
    return (
        np.stack(epochs).astype(float, copy=False),
        np.asarray(labels),
        np.asarray(runs),
    )


def interpolate(x, names, bads, montage):
    """Interpolate each cropped trial using sensor geometry only."""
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
    return x


def filter_epochs(x, sos=FILTER):
    filtered = sosfiltfilt(sos, x, axis=-1, padlen=27)
    return resample_poly(filtered, 1, NATIVE_HZ // OUTPUT_HZ, axis=-1)


def _behavior_run(number, trials):
    """Count horizontal outcomes before EEG exclusions, keeping missingness explicit."""
    counts = Counter()
    durations = {"hit": [], "error": [], "missing": []}
    for trial in trials:
        try:
            value = optional_scalar(trial, "result")
        except (ValueError, TypeError, OverflowError):
            counts["invalid"] += 1
            continue
        if np.isnan(value):
            kind = "missing"
            raw = np.asarray(getattr(trial, "result", []))
            counts["empty" if not raw.size else "nan"] += 1
        elif value in (0, 1):
            kind = "hit" if value == 1 else "error"
        else:
            counts["invalid"] += 1
            continue
        counts[kind] += 1
        try:
            seconds = optional_scalar(trial, "triallength")
        except (ValueError, TypeError, OverflowError):
            continue
        if np.isfinite(seconds) and seconds >= 0:
            durations[kind].append(seconds)
    valid = counts["hit"] + counts["error"]
    row = {
        "run": number,
        "trials": len(trials),
        "hits": counts["hit"],
        "errors": counts["error"],
        "valid": valid,
        "missing": counts["missing"],
        "empty_or_absent": counts["empty"],
        "nan": counts["nan"],
        "invalid": counts["invalid"],
    }
    if valid and not counts["invalid"]:
        row["cursor_pct"] = 100 * (counts["hit"] / valid)
    for kind, values in durations.items():
        row[f"{kind}_timed"] = len(values)
        if values:
            row[f"{kind}_mean_s"] = float(np.mean(values))
    return row


def cursor_summary(trials, *, runs=None):
    """Optionally retain aggregate run counts and timing in longitudinal reports."""
    by_run = {}
    previous = None
    reversal = False
    for trial in np.atleast_1d(trials).ravel(order="F"):
        if optional_scalar(trial, "tasknumber") != 1:
            continue
        run = optional_scalar(trial, "runnumber")
        if not run.is_integer():
            return {"cursor_reason": "invalid_run"}
        if previous is not None and run < previous:
            reversal = True
        previous = run
        by_run.setdefault(int(run), []).append(trial)
    rows = [_behavior_run(number, block) for number, block in by_run.items()]
    info = {
        f"cursor_{key}": sum(r[key] for r in rows)
        for key in ("valid", "missing", "invalid")
    }
    if runs is not None:
        runs.extend(rows)
    if info["cursor_invalid"]:
        info["cursor_reason"] = "unknown_result_codes"
    elif len(rows) != 6 or reversal:
        info["cursor_reason"] = "need_six_ordered_runs"
    else:
        if runs is not None:
            total = sum(r["trials"] for r in rows)
            hits = sum(r["hits"] for r in rows)
            info.update(
                cursor_trials=total,
                cursor_hits=hits,
                cursor_errors=info["cursor_valid"] - hits,
                coverage_pct=100 * info["cursor_valid"] / total,
                hits_all_pct=100 * hits / total,
            )
        if any(not r["valid"] for r in rows):
            info["cursor_reason"] = "run_without_valid_result"
            return info
        scores = [r["cursor_pct"] for r in rows]
        info.update(
            cursor_pct=float(np.mean(scores)),
            late_cursor_pct=float(np.mean(scores[3:])),
        )
        if runs is not None:
            info.update(
                early_cursor_pct=float(np.mean(scores[:3])),
                run_sd_pp=float(np.std(scores, ddof=1)),
            )
    return info


def read_crops(
    root, person, day, *, audit, tasks=(1,), with_cursor=False, longitudinal=False
):
    """Read one session into microvolts, with aggregate diagnostics only."""
    import mne

    path = session_path(root, person, day, longitudinal=longitudinal)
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
        if with_cursor:
            runs = record.setdefault("cursor_runs", []) if longitudinal else None
            record["cursor"] = cursor_summary(bci.TrialData, runs=runs)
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
        # A session can be several GB. Read it once and release it before filtering.
        record["task_target_counts"] = dict(
            Counter(
                f"{optional_scalar(trial, 'tasknumber'):g}/{optional_scalar(trial, 'targetnumber'):g}"
                for trial in np.atleast_1d(bci.TrialData).ravel(order="F")
            )
        )
        crops = {}
        for task in tasks:
            name = TASKS[task]
            details = (
                record
                if tasks == (1,)
                else record.setdefault("tasks", {}).setdefault(name, {})
            )
            try:
                crops[name] = collect(bci, picks, n_channels, details, task)
            except Unavailable as exc:
                details["error"] = str(exc)
                if tasks == (1,):
                    raise
        del bci
        if not crops:
            raise Unavailable("no_eligible_task")
        for task, (x, y, runs) in crops.items():
            crops[task] = interpolate(x, names, bads, montage), y, runs
        record["interpolated"] = bads
        return crops, [name.upper() for name in names]
    except Unavailable as exc:
        record["error"] = str(exc)
        raise
    except (AttributeError, IndexError, ValueError, TypeError, OverflowError) as exc:
        record["error"] = "invalid_BCI_structure_or_geometry"
        raise Unavailable(record["error"]) from exc


def read_day(root, person, day, *, audit):
    """Preserve v0.2 horizontal model labels (1 left, 2 right) and filtering."""
    crops, names = read_crops(root, person, day, audit=audit)
    x, y, _ = crops["LR"]
    return filter_epochs(x), 3 - y, names
