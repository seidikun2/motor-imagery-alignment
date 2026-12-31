"""Replay instructed phases and leg choices with frozen and local EEG models.

The native quality screen still uses the first half of each recording. These
isolated windows cannot estimate continuous false activations or command latency.
"""

import activation
import numpy as np
from calibration import enough
from native import BANDS


def _fit(x, pool):
    """Use six first-half pairs, preferably three per side, otherwise two and four."""
    y = x["y"]
    left, right = (pool[y[pool] == k] for k in (0, 1))
    if len(pool) < 6 or min(len(left), len(right)) < 2:
        return None
    n = min(len(left), max(3, 6 - len(right)))
    train = np.sort(np.r_[left[:n], right[: 6 - n]])
    task = x["task_motor"][train]
    phases = np.vstack((x["fixation_motor"][train], task))
    return {
        "train": train,
        "ids": x["position"][train].tolist(),
        "truth": y[train].tolist(),
        "phase": activation.fit(phases, np.repeat([0, 1], 6)),
        "side": activation.fit(task, y[train]),
    }


def _balanced(event, y):
    """Mean event rate in the two instructed sides, in percent."""
    return float(50 * sum(event[y == k].mean() for k in (0, 1)))


def _score(row, name, model, x, test, cue):
    log = row["decisions"][name] = {
        "train_ids": model["ids"].copy(),
        "train_truth": model["truth"].copy(),
    }
    if not len(test):
        if "control_opportunities" in row:
            row[name + "_all_pct"] = 0.0
        return
    y = x["y"][test]
    calls, sides = {}, {}
    for period in ("fixation", "task", "cue"):
        if period == "cue" and not cue.any():
            continue
        idx = test[cue] if period == "cue" else test
        z = x[period + "_motor"][idx]
        gate = model["phase"].decision_function(z)
        side = model["side"].decision_function(z)
        calls[period] = gate > 0
        sides[period] = (side > 0).astype(int)
        log[period] = {
            "phase_score": gate.tolist(),
            "side_score": side.tolist(),
            "calls": calls[period].astype(int).tolist(),
            "side": sides[period].tolist(),
        }
        if name == "frozen" and row["cue_triples"] >= 4:
            sel = slice(None) if period == "cue" else cue
            row[period + "_calls"] = float(100 * calls[period][sel].mean())
            if enough(y[cue]):
                row["frozen_" + period + "_side"] = _balanced(
                    sides[period][sel] == y[cue], y[cue]
                )
    if len(test) >= 4:
        row[name + "_phase"] = float(
            50 * ((~calls["fixation"]).mean() + calls["task"].mean())
        )
    # -1 is an omission. Every tested pair remains in the denominator.
    command = np.where(calls["task"], sides["task"], -1)
    log["command"] = command.tolist()
    if "control_opportunities" in row:
        row[name + "_all_pct"] = float(
            100 * (command == y).sum() / row["control_opportunities"]
        )
    if enough(y):
        row[name + "_side"] = _balanced(sides["task"] == y, y)
        row[name + "_command"] = _balanced(command == y, y)
        row[name + "_miss"] = _balanced(command == -1, y)
        row[name + "_wrong"] = _balanced((command >= 0) & (command != y), y)


def _band_controls(row, x, checks, train, test):
    """Keep local task indices fixed. Omit unsupported or incomplete bands."""
    for band in ("high", "slow"):
        lo, hi = BANDS[band]
        z = x.get("task_" + band)
        if (
            z is None
            or checks.get("lowpass_hz", np.inf) < hi
            or checks.get("highpass_hz", 0) > lo
            or not np.isfinite(z[np.r_[train, test]]).all()
        ):
            continue
        score = activation.fit(z[train], x["y"][train]).decision_function(z[test])
        side = (score > 0).astype(int)
        row["decisions"]["local"][band] = {
            "side_score": score.tolist(),
            "side": side.tolist(),
        }
        if "local_side" in row:
            row[band + "_side"] = _balanced(side == x["y"][test], x["y"][test])


def evaluate(x, checks, day, history):
    """Keep a chronological history per participant, condition and sampling rate.

    Phase uses all tested pairs. Period-specific controls use the same triples.
    Command rates average the two sides. With original cue counts, all_pct also
    counts every excluded second-half opportunity as a failure, without balancing.
    """
    day = int(day)
    if "last_day" in history and day <= history["last_day"]:
        raise ValueError("Non-increasing control day")
    y, pos, early = x["y"], x["position"], x["early"]
    if (
        y.ndim != 1
        or y.dtype.kind not in "iub"
        or not np.isin(y, [0, 1]).all()
        or pos.shape != y.shape
        or pos.dtype.kind not in "iu"
        or np.any(pos < 0)
        or np.any(pos[1:] <= pos[:-1])
        or any(
            x[k].shape != y.shape or x[k].dtype != bool
            for k in ("early", "fixation_ok", "task_ok", "cue_ok")
        )
        or np.any(~early[:-1] & early[1:])
    ):
        raise ValueError("Invalid control ledger")
    pairs = x["fixation_ok"] & x["task_ok"]
    pool = np.flatnonzero(pairs & early)
    test = np.flatnonzero(pairs & ~early)
    cue = x["cue_ok"][test]
    row = {
        "control_early_pairs": len(pool),
        "phase_pairs": len(test),
        "cue_triples": int(cue.sum()),
        "decisions": {
            "ids": pos[test].tolist(),
            "truth": y[test].tolist(),
            "cue_ids": pos[test[cue]].tolist(),
        },
    }
    if "raw_cues" in checks:
        n = int(checks["raw_cues"])
        if np.any(pos >= n) or not np.array_equal(early, pos < n // 2):
            raise ValueError("Inconsistent original cue positions")
        if n > 0:
            row["control_opportunities"] = n - n // 2
            row["control_coverage"] = 100 * len(test) / row["control_opportunities"]
    if "fixation_strict" in x and "task_strict" in x:
        strict = (x["fixation_strict"] & x["task_strict"])[test]
        row["strict_pairs"] = int(strict.sum())
        row["decisions"]["strict"] = strict.tolist()

    # The first eligible training set is fixed even if that day's test is lost.
    local = _fit(x, pool)
    frozen = history.get("model", local)
    if frozen is not None:
        row["control_day"] = history.get("control_day", day)
        _score(row, "frozen", frozen, x, test, cue)
        if local is not None:
            _score(row, "local", local, x, test, cue)
            if len(test):
                _band_controls(row, x, checks, local["train"], test)
        history.update(model=frozen, control_day=row["control_day"])
    history["last_day"] = day
    return row
