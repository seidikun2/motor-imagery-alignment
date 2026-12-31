"""Reconcile the WAP inventory, original acquisition and native MI-12 windows."""

import sys
from collections import Counter
from datetime import UTC, datetime
from functools import partial
from hashlib import sha256
from pathlib import Path

import native
import numpy as np
import pairing
import stream
from scipy.stats import median_abs_deviation

from mi_alignment import checkpoints
from mi_alignment.comparison import cache, sources
from mi_alignment.mi12 import recordings as rec
from mi_alignment.mi12 import workflow
from mi_alignment.mi12.__main__ import load

DATASET = "mi12_session"
RETAIN = 0.75
ERRORS = (
    *sources.ERRORS,
    ImportError,
    AttributeError,
    EOFError,
    OverflowError,
    AssertionError,
)
WAP_FIELDS = (
    "status",
    "interpolated",
    "excluded",
    "medial_repaired",
    "review",
    "timed",
    "epoch_kept",
    "lost_trials_fraction",
    "amplitude_review_fraction",
    "left_cues",
    "right_cues",
    "left_kept",
    "right_kept",
    "absolute_kept",
    "relative_kept",
    "signal_reject",
    "task_native_flat",
    "cue_native_flat",
    "task_max_ptp_p95_uv",
    "cue_max_ptp_p95_uv",
)


def project(args, identity):
    """The WAP project owns the study roster, GDF mapping and recording QC."""
    sys.path.insert(0, str(args.foundation.resolve() / "src"))
    from motor_imagery.datasets import wap

    if (
        not Path(wap.__file__)
        .resolve()
        .is_relative_to(args.foundation.resolve() / "src")
    ):
        raise ValueError("Unexpected companion reader")
    path = args.wap.expanduser().resolve()
    cfg, root, catalog = load(path, args.wap_root)
    cfg["_mi12_relative"] = True
    if not cfg["preprocessing"]["reject_by_annotation"] or set(
        cfg["trial_classes"]
    ) != {"Left", "Right"}:
        raise ValueError("Check WAP trial classes and annotation rejection")
    identity["wap_qc"] = checkpoints.digest(
        [workflow.version(path, cfg), identity["code"]["trajectory/quality.py"]]
    )
    identity["minimum_per_leg"] = max(
        10, int(cfg["preprocessing"].get("min_trials_per_class", 10))
    )
    identity["wap_epoch_s"] = [cfg["trial_tmin"], cfg["trial_tmax"]]
    identity["native_session"] = checkpoints.digest(
        [
            identity["software"],
            identity["phase_cache"],
            identity["code"]["trajectory/stream.py"],
            identity["code"]["validation/calibration.py"],
        ]
    )
    return pairing.inventory(root, catalog), cfg


def _verify_incomplete(path, cfg, item):
    """Retain a verified short acquisition even if WAP cannot build a full epoch."""
    try:
        from wap.data import read_recording, stimulus_events

        with read_recording(path, cfg) as raw:
            events = stimulus_events(raw, cfg["stim"], supplement=True)
            cues = events[np.isin(events[:, 2], rec.CUES)][:, [0, 2]]
            return len(cues) > 0 and sha256(
                np.asarray(cues, dtype="<i8").tobytes()
            ).hexdigest() == item.get("event_digest")
    except ERRORS:
        return False


def _wap(path, cfg):
    """Call the installed WAP epoch audit and retain the original positions it accepted."""
    from wap.data import read_recording, stimulus_events
    from wap.preprocessing import make_epochs, repair_assessment, repair_signal

    with read_recording(path, cfg) as raw:
        events = stimulus_events(raw, cfg["stim"], supplement=True).copy()
        cues = events[np.isin(events[:, 2], rec.CUES)][:, [0, 2]]
        counts = Counter(
            fingerprint=sha256(
                raw.get_data(picks="eeg", exclude=[]).tobytes()
            ).hexdigest(),
            event_digest=sha256(np.asarray(cues, dtype="<i8").tobytes()).hexdigest(),
            marker_digest=sha256(
                np.asarray(events[events[:, 2] == 781, 0], dtype="<i8").tobytes()
            ).hexdigest(),
            status="channel_qc",
        )
        repaired = repair_signal(raw, cfg)
        qc, signal = repaired["qc"], repaired["raw"]
        measured = set(qc.loc[qc.action.eq("retained"), "channel"])
        counts.update(
            interpolated=int(qc.action.eq("interpolated").sum()),
            excluded=int(qc.action.eq("excluded").sum()),
            review=int(qc.amplitude_outlier.sum()),
            medial_repaired=sum(rec.CHANNELS[i] not in measured for i in rec.MEDIAL),
        )
        if (
            measured != set(cfg["preprocessing"]["expected_channels"])
            or not set(rec.CHANNELS) <= measured
            or signal.info["sfreq"] != rec.FS
        ):
            return dict(counts), {}
        _, audit = make_epochs(repaired, cfg)
        quality = repair_assessment(qc, cfg, audit)
        counts.update(
            epoch_kept=int(audit.kept.sum()),
            lost_trials_fraction=quality["lost_trials_fraction"],
            amplitude_review_fraction=quality["amplitude_review_fraction"],
        )
        fs = raw.info["sfreq"]
        events[:, 0] = np.rint((events[:, 0] - raw.first_samp) * rec.FS / fs)
        original = events[np.isin(events[:, 2], rec.CUES)]
        if (
            len(audit) != len(original)
            or not np.array_equal(audit.event_code, original[:, 2])
            or not np.array_equal(
                audit.event_sample - signal.first_samp, original[:, 0]
            )
            or np.any(np.diff(original[:, 0]) <= 0)
        ):
            return {**counts, "status": "event_disagreement"}, {}
        starts = original[:, 0]
        cuts = [
            round((a["onset"] - signal.first_time) * rec.FS)
            for a in signal.annotations
            if a["description"].casefold().startswith(("bad boundary", "edge boundary"))
        ]
        timed = list(rec.trials(events, signal.n_times, counts, cuts))
        counts["timed"] = len(timed)
        if not timed:
            return {**counts, "status": "no_timed_windows"}, {}
        labels, cue, task, _ = zip(*timed, strict=True)
        idx = np.searchsorted(starts, cue)
        eeg = signal.get_data(
            picks=rec.CHANNELS, reject_by_annotation="NaN", units="uV"
        )
        native_data = (raw.get_data(picks=rec.CHANNELS, units="uV"), fs)
        absolute = audit.kept.to_numpy()[idx].copy()
        relative = absolute.copy()
        for phase, times in (("task", task), ("cue", cue)):
            data = rec._windows(eeg, times, native_data, phase, counts)
            strict, robust = rec._masks(data, phase, counts)
            absolute &= strict
            relative &= robust
        kept = np.asarray(labels)[relative]
        counts.update(
            absolute_kept=int(absolute.sum()),
            relative_kept=len(kept),
            signal_reject=len(timed) - len(kept),
            left_kept=int((kept == 0).sum()),
            right_kept=int((kept == 1).sum()),
        )
        return {**counts, "status": "OK"}, {"positions": idx[relative]}


def _validate(x):
    if not x:
        return
    y, pos, end = x["y"], x["position"], x["window_end_s"]
    n = len(y)
    shapes = {
        "y": (),
        "position": (),
        "window_end_s": (),
        "digests": (),
        "strict": (),
        "cov": (14, 14),
        "bank": (3, 14, 14),
        "eeg": (14, 200),
        "fixation": (105,),
        "cue": (105,),
        "mu": (14,),
        "beta": (14,),
        "ptp": (14,),
        "fixation_ptp": (14,),
        "cue_ptp": (14,),
    }
    if (
        not n
        or any(x[k].shape != (n, *shape) for k, shape in shapes.items())
        or y.dtype.kind not in "iu"
        or not np.isin(y, [0, 1]).all()
        or pos.dtype.kind not in "iu"
        or pos[0] < 0
        or (pos[1:] <= pos[:-1]).any()
        or end[0] <= 0
        or (end[1:] <= end[:-1]).any()
        or x["strict"].dtype != bool
        or len(set(x["digests"])) != n
        or any(
            not np.isfinite(x[k]).all()
            for k in ("cov", "bank", "ptp", "eeg", "window_end_s")
        )
    ):
        raise ValueError("Invalid native session checkpoint")


def _reason(item, wap):
    if item["conflict"]:
        return "inventory_conflict"
    if (
        item.get("event_digest") != wap["event_digest"]
        or wap["status"] == "event_disagreement"
    ):
        return "cue_count_disagreement"
    if item["native_status"] != "ok":
        return item["native_status"]
    if item.get("marker_digest") != wap.get("marker_digest"):
        return "feedback_marker_disagreement"
    if item["start"] is None or item["end"] is None:
        return "unknown_acquisition_time"
    if datetime.fromtimestamp(item["start"], UTC).date().isoformat() != item["date"]:
        return "header_date_conflict"
    if item.get("samples_outside_limits", 0):
        return "outside_header_limits"
    if wap["status"] == "channel_qc":
        return "repaired_channels"
    if wap.get("status") != "OK":
        return "wap_rejected"
    if (item["left"], item["right"]) != (
        wap.get("left_cues", 0),
        wap.get("right_cues", 0),
    ):
        return "cue_count_disagreement"
    if wap["interpolated"] or wap["excluded"] or wap["medial_repaired"]:
        return "repaired_channels"
    if wap.get("amplitude_review_fraction", 0) > 0.25:
        return "widespread_amplitude_flags"
    if wap["relative_kept"] < RETAIN * item["raw_cues"]:
        return "wap_low_retention"
    return "checked"


def inspect(items, cfg, identity, root, checkpoint, counts, flags):
    """First pass is blind to performance. Quarantine both copies of repeated EEG."""
    folder = root / "trajectory.parts"
    fingerprints = Counter()
    for i, item in enumerate(items, 1):
        item["minimum_per_leg"] = identity["minimum_per_leg"]
        path = item["path"]
        item["muscle_report"] = {True: "positive", False: "negative"}.get(
            flags.get(item["subject"].strip().upper()), "unknown"
        )
        try:
            token = checkpoints.digest([identity["native_session"], cache.sha(path)])

            def read(path=path):
                meta, x = stream.read(path)
                if meta["status"].startswith("input_"):
                    meta["failures"] = True
                return meta, x

            meta, x, hit = checkpoint(folder, token, read, validate=_validate)
            _validate(x)
            counts["reused"] += int(hit)
            item.update(meta, token=token, native_status=meta["status"])
            if item["native_status"] == "ok" and not x:
                raise ValueError("Empty signal cache")
            wap_key = checkpoints.digest([identity["wap_qc"], token, str(path)])
            wap, kept, hit = checkpoint(folder, wap_key, partial(_wap, path, cfg))
            if wap["status"] == "OK":
                positions = kept["positions"]
                if len(positions) != wap["relative_kept"] or np.any(
                    np.diff(positions) <= 0
                ):
                    raise ValueError("Invalid WAP trial positions")
                item["wap_positions"] = positions.tolist()
            counts["wap_reused"] += int(hit)
            item.update({"wap_" + k: wap[k] for k in WAP_FIELDS if k in wap})
            if "fingerprint" in wap:
                item["fingerprint"] = wap["fingerprint"]
                fingerprints[item["fingerprint"]] += 1
            item["status"] = _reason(item, wap)
            if item["status"] == "cue_count_disagreement":
                item["complete"] = None
        except ERRORS as error:
            item["status"] = "input_" + type(error).__name__
            # A failed second reader cannot certify a suspected incomplete run.
            if item.get("complete") is False and not _verify_incomplete(
                path, cfg, item
            ):
                item["complete"] = None
        if i == 1 or i % 25 == 0 or i == len(items):
            print(
                f"MI-12 · {i}/{len(items)} files · {counts['wap_reused']} WAP and {counts['reused']} native cache hits",
                flush=True,
            )
    for item in items:
        if fingerprints[item.get("fingerprint")] > 1:
            item["status"] = "repeated_eeg"
        if item["conflict"] or item["status"] == "header_date_conflict":
            item.update(start=None, end=None, complete=None)


def arrays(folder, item):
    """Reopen only a selected pair, with no raw signals retained across people."""
    with np.load(folder / (item["token"] + ".npz"), allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files if k != "manifest"}
    _validate(data)
    mask = np.isin(data["position"], item["wap_positions"])
    item["common_windows"] = int(mask.sum())
    return {k: v[mask] for k, v in data.items()}


def limits(x, field, indices):
    """Return a fixed log-range envelope estimated entirely from calibration."""
    ptp = x[field][indices]
    valid = (np.isfinite(ptp) & (ptp > 0.05)).all(axis=1)
    if valid.sum() < 6:
        return None
    logs = np.log10(ptp[valid])
    width = 5 * np.maximum(0.1, median_abs_deviation(logs, axis=0, scale="normal"))
    return np.median(logs, axis=0), width


def keep(x, field, envelope):
    if envelope is None:
        return np.zeros(len(x["y"]), bool)
    center, width = envelope
    ptp = x[field]
    logs = np.log10(np.maximum(ptp, 1e-30))
    return ((ptp > 0.05) & (np.abs(logs - center) <= width)).all(axis=1)


def eligible(item, x, envelope):
    valid = keep(x, "ptp", envelope)
    ids = np.flatnonzero(valid)
    for side, name in enumerate(("left", "right")):
        item[name + "_retained"] = int((x["y"][ids] == side).sum())
    if (
        len(ids) < RETAIN * item["raw_cues"]
        or min(item["left_retained"], item["right_retained"]) < 6
    ):
        raise native.Rejected("low_native_retention")
    return ids
