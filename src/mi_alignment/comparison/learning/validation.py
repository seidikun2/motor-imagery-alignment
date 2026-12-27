"""Recording-level MI-12 audit. Amplitudes are nominal µV, never gain-corrected."""

from pathlib import Path

import numpy as np
import pandas as pd

from .. import features, mi12

# Explicit allowlists exclude local recording IDs, paths and exceptions.
COUNTS = (
    "cues",
    "trials",
    "overlap_trials",
    "repaired_trials",
    "invalid_trials",
    "native_cues",
    "order_errors",
    "matched_trials",
    "paired_trials",
    "baseline_trials",
    "flat_trials",
    "repeated_extrema",
    "above_200_native",
    "above_200_processed",
    "above_200_band",
    "samples_at_limits",
    "samples_outside_limits",
)
MEASURES = (
    "delay_s",
    "min_delay_s",
    "max_delay_s",
    "parity_gap",
    "high_to_beta_db",
    "cached_ptp_uv",
    "native_ptp_uv",
    "processed_ptp_uv",
    "band_ptp_uv",
    "sfreq_hz",
    "bad_channels",
    "header_uv_per_unit",
    "max_read_error_uv",
)
CHECKS = (
    "cache",
    "native",
    "channels",
    "header",
    "timing",
    "gain",
    "feedback",
    "muscle_report",
)
READ_ERRORS = (
    ImportError,
    OSError,
    EOFError,
    AttributeError,
    IndexError,
    KeyError,
    TypeError,
    ValueError,
    RuntimeError,
    OverflowError,
)


def _header(path, raw):
    """Compare nominal GDF units with MNE independently of instrument calibration."""
    from motor_imagery.datasets.inspect_wap import calibration

    if len(raw.ch_names) * raw.n_times * 8 <= 256 * 2**20:
        raw.load_data(verbose=False)
    channels = calibration(path, raw)["channels"]
    gain = float(np.median([c["uv_per_unit"] for c in channels]))
    error = max(c["max_error_uv"] for c in channels)
    if not np.isfinite([gain, error]).all():
        raise ValueError("Invalid GDF scaling")
    return {
        "header": "matches_mne" if all(c["matches"] for c in channels) else "mismatch",
        "header_uv_per_unit": gain,
        "max_read_error_uv": float(error),
        "samples_at_limits": sum(c["at_limits"] for c in channels),
        "samples_outside_limits": sum(c["outside_limits"] for c in channels),
    }


def _native(path, keys, y, position, delay, cues):
    """Pair the same one-second task window by sample, label, latency and cue order."""
    from motor_imagery.datasets import wap

    gdf = path.suffix.lower() == ".gdf"
    with wap._open(path) as raw:
        meta = {"channel_source": "fif_labels"}
        out = {"native": "GDF" if gdf else "FIF", "header": "not_gdf"}
        if gdf:
            wap._apply_template(raw, meta)
            try:
                out.update(_header(path, raw))
            except READ_ERRORS:
                out["header"] = "unverified"
        fs = float(raw.info["sfreq"])
        events, cuts = mi12._timeline(raw)
        index = {key[-1]: i for i, key in enumerate(keys)}
        rows, epochs = [], []
        n = baseline = order_errors = 0
        for sample, code, info, _, data, reasons, dt in wap._read_segments(
            raw, (0.25, 1.25), "781"
        ):
            n += 1
            if sample not in index:
                continue
            i = index[sample]
            if position[i] != n - 1:
                order_errors += 1
                continue
            if (
                reasons
                or dt is None
                or code - 769 != y[i]
                or not np.isclose(dt, delay[i], atol=1e-8, rtol=0)
                or data.shape[1] != round(1.25 * fs) - round(0.25 * fs)
            ):
                continue
            rows.append(i)
            epochs.append(data[[info.ch_names.index(c) for c in mi12.CHANNELS]])
            baseline += mi12._verified(
                events, cuts, sample, dt, fs, raw.first_samp + raw.n_times
            )
        out.update(
            channels=meta["channel_source"],
            sfreq_hz=fs,
            bad_channels=len(set(raw.info["bads"]).intersection(mi12.CHANNELS)),
            native_cues=n,
            order_errors=order_errors,
            matched_trials=len(rows),
            timing="matched" if n == cues and len(rows) == len(y) else "mismatch",
            baseline_trials=int(baseline),
        )
        return out, np.asarray(rows, int), np.asarray(epochs) * 1e6


def _amplitudes(native, processed):
    """Same finite trial pairs at all three stages, before relative screening."""
    repeats = (native == native.min(-1, keepdims=True)) | (
        native == native.max(-1, keepdims=True)
    )
    out = {
        "repeated_extrema": int((repeats.mean(-1) > 0.05).any(1).sum()),
        "flat_trials": int((np.ptp(native, axis=-1) == 0).any(1).sum()),
    }
    for stage, signal in (
        ("native", native),
        ("processed", processed),
        ("band", features.spatial(processed)),
    ):
        ptp = np.ptp(signal, axis=-1).max(axis=1)
        out[f"{stage}_ptp_uv"] = float(np.median(ptp))
        out[f"above_200_{stage}"] = int((ptp > 200).sum())
    return out


def audit(v, paths, indices=None):
    """Inspect the common Round 4 selection, including blocks without a usable Visit."""
    keys, y, pos, n, dt, repaired, x = mi12.read_window(
        paths[0], slice(None) if indices is None else indices
    )
    if x.shape != (len(y), len(mi12.CHANNELS), 200):
        raise ValueError("Unexpected MI-12 task epochs")
    x *= 1e6
    finite = np.isfinite(x).all(axis=(1, 2))
    out = {
        "cues": int(n),
        "trials": len(y),
        "overlap_trials": int((dt < 0.75).sum()),
        "repaired_trials": int(repaired.sum()),
        "invalid_trials": int((~finite).sum()),
        "delay_s": float(np.median(dt)),
        "min_delay_s": float(dt.min()),
        "max_delay_s": float(dt.max()),
        "cache": "no_visit",
        "native": "unavailable",
        "header": "unavailable",
        "channels": "unknown",
        "timing": "unverified",
        "gain": "unverified",
        "muscle_report": "unknown",
        "feedback": "frame_unobserved" if keys[0][2] == "BarTrn1" else "open_loop",
    }
    if len(np.unique(y)) == 2:
        # Absolute difference in P(odd cue | class), retaining original positions.
        out["parity_gap"] = float(
            abs((pos[y == 1] % 2).mean() - (pos[y == 0] % 2).mean())
        )
    if finite.any():
        out["cached_ptp_uv"] = float(np.median(np.ptp(x[finite], axis=2).max(1)))
        power = features.bands(x[finite])
        # Average PSD ratio (10 vs 17 bins). High-frequency activity is nonspecific.
        ratio = power["high"] - power["beta"] + np.log(17 / 10)
        out["high_to_beta_db"] = float(10 * np.median(ratio) / np.log(10))
    if v is not None:
        keep = np.r_[v.early, v.test]
        same = (
            np.array_equal(y, v.y)
            and np.array_equal(v.x["order"], np.column_stack((pos, pos % 2)))
            and np.array_equal(v.x["_epochs"][keep], x[keep].astype(np.float32))
        )
        out["cache"] = "matched" if same else "mismatch"
        if v.qc.get("report_known"):
            out["muscle_report"] = "flagged" if v.qc["reported"] else "unflagged"
    if len(paths) > len(mi12.WINDOWS):
        try:
            checks, rows, native = _native(Path(paths[-1]), keys, y, pos, dt, n)
        except READ_ERRORS:
            out["native"] = "unreadable"
        else:
            out.update(checks)
            valid = finite[rows]
            out["paired_trials"] = int(valid.sum())
            if valid.any():
                out.update(_amplitudes(native[valid], x[rows[valid]]))
    return out


def summarize(frame):
    """Summarize a single condition with one vote per recording and metric."""
    values = []
    for metric in (*COUNTS, *MEASURES):
        if metric not in frame:
            continue
        s = frame[metric].dropna()
        if len(s):
            q25, median, q75 = s.quantile([0.25, 0.5, 0.75])
            values.append(
                (
                    metric,
                    len(s),
                    s.sum() if metric in COUNTS else None,
                    median,
                    q25,
                    q75,
                )
            )
    checks = [
        (field, status, count)
        for field in CHECKS
        if field in frame
        for status, count in frame[field].fillna("unknown").value_counts().items()
    ]
    return {
        "validation": pd.DataFrame(
            values, columns=["metric", "blocks", "total", "median", "q25", "q75"]
        ),
        "checks": pd.DataFrame(checks, columns=["check", "status", "blocks"]),
    }
