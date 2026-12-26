"""Read the matched MI-12 windows and optional local muscle-use reports."""

import json
import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

from .features import bands

CHANNELS = (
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
    "Pz",
)

WINDOWS = ("start250", "cue", "start0", "start500")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan(run):
    folds = read(run / "folds.json")
    info = read(run / "summary.json")
    config = info["config"]
    if (
        tuple(config["channels"]) != CHANNELS
        or config["sfreq"] != 200
        or config["dataset"] != "MI-12"
        or config["reference"] != "average"
        or config["duration"] != 1
        or list(config["band"]) != [0.1, 75]
    ):
        raise ValueError("Unexpected montage or sampling rate")
    data = {}
    seen = set()
    expected = {
        "start250": ["781", 0.25],
        "start0": ["781", 0.0],
        "start500": ["781", 0.5],
        "cue": ["cue", 0.0],
    }
    if isinstance(config["windows"], dict) and config["windows"] != expected:
        raise ValueError("Invalid temporal anchors")
    for window in WINDOWS:
        cache = read(run / f"{window}.json")["input_cache"]
        if cache in seen or len(cache) != 64 or set(cache) - set("abcdef0123456789"):
            raise ValueError("Invalid cache token")
        seen.add(cache)
        data[window] = {}
        for (person, day, task), idx in folds["selection"][window]:
            if task not in ("Trn1", "BarTrn1") or not (1 <= person <= 12 and day >= 1):
                raise ValueError("Invalid visit")
            path = run.parent / "cache" / cache / f"{person}-{day}-{task}.npz"
            if (person, day, task) in data[window] or not idx or min(idx) < 0:
                raise ValueError("Invalid trial selection")
            data[window][person, day, task] = (path, idx)
    keys = sorted(data["start250"])
    if (
        any(sorted(data[w]) != keys for w in WINDOWS)
        or sum(len(data["start250"][k][1]) for k in keys) != info["common_trials"]
    ):
        raise ValueError("Window roster mismatch")
    return {k: {w: data[w][k] for w in WINDOWS} for k in keys}


def read_window(path, index):
    with np.load(path, allow_pickle=False) as src:
        ledger = json.loads(str(src["ledger"]))
        valid = [i for i, row in enumerate(ledger) if not row["exclusions"]]
        position = np.asarray(valid)[index]
        rows = [ledger[i] for i in position]
        keys = [tuple(row["key"]) for row in rows]
        labels = src["y"][index].astype(int)
        x = src["x"][index].astype(float)
    if len({k[:-1] for k in keys}) != 1:
        raise ValueError("ambiguous_recording")
    # An excluded recording on the same date must not change cue parity.
    this_run = [tuple(row["key"][:-1]) == keys[0][:-1] for row in ledger]
    position = np.cumsum(this_run)[position] - 1
    if (
        len(set(keys)) != len(keys)
        or np.any(np.diff(position) <= 0)
        or np.any(np.diff([k[-1] for k in keys]) <= 0)
    ):
        raise ValueError("trial_order")
    if not np.array_equal(labels, [row["label"] for row in rows]) or set(labels) - {
        0,
        1,
    }:
        raise ValueError("trial_identity")
    delay = np.array([row["next_781_s"] for row in rows], dtype=float)
    if not np.isfinite(delay).all() or np.any(delay <= 0):
        raise ValueError("timing")
    repaired = np.asarray([bool(row["interpolated"]) for row in rows])
    return keys, labels, position, sum(this_run), delay, repaired, x


def discover(foundation):
    """Prefer a complete local trial cache, then maximum coverage and latest run."""
    root = foundation / "results" / "MI-12-round4"
    options = []
    for summary in sorted(root.glob("*/summary.json")):
        try:
            run = summary.parent
            index = plan(run)
            ready = sum(
                len(v["start250"][1])
                for v in index.values()
                if all(path.is_file() for path, _ in v.values())
            )
            if ready:
                options.append((ready, run, index))
        except (OSError, KeyError, ValueError, TypeError):
            continue
    if not options:
        raise ValueError("No compatible Round 4 trial cache")
    return max(options)[1:]


def session(key, paths, reported, master):
    _person, _day, task = key
    data = {}
    for name, (path, idx) in paths.items():
        ids, labels, pos, count, delay, interp, signal = read_window(path, idx)
        if not data:
            keys, y, order, n, dt, repair = (
                ids,
                labels,
                pos,
                count,
                delay,
                interp.copy(),
            )
        if (
            ids != keys
            or task != ids[0][2]
            or n != count
            or not all(
                np.array_equal(a, b)
                for a, b in [(labels, y), (pos, order), (delay, dt)]
            )
        ):
            raise ValueError("trial_identity")
        repair |= interp
        data[name] = signal * 1e6

    if len(keys[0]) != 6 or keys[0][0] != "wap":
        raise ValueError("Invalid session identity")
    subject = str(keys[0][1]).strip().upper()
    out = dict(
        y=y,
        first=order < n // 2,
        position=order,
        channels=tuple(c.upper() for c in CHANNELS),
        raw_cues=n,
        reported=reported.get(subject, False),
        report_known=subject in reported,
        repair=repair,
        overlap=dt < 0.75,
        eeg=data.pop("start250"),
        **data,
    )
    if master is not None:
        try:
            pre = baseline(master, keys, labels=y, delays=dt)
            out.update(
                pre_mu=pre["mu"],
                pre_beta=pre["beta"],
                native_ptp_uv=pre["native_ptp_uv"],
                repeated_limit=pre["repeated_limit"],
                baseline_verified=True,
            )
        except (
            ImportError,
            OSError,
            AttributeError,
            KeyError,
            ValueError,
            RuntimeError,
            TypeError,
        ):
            out["missing_reference"] = True
    return out


INTERVAL = (-1.1, -0.1)
EVENT = re.compile(r"(?<!\d)(768|769|770|781|786|800)\s*$")


def _timeline(raw):
    """Absolute sample coordinates match the GDF and FIF cue keys."""
    fs = float(raw.info["sfreq"])
    events, cuts = [], []
    for annotation in raw.annotations:
        name = annotation["description"]
        sample = raw.first_samp + round((annotation["onset"] - raw.first_time) * fs)
        if name.casefold().startswith(("bad", "edge")):
            cuts.append((sample, sample + round(annotation["duration"] * fs)))
        elif match := EVENT.search(name):
            events.append((sample, int(match[1])))
    return events, cuts


def _verified(events, cuts, cue, delay, fs, end):
    """A local 786 must cover the baseline and a unique 781 must follow the cue."""
    if delay is None or delay <= 0 or not np.isfinite(delay):
        return False
    start = cue + round(INTERVAL[0] * fs)
    marker = cue + round(delay * fs)
    stop = marker + round(1.25 * fs)
    if stop > end or any(a < stop and b >= start for a, b in cuts):
        return False
    if any(t < cue and c == 781 and t + round(1.25 * fs) > start for t, c in events):
        return False
    previous = max((t for t, c in events if t < cue and c != 786), default=-1)
    fixation = [t for t, c in events if c == 786 and previous <= t < cue]
    if len(fixation) != 1 or fixation[0] > start:
        return False
    if any(fixation[0] < a <= start for a, _ in cuts):
        return False
    return [(t, c) for t, c in events if cue < t < stop] == [(marker, 781)]


def baseline(master, keys, *, labels=None, delays=None):
    """Return log mu and beta power (n, 14), preserving missing rows as NaN.

    Supply keys from a single run. Optional labels and 781 delays in seconds
    allow direct comparison with the Round 4 ledger. No replacement trial is used.
    """
    from motor_imagery.datasets import wap
    from motor_imagery.datasets.core import Trial
    from motor_imagery.round2_data import transform_interval

    keys = [tuple(k) for k in keys]
    out = {name: np.full((len(keys), len(CHANNELS)), np.nan) for name in ("mu", "beta")}
    out["native_ptp_uv"] = np.full(len(keys), np.nan)
    out["repeated_limit"] = np.full(len(keys), np.nan)
    if not keys:
        return out
    if (
        any(len(k) != 6 or k[0] != "wap" or k[:-1] != keys[0][:-1] for k in keys)
        or len(set(keys)) != len(keys)
        or any(v is not None and len(v) != len(keys) for v in (labels, delays))
    ):
        raise ValueError("Expected distinct aligned WAP keys from one recording")
    _, subject, condition, session, run, _ = keys[0]
    index = {k[-1]: i for i, k in enumerate(keys)}
    try:
        paths = wap._recordings(Path(master), subject, condition, [int(session)])
        matches = [(p, m) for _, p, m in paths if m["recording_id"] == run]
        if len(matches) != 1:
            raise ValueError("Expected one matching recording")
        path, meta = matches[0]
        with wap._open(path) as raw:
            if path.suffix.lower() == ".gdf":
                wap._apply_template(raw, meta)
            fs = float(raw.info["sfreq"])
            events, cuts = _timeline(raw)
            records = []
            for sample, code, info, _, data, reasons, delay in wap._read_segments(
                raw, (0.25, 1.25), "781"
            ):
                if (
                    reasons
                    or sample not in index
                    or not set(CHANNELS).issubset(info.ch_names)
                ):
                    continue
                j = index[sample]
                if labels is not None and labels[j] != code - 769:
                    continue
                if delays is not None and not np.isclose(
                    delays[j], delay, atol=1e-8, rtol=0
                ):
                    continue
                picked = data[[info.ch_names.index(c) for c in CHANNELS]]
                out["native_ptp_uv"][j] = 1e6 * np.max(np.ptp(picked, axis=1))
                repeats = (picked == picked.min(1, keepdims=True)) | (
                    picked == picked.max(1, keepdims=True)
                )
                out["repeated_limit"][j] = float((repeats.mean(1) > 0.05).any())
            for sample, code, info, tmin, data, reasons, delay in wap._read_segments(
                raw, INTERVAL, "cue"
            ):
                if reasons or sample not in index:
                    continue
                i = index[sample]
                if not _verified(
                    events, cuts, sample, delay, fs, raw.first_samp + raw.n_times
                ):
                    continue
                if labels is not None and labels[i] != code - 769:
                    continue
                if delays is not None and (
                    delays[i] is None
                    or not np.isclose(delay, delays[i], atol=1e-8, rtol=0)
                ):
                    continue
                records.append(
                    Trial(
                        dataset="wap",
                        subject=subject,
                        session=session,
                        run=run,
                        condition=condition,
                        trial=sample,
                        event=code,
                        label=code - 769,
                        data=data,
                        info=info.copy(),
                        tmin=tmin,
                        time_origin="cue",
                        metadata={"next_781_s": delay},
                    )
                )
    except (OSError, EOFError, IndexError, ValueError, RuntimeError) as exc:
        raise ValueError("Could not verify local baseline recording") from exc
    ready, _ = transform_interval(records, INTERVAL, "0.1-75", "average")
    valid = [
        t
        for t in ready
        if tuple(t.info.ch_names) == CHANNELS
        and t.key == keys[index[t.trial]]
        and not t.metadata.get("interpolated_channels")
        and np.all(np.subtract(*np.percentile(t.data, [75, 25], axis=1)) > 0)
    ]
    if valid:
        power = bands(np.stack([trial.data for trial in valid]) * 1e6)
        rows = [index[t.trial] for t in valid]
        for name in ("mu", "beta"):
            out[name][rows] = power[name]
    return out


def reported_codes(results: Path) -> dict[str, bool]:
    """Return local codes only when the relative QC report matches the private roster."""
    report = Path(results) / "mi12-relative.zip"
    parts = report.with_suffix(".parts")
    try:
        with (
            ZipFile(report) as outer,
            pd.ExcelFile(BytesIO(outer.read("Results.xlsx"))) as book,
        ):

            def _sheet(book, name):
                return pd.read_excel(
                    book, sheet_name=name, header=1, dtype=str, keep_default_na=False
                )

            (run,) = _sheet(book, "Run").to_dict("records")
            if (
                run["analysis"] != "Relative QC sensitivity"
                or run["covariance"] != "OAS / trace"
            ):
                return {}
            audit = _sheet(book, "Audit")
            review = _sheet(book, "Review")
        link = ["record", "day", "task", "person"]
        local = pd.read_csv(
            parts / "private-audit.csv",
            usecols=[*link, "status", "subject"],
            dtype=str,
            keep_default_na=False,
        )
        audit = audit.loc[audit.status.eq("OK"), link].copy()
        local = local.loc[local.status.eq("OK")].copy()
        for table in (audit, local):
            table["day"] = pd.to_numeric(table["day"])
            if (
                not table.record.is_unique
                or table[link].isna().any().any()
                or table[link].eq("").any().any()
                or table.duplicated(link[1:]).any()
            ):
                return {}
        if not (
            0
            < len(audit)
            == len(local)
            == len(audit.merge(local, on=link, validate="1:1"))
        ):
            return {}
        roster = local[["person", "subject"]].drop_duplicates()
        key = parts / "private.key"
        if key.is_file():
            salt = key.read_bytes()
            hashes = roster.subject.map(
                lambda code: "P" + sha256(salt + code.encode()).hexdigest()[:10]
            )
            if len(salt) != 32 or not hashes.eq(roster.person).all():
                return {}
        codes = roster.subject.str.strip().str.upper()
        flag = (
            review.flagged.str.strip()
            .str.lower()
            .map({"true": 1, "false": 0, "1": 1, "0": 0})
        )
        if (
            not codes.is_unique
            or codes.eq("").any()
            or not roster.person.is_unique
            or not review.person.is_unique
            or set(review.person) != set(roster.person)
            or flag.isna().any()
        ):
            return {}
        reviewed = roster.person.map(dict(zip(review.person, flag, strict=True)))
        return dict(zip(codes, reviewed.astype(bool), strict=True))
    except (
        OSError,
        EOFError,
        BadZipFile,
        AttributeError,
        IndexError,
        TypeError,
        KeyError,
        ValueError,
        RuntimeError,
    ):
        return {}
