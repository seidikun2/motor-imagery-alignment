"""Chronological hand imagery from the public study and optional Farabbi GDFs."""

import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .. import checkpoints
from ..data import Unavailable
from ..extensive import physiology, pipeline, recordings, representation
from ..paper.longitudinal import find_root
from ..replication import cohorts, input_token, readers

CHANNELS = readers.COMMON
_BANDS = ("mu_asymmetry_db", "beta_asymmetry_db")
_ERRORS = (*pipeline.BAD_INPUT, OSError, TypeError, RuntimeError)


def _index(archive):
    """Only trust recordings indexed by a verified extensive run."""
    manifest = json.loads((archive / "run.json").read_text(encoding="utf-8"))
    data = manifest["data"]
    if manifest["digest"] != checkpoints.digest(data):
        raise Unavailable("Invalid study digest")
    files = {}
    for visit in data["index"]:
        key = tuple(visit["row"][k] for k in pipeline.ID)
        site, person, day = key
        token = visit["token"]
        if (
            site not in recordings.SOURCES
            or not re.fullmatch(r"P[0-9]{3}", person)
            or type(day) is not int
            or day < 1
            or not re.fullmatch(r"[a-f0-9]{64}", token)
            or key in files
        ):
            raise Unavailable("Invalid public visit index")
        files[key] = recordings.public(archive / (token + ".npz"))
    if len(set(files.values())) != len(files):
        raise Unavailable("Duplicate public cache token")
    return files


def _extract(cache, native, root, zhou, missing, failures):
    root = find_root(native, root, allow_partial=True)
    # The inventory API requires a Stieger directory even for other cohorts.
    with TemporaryDirectory() as empty:
        folder = native if native.is_dir() else Path(empty)
        items = recordings.inventory(folder, root, zhou)
        # Restore all visits of an affected participant to retain source peak bins.
        inputs = [r for r in items if not missing or (r[0], f"P{r[1]:03}") in missing]
    if not inputs:
        return []
    cache.mkdir(parents=True, exist_ok=True)
    visits, coverage = pipeline.prepare(cache, inputs, {})
    failures.extend(
        {"dataset": r["dataset"], "reason": "Recording excluded at extraction"}
        for r in coverage
        if "input_key" not in r
    )
    return visits


def _farabbi_epoch(runs):
    """Split four acquired runs before trial exclusions. MNE delivers volts."""
    rows = recordings.Collector(CHANNELS, 250)
    for number, run in enumerate(runs):
        for trial in run.trials():
            if trial is None:
                rows.add(None, None, number < 2)
            else:
                signal, label = trial
                rows.add(signal * 1e6, label, number < 2)
    return rows.finish()


def _convert_farabbi(path, cache, tokens):
    with TemporaryDirectory(dir=cache) as tmp:
        folder = Path(tmp)
        (folder / path.name).symlink_to(path.resolve())
        for (site, person, day, _), runs in cohorts.farabbi(folder):
            key = {"dataset": site, "participant": person, "session": day}
            meta, arrays = pipeline.analyse_epoch(_farabbi_epoch(runs), key, None)
            part = folder / "visit.npz"
            meta["token"] = tokens[day]
            np.savez_compressed(part, metadata=pipeline.dump(meta), **arrays)
            part.replace(cache / f"{tokens[day]}.npz")


def _farabbi(cache, folder, failures):
    """Reuse the validated session reader. Isolate archives so one failure stays local."""
    version = checkpoints.software_hash(
        pipeline.source_hash(
            cohorts,
            recordings,
            pipeline,
            physiology,
            representation,
            sys.modules[__name__],
        )
    )
    for i in range(1, 13):
        try:
            path = recordings.public(folder / f"{i:02}.zip")
            if not path.is_file():
                continue
            cache.mkdir(parents=True, exist_ok=True)
            pid = f"P{i:03}"
            tokens = {
                day: input_token([version, day], "farabbi", pid, [path])
                for day in (1, 2, 3)
            }
            try:
                for token in tokens.values():
                    pipeline.read(cache, token)
            except _ERRORS:
                _convert_farabbi(path, cache, tokens)
            for day, token in tokens.items():
                yield ("farabbi", pid, day), cache / f"{token}.npz"
        except _ERRORS as exc:
            failures.append({"dataset": "farabbi", "reason": type(exc).__name__})


def prepare(results: Path, native: Path, root: Path | None, zhou: Path, farabbi: Path):
    """Return local visit descriptors and de-identified extraction failures."""
    archive = recordings.public(results / "extensive.parts")
    cache = recordings.public(results / "study.parts" / "hands")
    files, failures = {}, []
    if (archive / "run.json").is_file():
        try:
            files = _index(archive)
        except _ERRORS:
            failures.append(
                {"dataset": "hands", "reason": "Invalid extensive manifest"}
            )
    missing = {key[:2] for key, path in files.items() if not path.is_file()}
    if not files or missing:
        try:
            extract = _extract(cache, native, root, zhou, missing, failures)
            for entry in extract:
                key = tuple(entry["row"][k] for k in pipeline.ID)
                if not missing or (key in files and not files[key].is_file()):
                    files[key] = cache / (entry["token"] + ".npz")
        except _ERRORS as exc:
            failures.append({"dataset": "hands", "reason": type(exc).__name__})
    if farabbi and farabbi.is_dir():
        files.update(_farabbi(cache, farabbi, failures))
    visits = []
    for key, path in files.items():
        if path.is_file():
            visits.append((*key, (path, key)))
        else:
            failures.append({"dataset": key[0], "reason": "Missing visit cache"})
    return visits, failures


def dependencies(item):
    return [item[0]]


def read(item):
    """Return +2 to +3 s CAR EEG in µV at 200 Hz, left 0 and right 1.

    Trial markers are native C4 minus C3 changes from −1.5 to −0.5 s, in dB.
    The peak range covers both windows and all measured EEG channels.
    """
    path, key = item
    meta, data = pipeline.read(path.parent, path.stem)
    row, y, first = meta["row"], data["y"], data["first"]
    if (
        tuple(row[k] for k in pipeline.ID) != key
        or tuple(row["channels"].split()[:7]) != CHANNELS
        or y.shape != (row["retained"],)
        or not np.isin(y, (1, 2, 3, 4)).all()
        or first.dtype != bool
        or first.shape != y.shape
        or np.any(first[1:] & ~first[:-1])
        or not representation.valid(y, first)
        or data["eeg"].shape != (len(y), 7, 200)
        or any(data[k].shape != y.shape for k in ("eeg_ptp_uv", *_BANDS))
        or not all(np.isfinite(data[k]).all() for k in ("eeg", "eeg_ptp_uv", *_BANDS))
    ):
        raise Unavailable("Invalid hand trial cache")
    hand = y <= 2
    out = dict(
        channels=CHANNELS,
        y=(y[hand] == 1).astype(int),
        first=first[hand],
        eeg=data["eeg"][hand],
        ptp_uv=data["eeg_ptp_uv"][hand],
        **{k: data[k][hand] for k in _BANDS},
    )
    # Preserve the native first-half Laplacian marker used in the quality study.
    for field in ("beta_laplacian_db", "mu_laplacian_db"):
        if field in row and row[field] is not None and np.isfinite(row[field]):
            out[field] = float(row[field])
    # Pooled log-power controls have distinct meanings for EOG and EMG.
    if row.get("aux") in ("EOG", "EMG") and "aux_rms_uv" in data:
        rms = data["aux_rms_uv"][hand]
        if np.isfinite(rms).all() and (rms > 0).all():
            name = "emg" if row["aux"] == "EMG" else "aux"
            out[name] = 2 * np.log(rms[:, None])
    return out
