"""Epoch once. Only compact seven-channel windows and derived measurements are cached."""

import csv
import json
import sys
import zlib
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
from scipy.io.matlab import MatReadError

from .. import checkpoints, mechanisms, stieger
from ..data import Unavailable
from ..replay import K
from ..replication import history, input_token, periods, practice, readers, zhou
from . import physiology, recordings
from . import representation as rep

FOUR = (1, 2, 3, 4)
HANDS = (1, 2)
ID = ("dataset", "participant", "session")
BAD_INPUT = (
    ValueError,
    BadZipFile,
    MatReadError,
    EOFError,
    AttributeError,
    KeyError,
    IndexError,
    zlib.error,
)


def source_hash(*modules):
    return checkpoints.digest([history.digest(Path(m.__file__)) for m in modules])


def native(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(str(type(value)))


def dump(value):
    return json.dumps(value, default=native, allow_nan=False, sort_keys=True)


def atomic_json(path, value):
    with TemporaryDirectory(dir=path.parent) as tmp:
        output = Path(tmp) / "data"
        output.write_text(dump(value), encoding="utf-8")
        output.replace(path)


def arms(path):
    if path is None:
        return {}
    groups = {}
    with recordings.public(path).open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key, group = row["participant"], row["group"]
            if (
                key in groups
                or group not in ("MBSR", "Waitlist")
                or key not in {f"P{i:03}" for i in range(1, 63)}
            ):
                raise ValueError(
                    "Expected unique Stieger codes P001–P062 and MBSR or Waitlist"
                )
            groups[key] = group
    return groups


def analyse_epoch(e, identity, peaks, extra=None):
    y, first = e.y, e.first
    if not rep.valid(y, first) or len(y) <= K or not first[:K].all():
        raise Unavailable("Incomplete hands or calibration")
    row, signals, peaks = physiology.measure(
        e.x, e.fs, e.names, y, first, aux=e.aux, individual=peaks
    )
    row.update(
        e.counts,
        **identity,
        channels=" ".join(e.names),
        right_n=int((y == 1).sum()),
        left_n=int((y == 2).sum()),
    )
    if e.aux is not None:
        row["aux"] = "EMG" if identity["dataset"] == "openbmi" else "EOG"
        power = np.log(np.maximum(e.aux[:, :, -e.fs :].var(axis=2), 1e-24))
        if np.ptp(power, axis=0).max() > 1e-10:
            try:
                row["aux_bacc"] = rep.score_halves(power, y, first)
            except Unavailable:
                row["aux_status"] = "No discriminative variance"
    geometry = []
    for phase, matrix in rep.windows(e):
        hand_geometry = rep.geometry(matrix, y, first, HANDS)
        geometry.append(dict(**identity, task="Hands", phase=phase, **hand_geometry))
        if identity["dataset"] in ("bnci2a", "zhou"):
            geometry.append(
                dict(
                    **identity,
                    task="Four classes",
                    phase=phase,
                    **rep.geometry(matrix, y, first, FOUR),
                )
            )
        if phase == "Task":
            x = matrix
            row["participation_ratio"] = hand_geometry["participation_ratio"]
    if extra is not None:
        for phase, matrix in rep.windows(extra):
            geometry.append(
                dict(
                    **identity,
                    task="2D control",
                    phase=phase,
                    **rep.geometry(matrix, extra.y, extra.first, FOUR),
                )
            )
    row.update(rep.hand_metrics(x, y, first), split_bacc=rep.score_halves(x, y, first))
    payload = {
        k: signals[k]
        for k in ("mu_asymmetry_db", "beta_asymmetry_db", "aux_rms_uv", "eeg_ptp_uv")
        if k in signals
    }
    payload.update(y=y, first=first, x=x, eeg=rep.broadband(e))
    return {"row": row, "peaks": peaks, "geometry": geometry}, payload


def visit(path, site, identity, runs, peaks):
    extra = None
    if site == "stieger":
        blocks = recordings.horizontal_and_2d(path)
        _, e = next(blocks)
        try:
            _, extra = next(blocks, (None, None))
        except BAD_INPUT as exc:
            e.counts["control_2d"] = f"Excluded ({type(exc).__name__})"
        finally:
            blocks.close()
    elif site == "zhou":
        e = recordings.zhou_visit(path, runs)
    else:
        e = recordings.external(site, path)
    return analyse_epoch(e, identity, peaks, extra)


def read(cache, token):
    path = cache / f"{token}.npz"
    if len(token) != 64 or not all(c in "abcdef0123456789" for c in token):
        raise ValueError("Invalid cache key")
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(data["metadata"].item())
        if metadata.pop("token") != token:
            raise ValueError("Mismatched recording cache")
        return metadata, {k: data[k] for k in data.files if k != "metadata"}


def recording(cache, version, path, identity, runs, peaks):
    site, pid, _ = (identity[k] for k in ID)
    key = [version, identity, peaks, runs]
    token = input_token(key, site, pid, [path])
    dest = cache / f"{token}.npz"
    if dest.exists():
        try:
            meta, _ = read(cache, token)
            return meta, token, "Reused"
        except (*BAD_INPUT, OSError):
            print("Rebuilding damaged visit cache", flush=True)
    meta, payload = visit(path, site, identity, runs, peaks)
    if input_token(key, site, pid, [path]) != token:
        raise RuntimeError("Input changed during extraction")
    with TemporaryDirectory(dir=cache) as tmp:
        part = Path(tmp) / "visit.npz"
        np.savez_compressed(part, metadata=dump(dict(meta, token=token)), **payload)
        part.replace(dest)
    return meta, token, "Processed"


def prepare(cache, inventory, groups):
    """Visit order fixes peak bins at the first usable recording per participant."""
    version = checkpoints.software_hash(
        source_hash(
            recordings,
            readers,
            periods,
            practice,
            stieger,
            mechanisms,
            zhou,
            physiology,
            rep,
            sys.modules[__name__],
        )
    )
    peaks, start, coverage, visits = {}, {}, [], []
    for site, i, day, path in inventory:
        pid = f"P{i:03}"
        person = site, pid
        key = {"dataset": site, "participant": pid}
        try:
            days = (
                enumerate(recordings.zhou_days(path), 1)
                if site == "zhou"
                else [(day, None)]
            )
        except (BadZipFile, Unavailable, OSError) as exc:
            coverage.append(
                dict(**key, status=f"Unreadable archive ({type(exc).__name__})")
            )
            continue
        for session, runs in days:
            identity = dict(**key, session=session)
            print(f"{site} · {pid} · S{session} ", end="", flush=True)
            try:
                meta, token, status = recording(
                    cache, version, path, identity, runs, peaks.get(person)
                )
            except (*BAD_INPUT, OSError) as exc:
                if isinstance(exc, OSError) and exc.errno is not None:
                    raise
                reason = (
                    str(exc) if isinstance(exc, Unavailable) else type(exc).__name__
                )
                print(f"excluded · {reason}", flush=True)
                coverage.append(dict(**identity, status="Excluded", reason=reason))
                continue
            print(status, flush=True)
            peaks[person] = meta["peaks"]
            start.setdefault(person, session)
            meta["row"].update(
                source=recordings.SOURCES[site],
                peak_visit=start[person],
                group=groups.get(pid) if site == "stieger" else None,
            )
            visits.append(dict(token=token, **meta))
            coverage.append(
                dict(
                    **identity,
                    status=status,
                    input_key=token,
                    recorded=meta["row"]["recorded"],
                    retained=meta["row"]["retained"],
                )
            )
    return visits, coverage


def cohorts(visits):
    people = defaultdict(dict)
    for item in visits:
        row = item["row"]
        people[row["dataset"], row["participant"]][row["session"]] = item
    return people


def targets(site, days):
    return sorted(d for d in days if d >= (7 if site == "stieger" else 2))


def classical(cache, visits):
    people = cohorts(visits)
    directions = defaultdict(dict)
    models = {}
    for (site, pid), days in people.items():
        day = recordings.SOURCES[site]
        if day in days:
            _, a = read(cache, days[day]["token"])
            models[site, pid] = rep.probe(a["x"], a["y"], normalize=False)
            directions[site][pid] = practice.direction(a["x"], a["y"])
    # Source directions from the other dataset. No local labels fit this template.
    external = {
        site: np.mean(list(pool.values()), axis=0) for site, pool in directions.items()
    }
    for (site, pid), model in models.items():
        days = people[site, pid]
        for t in targets(site, days):
            _, data = read(cache, days[t]["token"])
            x, y, first = (data[k] for k in ("x", "y", "first"))
            row = days[t]["row"]
            row.update(rep.replay(model, x, y, first))
            row.update(rep.peer_scores(directions[site], pid, x, y, first))
            donor = "openbmi" if site == "stieger" else "stieger"
            if donor in external:
                scores = (x[K:] - x[:K].mean(0)) @ external[donor]
                row.update(
                    external_source=donor, external_bacc=practice.bacc(scores, y[K:])
                )
    return [v["row"] for v in visits]
