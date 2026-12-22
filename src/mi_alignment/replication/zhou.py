"""Zhou motor imagery. Read numeric NSsignal arrays inside one ZIP at a time."""

import shutil
from collections import defaultdict
from http.client import HTTPException
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

import numpy as np

from .. import checkpoints, replay
from . import history, input_token, periods, software

BASE = "https://zenodo.org/records/18988317/files"
# FC1, FC2, C3, Cz, C4, CP1, CP2 in the 26 shared columns of both layouts.
PICKS = [7, 9, 13, 15, 17, 21, 23]
TARGET = {770: 1, 769: 2, 771: 3, 780: 4}
RESERVE = 2 * 1024**3


def download(path):
    """Keep earlier files and leave free space for the study and operating system."""
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / "subject.zip"
        with (
            urlopen(f"{BASE}/{path.name}", timeout=90) as response,
            part.open("wb") as stream,
        ):
            if response.status != 200 or not response.geturl().startswith("https://"):
                raise ValueError("Unexpected download response")
            expected = int(response.headers.get("Content-Length", 0))
            if shutil.disk_usage(path.parent).free < RESERVE + expected:
                raise OSError("Insufficient space for download and 2 GiB reserve")
            while chunk := response.read(4 * 1024**2):
                if shutil.disk_usage(path.parent).free < RESERVE + len(chunk):
                    raise OSError("Reached 2 GiB reserve")
                stream.write(chunk)
        if expected and part.stat().st_size != expected:
            raise OSError("Incomplete download")
        with ZipFile(part) as archive:
            if (
                not any(n.lower().endswith(".npz") for n in archive.namelist())
                or archive.testzip()
            ):
                raise ValueError("Invalid Zhou archive")
        if path.exists():
            raise FileExistsError(path)
        part.rename(path)


def run_trials(content):
    with np.load(BytesIO(content), allow_pickle=False) as z:
        signal = z["signal"]
        events = z["MarkOnSignal"]
        rate = np.asarray(z["SampleRate"]).item()
    if rate != 500 or signal.ndim != 2 or signal.shape[1] not in (29, 46):
        raise ValueError("Unexpected Zhou montage or sampling rate")
    if events.ndim != 2 or events.shape[1] != 2 or not np.isfinite(events).all():
        raise ValueError("Invalid MarkOnSignal")
    previous = -1
    for sample, code in events:
        if code not in TARGET:
            continue
        cue = int(sample)
        if cue != sample or cue <= previous:
            raise ValueError("Invalid cue order")
        previous = cue
        # Retain foot and rest events in the chronological calibration stream.
        if cue >= 1000 and cue + 1500 <= len(signal):
            x = signal[cue - 1000 : cue + 1500, PICKS].T.astype(float)
            if np.isfinite(x).all() and (np.ptp(x, axis=1) > 0).all():
                yield x, TARGET[code]


def visit(rows):
    if not rows:
        raise ValueError("No complete Zhou trials")
    x, y, first = map(np.asarray, zip(*rows, strict=True))
    if first.sum() < replay.K or any(
        (y[m] == hand).sum() < 2 for m in (first, ~first) for hand in (1, 2)
    ):
        raise ValueError("Insufficient trials in one half")
    base = periods._power(x[:, [2, 4], 250:750], 500)
    active = x[:, :, 2000:2500]
    power = periods._power(active[:, [2, 4]], 500)
    if np.any(base <= 0) or np.any(power <= 0):
        raise ValueError("Undefined baseline or active power")
    db = 10 * np.log10(power / base)
    delta = db[:, 1] - db[:, 0]
    lat = (delta[first & (y == 1)].mean(0) - delta[first & (y == 2)].mean(0)) / 2
    markers = {
        f"early_runs_central_{band}_db": value
        for band, value in zip(replay.BANDS, lat, strict=True)
    }
    return {
        "y": y.tolist(),
        "train": first.tolist(),
        "coverage": {"retained": len(y)},
        "late": {"markers": markers, "x": periods._features(active, 500).tolist()},
    }


def extract(path, person):
    groups = defaultdict(list)
    with ZipFile(path) as archive:
        for name in archive.namelist():
            member = Path(name)
            if (
                member.suffix.lower() == ".npz"
                and not member.name.startswith(".")
                and "__MACOSX" not in member.parts
            ):
                groups[member.parent].append(name)
        if len(groups) != 7:
            raise ValueError(
                f"Expected seven Zhou session folders, found {len(groups)}"
            )
        result = []
        for folder in sorted(groups):
            runs = sorted(groups[folder])
            rows = []
            for j, name in enumerate(runs):
                rows.extend(
                    (x, y, j < len(runs) // 2)
                    for x, y in run_trials(archive.read(name))
                )
            result.append(visit(rows))
        return result


def load(root, cache, fetch):
    data, coverage = {}, []
    cache.mkdir(parents=True, exist_ok=True)
    version = [
        software()[1],
        history.digest(Path(__file__)),
        history.digest(Path(periods.__file__)),
    ]
    failures = 0
    for person in range(1, 21):
        path = root / f"S{person:02d}.zip"
        pid = f"P{person:03d}"
        print(f"Zhou · {pid} · {path.name}", flush=True)
        status = {"dataset": "zhou", "participant": pid}
        coverage.append(status)
        if not path.exists() and fetch and failures < 2:
            try:
                download(path)
                failures = 0
            except (OSError, ValueError, BadZipFile, HTTPException, EOFError) as exc:
                print(f"Download failed · {exc}", flush=True)
                failures += 1
                status["reason"] = f"download_{type(exc).__name__}"
                continue
        if not path.is_file():
            status["reason"] = "missing_archive"
            continue
        try:
            token = input_token(version, "zhou", person, [path])
            days = checkpoints.part(cache, path, person, token, False, extract)
            if token != input_token(version, "zhou", person, [path]):
                raise ValueError("Input changed during processing")
        except (
            OSError,
            ValueError,
            BadZipFile,
            KeyError,
            EOFError,
            IndexError,
            TypeError,
        ) as exc:
            print(f"Zhou · {pid} excluded · {exc}", flush=True)
            status["reason"] = f"input_{type(exc).__name__}"
            continue
        for day, record in enumerate(days, 1):
            data["zhou", pid, day] = record
        status["sessions"] = len(days)
    return data, coverage
