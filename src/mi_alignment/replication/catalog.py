"""Local input inventory and explicit, resumable downloads from the MOABB hosts."""

import os
import shutil
import tempfile
import time
import zlib
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

from scipy.io import whosmat
from scipy.io.matlab import MatReadError

from .. import data

OPENBMI = "https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100542/"
BNCI = "https://lampx.tugraz.at/~bci/database/"
PRIMARY = ("openbmi", "bnci2a")
PUBLIC = (*PRIMARY, "bnci2b")
COUNTS = {"openbmi": 54, "bnci2a": 9, "bnci2b": 9, "ma2022": 25}
FOLDERS = {"openbmi": "OpenBMI", "bnci2a": "001-2014", "bnci2b": "004-2014"}


def links(dataset, person):
    if dataset == "openbmi":
        for day in (1, 2):
            name = f"sess{day:02d}_subj{person:02d}_EEG_MI.mat"
            yield name, f"{OPENBMI}session{day}/s{person}/{name}"
    elif dataset in ("bnci2a", "bnci2b"):
        letter = "A" if dataset == "bnci2a" else "B"
        for phase in ("T", "E"):
            name = f"{letter}{person:02d}{phase}.mat"
            yield name, f"{BNCI}{FOLDERS[dataset]}/{name}"
    else:
        raise ValueError("no public MAT source")


def download(url, destination):
    """Only publish a closed, size-checked MATLAB file. Leave earlier files alone."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        path = Path(tmp) / "signal.mat"
        with urlopen(url, timeout=90) as response, path.open("wb") as stream:
            if response.status != 200 or not response.geturl().startswith("https://"):
                raise ValueError("invalid download response")
            expected = response.headers.get("Content-Length")
            with_header = response.read(128)
            if not with_header.startswith(b"MATLAB 5.0 MAT-file"):
                raise ValueError("expected MATLAB v5, check the dataset URL")
            stream.write(with_header)
            shutil.copyfileobj(response, stream, 1024 * 1024)
        if expected is not None and path.stat().st_size != int(expected):
            raise ValueError("incomplete download")
        key = "EEG_MI_train" if destination.name.startswith("sess") else "data"
        if key not in {k for k, _, _ in whosmat(path)}:
            raise ValueError("missing MAT variable")
        if destination.exists():
            raise FileExistsError(destination)
        os.replace(path, destination)


def _paths(folder, dataset, person, name):
    yield folder / name
    if dataset == "openbmi":
        session = int(name[4:6])
        yield folder / f"session{session}" / f"s{person}" / name


def inventory(root, dataset, fetch):
    """Return all complete pairs, recording gaps and stopping a failed host early."""
    folder = root / FOLDERS[dataset]
    pairs, missing = {}, {}
    failed = False
    for person in range(1, COUNTS[dataset] + 1):
        files = []
        for name, url in links(dataset, person):
            candidates = [
                p for p in _paths(folder, dataset, person, name) if p.is_file()
            ]
            if len(candidates) > 1:
                raise ValueError(f"duplicate recording {name}")
            if not candidates and fetch and not failed:
                print(f"Download · {dataset} · {name}", flush=True)
                for attempt in range(2):
                    try:
                        download(url, folder / name)
                    except (
                        OSError,
                        ValueError,
                        TypeError,
                        EOFError,
                        HTTPException,
                        MatReadError,
                        zlib.error,
                        IndexError,
                    ) as exc:
                        if attempt == 0:
                            time.sleep(1)
                            continue
                        print(f"{dataset} · {url} · {exc}", flush=True)
                        failed = True
                    else:
                        candidates = [folder / name]
                    break
            if candidates:
                files.append(candidates[0])
            else:
                missing.setdefault(person, []).append(name)
        if len(files) == 2:
            pairs[person] = files
    return pairs, missing


def ma_inventory(folder):
    """This loader uses only retained windows in development days 1–4."""
    if not folder.is_dir():
        raise ValueError("Ma2022 directory not found")
    data.check_figshare(folder)
    pairs, missing = {}, {}
    shared = folder / data.SHARED_CHANNELS
    for i in range(1, COUNTS["ma2022"] + 1):
        days = {}
        for d in (1, 2, 3, 4):
            stem = f"sub-{i:03}_ses-{d:02}_task-motorimagery_"
            if shared.is_file() and (folder / (stem + "events.tsv")).is_file():
                edfs = list(folder.rglob(stem + "eeg.edf"))
                if len(edfs) > 1:
                    raise ValueError("duplicate_edf")
                files = [
                    shared,
                    folder / (stem + "events.tsv"),
                    edfs[0] if edfs else folder / "edf_files.zip",
                ]
            else:
                base = folder / f"sub-{i:03}" / f"ses-{d:02}" / "eeg"
                files = [
                    base / (stem + k) for k in ("channels.tsv", "events.tsv", "eeg.edf")
                ]
            if all(p.is_file() for p in files):
                days[d] = files
            else:
                missing.setdefault(i, []).append(d)
        if 1 in days and len(days) >= 2:
            pairs[i] = days
    return pairs, missing
