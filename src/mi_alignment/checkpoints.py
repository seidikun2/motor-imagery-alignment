"""Local participant checkpoints shared by the Stieger development modes."""

import gzip
import hashlib
import json
import platform
import tempfile
import zlib
from importlib.metadata import version
from pathlib import Path

from . import stieger


def software_hash(code):
    return [
        code,
        platform.python_version(),
        *[
            version(pkg)
            for pkg in (
                "mi-alignment",
                "numpy",
                "scipy",
                "mne",
                "scikit-learn",
                "pyriemann",
                "matplotlib",
            )
        ],
    ]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def fingerprint(root, person, software, days):
    """Only stat explicitly selected sessions. Persist no local paths."""
    inputs = []
    if root is not None:
        for day in days:
            path = stieger.session_path(root, person, day, longitudinal=True)
            try:
                st = path.stat()
                inputs.append((st.st_size, st.st_mtime_ns))
            except FileNotFoundError:
                inputs.append(None)
    return digest(
        [software, person, str(root.resolve()) if root is not None else None, inputs]
    )


def part(folder, root, person, token, overwrite, compute):
    path = folder / f"P{person:03}-{token}.json.gz"
    if not overwrite and path.is_file():
        try:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                saved = json.load(f)
            if saved["token"] == token:
                print("  resuming from verified checkpoint", flush=True)
                return saved["data"]
        except (OSError, EOFError, ValueError, KeyError, TypeError, zlib.error):
            print("  unreadable checkpoint, recomputing", flush=True)
    data = compute(root, person)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        tmp = Path(temp) / "part.gz"
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as f:
            json.dump(
                {"token": token, "data": data},
                f,
                default=lambda v: v.item(),
                allow_nan=False,
            )
        tmp.replace(path)
    return data
