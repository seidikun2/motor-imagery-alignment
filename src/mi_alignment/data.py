"""Read retained windows in file order. No resampling or event synthesis."""

import csv
import zipfile
from pathlib import Path

import edfio
import numpy as np

CHANNELS = [
    "FP1",
    "FP2",
    "FZ",
    "F3",
    "F4",
    "F7",
    "F8",
    "FC1",
    "FC2",
    "FC5",
    "FC6",
    "CZ",
    "C3",
    "C4",
    "T3",
    "T4",
    "A1",
    "A2",
    "CP1",
    "CP2",
    "CP5",
    "CP6",
    "PZ",
    "P3",
    "P4",
    "T5",
    "T6",
    "PO3",
    "PO4",
    "OZ",
    "O1",
    "O2",
]
KEEP = [c for c in CHANNELS if c not in {"F3", "T6", "A2"}]
FS = 250
SAMPLES = 1000
SEED = 2022


class Unavailable(ValueError):
    """A safe, path-free reason to report."""


def table(path):
    if not path.is_file():
        raise Unavailable("missing_" + path.name.split("_")[-1])
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def event(row):
    mapping = {"left_hand": 1, "right_hand": 2, "left": 1, "right": 2, "1": 1, "2": 2}
    name = row.get("trial_type", "").lower().replace(" ", "_").replace("-", "_")
    value = row.get("value", "n/a")
    code = mapping.get(name)
    if value not in ("", "n/a"):
        if code is not None and float(value) != code:
            raise Unavailable("conflicting_event")
        if not name or name == "n/a":
            code = mapping.get(value)
    if code is None:
        raise Unavailable("unknown_event")
    return code


SHARED_CHANNELS = "task-motorimagery_channels.tsv"


def check_figshare(root):
    """Check the archive directory without reading any signal payloads."""
    archive = root / "edf_files.zip"
    if not archive.is_file() or any(root.rglob("*_ses-0[1-4]_*.edf")):
        return
    try:
        with zipfile.ZipFile(archive) as z:
            files = [f for f in z.infolist() if f.filename.lower().endswith(".edf")]
            if not files:
                raise Unavailable(
                    "No EDF files found in edf_files.zip. Check the archive layout."
                )
            if any(f.flag_bits & 1 for f in files):
                raise Unavailable(
                    "Encrypted edf_files.zip. Follow README.txt to obtain access, then extract the EDF files under the data root."
                )
    except zipfile.BadZipFile as exc:
        raise Unavailable("Invalid edf_files.zip. Check the download.") from exc


def figshare_edf(root, filename):
    """Prefer a local extracted session. Read only the requested ZIP member."""
    paths = list(root.rglob(filename))
    if len(paths) > 1:
        raise Unavailable("duplicate_edf")
    if paths:
        return paths[0]
    archive = root / "edf_files.zip"
    if archive.is_file():
        with zipfile.ZipFile(archive) as z:
            members = [f for f in z.infolist() if Path(f.filename).name == filename]
            if len(members) > 1:
                raise Unavailable("duplicate_edf")
            if members:
                member = members[0]
                if member.flag_bits & 1:
                    raise Unavailable("encrypted_edf")
                if member.file_size > 32 * 1024 * 1024:
                    raise Unavailable("unexpected_edf_size")
                return z.read(member)
    raise Unavailable("missing_edf")


def read_day(root, person, day):
    if day not in (1, 2, 3, 4):
        raise ValueError("Outside development sessions")
    subject, session = f"sub-{person:03}", f"ses-{day:02}"
    folder = Path(root) / subject / session / "eeg"
    stem = f"{subject}_{session}_task-motorimagery_"
    path = folder / (stem + "eeg.edf")
    try:
        if (Path(root) / SHARED_CHANNELS).is_file() and (
            Path(root) / (stem + "events.tsv")
        ).is_file():
            path = figshare_edf(Path(root), stem + "eeg.edf")
            events = table(Path(root) / (stem + "events.tsv"))
            channels = table(Path(root) / SHARED_CHANNELS)
        else:
            if not path.is_file():
                raise Unavailable("missing_edf")
            events = table(folder / (stem + "events.tsv"))
            channels = table(folder / (stem + "channels.tsv"))
        if not events:
            raise Unavailable("no_events")
        for i, row in enumerate(events):
            if float(row["onset"]) != 4 * i or float(row["duration"]) != 4:
                raise Unavailable("unexpected_window")
            if (
                row.get("sample", "n/a") != "n/a"
                and float(row["sample"]) != i * SAMPLES
            ):
                raise Unavailable("sample_mismatch")
        y = np.array([event(row) for row in events])
        status = {r["name"].upper(): r.get("status", "good").lower() for r in channels}
        edf = edfio.read_edf(path)
        signals = {s.label.strip().upper(): s for s in edf.signals}
        if (
            set(signals) != set(CHANNELS)
            or set(status) != set(CHANNELS)
            or len(edf.signals) != 32
            or len(channels) != 32
        ):
            raise Unavailable("unexpected_channels")
        data = []
        for name in KEEP:
            s = signals[name]
            if s.sampling_frequency != FS or status[name] != "good":
                raise Unavailable("bad_channel_or_rate")
            unit = s.physical_dimension.replace("µ", "u").replace("μ", "u")
            if unit not in ("uV", "V"):
                raise Unavailable("unknown_unit")
            signal = s.data * (1e6 if unit == "V" else 1)
            if signal.size != len(y) * SAMPLES or not np.isfinite(signal).all():
                raise Unavailable("invalid_signal")
            data.append(signal.reshape(len(y), SAMPLES))
        return np.stack(data, axis=1), y, KEEP
    except Unavailable:
        raise
    except (
        zipfile.BadZipFile,
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        csv.Error,
    ) as exc:
        raise Unavailable("invalid_edf_or_sidecar") from exc


def simulate(person, day, mode="rhythm"):
    """64 epochs, eight sensors, independent day noise and a drifting spatial axis."""
    names = ["C3", "C4", "CZ", "FC1", "FC2", "CP1", "CP2", "PZ"]
    rng = np.random.default_rng([SEED, person, day])
    y = rng.permutation([1, 2] * 32)
    x = rng.normal(size=(len(y), len(names), SAMPLES))
    t = np.arange(SAMPLES) / FS
    if mode == "rhythm":
        angle = (day - 1) * (0.09 + 0.03 * person)
        mixing = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        waves = np.sin(2 * np.pi * 11 * t + rng.uniform(0, 2 * np.pi, (len(y), 2, 1)))
        amplitude = rng.lognormal(-1.3, 0.45, (len(y), 2)) + 0.15 * (
            y[:, None] == [2, 1]
        )
        x[:, :2] += mixing @ (waves * amplitude[:, :, None])
    elif mode == "artifact":
        x[np.arange(len(y)), y - 1] += 25 * np.exp(-(((t - 1.6) / 0.014) ** 2))
    elif mode != "noise":
        raise ValueError(mode)
    return x, y, names
