"""Access continuous recordings first. Apply the same cue windows to every new cohort."""

import csv
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from .. import replay
from . import periods, prospective, readers
from .matching import check


@dataclass
class Run:
    """Continuous EEG in samples × named channels. All indices are zero-based."""

    eeg: np.ndarray
    channels: list
    fs: int
    cues: np.ndarray
    labels: np.ndarray
    stops: np.ndarray | None = None  # first forbidden sample per trial

    def trials(self):
        names = [str(s).strip().upper() for s in self.channels]
        check(
            self.fs in (250, 500, 1000)
            and self.eeg.ndim == 2
            and len(names) == len(set(names)) == self.eeg.shape[1],
            "Invalid rate or montage",
        )
        check(set(readers.COMMON) <= set(names), "Missing common EEG channels")
        picks = [names.index(c) for c in readers.COMMON]
        cues, labels = readers._ints(self.cues), readers._ints(self.labels)
        check(
            len(cues) > 0 and np.all(np.diff(cues) > 0) and np.isin(labels, (1, 2, 3, 4)).all(),
            "Check cue ordering and hand mapping",
        )
        ends = np.r_[cues[1:], len(self.eeg)]
        if self.stops is not None:
            stops = readers._ints(self.stops)
            check(len(stops) == len(cues) and (stops > cues).all(), "Invalid trial boundaries")
            ends = np.minimum(ends, stops)
        check(
            len(cues) == len(labels) and cues[0] >= 0 and cues[-1] < len(self.eeg),
            "Invalid event counts or samples",
        )
        for t, y, end in zip(cues, labels, ends, strict=True):
            left, right = t - 2 * self.fs, t + 3 * self.fs
            if left < 0 or right > end:
                yield None
                continue
            x = self.eeg[left:right, picks].T.astype(float)
            yield (x, y) if np.isfinite(x).all() and (np.ptp(x, axis=1) > 0).all() else None


def extract(runs):
    """Split by acquired position before exclusions. No windows cross recording boundaries."""
    trials = []
    fs = None
    for run in runs:
        check(fs in (None, run.fs), "Mixed sampling rates in a visit")
        fs = run.fs
        trials.extend(run.trials())
    kept = [(*row, i < len(trials) // 2) for i, row in enumerate(trials) if row is not None]
    check(kept, "No complete trials")
    x, y, a = map(np.asarray, zip(*kept, strict=True))
    check(
        a.sum() >= replay.K and all((y[m] == k).sum() >= 2 for k in (1, 2) for m in (a, ~a)),
        "Each half needs both hands and enough calibration trials",
    )
    active = x[:, :, 4 * fs : 5 * fs]
    power = periods._power(active[:, [2, 4]], fs)
    base = periods._power(x[:, [2, 4], fs // 2 : fs // 2 + fs], fs)
    check((power > 0).all() and (base > 0).all(), "Undefined ERD/ERS")
    db = 10 * np.log10(power / base)
    lat = db[:, 1] - db[:, 0]
    effect = (lat[a & (y == 1)].mean(0) - lat[a & (y == 2)].mean(0)) / 2
    data = periods._features(active, fs), y, a
    markers = {f"early_runs_central_{k}_db": v for k, v in zip(replay.BANDS, effect, strict=True)}
    features = prospective.split(
        {"y": y, "train": a, "coverage": {}, "late": {"x": data[0], "markers": markers}}
    )
    return data, dict(features, recorded=len(trials), retained=len(kept))


def manifest(root):
    """A local bridge for future datasets. Native readers can yield Run objects directly."""
    with (root / "visits.tsv").open(encoding="utf-8-sig") as file:
        rows = csv.DictReader(file, delimiter="\t")
        groups = defaultdict(dict)
        paths = set()
        for r in rows:
            key = r["dataset"], r["participant"], int(r["visit"]), r["role"]
            check(
                all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", s) for s in key[:2]),
                "Use pseudonymous identifiers",
            )
            index = int(r["run"])
            path = (root / r["file"]).resolve()
            check(
                index not in groups[key]
                and path not in paths
                and path.is_relative_to(root.resolve()),
                "Duplicate or unsafe run",
            )
            paths.add(path)
            groups[key][index] = path

    def load(path):
        with np.load(path, allow_pickle=False) as z:
            rate = float(z["fs"].item())
            check(rate.is_integer(), "Non-integer rate")
            return Run(
                z["eeg"], z["channels"].tolist(), int(rate), z["cues"], z["labels"], z.get("stops")
            )

    for key, files in sorted(groups.items()):
        yield key, map(load, [files[i] for i in sorted(files)])


# Zero-based LiveAmp positions for readers.COMMON in MOABB Farabbi2020 / Batista2022.
LIVEAMP_PICKS = (6, 28, 7, 23, 24, 11, 22)


def _gdf(path):
    import mne

    with mne.io.read_raw_gdf(path, preload=True, verbose=False) as raw:
        check(raw.info["sfreq"] == 250 and len(raw.ch_names) == 35, "Check Farabbi GDF layout")
        events, _ = mne.events_from_annotations(raw, event_id={"769": 2, "770": 1}, verbose=False)
        check(
            all((events[:, 2] == h).sum() == 20 for h in (1, 2)),
            "Expected 20 Farabbi trials per hand",
        )
        names = [s.strip().upper() for s in raw.ch_names[:32]]
        if set(readers.COMMON) <= set(names):
            picks = [names.index(c) for c in readers.COMMON]
        else:
            check(not set(names).intersection(readers.COMMON), "Ambiguous Farabbi montage")
            picks = list(LIVEAMP_PICKS)
        return raw.info["meas_date"], Run(
            raw.get_data(picks=picks).T,
            readers.COMMON,
            250,
            events[:, 0] - raw.first_samp,
            events[:, 2],
        )


def farabbi(folder, download=False):
    """Read only the three MI sessions from each available Zenodo subject ZIP."""
    folder.mkdir(exist_ok=True, parents=True)
    for i in range(1, 13):
        path = folder / f"{i:02}.zip"
        if download and not path.exists():
            print(f"Downloading Farabbi {path.name}")
            with TemporaryDirectory(dir=folder) as temp:
                tmp = Path(temp) / path.name
                url = f"https://zenodo.org/records/5882500/files/{path.name}"
                with urlopen(url, timeout=90) as response, tmp.open("wb") as file:
                    copyfileobj(response, file)
                with ZipFile(tmp) as z:
                    check(
                        z.testzip() is None
                        and any(n.lower().endswith(".gdf") for n in z.namelist()),
                        "Invalid GDF archive",
                    )
                tmp.replace(path)
        if not path.is_file():
            continue
        with ZipFile(path) as z, TemporaryDirectory() as temp:
            for day in (1, 2, 3):
                runs = []
                for name in sorted(z.namelist()):
                    p = Path(name)
                    if (
                        p.suffix.lower() != ".gdf"
                        or "rest" in p.name.lower()
                        or p.name.startswith(".")
                        or "__MACOSX" in p.parts
                        or not any(
                            re.search(rf"_session_0*{day}$", s, re.IGNORECASE) for s in p.parts
                        )
                    ):
                        continue
                    dest = Path(temp) / "recording.gdf"
                    with z.open(name) as src, dest.open("wb") as f:
                        copyfileobj(src, f)
                    runs.append(_gdf(dest))
                check(len(runs) == 4, f"{path.name} S{day} needs four imagery runs")
                dates = [date for date, _ in runs]
                if all(dates) and len(set(dates)) == 4:
                    runs.sort(key=lambda pair: pair[0])
                else:
                    print(f"{path.name} S{day} uses filename order. Offline comparison only.")
                yield (
                    ("farabbi", f"P{i:03}", day, "train" if day == 1 else "test"),
                    [r for _, r in runs],
                )


def append(stream, records, data):
    """Add a complete, validated cohort atomically."""
    extra = {}
    train = {}
    samples = {}
    existing = {s.lower() for s, p, d in records} | set(prospective.DESIGNS) | {"combined"}

    for (s, p, d, role), runs in stream:
        key = s, p, d
        check(
            s.lower() not in existing and key not in extra and role in ("train", "test"),
            "Duplicate dataset, visit or invalid role",
        )
        if role == "train":
            check((s, p) not in train, "Exactly one training session per participant")
            train[s, p] = d
        samples[key], extra[key] = extract(runs)
    check(extra, "No external recordings found")
    for (s, p, d), r in extra.items():
        check((s, p) in train and d >= train[s, p], "Training must precede every test")
        if d != train[s, p]:
            r["source"] = train[s, p]
    check(
        set(train) == {(s, p) for (s, p, d), r in extra.items() if "source" in r},
        "Every participant needs a later test",
    )
    check(
        min(Counter(s for s, p in train).values()) >= 4,
        "At least four participants per cohort are required",
    )
    records.update(extra)
    data.update(samples)
    return len(train)
