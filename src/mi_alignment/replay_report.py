"""Resumable, strictly S3/S5 reports for horizontal Stieger recordings."""

import hashlib
import json
import time
import zipfile
import zlib
from collections import defaultdict

import numpy as np
from scipy.io.matlab import MatReadError
from threadpoolctl import threadpool_limits

from . import checkpoints, replay, replay_figures, replay_stats, stieger
from .report import csv_bytes, provenance, publish, read_csv


def _captions(simulated):
    title = (
        "SIMULATION · generated signals, no cursor outcomes"
        if simulated
        else "Stieger 2021 · S3 → S5"
    )
    return f"""# {title}

Exploratory horizontal imagery study. Check manifest.json for missing pairs and failures.
Each point, line or within-person difference represents one participant. Intervals are
pointwise 95% participant percentile bootstrap intervals. p_H denotes two-sided
Holm-adjusted p within each figure. A dash indicates an unavailable test.

## Figure 1 · primary

A. Spearman correlation of S5 minus S3 changes in early central mu lateralization
(first three horizontal runs) and late valid cursor accuracy (last three runs).
B. Percentage reduction of S5 central mu mean squared error (EQM) relative to a
hand + baseline model when adding S3-trained tangent components. The representation
excludes C3, C4, O1 and O2. Diamond and whiskers show the mean and its interval.
C. S5 balanced accuracy (BACC) without and with translation. The S3 logistic model
uses 16 PCs, a forward filter and the first 16 eligible S5 trials without labels.
The paired test starts on trial 17. Bars show means. Δ is in percentage points (pp).

## Figure 2 · lateralization

A–D. Early-run mu and beta lateralization at C3/C4 and posterior control O1/O2.
L is ipsilateral minus contralateral change in dB, equally weighted across hands.
Bars show means. Δ is the mean within-person difference S5 minus S3.

## Individual PDFs in the local checkpoint directory

A–B. Diamonds mark baseline. Increasing circles mark hand means for six overlapping
one-second windows with 200 ms steps. D and E denote right and left. The two
log-covariance PCs are fitted on early S3 only. Both plots use the late runs.
C. Late-run central response in dB relative to baseline. Descriptive only.

See statistics.csv for raw and adjusted probabilities, valid resamples and sample
sizes. A uses permutation of participant ranks. Other tests flip the signs of
participant differences under a symmetric null. The cursor is recorded behavior.
Replay makes one prediction per trial from the observed prefix. It cannot measure
the effect of changing feedback. Protocol, exclusions and assumptions are in docs/s3-s5.md.
""".encode()


def verify(path):
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if (
            manifest["mode"] != "s3-s5"
            or manifest["sessions"] != list(replay.DAYS)
            or manifest["zip_bytes"] != path.stat().st_size
        ):
            raise ValueError("Invalid S3/S5 report.")
        for name, expected in manifest["checksums"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch: {name}")
        visits = read_csv(archive, "visits.csv")
        pairs = {(r["participant"], int(r["session"])) for r in visits}
        expected = {(p, d) for p in manifest["participants"] for d in replay.DAYS}
        if pairs != expected or len(pairs) != len(visits):
            raise ValueError("Incomplete S3/S5 pairing.")
        if len(read_csv(archive, "statistics.csv")) != 7:
            raise ValueError("Missing tests.")
    return manifest


def _available(root, n):
    if root is None:
        return list(range(1, n + 1)), {}
    missing = {}
    ids = []
    for person in range(1, n + 1):
        absent = [
            day
            for day in replay.DAYS
            if not stieger.session_path(root, person, day, longitudinal=True).is_file()
        ]
        if absent:
            missing[f"P{person:03}"] = absent
        else:
            ids.append(person)
    return ids, missing


def _summarize(tables, simulated):
    indicators = replay_stats.indicators(tables)
    stats = replay_stats.tests(indicators)
    files = {name + ".csv": csv_bytes(rows) for name, rows in tables.items()}
    files.update(
        {
            "cohort.csv": csv_bytes(list(replay_stats.cohort(tables["replay"]))),
            "indicators.csv": csv_bytes(indicators),
            "statistics.csv": csv_bytes(stats),
            "README.md": _captions(simulated),
        }
    )
    files.update(replay_figures.group_figures(indicators, stats, simulated))
    return files


def run_replay(path, root, n, overwrite):
    simulated = root is None
    title = "SIMULATION" if simulated else "Stieger LR"
    start = time.monotonic()
    info = provenance()
    software = checkpoints.software_hash(info["code_sha256"])

    def inputs():
        ids, missing = _available(root, n)
        tokens = {
            i: checkpoints.fingerprint(root, i, software, replay.DAYS) for i in ids
        }
        return tokens, missing

    tokens, missing = inputs()
    if not tokens:
        raise SystemExit("No S3/S5 pairs.")
    signature = checkpoints.digest(["s3-s5", tokens, missing])
    retry = path.exists() and not overwrite
    if retry:
        try:
            meta = verify(path)
        except (KeyError, ValueError, OSError, zipfile.BadZipFile) as exc:
            raise SystemExit(f"Cannot verify {path}. Choose a new --output.") from exc
        if meta.get("signature") != signature:
            raise SystemExit(f"Different report at {path}. Choose a new --output.")
        if not meta["failures"]:
            print(f"{title} · verified completed report {path}", flush=True)
            return
        # Previously failed files are retried. Successful peers are checkpointed.
        print(f"{title} · retrying incomplete report", flush=True)
    folder = path.with_suffix(".parts")
    if folder.is_symlink() or (
        root is not None and folder.resolve().is_relative_to(root.resolve())
    ):
        raise SystemExit("Use a local checkpoint directory outside the dataset.")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    local = folder / signature[:16]
    if local.is_symlink():
        raise SystemExit("Choose a local output directory.")
    local.mkdir(mode=0o700, exist_ok=True)
    tables = defaultdict(list)
    completed = []
    failures = {}
    with threadpool_limits(limits=1):
        for index, (person, token) in enumerate(tokens.items(), 1):
            pid = f"P{person:03}"
            print(
                f"{title} · S3 → S5 · {index}/{len(tokens)} · {pid} · {time.monotonic() - start:.0f} s",
                flush=True,
            )
            try:
                rows = checkpoints.part(
                    folder, root, person, token, overwrite, replay.participant
                )
            except (
                ValueError,
                TypeError,
                AttributeError,
                IndexError,
                KeyError,
                RuntimeError,
                EOFError,
                OSError,
                MatReadError,
                zlib.error,
                np.linalg.LinAlgError,
            ) as error:
                failures[pid] = type(error).__name__
                print(f"{pid} · {type(error).__name__} · {error}", flush=True)
                continue
            # One local file per participant. No raw EEG or trial rows in the ZIP.
            (local / f"{pid}_local_trials.csv").write_bytes(
                csv_bytes(rows.pop("local_trials"))
            )
            (local / f"{pid}.pdf").write_bytes(
                replay_figures.trajectory(rows, pid, simulated)
            )
            for key, records in rows.items():
                tables[key].extend(dict(participant=pid, **r) for r in records)
            completed.append(pid)
        if not completed:
            raise SystemExit(
                "No usable S3/S5 pairs. Check trial timing, montage and horizontal runs."
            )
        if inputs() != (tokens, missing):
            raise SystemExit(
                "S3/S5 files changed during the run. Repeat with stable inputs."
            )
        print(f"{title} · participant tests and figures", flush=True)
        files = _summarize(tables, simulated)
    manifest = {
        "mode": "s3-s5",
        "simulated": simulated,
        "eligible_pairs": len(tokens),
        "sessions": replay.DAYS,
        "validation_sessions": list(range(7, 12)),
        "signature": signature,
        "participants": completed,
        "missing_sessions": missing,
        "failures": failures,
        "software": software,
        "provenance": info,
        "task": "LR",
        "sample_rate_hz": replay.FS,
        "baseline_ms": replay.WINS[0],
        "alternate_baseline_ms": (-1000, 0),
        "active_ms": (750, 1750),
        "bands_hz": replay.BANDS,
        "decision_ms": 2000,
        "calibration": replay.K,
        "models": replay.MODELS,
        "primary": {
            "mode": "causal",
            "model": "logistic16",
            "first_trial": replay.K + 1,
        },
        "inference": {
            "bootstrap": replay_stats.BOOTSTRAPS,
            "permutations": replay_stats.PERMUTATIONS,
            "correction": "Holm per family",
            "seed": replay_stats.SEED,
        },
        "elapsed_seconds": round(time.monotonic() - start, 1),
        "zip_bytes": 0,
        "checksums": {
            name: hashlib.sha256(blob).hexdigest() for name, blob in files.items()
        },
    }
    publish(path, files, manifest, overwrite or retry, verify)
    print(f"{title} · {len(completed)}/{len(tokens)} · {path} · {local}", flush=True)
    if failures:
        raise SystemExit(f"Partial S3/S5 report. Check failures in {path} and rerun.")
