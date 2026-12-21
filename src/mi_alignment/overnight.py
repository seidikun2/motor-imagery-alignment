"""Resumable follow-up, adding fixed within-day and source-only transfer comparisons."""

import gzip
import hashlib
import json
import platform
import tempfile
import time
import zipfile
import zlib
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import longitudinal, profiles, stieger, study, study_report
from .data import Unavailable
from .report import csv_bytes, provenance

ROUTES = ((1, 3), (1, 5), (3, 5))
BUDGETS = (8, 16, 32)
TUNED_DIMS = ("8", "16")


def within_day(trials, profile, meta):
    """Fixed decoders on chronological horizontal blocks, independent of cursor results."""
    runs = np.unique(trials.runs)
    if len(runs) != 6 or np.any(np.diff(trials.runs) < 0):
        raise Unavailable("need_six_ordered_runs")
    early = trials.runs < runs[3]
    if any(
        np.sum(mask & (trials.y == c)) < 2 for mask in (early, ~early) for c in (1, 2)
    ):
        raise Unavailable("insufficient_class_in_block")
    a, b, pca, rank, _ = study.project(
        trials, trials, study.PIPELINES[profile], early, ~early
    )
    train, test = pca.transform(a), pca.transform(b)
    for k in study.DIMS if profile == study.REF else TUNED_DIMS:
        if k != "full" and int(k) > rank:
            yield dict(meta, k=k, reason="rank_below_k")
            continue
        x, t = (a, b) if k == "full" else (train[:, : int(k)], test[:, : int(k)])
        retained = 1.0 if k == "full" else pca.explained_variance_ratio_[: int(k)].sum()
        for decoder in study.DECODERS:
            clf = study.classifier(decoder, x, trials.y[early])
            yield dict(
                meta,
                k=k,
                decoder=decoder,
                retained=retained,
                **study.scores(trials.y[~early], clf.predict(t), (1, 2)),
            )


def transfer_pair(pid, data, first, last):
    base = {"participant": pid, "source": first, "target": last}
    if first not in data or last not in data:
        yield dict(base, reason="session_unavailable")
        return
    (source, left), (target, right) = data[first], data[last]
    if left != right:
        yield dict(base, reason="channel_mismatch")
        return
    for task in (*stieger.CLASSES, study.CROSS):
        origin, dest = ("LR", "2D") if task == study.CROSS else (task, task)
        meta = dict(base, task=task)
        if origin not in source or dest not in target:
            yield dict(meta, reason="missing_task")
            continue
        a, b = source[origin], target[dest]
        if task == study.CROSS:
            b = study.horizontal_subset(b)
        meta["n_train"] = len(a.y)
        meta["n_test"] = max(0, len(b.y) - max(BUDGETS))
        for profile in study.PIPELINES if task == "LR" else (study.REF,):
            cell = dict(meta, profile=profile)
            try:
                yield from study.evaluate(
                    a, b, task, profile, cell, budgets=BUDGETS, tuned_dims=TUNED_DIMS
                )
            except Unavailable as exc:
                yield dict(cell, reason=str(exc))


def participant(root, person):
    pid = f"P{person:03}"
    audit, data, within = [], {}, []
    rows = list(
        profiles.sessions(root, person, audit, longitudinal=True, transfer=data)
    )
    for day, (tasks, _) in data.items():
        if "LR" not in tasks:
            continue
        for profile in study.PIPELINES:
            base = {"participant": pid, "session": day, "profile": profile}
            try:
                within.extend(within_day(tasks["LR"], profile, base))
            except Unavailable as exc:
                within.append(dict(base, reason=str(exc)))
    transfers = []
    for first, last in ROUTES:
        if first in data and last in data:
            print(f"  {pid} transfer S{first} to S{last}", flush=True)
        transfers.extend(transfer_pair(pid, data, first, last))
    return {"sessions": rows, "audit": audit, "within": within, "transfers": transfers}


def within_changes(rows, sessions):
    """S5-S3 change by pipeline with an optional paired cursor association."""
    sessions = {(r["participant"], r["session"]): r for r in sessions}
    cells = defaultdict(dict)
    for row in rows:
        if "ba_pct" in row:
            key = row["profile"], row["k"], row["decoder"]
            cells[key][row["participant"], row["session"]] = row["ba_pct"]
    for (profile, k, decoder), values in cells.items():
        changes, cursor = {}, {}
        for (pid, day), score in values.items():
            if day != 5 or (pid, 3) not in values:
                continue
            start, end = sessions[pid, 3], sessions[pid, 5]
            if start["sensors"] != end["sensors"]:
                continue
            changes[pid] = score - values[pid, 3]
            if "cursor_pct" in start and "cursor_pct" in end:
                cursor[pid] = end["cursor_pct"] - start["cursor_pct"]
        assoc = profiles.association(
            np.array([changes[p] for p in cursor]), np.array(list(cursor.values()))
        )
        yield dict(
            profile=profile,
            k=k,
            decoder=decoder,
            **study_report.estimate(changes),
            **{"cursor_" + key: v for key, v in assoc.items()},
        )


def transfer_stats(rows):
    """Hold test trials fixed for method, model, band and calibration comparisons."""
    groups = defaultdict(list)
    for r in rows:
        if "ba_pct" in r:
            groups[r["source"], r["target"], r["budget"]].append(r)
    for first, last in ROUTES:
        reference = study_report.group(groups[first, last, 16])
        for budget in BUDGETS:
            cells = (
                reference
                if budget == 16
                else study_report.group(groups[first, last, budget])
            )
            meta = {"source": first, "target": last, "budget": budget}
            for r in study_report.contrasts(cells):
                yield {**meta, **r}
            comparisons = {}
            if budget != 16:
                comparisons["minus_budget16"] = reference
            if (first, last) == (3, 5):
                comparisons["minus_source1"] = study_report.group(groups[1, 5, budget])
            for contrast, control in comparisons.items():
                for key, values in cells.items():
                    if contrast == "minus_budget16" and key[-1] == "identity":
                        continue
                    delta = study_report.difference(values, control.get(key, {}))
                    yield dict(
                        meta,
                        **dict(zip(study_report.FIELDS, key, strict=True)),
                        contrast=contrast,
                        unit="pp",
                        **study_report.estimate(delta),
                    )


def summary(title, stats):
    lines = [
        f"# {title} | Extended transfer study",
        "",
        "Can the same decoder recognize the instructed target on a later visit? The longitudinal primary endpoint is unchanged. See README.md.",
        "",
        "## Horizontal task at 5–35 Hz, PCA16 and 16 calibration trials",
        "",
        "Fixed models. BACC in percent. Paired effects in percentage points with exploratory participant intervals. Positive favors the first condition.",
        "",
        "| Transfer | Decoder | Translation BACC | n | Translation minus identity | Rotation minus translation | Rotation pairs |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    ref = {
        (r["source"], r["target"], r["decoder"], r["method"], r["contrast"]): r
        for r in stats
        if r["budget"] == 16
        and r["task"] == "LR"
        and r["profile"] == study.REF
        and r["k"] == "16"
        and r["selection"] == "fixed"
    }
    for i, j in ROUTES:
        for decoder in study.DECODERS:
            x = ref.get((i, j, decoder, "translation", "bacc"))
            if not x:
                continue
            diff = ref[i, j, decoder, "translation", "minus_identity"]
            turn = ref.get(
                (i, j, decoder, "rotation", "minus_translation"), {"participants": 0}
            )
            lines.append(
                f"| S{i} → S{j} | {decoder} | {x['estimate']:.2f} | {x['participants']} | {study_report.display(diff)} | {study_report.display(turn)} | {turn['participants']} |"
            )
    lines.extend(["", "## Does the more recent source help on the same S5 trials?", ""])
    for decoder in study.DECODERS:
        gap = ref.get(
            (3, 5, decoder, "translation", "minus_source1"), {"participants": 0}
        )
        lines.append(
            f"- {decoder} with translation, S3 minus S1 = {study_report.display(gap)}, n = {gap['participants']}."
        )
    lines.extend(
        [
            "",
            "- within.csv and within_changes.csv measure horizontal decoding on the last three runs of each odd visit and its change from S3 to S5. Cursor correlations require real outcomes.",
            "- transfer.csv and transfer_contrasts.csv compare each participant with themselves. Test trials always begin after 32 eligible targets. Budgets use the first 8, 16 or 32. Identity is repeated as the same uncalibrated control.",
            "- Only translation uses an unlabeled target prefix. Both rotations require its labels. Tuning uses only the source session. Check sample counts and class recall.",
            "- LR is horizontal, UD is both hands vs rest, 2D has four targets. LR_to_2D_LR uses the horizontal subset in 2D. Context and day change together.",
            "- These exploratory results share observations. Avoid choosing a winner on S5 for claims about S5. Intervals are unadjusted. No S6 or later files enter this study. See docs/overnight.md.",
        ]
    )
    return "\n".join(lines) + "\n"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def fingerprint(root, person, software):
    """Use only the five expected filenames. Persist no local paths."""
    inputs = []
    if root is not None:
        for day in longitudinal.DAYS:
            path = stieger.session_path(root, person, day, longitudinal=True)
            try:
                st = path.stat()
                inputs.append((st.st_size, st.st_mtime_ns))
            except FileNotFoundError:
                inputs.append(None)
    return digest(
        [software, person, str(root.resolve()) if root is not None else None, inputs]
    )


def part(folder, root, person, token, overwrite):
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
    data = participant(root, person)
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


def verify(path):
    primary = longitudinal.verify(path)
    with zipfile.ZipFile(path) as archive:
        settings = json.loads(archive.read("manifest.json"))["overnight"]
        for name, expected in settings["checksums"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError(f"Corrupt overnight table {name}")
    return primary


def run_overnight(path, root, n, overwrite):
    title = "SIMULATION" if root is None else stieger.TITLE
    start = time.monotonic()
    software = [
        provenance()["code_sha256"],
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
            )
        ],
    ]
    tokens = [fingerprint(root, i, software) for i in range(1, n + 1)]
    signature = digest(tokens)
    if path.exists() and not overwrite:
        try:
            with zipfile.ZipFile(path) as z:
                meta = json.loads(z.read("manifest.json"))
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
            raise SystemExit(
                f"Cannot verify existing {path}. Choose a new --output."
            ) from exc
        if (
            meta.get("mode") != "overnight"
            or meta.get("overnight", {}).get("signature") != signature
        ):
            raise SystemExit(f"Different report at {path}. Choose a new --output.")
        primary = verify(path)
        if root is not None and not primary["participants"]:
            raise SystemExit(f"No valid S3/S5 primary pairs. Inspect {path}.")
        print(f"{title} · verified completed report {path}", flush=True)
        return
    folder = path.with_suffix(".parts")
    if folder.is_symlink() or (
        root is not None and folder.resolve().is_relative_to(root.resolve())
    ):
        raise SystemExit("Use a local checkpoint directory outside the dataset.")
    folder.mkdir(parents=True, exist_ok=True)
    rows, audit, within, transfers = [], [], [], []
    with threadpool_limits(limits=1):
        for i, token in enumerate(tokens, 1):
            print(
                f"{title} · overnight {i}/{n} · {time.monotonic() - start:.0f} s",
                flush=True,
            )
            result = part(folder, root, i, token, overwrite)
            rows.extend(result["sessions"])
            audit.extend(result["audit"])
            within.extend(result["within"])
            transfers.extend(result["transfers"])
        if any(
            fingerprint(root, i, software) != token for i, token in enumerate(tokens, 1)
        ):
            raise SystemExit(
                "Dataset changed during processing. Rerun with unchanged files."
            )
        print(f"{title} · aggregating participant contrasts", flush=True)
        stats = list(transfer_stats(transfers))
        empty = [{"reason": "no_eligible_observations"}]
        extra = {
            "transfer.md": summary(title, stats).encode(),
            "within.csv": csv_bytes(within or empty),
            "within_changes.csv": csv_bytes(
                list(within_changes(within, rows)) or empty
            ),
            "transfer.csv": csv_bytes(transfers),
            "transfer_contrasts.csv": csv_bytes(stats or empty),
        }
        settings = {
            "signature": signature,
            "routes": ROUTES,
            "profiles": study.PIPELINES,
            "decoders": study.DECODERS,
            "dimensions": study.DIMS,
            "tuned_dimensions": TUNED_DIMS,
            "budgets": BUDGETS,
            "test_start": max(BUDGETS),
            "tasks": [*stieger.CLASSES, study.CROSS],
            "scored_transfer_rows": sum("ba_pct" in r for r in transfers),
            "checksums": {
                name: hashlib.sha256(buf).hexdigest() for name, buf in extra.items()
            },
        }
        longitudinal.write_report(
            path,
            root,
            n,
            overwrite,
            start,
            rows,
            audit,
            extension=(extra, settings, verify),
        )
