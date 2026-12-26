"""Describe local inputs without copying raw data or exposing recording names."""

import sys
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np

from mi_alignment import checkpoints
from mi_alignment.data import Unavailable
from mi_alignment.extensive.pipeline import BAD_INPUT

from . import cache, hands, legs, mi12, rescore

ERRORS = (
    Unavailable,
    OSError,
    TypeError,
    *BAD_INPUT,
    RuntimeError,
    np.linalg.LinAlgError,
)
SITES = (
    "mi12_Trn1",
    "mi12_BarTrn1",
    "stieger",
    "openbmi",
    "bnci2a",
    "zhou",
    "farabbi",
    "zuo",
    "imu",
)


def stieger_directory():
    """Prefer a local dataset, then a single matching Linux removable drive."""
    home = Path.home()
    local = home / "Datasets" / "dados_stieger"
    if local.is_dir():
        return local
    drives = [
        path
        for path in (Path("/media") / home.name).glob("*/dados_stieger")
        if path.is_dir()
    ]
    if len(drives) > 1:
        print("Multiple Stieger directories. Use --native to choose a raw source.")
    return drives[0] if len(drives) == 1 else local


def folder(args, name, *alternates):
    explicit = getattr(args, name)
    if explicit is not None:
        return explicit
    folders = [
        root / sub
        for root in (
            Path.home() / "Datasets",
            args.native.parent,
            Path.home() / "Área de trabalho" / "Datasets",
        )
        for sub in alternates
    ]
    return next((d for d in folders if d.is_dir()), folders[0])


def _private(args, jobs, issues):
    run, items = mi12.discover(args.foundation)
    cfg = mi12.read(run / "summary.json")["config"]
    predictions, errors = rescore.load(run) if "ubm" in args.models else ({}, [])
    issues.extend(errors)
    flags = mi12.reported_codes(args.results)
    if not flags:
        issues.append(
            {"dataset": "MI-12", "reason": "No verified local muscle-use flags"}
        )
    master = args.foundation / "results" / "wap-index" / "candidates.csv"
    verified = master.is_file() and cfg.get("master_sha256") == cache.sha(master)
    if verified:
        sys.path.append(str(args.foundation / "src"))
    else:
        issues.append({"dataset": "MI-12", "reason": "Missing or changed native index"})
        master = None
    run_token = checkpoints.digest(
        [
            cache.sha(run / "folds.json"),
            cfg,
            sorted(flags.items()),
            cache.sha(master) if master else None,
        ]
    )
    by_site = defaultdict(dict)
    for (number, day, task), selection in items.items():
        key = number, day, task
        person = f"P{number:03}"
        site = "mi12_" + task
        paths = [p for p, idx in selection.values()]
        token = run_token
        if master:
            # Hash just the associated native file. An offline drive can be restored on resume.
            try:
                from motor_imagery.datasets import wap

                keys = mi12.read_window(*selection["start250"])[0]
                _, subject, _, session, record, _ = keys[0]
                raw = [
                    p
                    for _, p, m in wap._recordings(
                        master, subject, task, [int(session)]
                    )
                    if m["recording_id"] == record
                ]
                if len(raw) == 1:
                    paths += raw
            except (*ERRORS, ImportError):
                token += "-offline"
        jobs[site].append(
            (
                person,
                day,
                paths,
                token,
                partial(mi12.session, key, selection, flags, master),
            )
        )
        by_site[site][person, day] = predictions.get(key, {})
    return by_site, cfg.get("seeds", [])


def inventory(args):
    jobs, issues = defaultdict(list), []
    predictions, seeds = {}, []
    try:
        if any(s.startswith("mi12_") for s in args.datasets):
            predictions, seeds = _private(args, jobs, issues)
    except ERRORS as error:
        issues.append(
            {
                "dataset": "MI-12",
                "reason": "Round 4 cache unavailable / " + type(error).__name__,
            }
        )
    try:
        visits, errors = (
            hands.prepare(
                args.results,
                args.native,
                args.root,
                folder(args, "zhou", "Zhou2020"),
                folder(args, "farabbi", "Farabbi2020")
                if "farabbi" in args.datasets
                else None,
            )
            if set(args.datasets) & set(SITES[2:7])
            else ([], [])
        )
        issues.extend(errors)
        for site, p, day, item in visits:
            jobs[site].append(
                (p, day, hands.dependencies(item), None, partial(hands.read, item))
            )
    except ERRORS as error:
        issues.append(
            {"dataset": "hands", "reason": "Public inventory / " + type(error).__name__}
        )
    for site, root in (
        ("zuo", folder(args, "zuo", "Zuo2025", "nm001372")),
        ("imu", folder(args, "imu", "nm000316", "IMU-MI_A")),
    ):
        if site not in args.datasets:
            continue
        try:
            for p, day, item in legs.inventory(site, root):
                jobs[site].append(
                    (
                        p,
                        day,
                        legs.dependencies(item),
                        None,
                        partial(legs.read, site, item),
                    )
                )
        except ERRORS as error:
            issues.append(
                {"dataset": site, "reason": "Leg inventory / " + type(error).__name__}
            )
    return jobs, issues, predictions, seeds
