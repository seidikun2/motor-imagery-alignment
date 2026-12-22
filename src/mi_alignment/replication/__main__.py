"""One local command for the multi-dataset EEG study."""

import argparse
import hashlib
import os
import time
import zipfile
import zlib
from functools import partial
from pathlib import Path

from scipy.io.matlab import MatReadError
from threadpoolctl import threadpool_limits

from .. import checkpoints, replay_stats, stieger, transfer_report
from ..report import provenance
from . import PROTOCOL, analysis, catalog, history, inference, readers, report


def software():
    # Keep historical Stieger fingerprints valid. This package has its own digest.
    info = provenance()
    digest = hashlib.sha256()
    compute = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
        if path.stem in ("analysis", "readers", "__init__"):
            compute.update(path.read_bytes())
    info["replication_sha256"] = digest.hexdigest()
    return info, checkpoints.software_hash(
        [PROTOCOL, info["code_sha256"], compute.hexdigest()]
    )


def _token(version, site, person, files):
    if isinstance(files, dict):
        files = [p for day in sorted(files) for p in files[day]]
    records = []
    for path in files:
        stat = path.stat()
        records.append([str(path.resolve()), stat.st_size, stat.st_mtime_ns])
    return checkpoints.digest([version, site, person, records])


def _same_inputs(job):
    return (
        _token(job["version"], job["site"], job["person"], job["files"]) == job["token"]
    )


def _stieger_inventory(args, coverage):
    pairs = {}
    counts = {"bridge": 0, "validation": 0}
    for i in range(1, 63):
        s5 = stieger.session_path(args.stieger, i, 5, longitudinal=True)
        if not s5.is_file():
            continue
        days = {5: [s5]}
        if args.bridge_stieger:
            s3 = stieger.session_path(args.stieger, i, 3, longitudinal=True)
            if s3.is_file():
                days[3] = [s3]
                counts["bridge"] += 1
        if args.validate_stieger:
            for day in readers.VALIDATION:
                path = args.stieger / f"S{i}_Session_{day}.mat"
                if path.is_file():
                    days[day] = [path]
            available = [d for d in readers.VALIDATION if d in days]
            counts["validation"] += bool(available)
            coverage.append(
                {
                    "dataset": "stieger_validation",
                    "participant": f"P{i:03}",
                    "status": "available" if available else "no_followup",
                    "sessions": " ".join(map(str, available)),
                }
            )
        if len(days) > 1:
            pairs[i] = days
    if args.bridge_stieger and not counts["bridge"]:
        raise ValueError("No Stieger S3/S5 pairs")
    if args.validate_stieger and not counts["validation"]:
        raise ValueError("No Stieger S5 with S7–11 follow-up")
    return pairs


def _select(args):
    if args.history_only:
        return []
    if args.datasets:
        return list(dict.fromkeys(args.datasets))
    if args.download:
        return list(catalog.PUBLIC)
    return [s for s in catalog.PUBLIC if (args.root / catalog.FOLDERS[s]).is_dir()]


def _prepare(args, version):
    jobs = []
    coverage = []
    failures = {}
    sites = _select(args)
    roots = {s: args.root for s in sites}
    if args.ma2022:
        roots["ma2022"] = args.ma2022
    if args.bridge_stieger or args.validate_stieger:
        roots["stieger"] = args.stieger
    for site, root in roots.items():
        try:
            if site == "stieger":
                pairs, missing = _stieger_inventory(args, coverage), {}
            elif site == "ma2022":
                pairs, missing = catalog.ma_inventory(root)
            else:
                pairs, missing = catalog.inventory(root, site, args.download)
        except (ValueError, OSError) as exc:
            failures[site] = type(exc).__name__
            coverage.append({"dataset": site, "status": "failed"})
            print(f"{site} · {exc}", flush=True)
            continue
        for i, files in pairs.items():
            token = _token(version, site, i, files)
            jobs.append(
                {
                    "version": version,
                    "site": site,
                    "person": i,
                    "files": files,
                    "root": root,
                    "token": token,
                }
            )
        for i, names in missing.items():
            coverage.append(
                {
                    "dataset": site,
                    "participant": f"P{i:03}",
                    "status": "missing",
                    "missing": " ".join(map(str, names)),
                }
            )
        print(f"{site} · {len(pairs)} participantes disponíveis", flush=True)
        if not pairs or (args.download and site in catalog.PUBLIC and missing):
            failures[site] = "no complete pairs" if not pairs else "incomplete download"
    return jobs, coverage, failures


def _compute(jobs, folder, tables, coverage, failures):
    local = {}
    start = time.monotonic()
    for n, job in enumerate(jobs, 1):
        site, i, files = job["site"], job["person"], job["files"]
        pid = f"P{i:03}"
        print(
            f"{n}/{len(jobs)} · {site} · {pid} · {time.monotonic() - start:.0f} s",
            flush=True,
        )
        worker = (
            partial(analysis.stieger_participant, files=files)
            if site == "stieger"
            else partial(analysis.participant, dataset=site, files=files)
        )
        try:
            result = checkpoints.part(
                folder, job["root"], i, job["token"], False, worker
            )
        except (
            OSError,
            ValueError,
            TypeError,
            AttributeError,
            RuntimeError,
            IndexError,
            KeyError,
            EOFError,
            MatReadError,
            zlib.error,
        ) as exc:
            failures[f"{site}/{pid}"] = type(exc).__name__
            coverage.append({"dataset": site, "participant": pid, "status": "failed"})
            print(f"{site} · {pid} · {type(exc).__name__} · {exc}", flush=True)
            continue
        if not _same_inputs(job):
            raise ValueError(f"{site}/{pid} changed while reading")
        coverage.append({"dataset": site, "participant": pid, "status": "processed"})
        if result["local"]:
            local.setdefault(site, {})[pid] = result["local"]
        output_site = "stieger_validation" if site == "stieger" else site
        for key in ("paired", "scores", "visits"):
            tables.setdefault(key, []).extend(
                dict(dataset=output_site, participant=pid, **r) for r in result[key]
            )
    tables["transfer"] = analysis.across_sites(local)


def _paths(args):
    for folder in (args.output, args.output / "participants.parts"):
        if folder.is_symlink() or any(
            root and folder.resolve().is_relative_to(root.resolve())
            for root in (args.root, args.stieger, args.ma2022, args.reports)
        ):
            raise ValueError(
                "Keep replication output outside datasets and Stieger reports"
            )
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    if args.download and args.root.resolve().is_relative_to(
        Path(__file__).resolve().parents[3]
    ):
        raise ValueError("Choose a download folder outside the repository")
    return args.output / "participants.parts"


def run(args):
    folder = _paths(args)
    info, version = software()
    complete = args.reports / "transfer.zip"
    # A complete 0.9 snapshot can be read even if the data drive is offline.
    if args.stieger and (
        not complete.exists() or transfer_report.verify(complete)["failures"]
    ):
        if not args.stieger.is_dir():
            raise ValueError(
                "Check Stieger mount or omit --stieger to use only earlier ZIPs"
            )
        transfer_report.run_transfer(complete, args.stieger, 62, False)
    tables, audit = history.reuse(args.reports)
    if not audit and (args.history_only or args.reports != Path("results/stieger")):
        raise ValueError("No compatible Stieger reports in --reports")
    if not audit:
        print("Aviso · sem relatórios históricos do Stieger", flush=True)
    jobs, coverage, failures = _prepare(args, version)
    if not jobs and not args.history_only:
        raise ValueError(
            "No complete external data. Check the directory names, URLs and failed downloads."
        )
    signature = checkpoints.digest(
        [
            version,
            info["replication_sha256"],
            audit,
            [j["token"] for j in jobs],
            coverage,
            failures,
            args.history_only,
            args.validate_stieger,
            args.bridge_stieger,
            _select(args),
        ]
    )
    name = "stieger-summary.zip" if args.history_only else "report.zip"
    output = args.output / name
    if output.is_symlink():
        raise ValueError("Choose an output without symbolic links")
    old = None
    if output.exists():
        old = report.verify(output)
        if old["signature"] == signature and not old["failures"]:
            state = "parcial" if old["partial"] else "completo"
            print(f"Relatório {state} verificado · {output}", flush=True)
            return
    _compute(jobs, folder, tables, coverage, failures)
    if any(not _same_inputs(job) for job in jobs):
        raise ValueError("Input changed during processing. Repeat with stable files")
    if any(
        history.digest(args.reports / (key + ".zip")) != item["sha256"]
        for key, item in audit.items()
    ):
        raise ValueError("A Stieger report changed during processing")
    for mode, item in audit.items():
        coverage.append(
            {"dataset": "stieger", "status": "imported", "study": mode, "n": item["n"]}
        )
    tables["coverage"] = coverage
    meta = {
        "signature": signature,
        "protocol": PROTOCOL,
        "history": audit,
        "software": version,
        "provenance": info,
        "history_only": args.history_only,
        "partial": bool(
            failures
            or any(r["status"] == "missing" for r in coverage)
            or (
                not args.history_only and not set(catalog.PRIMARY) <= set(_select(args))
            )
        ),
        "public_sites": _select(args),
        "failures": failures,
        "calibration": analysis.K,
        "common_sensors": readers.COMMON,
        "primary": inference.EFFECTS,
        "external_family": catalog.PRIMARY,
        "seed": inference.SEED,
        "bootstrap": replay_stats.BOOTSTRAPS,
        "permutations": replay_stats.PERMUTATIONS,
        "stieger_reserved": [] if args.validate_stieger else readers.VALIDATION,
        "temporal_validation": args.validate_stieger,
        "stieger_bridge": args.bridge_stieger,
        "mi12": False,
    }
    if failures:
        output = args.output / f"partial-{signature[:12]}.zip"
        if output.is_symlink():
            raise ValueError("Choose an output without symbolic links")
        old = report.verify(output) if output.is_file() else None
    if old and not failures:
        # Keep previous successful reports, including when a new cohort is added.
        archive = output.with_name(output.stem + "-" + old["signature"][:16] + ".zip")
        if not archive.exists():
            os.link(output, archive)
        elif history.digest(output) != history.digest(archive):
            raise ValueError("Conflicting existing archived output")
    print("Estatística por participante · figuras", flush=True)
    report.save(output, tables, meta, replace=bool(old))
    print(f"{'Parcial' if meta['partial'] else 'Concluído'} · {output}", flush=True)
    if failures:
        raise SystemExit(
            f"Falhas em {', '.join(failures)}. Corrija a entrada e repita o comando."
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        type=Path,
        nargs="?",
        help="External directory containing OpenBMI, 001-2014 and 004-2014",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=catalog.PUBLIC,
        help="Restrict the public datasets",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing MI MAT files from public hosts",
    )
    parser.add_argument(
        "--reports",
        type=Path,
        default=Path("results/stieger"),
        help="Directory of completed Stieger ZIPs",
    )
    parser.add_argument(
        "--stieger", type=Path, help="Fill missing native transfer.zip using S1–5 only"
    )
    parser.add_argument(
        "--bridge-stieger",
        action="store_true",
        help="Also extract a new seven-sensor map from raw Stieger S3 and S5",
    )
    parser.add_argument(
        "--validate-stieger",
        action="store_true",
        help="Explicitly open all available validation visits S7–11, with the decoder fixed at S5",
    )
    parser.add_argument(
        "--ma2022", type=Path, help="Optional authorized EDF + TSV folder"
    )
    parser.add_argument(
        "--history-only",
        action="store_true",
        help="Summarize existing Stieger ZIPs only",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/replication"),
        help="Report directory",
    )
    args = parser.parse_args(argv)
    if args.history_only and any(
        (args.root, args.download, args.stieger, args.ma2022, args.datasets)
    ):
        parser.error("--history-only accepts just --reports and --output")
    if not args.history_only and not args.root:
        parser.error("Choose an external directory")
    if (args.bridge_stieger or args.validate_stieger) and not args.stieger:
        parser.error("--bridge-stieger and --validate-stieger require --stieger")
    try:
        with threadpool_limits(limits=1):
            run(args)
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
