"""Two stages share a verified manifest. The model stack lives in a UV overlay."""

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

from threadpoolctl import threadpool_limits

from .. import checkpoints
from ..paper.longitudinal import find_root
from ..replication import history
from . import encoder, evidence, foundation, pipeline, recordings, report


def arguments():
    cli = argparse.ArgumentParser(description="Public EEG study. Use mi_alignment.mi12 for legs.")
    cli.add_argument("native", type=recordings.public, help="Stieger MAT directory")
    cli.add_argument(
        "--root", type=recordings.public, help="Parent of OpenBMI and 001-2014"
    )
    cli.add_argument("--zhou", type=recordings.public, help="Zhou S01.zip to S20.zip")
    cli.add_argument(
        "--groups",
        type=recordings.public,
        help="Verified Stieger participant,group CSV",
    )
    cli.add_argument(
        "--weights",
        type=recordings.public,
        help="Offline directory with tiny/ and xtiny/ releases",
    )
    cli.add_argument("--results", type=recordings.public, default=Path("results"))
    cli.add_argument(
        "--classical-only", action="store_true", help="Run A–C without UBM"
    )
    cli.add_argument("--resume-encoder", action="store_true", help=argparse.SUPPRESS)
    return cli.parse_args()


def classical(args, cache):
    root = find_root(args.native, args.root, allow_partial=True)
    if root and not root.is_dir():
        raise ValueError("Missing --root directory")
    if args.zhou and not args.zhou.is_dir():
        raise ValueError("Missing --zhou directory")
    zhou = args.zhou
    if zhou is None:
        options = (
            Path.home() / "Datasets" / "Zhou2020",
            args.native.parent / "Zhou2020",
        )
        zhou = max(
            options,
            key=lambda folder: sum(
                (recordings.public(folder) / f"S{i:02}.zip").is_file()
                for i in range(1, 21)
            ),
        )
    inventory = list(recordings.inventory(args.native, root, zhou))
    for site in recordings.SOURCES:
        n = sum(i[0] == site for i in inventory)
        print(f"{site} · {n} local {'archives' if site == 'zhou' else 'recordings'}")
    if not inventory:
        raise ValueError("No public recordings found")
    visits, coverage = pipeline.prepare(cache, inventory, pipeline.arms(args.groups))
    if not visits:
        raise ValueError("No usable recordings. Check exclusions above.")
    rows = pipeline.classical(cache, visits)
    if not any(r.get("bacc") is not None for r in rows):
        raise ValueError(
            "No usable source and future pair. Stieger requires S5 and at least one S7–11."
        )
    print("Estimating participant effects and longitudinal models", flush=True)
    tables = evidence.classical(visits, coverage)
    tables["Software"] = [
        {"package": k, "version": version(k)}
        for k in (
            "mi-alignment",
            "numpy",
            "scipy",
            "scikit-learn",
            "pyriemann",
            "pandas",
            "statsmodels",
        )
    ]
    tables["Software"].append({"package": "Python", "version": sys.version.split()[0]})
    tables["Software"].append(
        {
            "package": "Analysis source SHA-256",
            "version": checkpoints.digest(
                [history.digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))]
            ),
        }
    )
    index = [
        {"token": v["token"], "row": {k: v["row"][k] for k in pipeline.ID}}
        for v in visits
    ]
    data = json.loads(pipeline.dump({"index": index, "tables": tables}))
    pipeline.atomic_json(
        cache / "run.json", {"data": data, "digest": checkpoints.digest(data)}
    )
    state = "Classical only" if args.classical_only else "Pending"
    report.publish(args.results, tables, {size: state for size in foundation.SIZES})


def models(args, cache):
    manifest = json.loads((cache / "run.json").read_text())
    data = manifest["data"]
    if manifest["digest"] != checkpoints.digest(data):
        raise ValueError("Invalid run manifest. Restart the launcher.")
    tables = data["tables"]
    status = {size: "Pending" for size in foundation.SIZES}
    rows, audit, metadata = [], [], {}
    for size in foundation.SIZES:
        print(f"Loading UBM {size} · no EEG is uploaded", flush=True)
        weights = recordings.public(args.weights / size) if args.weights else "hub"
        try:
            model = encoder.load_model(weights, size=size, pins=cache)
        except (OSError, ValueError, RuntimeError) as exc:
            status[size] = f"Unavailable ({type(exc).__name__})"
            print(f"UBM {size} failed · {exc}", file=sys.stderr)
        else:
            results, timing = foundation.run(cache, data["index"], model, size)
            rows.extend(results)
            audit.extend(timing)
            if results:
                metadata[size] = model.metadata
            status[size] = (
                "Hub release"
                if model.metadata["source"] == "hub"
                else "Unverified local weights"
            )
            if not results:
                status[size] = "No eligible participants"
            del model
        if audit:
            tables.update(evidence.model_tables(rows, audit, metadata))
        report.publish(
            args.results,
            tables,
            status,
            complete=len(metadata) == len(foundation.SIZES),
        )
    if len(metadata) != len(foundation.SIZES):
        raise SystemExit(
            "Incomplete UBM stage. Check Hub access or --weights. Repeat the command to resume."
        )


def main():
    args = arguments()
    cache = recordings.public(args.results / "extensive.parts")
    cache.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        if args.resume_encoder:
            models(args, cache)
        else:
            classical(args, cache)


if __name__ == "__main__":
    main()
