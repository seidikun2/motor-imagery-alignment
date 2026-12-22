"""Run local Ma2022 or Stieger analysis with an optional separate simulation."""

import argparse
import json
import re
import time
from functools import partial
from pathlib import Path

from threadpoolctl import threadpool_limits

from . import stieger
from .data import SHARED_CHANNELS, Unavailable, check_figshare, read_day, simulate
from .protocol import participant
from .report import save


def run(output, data, n, overwrite, *, use_stieger=False):
    start = time.monotonic()
    simulated = data is None
    audit = None
    prepared_hz = None
    if simulated:
        load, release = simulate, "synthetic-v1"
        title = "SIMULATION"
    elif use_stieger:
        audit = []
        prepared_hz = stieger.OUTPUT_HZ
        load = partial(stieger.read_day, data, audit=audit)
        release = "Figshare 13123148, local revision unverified"
        title = stieger.TITLE
    else:
        title = "Ma2022 SHU"
        source = (
            "Figshare 19228725"
            if (data / SHARED_CHANNELS).is_file()
            and any(data.glob("sub-*_ses-0[1-4]_*events.tsv"))
            else "nm000288"
        )
        load, release = partial(read_day, data), source + " revision unknown"
        desc = data / "dataset_description.json"
        if desc.is_file():
            rev = str(
                json.loads(desc.read_text(encoding="utf-8")).get("DatasetVersion", "")
            )
            if re.fullmatch(r"v?\d+(\.\d+){0,3}", rev):
                release = source + " " + rev
    with threadpool_limits(limits=1):
        rows = []
        for p in range(1, n + 1):
            if use_stieger:
                print(f"{title} · participant {p}/{n}", flush=True)
            rows.extend(participant(p, load, prepared_hz=prepared_hz))
        if use_stieger and n <= 3:
            for rec in audit:
                offset = rec.get("control_offset_s", {}).get("median")
                timing = "unavailable" if offset is None else f"{offset:.4g} s"
                details = rec.get("error") or (
                    f"left={rec['left']} right={rec['right']} "
                    f"interpolated={','.join(rec['interpolated']) or 'none'} "
                    f"median control offset={timing}"
                )
                print(
                    f"{rec['participant']} session {rec['session']}: {details}",
                    flush=True,
                )
        result = save(
            output, rows, simulated, n, start, overwrite, release, stieger_audit=audit
        )
    print(
        title,
        output,
        f"{output.stat().st_size} bytes, {time.monotonic() - start:.1f} s",
    )
    # verify() returns CSV fields, including "0" as a nonempty string.
    if int(result["days"]) == 0:
        reasons = sorted(
            {
                r["reason"]
                for r in rows
                if r["k"] == "8"
                and r["budget"] == 16
                and r["suffix"] == "own"
                and r["method"] in ("rotation", "translation")
                and r["reason"]
            }
        )
        hint = ""
        if use_stieger:
            exclusions = sorted(
                {key for rec in audit for key in rec.get("excluded", {})}
            )
            hint = f" Trial exclusions: {', '.join(exclusions) or 'none'}. Check session_audit in manifest.json."
        elif any("missing_edf" in reason for reason in reasons):
            hint = (
                " Check --data. For Figshare, select the folder containing "
                "task-motorimagery_channels.tsv, individual events TSVs and "
                "edf_files.zip or extracted EDFs."
            )
        raise SystemExit(
            f"No primary pairs. Reasons: {', '.join(reasons)}.{hint} "
            f"See sessions.csv in {output}."
        )
    print(
        f"Rotation gain {float(result['estimate']):+.2f} pp, "
        f"{result['participants']}/{n} participants, {result['days']}/{3 * n} days",
        flush=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--simulate", action="store_true", help="Run synthetic controls first"
    )
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--data", type=Path, help="Local Ma2022 Figshare or NEMAR directory"
    )
    inputs.add_argument(
        "--stieger",
        type=Path,
        help="Directory containing S1_Session_1.mat etc. (default LR only, sessions 1–4)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Process IDs 1 through N (default 25 for Ma2022 or 62 for Stieger)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output ZIP. With both modes, simulation adds -simulation to the name.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--transfer",
        action="store_true",
        help="Shared beta template from S1–4, held-out people and contexts on S5.",
    )
    mode.add_argument(
        "--mechanisms",
        action="store_true",
        help="S3-only forecast, physiological controls and alignment mechanisms on S5.",
    )
    mode.add_argument(
        "--s3-s5",
        action="store_true",
        help="Stieger S3 and S5 only: ERD/ERS, trajectories and pre-feedback replay.",
    )
    mode.add_argument(
        "--overnight",
        action="store_true",
        help="Run the full S1–5 follow-up and extended EEG comparisons with automatic per-participant resume.",
    )
    mode.add_argument(
        "--longitudinal",
        action="store_true",
        help="Follow horizontal EEG and cursor control through S5, comparing S3 to S5 (Stieger or synthetic).",
    )
    mode.add_argument(
        "--profiles",
        action="store_true",
        help="Profile within-session horizontal EEG and cursor outcomes across S1–4 (Stieger or synthetic).",
    )
    mode.add_argument(
        "--investigate",
        action="store_true",
        help="Compare linear and RBF decoders on S1 to S3, LR, UD and 2D (Stieger or synthetic).",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    use_stieger = args.stieger is not None
    root = args.stieger if use_stieger else args.data
    if not args.simulate and root is None:
        parser.error("Choose --simulate, --data, or --stieger.")
    paired = args.s3_s5 or args.mechanisms
    if args.transfer and args.data is not None:
        parser.error("--transfer supports Stieger or synthetic data only.")
    if args.mechanisms and args.data is not None:
        parser.error("--mechanisms supports Stieger or synthetic data only.")
    if args.s3_s5 and args.data is not None:
        parser.error("--s3-s5 supports Stieger or synthetic data only.")
    if args.overnight and args.data is not None:
        parser.error("--overnight supports Stieger or synthetic data only.")
    if args.longitudinal and args.data is not None:
        parser.error("--longitudinal supports Stieger or synthetic data only.")
    if args.profiles and args.data is not None:
        parser.error("--profiles supports Stieger or synthetic data only.")
    if args.investigate and args.data is not None:
        parser.error("--investigate supports Stieger or synthetic data only.")
    maximum = 62 if use_stieger else 25
    if args.limit is not None and (root is None or not 1 <= args.limit <= maximum):
        parser.error(f"--limit requires a dataset and a count from 1 to {maximum}.")
    n = args.limit or maximum
    if root is not None and not root.is_dir():
        parser.error("Dataset directory not found. Check the path and drive mount.")
    if use_stieger and args.transfer:
        from .transfer_report import inventory

        sources, targets = inventory(root, n)
        if len(sources) < 2 or not targets:
            parser.error(
                "Need at least two people with S1–4 training data and at least one S5 file."
            )
    elif use_stieger and (args.longitudinal or args.overnight or paired):
        if not any(
            all(
                stieger.session_path(root, p, d, longitudinal=True).is_file()
                for d in (3, 5)
            )
            for p in range(1, n + 1)
        ):
            parser.error(
                "No participant with both S3 and S5 MAT files among the selected IDs."
            )
    elif use_stieger:
        days = (1, 2, 3, 4) if args.profiles else (1,)
        if not any(
            stieger.session_path(root, p, d).is_file()
            for p in range(1, n + 1)
            for d in days
        ):
            if args.profiles:
                parser.error(
                    "No Stieger development MAT found in sessions 1–4 for the selected IDs."
                )
            parser.error(
                f"No session 1 MAT found for IDs 1 through {n}. Point --stieger at the directory containing S1_Session_1.mat etc."
            )
    elif args.data is not None and (args.data / "edf_files.zip").exists():
        try:
            check_figshare(args.data)
        except Unavailable as exc:
            parser.error(str(exc))
    if args.output is None:
        filename = "investigation.zip" if args.investigate else "report.zip"
        if args.transfer:
            filename = "transfer.zip"
        elif paired:
            filename = "mechanisms.zip" if args.mechanisms else "s3-s5.zip"
        elif args.profiles:
            filename = "profiles.zip"
        elif args.overnight:
            filename = "overnight.zip"
        elif args.longitudinal:
            filename = "longitudinal.zip"
        args.output = (
            Path("results") / ("stieger" if use_stieger else "alignment") / filename
        )
    if args.output.suffix.lower() != ".zip":
        parser.error("Choose a .zip output")

    jobs = []
    if args.simulate:
        path = args.output
        if root is not None:
            path = path.with_stem(path.stem + "-simulation")
        jobs.append((path, None, 6))
    if root is not None:
        jobs.append((args.output, root, n))

    # Check every destination before publishing either report.
    for path, _, _ in jobs:
        if root is not None and path.resolve().is_relative_to(root.resolve()):
            parser.error("Keep output outside the dataset")
        if path.is_dir() or (
            path.exists()
            and not args.overwrite
            and not (args.overnight or paired or args.transfer)
        ):
            parser.error(f"{path} exists. Choose another --output or use --overwrite.")
    for path, data, n in jobs:
        if args.transfer:
            from .transfer_report import run_transfer

            run_transfer(path, data, n, args.overwrite)
        elif paired:
            from .replay_report import run_replay

            if args.mechanisms:
                run_replay(path, data, n, args.overwrite, mode="mechanisms")
            else:
                run_replay(path, data, n, args.overwrite)
        elif args.overnight:
            from .overnight import run_overnight

            run_overnight(path, data, n, args.overwrite)
        elif args.longitudinal:
            from .longitudinal import run_longitudinal

            run_longitudinal(path, data, n, args.overwrite)
        elif args.profiles:
            from .profiles import profile

            profile(path, data, n, args.overwrite)
        elif args.investigate:
            from .study_report import investigate

            investigate(path, data, n, args.overwrite)
        elif use_stieger and data is not None:
            run(path, data, n, args.overwrite, use_stieger=True)
        else:
            run(path, data, n, args.overwrite)


if __name__ == "__main__":
    main()
