"""Run simulation, local Ma2022 analysis, or both in separate archives."""

import argparse
import json
import re
import time
from functools import partial
from pathlib import Path

from threadpoolctl import threadpool_limits

from .data import SHARED_CHANNELS, Unavailable, check_figshare, read_day, simulate
from .protocol import participant
from .report import save


def run(output, data, n, overwrite):
    start = time.monotonic()
    simulated = data is None
    if simulated:
        load, release = simulate, "synthetic-v1"
    else:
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
        rows = [r for p in range(1, n + 1) for r in participant(p, load)]
        result = save(output, rows, simulated, n, start, overwrite, release)
    print(
        "SIMULATION" if simulated else "Ma2022",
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
        if any("missing_edf" in reason for reason in reasons):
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
    parser.add_argument(
        "--data", type=Path, help="Local Ma2022 Figshare or NEMAR directory"
    )
    parser.add_argument(
        "--limit", type=int, help="Process Ma2022 IDs 001 through N (default 25)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/alignment/report.zip"),
        help="Output ZIP. With both modes, simulation adds -simulation to the name.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if not args.simulate and args.data is None:
        parser.error("Choose --simulate, --data, or both.")
    if args.limit is not None and (args.data is None or not 1 <= args.limit <= 25):
        parser.error("--limit requires --data and a count from 1 to 25.")
    if args.data is not None and not args.data.is_dir():
        parser.error("Missing BIDS root")
    if args.data is not None and (args.data / "edf_files.zip").exists():
        try:
            check_figshare(args.data)
        except Unavailable as exc:
            parser.error(str(exc))
    if args.output.suffix.lower() != ".zip":
        parser.error("Choose a .zip output")

    jobs = []
    if args.simulate:
        path = args.output
        if args.data is not None:
            path = path.with_stem(path.stem + "-simulation")
        jobs.append((path, None, 6))
    if args.data is not None:
        jobs.append((args.output, args.data, args.limit or 25))

    # Check every destination before publishing either report.
    for path, _, _ in jobs:
        if args.data is not None and path.resolve().is_relative_to(args.data.resolve()):
            parser.error("Keep output outside the dataset")
        if path.is_dir() or (path.exists() and not args.overwrite):
            parser.error(f"{path} exists. Choose another --output or use --overwrite.")
    for path, data, n in jobs:
        run(path, data, n, args.overwrite)


if __name__ == "__main__":
    main()
