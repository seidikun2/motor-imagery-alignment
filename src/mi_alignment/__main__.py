"""Run one dataset per report."""

import argparse
import json
import re
import time
from functools import partial
from pathlib import Path

from threadpoolctl import threadpool_limits

from .data import read_day, simulate
from .protocol import participant
from .report import save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--simulate", action="store_true")
    mode.add_argument("--data", type=Path, help="Local Ma2022 nm000288 BIDS root")
    parser.add_argument(
        "--output", type=Path, default=Path("results/alignment/report.zip")
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".zip":
        parser.error("Choose a .zip output")
    if args.output.exists() and not args.overwrite:
        parser.error("Output exists. Choose another --output or use --overwrite.")
    start = time.monotonic()
    if args.simulate:
        load, n, release = simulate, 6, "synthetic-v1"
    else:
        if not args.data.is_dir():
            parser.error("Missing BIDS root")
        if args.output.resolve().is_relative_to(args.data.resolve()):
            parser.error("Keep output outside the dataset")
        load, n, release = partial(read_day, args.data), 25, "nm000288 revision unknown"
        desc = args.data / "dataset_description.json"
        if desc.is_file():
            rev = str(
                json.loads(desc.read_text(encoding="utf-8")).get("DatasetVersion", "")
            )
            if re.fullmatch(r"v?\d+(\.\d+){0,3}", rev):
                release = "nm000288 " + rev
    with threadpool_limits(limits=1):
        rows = [r for p in range(1, n + 1) for r in participant(p, load)]
        result = save(
            args.output, rows, args.simulate, n, start, args.overwrite, release
        )
    print(
        "SIMULATION" if args.simulate else "Ma2022",
        args.output,
        args.output.stat().st_size,
        "bytes",
    )
    print(result)
    if not result["days"]:
        raise SystemExit("No primary pairs. Inspect report coverage.")


if __name__ == "__main__":
    main()
