"""Run the leg imagery study with a trusted, local WAP checkout."""

import argparse
import sys
from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile

import mne
import pandas as pd
from threadpoolctl import threadpool_limits

from . import analysis, report, screen, workflow


def load(wap, root):
    if not (wap / "wap" / "preprocessing.py").is_file():
        raise ValueError(
            f"Local WAP modules missing in {wap}. Set --wap to the trusted project directory."
        )
    sys.path.insert(0, str(wap))
    from wap import config, data

    if Path(config.__file__).resolve().parents[1] != wap:
        raise ValueError("A different WAP package is loaded")
    cfg = config.load_config(wap / "config.yaml")
    folder = root or config.configured_path(cfg, cfg["root"])
    cfg["root"] = str(folder.expanduser().resolve())
    # Changing the protocol requires explicit review rather than silently relabelling a report.
    codes = {
        769: "Left",
        770: "Right",
        781: "FeedbackContinuous",
        786: "CrossOnScreen",
        768: "StartOfTrial",
        800: "EndOfTrial",
    }
    if (
        not codes.items() <= cfg["stim"].items()
        or not cfg["preprocessing"]["average_reference"]
        or (cfg["fmin"], cfg["fmax"], cfg["ds_hz"]) != (1, 40, 200)
    ):
        raise ValueError(
            "Unexpected event map, filter, rate or reference. Check the MI-12 protocol."
        )
    root = Path(cfg["root"])
    catalog = data.scan_catalog(root)
    if catalog.empty:
        raise ValueError(f"No GDF recordings found in {root}")
    return cfg, root, catalog


def run(
    wap, root, output, reported_emg=(), *, relative=False, continue_after_check=False
):
    cfg, root, catalog = load(wap, root)
    reported = {s.strip().upper() for s in reported_emg}
    if not reported.issubset(catalog.subject):
        raise ValueError(
            "An EMG review code was not found. Check the local WAP inventory."
        )
    cfg["_mi12_relative"] = relative
    cache = output.with_suffix(".parts")
    source_id = workflow.version(wap, cfg)
    audit = workflow.scan(
        catalog, root, cfg, cache, source_id, continue_after_check=continue_after_check
    )
    coverage = workflow.totals(audit)
    print(audit.status.value_counts().to_string())
    print("Paired windows before file exclusions")
    print(coverage.set_index("task").T.to_string(), flush=True)
    tables = analysis.analyse(workflow.visits(audit))
    flags = set(audit.loc[audit.subject.isin(reported), "person"])
    screen.evaluate(tables, flags, relative=relative)
    tables["Trial QC"] = coverage
    try:
        behavior, note = workflow.behavior(cfg, audit)
    except (OSError, ValueError, KeyError, ImportError, TypeError, BadZipFile) as exc:
        # A separate, optional workbook must never block the EEG report.
        (cache / "private-workbook-error.txt").write_text(str(exc), encoding="utf-8")
        behavior, note = pd.DataFrame(), "Workbook unreadable. Check the private log."
    tables["Behavior"] = behavior
    tables["Audit"] = audit.drop(columns=workflow.PRIVATE, errors="ignore")
    tables["Run"] = pd.DataFrame(
        [
            dict(
                feature_version=source_id,
                analysis="Relative QC sensitivity" if relative else "Absolute QC",
                covariance="OAS / trace" if relative else "OAS",
                **{
                    f"code_{p.stem}": sha256(p.read_bytes()).hexdigest()
                    for p in sorted(Path(__file__).parent.glob("*.py"))
                },
                behavior=note,
            )
        ]
    )
    report.write(output, tables, relative=relative)
    n = len(tables["Transfer"])
    print(f"{output} · {len(tables['Visits'])} usable recordings · {n} matched tests")
    errors = audit.status.eq("Read or QC error").sum()
    if errors:
        print(f"{errors} read or QC errors. See {cache}/private-audit.csv locally.")
    if not n:
        raise ValueError(
            "No paired transfer estimates. Check Audit and Visits in Results.xlsx."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wap", type=Path, default=Path("../WAP-China-Analysis"))
    parser.add_argument(
        "--reported-emg",
        action="append",
        default=[],
        metavar="CODE",
        help="Local participant code with reported muscle use. Repeat for multiple reports.",
    )
    parser.add_argument(
        "--root", type=Path, help="Override the local GDF root in the WAP configuration"
    )
    parser.add_argument(
        "--relative-qc",
        action="store_true",
        help="Separate sensitivity study with relative amplitude QC and unit-trace covariances",
    )
    parser.add_argument(
        "--continue-after-check",
        action="store_true",
        help="Continue even if all files failed the relative QC early check",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        args.output = Path(
            "results/mi12-relative.zip" if args.relative_qc else "results/mi12.zip"
        )
    if args.relative_qc and args.output.resolve() == Path("results/mi12.zip").resolve():
        parser.error("Choose a separate output for the sensitivity study")
    if args.output.suffix != ".zip":
        parser.error("--output must end in .zip")
    mne.set_log_level("ERROR")
    with threadpool_limits(limits=1):
        try:
            run(
                args.wap.expanduser().resolve(),
                args.root,
                args.output,
                args.reported_emg,
                relative=args.relative_qc,
                continue_after_check=args.continue_after_check,
            )
        except (FileNotFoundError, ValueError, ImportError) as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
