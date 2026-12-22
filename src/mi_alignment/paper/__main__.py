"""Publish a private study from archives or run a matched-window analysis."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from threadpoolctl import threadpool_limits

from ..replication.history import digest
from . import audit, evidence, figures, page, training, workbook

FILES = ("Study.html", "Figures.pptx", "Results.xlsx")


def archived_panels(study):
    panels = [
        figures.generalization(study),
        figures.physiology(study),
    ]
    if study.tables.get("stages"):
        panels.append(figures.stages(study))
    control = figures.timing(study)
    control.note = figures.NOTES[2]
    panels.append(control)
    if study.audit:
        sequence = figures.sequence(study)
        sequence.note = figures.NOTES[3]
        panels.append(sequence)
    return panels


def build(study, output):
    output.parent.mkdir(exist_ok=True, parents=True)
    if (
        output.is_symlink()
        or output.suffix != ".zip"
        or output.resolve() in {p.resolve() for p in study.archives.values()}
    ):
        raise ValueError("Choose a separate output ZIP")
    if output.exists():
        with ZipFile(output) as old:
            if tuple(old.namelist()) != FILES:
                raise ValueError("Output already contains unrelated data")
    panels = (
        training.panels(study.practice) if study.practice else archived_panels(study)
    )
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        if study.practice:
            training.write(folder / FILES[0], study.practice, panels)
        else:
            page.write(folder / FILES[0], study, panels)
        figures.slides(folder / FILES[1], panels)
        print("Indexing study tables", flush=True)
        if study.practice:
            extra = "Controls" in study.practice
            workbook.write(
                folder / FILES[2],
                study,
                guide={**training.GUIDE, **training.EXTRA_GUIDE}
                if extra
                else training.GUIDE,
                shortcuts=training.EXTRA_SHORTCUTS if extra else training.SHORTCUTS,
            )
        else:
            workbook.write(folder / FILES[2], study)
        bundle = folder / "bundle.zip"
        with ZipFile(bundle, "w") as z:
            for name in FILES:
                if name.endswith(("xlsx", "pptx")):
                    with ZipFile(folder / name) as part:
                        if part.testzip():
                            raise ValueError("Damaged Office file")
                z.write(folder / name, name)
        for item in study.sources:
            key = item["archive"]
            if key in study.archives and digest(study.archives[key]) != item["sha256"]:
                raise ValueError(f"{key} changed during assembly")
        bundle.replace(output)
    print(f"Private study package · {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path, default=Path("results/replication/report.zip")
    )
    parser.add_argument("--reports", type=Path, default=Path("results/stieger"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--phases",
        nargs=2,
        type=Path,
        metavar=("REPLICATION_ROOT", "STIEGER_ROOT"),
        help="Compare early and late imagery windows, longitudinal changes and external templates",
    )
    parser.add_argument(
        "--validate-stieger",
        action="store_true",
        help="With --phases, include S7–11 separately using fixed S5 models",
    )
    parser.add_argument(
        "--robustness",
        action="store_true",
        help="With --phases, include temporal validation, forecasts and matched controls",
    )
    mode.add_argument(
        "--audit",
        nargs=2,
        type=Path,
        metavar=("REPLICATION_ROOT", "STIEGER_ROOT"),
        help="Run the timing study on local development recordings",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Destination ZIP. Rebuilds an existing study package.",
    )
    args = parser.parse_args(argv)
    if args.robustness:
        if not args.phases:
            parser.error("--robustness requires --phases")
        args.validate_stieger = True
    if args.validate_stieger and not args.phases:
        parser.error("--validate-stieger requires --phases")
    name = "study-audit" if args.audit else "study"
    if args.phases:
        name = "practice-validation" if args.validate_stieger else "practice"
    if args.robustness:
        name = "practice-robustness"
    output = args.output or Path("results") / (name + ".zip")
    try:
        with threadpool_limits(limits=1):
            if args.phases:
                if any(
                    output.resolve().is_relative_to(root.resolve())
                    for root in args.phases
                ):
                    raise ValueError(
                        "Keep the results outside the recording directories"
                    )
                cache = output.parent / "practice.parts"
                study = training.run(
                    *args.phases,
                    cache,
                    args.validate_stieger,
                    robustness=args.robustness,
                )
            else:
                study = evidence.load(args.report, args.reports)
            if args.audit:
                study.audit = audit.run(
                    study, *args.audit, output.with_suffix(".parts")
                )
            build(study, output)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
