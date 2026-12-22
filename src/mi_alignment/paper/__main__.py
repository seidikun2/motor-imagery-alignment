"""Build the English study package, optionally adding the local cue audit."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from threadpoolctl import threadpool_limits

from ..replication.history import digest
from . import audit, evidence, figures, page, workbook

FILES = ("Study.html", "Figures.pptx", "Results.xlsx")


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
    panels = [
        figures.generalization(study),
        figures.physiology(study),
        figures.timing(study),
    ]
    if study.audit:
        panels.append(figures.sequence(study))
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        page.write(folder / FILES[0], study, panels)
        figures.slides(folder / FILES[1], panels)
        print("Indexing study tables", flush=True)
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
    parser.add_argument(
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
    output = args.output or Path(
        "results/study-audit.zip" if args.audit else "results/study.zip"
    )
    try:
        with threadpool_limits(limits=1):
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
