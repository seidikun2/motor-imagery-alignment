"""Cross-session replay with an optional independent seven-visit cohort."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from threadpoolctl import threadpool_limits

from ..replication import catalog, periods, prospective, software, zhou
from . import evidence, figures, page, validation, workbook

NAMES = {**evidence.NAMES, "zhou": "Zhou"}
PANELS = (
    (
        "Covariance",
        "Does full covariance improve future hand decoding?",
        "Full beta log-covariance minus log variance. Both models train on one visit and score identical later trials.",
        "BACC gain (pp)",
    ),
    (
        "Physiology",
        "Do changes in early beta track later hand separation?",
        "Spearman correlation across participants between their beta and separation slopes. The trial halves are disjoint.",
        "Slope association",
    ),
    (
        "Transfer",
        "Does an external direction improve personal decoding?",
        "A 75% personal and 25% external mixture minus the personal model. Only the decision rule changes.",
        "BACC gain (pp)",
    ),
)
GUIDE = {
    "Design": "Stieger trains on S5 and tests S7–11. OpenBMI and BCI IV 2a train on S1 and test S2. Zhou trains on S1 and tests S2–7. Only Zhou is new to this analysis. No MI-12 data.",
    "Calibration": "Each target uses the first 16 unlabelled eligible trials to set the origin. BACC scores right vs left from trial 17. Feet and rest or tongue can enter calibration. Labels never enter calibration.",
    "Physiology": "First-half C3/C4 ipsilateral minus contralateral ERD/ERS averaged over hands. Beta 13–30 Hz and mu 8–13 Hz. Power at +2 to +3 s relative to −1.5 to −0.5 s from cue, in dB.",
    "Separation": "Second-half distance of hand means in beta log-covariance divided by the square root of mean within-hand total variance. Geometry uses labels only after scoring.",
    "Slopes": "Per session number on common visits, Stieger S3,5,7,9,11 and all visits elsewhere. Two visits give a difference. Correlations compare individual slopes across people. This differs from a within-person correlation.",
    "Models": "Balanced logistic on full log-covariance, log variances or log variances plus 21 correlations from the same OAS covariance. RBF SVM uses centered full features, C = 1 and gamma = scale. No tuning.",
    "Pooling": "External references average unit logistic directions from OpenBMI S1, except OpenBMI uses Stieger S1. Uncertainty conditions on these references.",
    "Statistics": "Average test visits within each person. Two-sided sign flips or Spearman permutations, exact or 49,999 draws. Pointwise 95% intervals from 10,000 participant bootstraps. Holm within each dataset for three primary and two secondary tests separately.",
    "Interpretation": "Only Stieger supplies cursor outcomes. Zhou has no feedback. Protocol differences prevent causal interpretation. A gain in BACC does not establish neural connectivity or learning.",
    "Coverage": "Zhou requires seven session folders in each participant ZIP. Check Coverage for missing archives. All private records stay local. Dataset identifiers are unrelated across datasets.",
}


def publish(folder, tables, name):
    plots = []
    for key, (title, question, caption, axis) in zip(
        prospective.PRIMARY, PANELS, strict=True
    ):
        rows = [
            (f"{NAMES[r['dataset']]}   n = {r['n']}", r)
            for r in tables["Tests"]
            if r["contrast"] == key
        ]
        plots.append(
            validation.effects(
                title,
                question,
                caption,
                "Participant estimates with pointwise 95% intervals. Holm correction over three primary tests per dataset.",
                rows,
                axis,
            )
        )
    report = folder / name
    study = evidence.Study(report, {}, {}, {}, [], practice=tables)
    html = (
        page.HEAD.split("<body>")[0]
        + """<body><main><header>
    <h1>Hand imagery across visits</h1>
    <p>Frozen decoders · 16 calibration trials · Later visits scored in acquisition order</p>
    <nav><a href="Results.xlsx">Private workbook</a> · <a href="Figures.pptx">Editable plots</a></nav></header>"""
    )
    html += "".join(page.article(p, i) for i, p in enumerate(plots, 1))
    html += "<aside><h2>Study design and limits</h2>"
    html += page.table(["Protocol", "Definition"], list(GUIDE.items())) + page.END
    with TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp)
        (path / "Study.html").write_text(html, encoding="utf-8")
        figures.slides(path / "Figures.pptx", plots)
        workbook.write(
            path / "Results.xlsx",
            study,
            guide=GUIDE,
            shortcuts=[
                ("Main tests", "Tests", "Primary and secondary effects"),
                ("Individual results", "People", "Matched participant averages"),
                (
                    "Visit trajectories",
                    "Visits",
                    "First-half EEG and second-half geometry",
                ),
            ],
        )
        with ZipFile(path / "bundle.zip", "w") as archive:
            for file in ("Study.html", "Figures.pptx", "Results.xlsx"):
                archive.write(path / file, file)
        (path / "bundle.zip").replace(report)
    print(f"Saved · {report}", flush=True)


def find_root(native, root, *, allow_partial=False):
    if root:
        return root
    home = Path.home()
    options = [
        parent / "mi-replicacao"
        for parent in (
            home / "Datasets",
            native.parent,
            home / "Área de trabalho" / "Datasets",
            home / "Desktop" / "Datasets",
            home,
        )
    ]
    options.extend(
        [home / "Datasets", native.parent, home / "Área de trabalho" / "Datasets"]
    )

    def count(folder):
        counts = [len(catalog.inventory(folder, s, False)[0]) for s in catalog.PRIMARY]
        return sum(counts) if allow_partial or all(counts) else 0

    chosen = max(options, key=count)
    if not count(chosen):
        if allow_partial:
            return None
        raise ValueError(
            "Could not locate OpenBMI and 001-2014. Supply --root /path/to/mi-replicacao"
        )
    return chosen


def run(args):
    folder = args.results
    folder.mkdir(parents=True, exist_ok=True)
    root = find_root(args.native, args.root)
    print(f"Local cohorts · {root}", flush=True)
    data, coverage = periods.load(root, args.native, folder / "practice.parts", True)
    refs = prospective.donors(data)
    tables = {
        "Tests": [],
        "People": [],
        "Visits": [],
        "Coverage": coverage,
        "Protocol": [software()[0]],
    }

    def add(site, records):
        donor = "stieger" if site == "openbmi" else "openbmi"
        tests, people, visits = prospective.summarize(site, records, refs[donor])
        for key, values in (("Tests", tests), ("People", people), ("Visits", visits)):
            tables[key].extend(values)
        print(f"{site} · {len(people)} people · {len(visits)} visits", flush=True)

    for site in periods.SITES:
        add(site, data)
    publish(folder, tables, "longitudinal-local.zip")
    del data
    if args.zhou or args.download:
        where = args.zhou or Path.home() / "Datasets" / "Zhou2020"
        print(f"External cohort · {where}", flush=True)
        other, status = zhou.load(where, folder / "zhou.parts", args.download)
        tables["Coverage"].extend(status)
        if other:
            add("zhou", other)
        complete = len(other) == 20 * 7
        publish(
            folder,
            tables,
            "longitudinal.zip" if complete else "longitudinal-partial.zip",
        )
        if not complete:
            print(
                f"Partial · {len(other) // 7}/20 Zhou participants · See Coverage. Local results are ready."
            )
            return 2
    print("Completed", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path, help="Stieger MAT directory")
    parser.add_argument(
        "--root", type=Path, help="Existing OpenBMI and 001-2014 parent"
    )
    parser.add_argument("--zhou", type=Path, help="External Zhou ZIP directory")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download missing Zhou ZIPs to ~/Datasets/Zhou2020 or --zhou",
    )
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        try:
            return run(args)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
