"""Compare calibration and donor selection using local longitudinal checkpoints."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from threadpoolctl import threadpool_limits

from ..replication import matching, prospective
from ..replication.matching import RANDOM, SEED, check, summarize
from . import figures, validation


def read_export(path):
    with ZipFile(path) as z:
        book = load_workbook(
            BytesIO(z.read("Results.xlsx")), read_only=True, data_only=True
        )
    records = {}
    rows = book["Visits"].iter_rows(min_row=2, values_only=True)
    header = next(rows)
    for values in rows:
        r = dict(zip(header, values, strict=True))
        site, p, d = r["dataset"], r["participant"], r["session"]
        source, targets, _ = prospective.DESIGNS[site]
        if d == source or r.get("full_bacc") is not None:
            key = site, p, d
            if d != source:
                check(
                    r.get("source") == source < d and d in targets,
                    f"Unexpected target {key}",
                )
            check(key not in records, f"Duplicate visit {key}")
            records[key] = r
    book.close()
    check(records, "Empty report")
    return records


def write_sheet(book, name, head, rows, widths):
    ws = book.create_sheet(name)
    for row in [head, *rows]:
        ws.append(row)
    for i, row in enumerate(ws, 1):
        ws.row_dimensions[i].height = 48 if name == "Guide" else 24
        for c in row:
            c.font = Font(
                name="Calibri",
                size=11,
                color="FFFFFF" if i == 1 else "102E42",
                bold=i == 1 or c.column == 1,
            )
            c.fill = PatternFill(
                "solid",
                fgColor="00685E" if i == 1 else ("EDF5F4" if i % 2 == 0 else "FFFFFF"),
            )
            c.alignment = Alignment(vertical="center", wrap_text=name == "Guide")
            if isinstance(c.value, float):
                c.number_format = (
                    "0.00000" if head[c.column - 1] in ("p", "p_holm") else "0.0000"
                )
    for j, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = width
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions
    ws.sheet_view.showGridLines = False


def worksheet(book, name, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    widths = [
        min(
            40,
            max(
                14,
                len(k) + 3,
                max(
                    (len(r[k]) + 3 for r in rows if isinstance(r.get(k), str)),
                    default=0,
                ),
            ),
        )
        for k in fields
    ]
    if "contrast" in fields:
        widths[fields.index("contrast")] = 33
    write_sheet(book, name, fields, [[r.get(k) for k in fields] for r in rows], widths)


def write_comparisons(book, items, records, data):
    visit_rows, pools = [], []
    for j, s in enumerate(sorted({r[0] for r in items})):
        group = [r for r in items if r[0] == s]
        print(
            f"{s} · calibration, spatial alignment and {RANDOM} donor subsets per recipient",
            flush=True,
        )
        for _, p, d, _, _, profile, *_ in group:
            for day in prospective.DESIGNS[s][1]:
                key = s, p, day
                if key not in data:
                    continue
                for r in matching.calibration(data[s, p, d], data[key]):
                    if r["first_trial"] == 17:
                        check(
                            abs(r["centred"] - records[key]["full_bacc"]) < 1e-7,
                            "Reference did not match",
                        )
                    visit_rows.append(
                        dict(
                            site=s, person=p, profile=profile, source=d, target=day, **r
                        )
                    )
        pools.extend(matching.pool_scores(s, group, data, records, SEED + 500 + j))
    contrasts = list(matching.mean_rows(visit_rows))
    results = list(matching.profile_tests(items, pools, contrasts))
    worksheet(book, "Tests", results)
    policy = matching.held_out(items, pools, records, data)
    worksheet(
        book,
        "Unseen dataset",
        list(
            summarize(
                policy,
                ["site"],
                ["bacc", "centred", "all", "vs_centre_pp", "vs_all_pp"],
            )
        ),
    )
    worksheet(book, "Predictions", policy)
    worksheet(
        book,
        "Calibration",
        list(
            summarize(
                contrasts,
                ["site", "first_trial", "prefix", "model", "control"],
                ["bacc", "reference", "gain_pp", "auc_pp", "gap_pp"],
            )
        ),
    )
    worksheet(
        book,
        "Donors",
        list(
            summarize(
                pools,
                ["site", "rule"],
                ["bacc", "gain_pp", "vs_all_pp", "vs_random_pp"],
            )
        ),
    )
    worksheet(book, "By participant", contrasts)
    worksheet(book, "By donor rule", pools)
    worksheet(book, "By visit", visit_rows)
    markers = []
    for s, p, d, _, c, group, _, _, gain, own in items:
        base = records[s, p, d]
        targets = [
            r
            for (site, person, day), r in records.items()
            if s == site and person == p and day != d
        ]
        m = {
            "site": s,
            "person": p,
            "profile": group,
            "agreement": c,
            "own_cosine": own,
            "centering_gain_pp": gain,
        }
        for key in ["beta_db", "mu_db", "separation", "late_hits_pct"]:
            if base.get(key) is not None and all(
                t.get(key) is not None for t in targets
            ):
                m["source_" + key] = base[key]
                m["future_" + key] = np.mean([t[key] for t in targets])
        markers.append(m)
    worksheet(book, "Physiology", markers)
    return results


def package(book, tests, table, output):
    caption = "Conditional on fixed training data. Each person contributes once. Sample sizes vary by calibration coverage."
    notes = "Two-sided tests. 95% participant bootstrap intervals. Holm across five tests within each dataset."
    names = {
        "stieger": "Stieger",
        "openbmi": "OpenBMI",
        "bnci2a": "BCI IV 2a",
        "zhou": "Zhou",
    }
    panels = []
    for key, title, unit in [
        (
            "Consistency vs centring",
            "Does consistency predict the value of centring?",
            "Spearman correlation",
        ),
        ("Centring vs raw", "Does unlabelled centring help?", "Change in BACC (pp)"),
        (
            "Rotation vs centring",
            "Does a labelled rotation add value?",
            "Change in BACC (pp)",
        ),
        (
            "Matched vs all donors",
            "Does donor matching outperform using all peers?",
            "Change in BACC (pp)",
        ),
    ]:
        rows = [
            (names[t["site"]] + "   n = " + str(t["n"]), t)
            for t in tests
            if t["contrast"] == key and t.get("estimate") is not None
        ]
        if rows:
            panels.append(validation.effects(key, title, caption, notes, rows, unit))
    for label, title in [
        ("Cosine", "Do consistent donors and recipients match preferentially?"),
        ("Mix gain (pp)", "Do consistent pairs gain more from transfer?"),
    ]:
        rows = [
            (names[r[0]], {"n": r[1], "estimate": r[5], "lo": r[6], "hi": r[7]})
            for r in table
            if r[0] in names and r[2] == label and r[3] == "Interaction"
        ]
        panels.append(
            validation.effects(
                label,
                title,
                "High minus low donor effect among higher recipients minus that effect among lower recipients.",
                "95% intervals resample people jointly as donors and recipients. Interactions are descriptive.",
                rows,
                label,
                tests=False,
            )
        )
    figures_file = BytesIO()
    figures.slides(figures_file, panels)
    payload = BytesIO()
    book.save(payload)
    package = BytesIO()
    with ZipFile(package, "w", compression=8) as z:
        z.writestr("Results.xlsx", payload.getvalue())
        z.writestr("Figures.pptx", figures_file.getvalue())
    with ZipFile(package) as z:
        check(z.testzip() is None, "Output verification failed")
    with output.open("xb") as file:
        file.write(package.getvalue())
    print(f"Saved private summary · {output}")


def run(report, output):
    check(output.suffix.lower() == ".zip", "Use a .zip output")
    check(not output.exists(), f"{output} already exists. Choose a new --output.")
    print(f"Matching {report} to local feature checkpoints", flush=True)
    records = read_export(report)
    data = matching.recover(report.parent, records)
    items, table, all_sites = [], [], {}
    for j, s in enumerate(sorted({k[0] for k in records})):
        people, groups, mat, diff = matching.evaluate(s, records, data)
        items.extend(people)
        estimates = matching.summaries(groups, mat, diff, SEED + j)
        all_sites[s] = len(people), estimates
        print(
            f"{s} · {len(people)} participants · {sum(r[3] for r in people)} personal visit scores verified"
        )
    measures = next(iter(all_sites.values()))[1]
    combined = {
        key: sum(n * res[key] for n, res in all_sites.values()) / len(items)
        for key in measures
    }
    for site, (n, summary) in [
        ("Standardized", (len(items), combined)),
        *all_sites.items(),
    ]:
        for (measure, recipient, donor), arr in summary.items():
            valid = np.isfinite(arr[1:])
            lo, hi = np.nanpercentile(arr[1:], [2.5, 97.5])
            table.append(
                [site, n, measure, recipient, donor, arr[0], lo, hi, int(valid.sum())]
            )
    book = Workbook()
    del book[book.sheetnames[0]]
    guide = [
        [
            "Unseen dataset",
            "Train a fixed ridge rule on other datasets with equal site weight. Select raw, centred, or a mixture with all, matched, consistent or ranked local peers. Only the rule is held out across sites. Personal and peer decoders may use the local source visit.",
        ],
        [
            "Prediction inputs",
            "Source split-half agreement, first-half beta and mu, source split BACC and count-adjusted separation. Standardize on the training sites only. Ridge penalty 1 with weights summing to 1. No tuning. Forecast fields are expected gains over centring in pp.",
        ],
        [
            "Policy limits",
            "On each held-out dataset compare the choice with always centring and always using all peers. Intervals describe recipients conditional on the trained rule and donor pool. No evidence of online training effects follows from replay.",
        ],
        [
            "Read first",
            "Tests gives the five planned contrasts per site. Estimates compares every ordered pair of distinct participants in the same dataset. Calibration and Donors show sensitivity analyses. Other sheets are private participant summaries.",
        ],
        [
            "Tests",
            "BACC uses balanced hand recall. Two-sided sign flips or Spearman permutations with 49,999 draws or exact, 10,000 bootstrap draws, Holm across five tests within each dataset. Estimates are exploratory and conditional on fitted pools.",
        ],
        [
            "Calibration",
            "Main comparison scores from trial 17 with 16 calibration trials. Sensitivities use 8, 16 or 32 calibration trials and a common suffix from trial 33. All keep the same seven-sensor beta features. Only compare within the same suffix.",
        ],
        [
            "Methods",
            "Centring vs raw shifts only the intercept. CORAL also aligns regularized covariances. Half and full rotation require labelled prefix hand contrasts. Target-only fits a new labelled classifier. Both hands must have two examples for these controls.",
        ],
        [
            "Measures",
            "Per-person average over matched visits. Gain, AUC and absolute hand recall gap changes use percentage points. Negative gap change means less imbalance. Intervals for sensitivity rows are descriptive. Rows with incomplete calibration remain in By visit.",
        ],
        [
            "Donor benchmarks",
            "Compare a normalized mean of all other source decoders with the upper quarter by consistency, source cosine with the recipient (Matched), or combined BACC and signed beta ranks. Mix 25% donor with 75% personal, then score trials 17 onward.",
        ],
        [
            "Random pools",
            "Each recipient uses 10,000 random donor subsets of the same size without replacement inside each subset. Random limits show pool variation. Same donor draws for all follow-ups. Selection uses source visits only. All donors exclude the recipient.",
        ],
        [
            "Physiology",
            "Source and future mean C3 and C4 ipsilateral minus contralateral ERD/ERS at +2 to +3 s vs −1.5 to −0.5 s, first half. Later hand separation uses the second half. Original late cursor hits are available in Stieger only.",
        ],
        [
            "Task",
            "Does higher source consistency improve matching between different people, or just make each person more repeatable? Within each dataset only. Only the labelled controls use the target prefix labels. No test suffix labels enter fitting.",
        ],
        [
            "Profiles",
            "Split at each cohort's median cosine of the two training halves' right-minus-left vectors. Higher is strictly above median. Stieger trains on S5. All others train on S1. Repeated predictions are averaged within person.",
        ],
        [
            "Cosine",
            "Compare the recipient's future whole-visit hand contrast with each donor's source hand contrast. The diagonal is reported separately. Greater reliability alone can raise similarity even with unchanged underlying geometry.",
        ],
        [
            "Mix gain",
            "Change from the calibrated personal model to 75% personal plus 25% of ONE donor from the same dataset. Compare identical trials from trial 17. This differs from using the mean decoder of another dataset.",
        ],
        [
            "Interaction",
            "Higher minus lower donor benefit among higher recipients minus that contrast among lower recipients. Check the interaction before calling a high–high mean evidence of preferential matching.",
        ],
        [
            "Centring",
            "BACC using the 16-trial unlabelled target mean minus BACC using the source hand mean. Same personal linear weights. Only the intercept changes. Compare groups by source consistency on 13–30 Hz features from +2 to +3 s.",
        ],
        [
            "Uncertainty",
            "Pointwise percentile 95% intervals. Resample identities in source strata 10,000 times, preserving donor and recipient roles, excluding all self copies. Ignore draws with no distinct pairs. Do not count pairs as independent.",
        ],
        [
            "Weights",
            "Standardized rows weight datasets by total people. N is cohort size. See People for the numbers per group. Source memberships stay fixed. Small strata can give unstable intervals. No independent replication is implied.",
        ],
        ["Source export", sha256(report.read_bytes()).hexdigest()],
        ["Analysis module", sha256(Path(matching.__file__).read_bytes()).hexdigest()],
        ["Report module", sha256(Path(__file__).read_bytes()).hexdigest()],
    ]
    write_sheet(book, "Guide", ["Field", "Definition"], guide, [24, 112])
    write_sheet(
        book,
        "Estimates",
        [
            "Dataset",
            "Total n",
            "Measure",
            "Recipient",
            "Donor",
            "Estimate",
            "95% low",
            "95% high",
            "Draws",
        ],
        table,
        [20, 10, 19, 21, 21, 14, 14, 14, 12],
    )
    write_sheet(
        book,
        "People",
        [
            "Dataset",
            "Person",
            "Source",
            "Tests",
            "Agreement",
            "Profile",
            "Raw %",
            "Centred %",
            "Gain pp",
            "Own cosine",
        ],
        items,
        [17, 12, 10, 10, 14, 14, 12, 12, 12, 15],
    )
    results = write_comparisons(book, items, records, data)
    package(book, results, table, output)


def default_report(folder):
    """Prefer the most complete longitudinal export and show the choice on startup."""
    for name in (
        "longitudinal.zip",
        "longitudinal-partial.zip",
        "longitudinal-local.zip",
    ):
        path = folder / name
        if path.is_file():
            return path
    raise ValueError(
        f"No longitudinal report under {folder}. Run scripts/longitudinal.sh first or use --report."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path, help="Longitudinal ZIP next to the feature checkpoints"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/profiles-overnight.zip"),
        help="New ZIP for the private workbook and editable figures",
    )
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        try:
            run(args.report or default_report(Path("results")), args.output)
        except (OSError, ValueError, KeyError, BadZipFile, EOFError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
