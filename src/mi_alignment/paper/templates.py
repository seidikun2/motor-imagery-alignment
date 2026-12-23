"""Effect sizes, fitted templates and projected EEG spaces across visits."""

import argparse
from hashlib import sha256
from http.client import HTTPException
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from openpyxl import load_workbook
from threadpoolctl import threadpool_limits

from ..replication import cohorts, software, templates
from ..replication import effects as fx
from ..replication.matching import check, recover
from . import evidence, figures, matching, page, validation, workbook

ORIGINAL = [
    "centred",
    "raw",
    "variance",
    "augmented",
    "rbf",
    "coral",
    "external",
    "pooled",
    "all",
    "consistent",
    "ranked",
    "matched",
    "rule",
]
LABELLED = ["centred", "half", "rotation", "target_only"]
ASSOCIATIONS = [
    (m, y)
    for m in fx.MARKERS
    for y in ("centred", "own_cosine", "centre_gain", "pool_gain", "mix_gain", "external_gain")
]


def read_profiles(profile, report=None):
    with ZipFile(profile) as z:
        book = load_workbook(BytesIO(z.read("Results.xlsx")), read_only=True, data_only=True)
    digest = dict(book["Guide"].values)["Source export"]
    candidates = (
        [report]
        if report
        else [
            profile.parent / n
            for n in ("longitudinal.zip", "longitudinal-partial.zip", "longitudinal-local.zip")
        ]
    )
    report = next(
        (p for p in candidates if p.is_file() and sha256(p.read_bytes()).hexdigest() == digest),
        None,
    )
    check(report, "Use --report with the longitudinal ZIP that generated this profile report")

    def sheet(name):
        rows = book[name].values
        fields = next(rows)
        return [dict(zip(fields, row, strict=True)) for row in rows]

    pred = sheet("Predictions")
    visits = [r for r in sheet("By visit") if r["first_trial"] == 17]
    phys = {(r["site"], r["person"]): r["own_cosine"] for r in sheet("Physiology")}
    book.close()
    return report, (pred, visits, phys)


def archived(tables, profile, records):
    """Use only the identical labelled hand suffix, never stack two exports."""
    pred, visits, phys = profile
    seen = set()
    for v in visits:
        v["dataset"], v["participant"] = v["site"], v["person"]
        key = v["site"], v["person"], v["target"]
        row = records[key]
        check(
            key not in seen
            and v["source"] == row["source"]
            and v["prefix"] == 16
            and abs(v["centred"] - row["full_bacc"]) < 1e-7,
            f"Unmatched visit {key}",
        )
        seen.add(key)
        for k in ("variance", "augmented", "rbf", "pooled", "external"):
            v[k] = row[k + "_bacc"]
    check(
        seen == {k for k, r in records.items() if r.get("full_bacc") is not None},
        "Missing follow-up",
    )
    source = {(r["site"], r["person"]): r for r in pred}
    rows = list(fx.paired(visits, ORIGINAL[:8]))
    check(
        len(rows) == len(source) == len(pred) and sum(r["visits"] for r in rows) == len(visits),
        "Incomplete score coverage",
    )
    labelled = list(fx.paired(visits, LABELLED))
    for r in rows + labelled:
        key = r["dataset"], r["participant"]
        q = source[key]
        r.update({k: q[k] for k in fx.MARKERS})
        if "raw" in r:
            check(abs(r["centred"] - q["centred"]) < 1e-7, "Participant replay mismatch")
            r.update({k: q[k] for k in ("all", "consistent", "ranked", "matched")})
            r.update(
                rule=q["bacc"],
                own_cosine=phys[key],
                pool_gain=q["all"] - r["centred"],
                centre_gain=r["centred"] - r["raw"],
            )
    for r in rows:
        r["mix_gain"] = r["pooled"] - r["centred"]
        r["external_gain"] = r["external"] - r["centred"]
        r["external_mix"] = r["external"] - r["pooled"]
        for label, sign in (("loss_rate", -1), ("gain_rate", 1)):
            r[label] = 100 * (
                int(sign * r["external_gain"] >= 5 - 1e-10) - int(sign * r["mix_gain"] >= 5 - 1e-10)
            )
        r["local_mix"] = r["all"] - r["pooled"]
        r["expert_pool"] = r["ranked"] - r["all"]
    fx.contrasts(tables, rows, ["external_mix", "local_mix", "expert_pool"], "Archive choices")
    fx.contrasts(
        tables, rows, ["gain_rate", "loss_rate"], "External minus mixture at 5 pp", "rate pp"
    )
    fx.compare(tables, rows, ORIGINAL, "Archive")
    fx.compare(tables, labelled, LABELLED, "Archive labelled")
    tables["Markers"] = fx.associations(rows, ASSOCIATIONS, "Training markers")


GUIDE = {
    "Scope": "Exploratory replay. Archive and Archive labelled use the previous participants. Follow-ups are averaged within each person. Additional cohorts enter only the new feature replay.",
    "Visits included": "Stieger S5 to all available sessions S7–S11. OpenBMI and BCI IV 2a S1 to S2. Zhou S1 to S2–7 when available. By cohort reports sample sizes.",
    "Reference": "centred is the personal balanced logistic model. Subtract the mean of the first 16 unlabelled target trials. Raw keeps the training hand mean. Score right vs left from trial 17.",
    "Rank": "Order by mean BACC within each block. Rank limits are the 2.5th and 97.5th percentiles in paired bootstrap draws. Differences in rank do not test superiority.",
    "Effects": "gain_pp is the paired change in balanced accuracy. dz is the mean change divided by its sample SD. Count gains and losses of at least 2, 5 and 10 pp separately. These are sensitivity margins.",
    "Weighting": "Each participant counts once. equal_site_pp weights datasets equally. Intervals for rankings resample participants within dataset 10,000 times, holding fitted references fixed.",
    "Inference": "Two-sided sign flips against the stated control, exact or 49,999 draws. Holm within each block and population. Direct tests have separate families and unstratified participant CIs. All 95% CIs are pointwise.",
    "Physiology": "Hann-windowed band power in dB relative to the pre-cue period. Compute ipsilateral minus contralateral change for each hand and average the two. A positive value can reflect either side.",
    "Markers": "Source consistency is the cosine between training halves. Beta and mu use first-half C3/C4 ipsilateral minus contralateral ERD/ERS. Own cosine compares training and future hand contrasts.",
    "Association": "Markers uses Spearman permutations with Holm across all rows. centre_gain is centred minus raw. pool_gain is the local mixture minus centred. By cohort correlations are descriptive.",
    "External gains": "mix_gain and external_gain compare the external mixture and the external classifier alone against centred. Rank correlations by absolute rho. The sign gives the direction.",
    "Interpretation": "All tests are exploratory. Fixed-model uncertainty omits donor refitting. Beta physiology and decoding use overlapping frequency content. Between-participant associations cannot establish learning.",
    "Features": "FC1 FC2 C3 Cz C4 CP1 CP2. Beta 13–30 Hz at +2 to +3 s from cue. OAS covariance and the tangent map at identity give 28 coordinates. Mu 8–13 Hz. Power baseline −1.5 to −0.5 s.",
    "Archive": "variance uses log variances. augmented adds sensor correlations. rbf is a personal RBF SVM. coral aligns the calibration covariance to the training covariance in feature space.",
    "Calibration": "The prefix includes every retained class in acquisition order. The BACC and hand-contrast calculations use only right and left. All comparisons within a block share identical test trials.",
    "Space": "Archive rotations and CORAL act in all 28 beta log-covariance coordinates. There is no PCA. Classifier mixtures combine signed scores without rotating the data.",
    "External": "external uses the normalized mean of OpenBMI S1 unit weights except for OpenBMI recipients, who use Stieger S1. pooled mixes 75% personal and 25% external scores. Both use unlabelled calibration.",
    "Local": "all mixes in 25% from the remaining local peers. consistent, matched and ranked select the top quarter by consistency, hand cosine or combined BACC and signed beta ranks. rule selects on other cohorts.",
    "Labelled": "half and rotation turn the labelled prefix right-minus-left mean direction halfway or fully to the same person’s training direction. target_only fits on calibration trials. Rank complete visits separately.",
    "Practical impact": "gain_rate and loss_rate compare the proportions of people gaining or losing at least 5 pp vs centred. Subtract the mixture rate from the external rate. These thresholds are illustrative.",
    "Direct choices": "external_mix compares external alone with pooled. local_mix compares all with pooled. expert_pool compares ranked with all. These paired tests use the same participants.",
}
NEW = {
    "Spaces": "full retains 28 coordinates. pca90 uses at least two training PCs explaining ≥90% variance. pca3 uses three training PCs. peer3 uses three right singular vectors of peers’ unit hand contrasts.",
    "Projection": "Fit the personal decoder again in each space. Projection compares centred models across spaces. In rotation blocks the control is the centred model fitted in that same space.",
    "Template": "own is the source hand contrast. peers averages unit training contrasts excluding the recipient. expert averages the upper quarter of peers by split BACC plus signed beta rank. Expert is a proxy.",
    "Rotation": "Rotate the source weights and target trials toward one common template by their respective minimal rotations. Half turns use unit bisectors. All rotations preserve the orthogonal complement.",
    "Direction": "decoder_cos measures the cosine of personal weights with the training hand direction. If they are parallel, all full rotations give identical scores. Template differences arise off that axis.",
    "Contrasts": "expert_own and the template contrasts compare expert with own and with peers, respectively. PCA interaction compares own rotation gains in pca90 vs full. Basis compares peer3 vs pca3.",
    "Components": "shared scores the signed mean peer hand axis. residual removes this axis from personal weights. shared_fraction is the squared projection of the unit late hand contrast on that axis.",
    "Identity": "Residual advantage is the mean own minus other cosine after projecting out a peer mean estimated without either identity. Later hand directions use the second half of a visit, before rotation.",
    "Frozen": "Linear and RBF SVMs train on the other original datasets’ source visits only. At most 24 trials per hand per person. Equal dataset, person and hand weight. No tuning.",
    "Visits": "Space columns name the basis, prefix length and last skipped trial. Budgets compares 16 and 32 calibration trials with the same visits and trials from 33. See Visits for unavailable scores.",
    "Checks": "shared_above_50 and residual_above_50 measure BACC relative to 50%. kernel_gain subtracts frozen linear from frozen RBF. Hand geometry tests both signed cosine measures against zero.",
    "Template markers": "Source physiology and consistency vs full and PCA90 own rotation gains, and expert vs own in full space. Holm across all tests in this table for the original datasets, separately per new dataset.",
    "Longitudinal": "Slopes use session number and ≥3 follow-ups shared by all participants within a dataset. Changes relates paired slopes. First-half physiology and second-half performance use disjoint trials.",
}


def plots(tables):
    combined = tables["Rankings"]
    archive = {r["method"]: r for r in combined if r["block"] == "Archive"}
    ref = archive["centred"]
    panel = figures.Panel(
        "Rank",
        "Which strategies change later balanced accuracy?",
        f"Reference · centred personal decoder {ref['bacc']:.2f}%  /  {ref['n']} people  /  {ref['visits']} later visits",
        note="Selected rows of 13. Holm tests compare each with the reference. Intervals resample people within datasets.",
    )

    def headers(p, fields):
        for x, t in fields:
            p.text(x, 13, t, 16, figures.INK, True, "middle" if x else "start")

    headers(
        panel,
        [
            (0, "Rank   Strategy"),
            (310, "BACC (%)"),
            (504, "Change (pp)"),
            (772, "Mean [95% CI]"),
            (950, "Holm p"),
        ],
    )
    labels = {
        "external": "External alone",
        "pooled": "External mix",
        "all": "Local mix",
        "rbf": "Personal RBF",
        "variance": "Log variances",
    }
    selected = [(labels[k], r) for k, r in archive.items() if k in labels]
    bound = max(max(abs(r["lo"]), abs(r["hi"])) for _, r in selected)

    def scale(a):
        return 505 + 128 * a / max(bound, 0.1)

    for v in [-bound, 0, bound]:
        panel.line(scale(v), 32, scale(v), 215, figures.MUTED if v == 0 else figures.GRID)
    for i, (label, r) in enumerate(selected):
        y = 49 + i * 37
        color = figures.GREEN if r["gain_pp"] >= 0 else figures.RUST
        panel.text(0, y, str(r["rank"]), 17, figures.MUTED)
        panel.text(47, y, label, 18, figures.INK, True)
        panel.text(310, y, figures.num(r["bacc"]), 18, anchor="middle")
        panel.line(scale(r["lo"]), y, scale(r["hi"]), y, color, 3)
        panel.box(scale(r["gain_pp"]) - 6, y - 6, 12, 12, color, True)
        ci = figures.interval(dict(r, estimate=r["gain_pp"]))
        panel.text(772, y, ci, 18, color, True, "middle")
        panel.text(950, y, validation._p(r), 17, anchor="middle")
        panel.description += f"{label} {ci} pp. "
    yield panel
    labelled = {r["method"]: r for r in combined if r["block"] == "Archive labelled"}
    direct = {r["contrast"]: r for r in tables["Contrasts"] if r["dataset"] == "Combined"}
    p = figures.Panel(
        "Magnitude",
        "How many people gained or lost at least 5 pp?",
        f"External alone vs mix  /  gain rate Holm p {figures.pvalue(direct['gain_rate'])}  /  loss rate Holm p {figures.pvalue(direct['loss_rate'])}.",
        note=f"Illustrative 5 pp margin. Both rotations use labelled calibration on {labelled['rotation']['visits']} matched visits.",
    )
    headers(
        p,
        [
            (0, "Strategy"),
            (318, "Lost ≥5"),
            (514, "Participants"),
            (710, "Gained ≥5"),
            (892, "Paired effect dz"),
        ],
    )
    group = [(labels[k], archive[k]) for k in ("external", "pooled", "all")] + [
        ("Half rotation", labelled["half"]),
        ("Full rotation", labelled["rotation"]),
    ]
    factor = 147 / max(1, max(max(v["gain_ge_5"], v["loss_ge_5"]) for _, v in group))
    p.line(514, 32, 514, 217, figures.MUTED)
    for i, (label, r) in enumerate(group):
        y = 49 + i * 37
        p.text(0, y, label, 18, figures.INK, True)
        for side, k, color in [(-1, "loss_ge_5", figures.RUST), (1, "gain_ge_5", figures.GREEN)]:
            w = r[k] * factor
            if w:
                p.box(514 - w if side < 0 else 514, y - 8, w, 16, color)
            p.text(514 + 196 * side, y, f"{r[k]}/{r['n']}", 18, color, True, "middle")
        p.text(892, y, figures.num(r["dz"]) if r["dz"] is not None else "—", 18, anchor="middle")
        p.description += (
            f"{label}, {r['loss_ge_5']} lost and {r['gain_ge_5']} gained at least five points. "
        )
    yield p
    markers = fx.by(tables["Markers"], "dataset")
    p = figures.Panel(
        "Markers",
        "Are training markers linked to accuracy or the gain from mixing?",
        "Spearman correlations with future personal BACC and with the gain from a 25% external score.",
        note=f"* Holm p < 0.05 across {len(tables['Markers'])} tests. Consistency uses split-half cosine. Beta and mu measure lateralization.",
    )
    headers(p, [(0, "Dataset"), (360, "Personal BACC"), (788, "External mix − personal")])
    for j in range(6):
        x = 222 + 139 * j + 12 * (j // 3)
        p.text(x, 42, ("Consistency", "Beta", "Mu")[j % 3], 16, anchor="middle")
    for i, (s, rows) in enumerate(markers.items()):
        y = 75 + 39 * i
        p.text(0, y, f"{evidence.NAMES.get(s, 'Zhou')} (n={rows[0]['n']})", 16, figures.INK, True)
        for j in range(6):
            r = next(
                v
                for v in rows
                if v["outcome"] == ("centred", "mix_gain")[j // 3]
                and v["marker"] == fx.MARKERS[j % 3]
            )
            x = 222 + 139 * j + 12 * (j // 3)
            v = r["estimate"]
            if v is None:
                p.text(x, y, "—", 18, anchor="middle")
                continue
            p.box(x - 67, y - 17, 134, 34, "#E5F3F0" if v > 0 else "#F9EDE6")
            p.text(
                x,
                y,
                figures.num(v if abs(v) >= 0.005 else 0) + (" *" if r["p_holm"] < 0.05 else ""),
                18,
                figures.GREEN if v > 0 else figures.RUST,
                True,
                "middle",
            )
            p.description += f"{s} {r['contrast']} {v:.2f}. "
    yield p
    geometry = [
        (r["contrast"].replace("_", " "), r)
        for r in tables["Contrasts"]
        if r["dataset"] == "Combined" and r["block"] == "Hand geometry"
    ]
    if geometry:
        yield validation.effects(
            "Identity",
            "Is there both shared and individual hand information?",
            "Shared cosine uses a peer axis. Residual advantage compares own and peer cosines after removing a common axis.",
            "Future contrasts use second-half trials. Positive residual advantage favours the same participant.",
            geometry,
            "Cosine",
        )
    for block, title in [
        ("Components", "What remains after separating the peer axis?"),
        ("Projection", "Does dimensionality reduction improve BACC?"),
        ("full · 16 to 17", "How does the template affect full-space rotation?"),
        ("pca90 · 16 to 17", "How does the template affect PCA-space rotation?"),
    ]:
        rows = [
            (r["method"].replace("_", " "), dict(r, estimate=r["gain_pp"]))
            for r in combined
            if r["block"] == block and r["method"] != "centred"
        ]
        if rows:
            yield validation.effects(
                block,
                title,
                "Reference · centred personal decoder in the corresponding space.",
                "Paired BACC change. Holm correction within block. See Guide for the exact reference.",
                rows,
                "Change (pp)",
            )


def publish(output, tables, guide):
    panels = list(plots(tables))
    study = evidence.Study(output, {}, {}, {}, [], practice=tables)
    html = (
        page.HEAD.split("<body>")[0]
        + """<style>
        aside h2{margin-top:22px}td{overflow-wrap:anywhere}th{white-space:nowrap}td:first-child{min-width:7rem}
        @media print{aside{display:block;break-before:page;font-size:9pt}aside h2{margin:9px 0 5px}
        aside h2:last-of-type{break-before:page}tr,h3,h2{break-inside:avoid}h2,h3{break-after:avoid}
        td,th{padding:3px 5px}section{overflow:visible}aside section:last-child td:first-child{width:26%}}
        </style><body><main><header><small>HAND IMAGERY   /   OFFLINE REPLAY</small>
    <h1>Effect size and transfer across EEG sessions</h1>
    <p>Right vs left hand imagery  ·  7 sensors  ·  Beta log-covariance  ·  16 calibration trials  ·  Exploratory analysis</p>
    <nav><a href="#details">Rankings and methods</a> · <a href="Figures.pptx">Edit figures</a> · <a href="Results.xlsx">Private workbook</a></nav></header>"""
    )
    html += "".join(page.article(p, i) for i, p in enumerate(panels, 1))
    html += '<aside id="details"><h2>Paired comparisons</h2>'
    html += "<p>Rank ranges cover the central 95% of participant bootstrap draws. Gains and losses count people. Each block has a separate reference and eligible sample.</p>"
    for block, rows in fx.by(tables["Rankings"], "block").items():
        html += (
            f"<h3>{block} · {rows[0]['n']} people · {rows[0]['visits']} visits</h3>"
            + page.table(
                ["Rank", "Method", "BACC %", "Gain pp", "95% CI", "Gain ≥5", "Loss ≥5", "Holm p"],
                [
                    (
                        f"{r['rank']} [{r['rank_low']}–{r['rank_high']}]",
                        r["method"],
                        figures.num(r["bacc"]),
                        figures.num(r["gain_pp"]),
                        f"{r['lo']:.2f} to {r['hi']:.2f}"
                        if r["method"] != r["reference"]
                        else "Reference",
                        r["gain_ge_5"],
                        r["loss_ge_5"],
                        validation._p(r),
                    )
                    for r in rows
                ],
            )
        )
    html += "<h2>Direct comparisons</h2>" + page.table(
        ["Family", "Difference", "Unit", "Mean [95% CI]", "Holm p"],
        [
            (r["block"], r["contrast"], r["unit"], figures.interval(r), validation._p(r))
            for r in tables["Contrasts"]
            if r["dataset"] == "Combined" and r["estimate"] is not None
        ],
    )
    observed = [r for r in tables["By cohort"] if r["block"].startswith("Archive")]
    changes = []
    for site, items in fx.by(observed, "dataset").items():
        by_name = {r["method"]: r for r in items}
        changes.append(
            (
                evidence.NAMES.get(site, "Zhou"),
                by_name["pooled"]["n"],
                *[
                    figures.num(by_name[k]["gain_pp"]) if k in by_name else "—"
                    for k in ("variance", "external", "pooled", "rotation")
                ],
            )
        )
    html += "<h2>Mean change from the personal reference (pp)</h2>" + page.table(
        ["Dataset", "n", "Log variances", "External alone", "External mix", "Full rotation"],
        changes,
    )
    extra = [r for r in tables["By cohort"] if r["block"] == "Replication"]
    if extra:
        html += "<h2>Independent cohorts</h2>" + page.table(
            ["Dataset", "n", "Method", "BACC %", "Gain pp", "95% CI", "Holm p"],
            [
                (
                    r["dataset"],
                    r["n"],
                    r["method"],
                    figures.num(r["bacc"]),
                    figures.num(r["gain_pp"]),
                    f"{r['lo']:.2f} to {r['hi']:.2f}"
                    if r["method"] != r["reference"]
                    else "Reference",
                    validation._p(r),
                )
                for r in extra
            ],
        )
    methods = [
        (k, v)
        for k, v in guide.items()
        if k in GUIDE or k in NEW or k in ("Farabbi", "Replication")
    ]
    html += "<h2>Methods</h2>" + page.table(["Measure", "Definition"], methods) + page.END
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        (folder / "Study.html").write_text(html, encoding="utf-8")
        figures.slides(folder / "Figures.pptx", panels)
        workbook.write(
            folder / "Results.xlsx",
            study,
            guide=guide,
            shortcuts=[
                ("Effect sizes", "Rankings", "Paired performance and rank uncertainty"),
                ("Direct comparisons", "Contrasts", "Differences between strategies"),
                ("Physiology", "Markers", "Training markers and later outcomes"),
            ],
        )
        with ZipFile(folder / "report.zip", "w", compression=8) as z:
            for file in ("Study.html", "Results.xlsx", "Figures.pptx"):
                z.write(folder / file, file)
        with ZipFile(folder / "report.zip") as z:
            check(z.testzip() is None, "Output verification failed")
        (folder / "report.zip").replace(output)
    print(f"Saved · {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, default=Path("results/profiles-overnight.zip"))
    parser.add_argument("--report", type=Path, help="Matching longitudinal ZIP")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--archive-only", action="store_true", help="Rank completed analyses without checkpoints"
    )
    parser.add_argument("--farabbi", type=Path, help="Directory with 01.zip through 12.zip")
    parser.add_argument("--download", action="store_true", help="Download missing Farabbi ZIPs")
    parser.add_argument("--cohort", type=Path, help="Explicit visits.tsv directory")
    args = parser.parse_args()
    name = "templates-farabbi.zip" if args.farabbi else "templates.zip"
    output = args.output or Path("results") / ("effects.zip" if args.archive_only else name)
    try:
        check(not args.download or args.farabbi, "Specify --farabbi DIR for downloads")
        check(
            not (args.archive_only and (args.farabbi or args.cohort)),
            "Extra cohorts require replay",
        )
        check(
            output.suffix == ".zip" and not output.exists(), "Choose a new --output ending in .zip"
        )
        report, profile = read_profiles(args.profiles, args.report)
        tables = {}
        guide = dict(GUIDE)
        print(f"Ranking archived predictions · {report}")
        records = matching.read_export(report)
        archived(tables, profile, records)
        if not args.archive_only:
            data = recover(report.parent, records)
            if args.farabbi:
                try:
                    n = cohorts.append(cohorts.farabbi(args.farabbi, args.download), records, data)
                    guide["Farabbi"] = (
                        f"{n}/12 participants, S1 to S2 and S3. Four runs per day. Presumed MOABB LiveAmp order for unnamed EEG. Acquisition date or filename order. Provisional offline evidence."
                    )
                except (
                    ValueError,
                    OSError,
                    KeyError,
                    BadZipFile,
                    EOFError,
                    HTTPException,
                    RuntimeError,
                ) as exc:
                    guide["Farabbi"] = f"Excluded after {type(exc).__name__}. Check templates.log."
                    print(f"WARNING · Farabbi excluded · {exc}", flush=True)
            if args.cohort:
                cohorts.append(cohorts.manifest(args.cohort), records, data)
            if args.cohort or args.farabbi:
                guide["Replication"] = (
                    "New datasets remain separate in By cohort. Compare centred with log variances, the OpenBMI S1 classifier and the 25% mixture. No new dataset enters training for another."
                )
            templates.analyse(tables, records, data)
            guide.update(NEW)
        info = software()[0]
        guide.update(
            {
                k: info[k]
                for k in ("commit", "dirty", "replication_sha256", "code_sha256")
                if k in info
            }
        )
        guide["report_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
        guide.update({p.name: sha256(p.read_bytes()).hexdigest() for p in (args.profiles, report)})
        publish(output, tables, guide)
    except (ValueError, OSError, KeyError, BadZipFile, EOFError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
