"""One private archive, with editable figures and an index of cohort estimates."""

from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from ..paper import evidence, figures, page, validation, workbook
from . import recordings

NAMES = {**evidence.NAMES, "zhou": "Zhou"}
GUIDE = {
    "Scope": "Exploratory public EEG. Left and right refer to instructed targets. S1 in Stieger precedes an intervention or wait. MI-12 is analyzed separately.",
    "Timing": "Relative to the cue, baseline −1.5 to −0.5 s, early +0.75 to +1.75 s, task +2 to +3 s. Stieger task includes cursor feedback. Protocols differ.",
    "A · Power": "First-half C3/C4, dB = 10 log10(task / baseline), averaged equally over hands. Negative means suppression. Lateralization is ipsilateral minus contralateral. Mu 8–<13 Hz and beta 13–<30 Hz.",
    "A · Checks": "Split rank correlation and absolute single-measure ICC(A,1) use the source visit only. Peak bins are fixed from the first available pre-cue block. Laplacian, posterior, EMG or EOG checks depend on the montage.",
    "B · Axes": "In 28 beta log-covariance coordinates, first-half condition axes are scored by signed cross-products with second-half means. At most one axis for hands and three for four targets. Participation ratio includes noise.",
    "B · Transfer": "Personal balanced logistic regression trains on Stieger S5 or S1 elsewhere. Follow-up begins at S7 or S2. Subtract the mean of 16 unlabelled trials. Score hands from trial 17. Other targets may enter the prefix.",
    "B · Templates": "Peer direction averages the other source hand contrasts. External donors come from OpenBMI for Stieger and Stieger elsewhere. Intervals condition on fitted references. The personal residual excludes both compared people from the shared direction.",
    "C · Practice": "REML random intercepts and session slopes. Participant and visit fixed effects for within-person associations, participant means for between-person effects. Check group_adjusted and snr_adjusted per model.",
    "C · Outcomes": "PVC is mean percent valid correct across the last three horizontal runs, Stieger only. BACC averages the two hand recalls. Separation divides late centroid distance by the square root of mean within-hand total variance.",
    "C · Prediction": "Ridge predicts future personal mean BACC, holding out one participant at a time. Base uses source split BACC and both SNRs. Positive gain means smaller mean absolute error. Delete-one jackknife intervals.",
    "D · Probes": "Identical scaled logistic probes. Compare frozen UBM with random weights, beta and broadband covariance. Fine-tune only block 3 on source hands. Possible pretraining overlap in Stieger, OpenBMI and BCI IV 2a. Zhou exposure unknown.",
    "D · Physiology": "Linear CKA on late trials after removing each hand mean, minus its exact within-hand permutation expectation. Compare frozen and random separately for C4−C3, peak-to-peak EEG and auxiliary amplitude.",
    "Inference": "A, B and D average visits within people. Participant bootstrap 95% intervals, two-sided sign flips or rank permutations. C uses participant-clustered or jackknife intervals with ≥10 people. Holm within named families.",
    "Magnitude": "BACC in percent. Differences in percentage points (pp). D reports matched absolute means, median change, any loss and both tails at 10 pp. Blank cells indicate unavailable estimates. Keep individual data private.",
}


def labels(rows):
    return [(f"{NAMES[r['dataset']]}   n = {r['n']}", r) for r in rows]


def plots(tables):
    contrasts = tables["B Tests"]
    yield validation.effects(
        "Identity",
        "Does the hand contrast retain a personal component?",
        "Future contrast scored against the participant and peers after removing a shared direction.",
        "Positive values favour self. References exclude the pair. Intervals condition on the fitted references.",
        labels(r for r in contrasts if r["contrast"] == "residual_advantage"),
        "Self − peer cosine",
    )
    pvc = [
        r
        for r in tables["C Associations"]
        if r["outcome"] == "late_cursor_pct"
        and r["level"] == "Within"
        and r["analysis"] in ("All visits", "Clean first half")
    ]
    if pvc:
        rows = [
            (
                f"{'β' if r['marker'].startswith('beta') else 'μ'}   {'Primary' if r['analysis'] == 'All visits' else 'Clean'}   n = {r['n']}",
                r,
            )
            for r in pvc
        ]
        yield validation.effects(
            "Cursor",
            "Do changes in lateralization track cursor control?",
            "Stieger. Earlier C3/C4 lateralization and later valid cursor accuracy within the same visit.",
            "Slopes adjust for participant, session and SNR. Clean omits flagged trials from the EEG measure.",
            rows,
            "Cursor accuracy (pp/dB)",
        )
    for size in ("tiny", "xtiny"):
        rows = labels(
            r
            for r in tables.get("D Comparisons", [])
            if r["size"] == size and r["reference"] == "Random"
        )
        if rows:
            name = "Tiny" if size == "tiny" else "XTiny"
            yield validation.effects(
                name,
                f"Do loaded UBM {name} weights improve hand decoding?",
                "Frozen minus random weights. Same architecture, training visit, probe and future trials.",
                "Positive values favour loaded weights. Pretraining exposure is uncertain. See D Settings for provenance.",
                rows,
                "BACC gain (pp)",
            )
    for axis in (2, 3):
        rows = labels(
            dict(
                r,
                **{
                    k: r[k] * 1000 if r[k] is not None else None
                    for k in ("lo", "hi", "estimate")
                },
            )
            for r in contrasts
            if r.get("phase") == "Task" and r["contrast"] == f"cv_{axis}"
        )
        if rows:
            yield validation.effects(
                f"Axis-{axis}",
                f"Does condition axis {axis} reproduce across blocks?",
                "Four targets. Signed held-out variance on the axis fitted to the first half.",
                "Stieger uses only 2D control. Target direction, feedback and task conditions differ across datasets.",
                rows,
                "Projection (×10⁻³ log²)",
            )
    for band in ("mu", "beta"):
        rows = labels(r for r in tables["A Power"] if r["contrast"] == band + "_db")
        yield validation.effects(
            band,
            f"Is {band} modulation lateralized during hand imagery?",
            "Ipsilateral minus contralateral change from pre-cue baseline. One mean per participant.",
            "See A Power for each side and A Repeatability for agreement across trial blocks.",
            rows,
            "Lateralization (dB)",
        )
    yield validation.effects(
        "Calibration",
        "Does unlabelled centring improve decoding?",
        "Subtract the first 16 target trials or keep the training origin. Both tests start at trial 17.",
        "Personal logistic regression with 28 beta log-covariance coordinates.",
        labels(r for r in contrasts if r["contrast"] == "bacc"),
        "BACC gain (pp)",
    )
    yield validation.effects(
        "Forecast",
        "Can EEG consistency improve the BACC forecast?",
        "Change in held-out absolute error after adding split-half cosine to source BACC and SNR.",
        "Positive values indicate smaller prediction errors. The decoder is unchanged.",
        labels(r for r in tables["C Prediction"] if r["model"] == "Agreement"),
        "Error reduction (pp)",
    )


def coverage(tables):
    for site in recordings.SOURCES:
        data = [r for r in tables["Visits"] if r["dataset"] == site]
        future = [r for r in data if r.get("bacc") is not None]
        yield {
            "dataset": site,
            "participants": len({r["participant"] for r in data}),
            "visits": len(data),
            "replay_participants": len({r["participant"] for r in future}),
            "replay_visits": len(future),
        }


def publish(folder, tables, status, complete=False):
    path = folder / "extensive-partial.zip"
    summary = list(coverage(tables))
    state = " · ".join(f"{k.upper()} {v}" for k, v in status.items())
    if (
        not any(
            r["group_adjusted"] for r in tables["C Curves"] if r["dataset"] == "stieger"
        )
        and summary[0]["visits"]
    ):
        state += " · Stieger curves unadjusted for intervention group"
    # The stage manifest sorts keys for hashing. Restore scientific reading order.
    first = (
        "dataset",
        "participant",
        "session",
        "size",
        "task",
        "phase",
        "model",
        "contrast",
        "reference",
        "outcome",
        "level",
        "marker",
        "analysis",
        "term",
        "n",
        "unit",
        "estimate",
        "lo",
        "hi",
        "p_holm",
        "status",
    )
    tables = {
        name: [{**{k: r[k] for k in first if k in r}, **r} for r in rows]
        for name, rows in tables.items()
    }
    tables = {
        "Cohorts": summary,
        "Run": [{"model": k, "status": v} for k, v in status.items()],
        **tables,
    }
    panels = list(plots(tables))
    html = (
        page.HEAD.split("<body>")[0]
        + f"""<body><main><header>
    <small>EXPLORATORY EEG / PUBLIC COHORTS</small>
    <h1>Hand imagery across sessions</h1><p>{escape(state)}</p>
    <nav><a href="#methods">Cohorts and methods</a> · <a href="Results.xlsx">Private workbook</a> ·
    <a href="Figures.pptx">Editable figures</a></nav></header>"""
    )
    html += "".join(page.article(p, i) for i, p in enumerate(panels, 1))
    html += '<aside id="methods"><h2>Coverage and analysis</h2>'
    html += page.table(
        ["Dataset", "People", "Visits", "People in replay", "Future visits"],
        [list(r.values()) for r in summary],
    )
    gains = [
        r
        for r in tables.get("D Comparisons", [])
        if r["reference"] == "Random" and r["n"]
    ]
    if gains:
        html += "<h3>Frozen and random weights on matched trials</h3>"
        html += page.table(
            [
                "Dataset",
                "Size",
                "People",
                "Frozen %",
                "Random %",
                "Median Δ pp",
                "Any loss %",
                "Gain ≥10 pp %",
            ],
            [
                [
                    NAMES[r["dataset"]],
                    r["size"],
                    r["n"],
                    *(
                        figures.num(r[k], 1)
                        for k in (
                            "mean",
                            "reference_mean",
                            "median",
                            "harmed_pct",
                            "gain_10pp_pct",
                        )
                    ),
                ]
                for r in gains
            ],
        )
    html += page.table(["Method", "Definition"], GUIDE.items()) + page.END
    bundle(
        path,
        tables,
        panels,
        html,
        GUIDE,
        shortcuts=[
            ("A   Physiology", "A Power", "ERD/ERS by hemisphere"),
            ("B   Representation", "B Tests", "Condition axes and transfer"),
            ("C   Practice", "C Associations", "Within and between participants"),
            ("C   Forecast", "C Prediction", "Held-out error"),
            (
                "D   Foundation models",
                "D Comparisons",
                "Paired benefits and losses",
            ),
        ],
    )
    if complete:
        path = path.replace(folder / "extensive.zip")
    print(f"Saved · {path}", flush=True)


def bundle(path, tables, panels, html, guide, shortcuts):
    """Publish the same three editable outputs atomically for both studies."""
    with TemporaryDirectory(dir=path.parent) as tmp:
        root = Path(tmp)
        (root / "Study.html").write_text(html, encoding="utf-8")
        figures.slides(root / "Figures.pptx", panels)
        study = evidence.Study(path, {}, {}, {}, [], practice=tables)
        workbook.write(
            root / "Results.xlsx",
            study,
            guide=guide,
            shortcuts=shortcuts,
        )
        with ZipFile(root / "archive.zip", "w", compression=ZIP_DEFLATED) as z:
            for name in ("Study.html", "Figures.pptx", "Results.xlsx"):
                z.write(root / name, name)
        (root / "archive.zip").replace(path)
