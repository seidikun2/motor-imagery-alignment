"""One question per editable panel. Keep trial and archive evidence distinct."""

from math import ceil

import pandas as pd

from ..paper import figures as fig
from ..paper import page
from . import balanced, recordings, report

QUESTIONS = {
    "self_cos": (
        "Is the hand contrast stable within a person?",
        "within-person stability",
    ),
    "shared_cos": ("Is the hand contrast shared across people?", "similarity to peers"),
    "residual_advantage": (
        "Does a personal component remain?",
        "the personal component",
    ),
}
GUIDE = {
    "Scope": "Exploratory reanalysis of public EEG. MI-12 is analyzed separately. Stieger S5 to S7–11, OpenBMI and BCI IV 2a S1 to S2, Zhou S1 to S2–7. Only available visits enter each mean.",
    "Hand contrast": "Unit vector from the left to the right task centroid. Seven channels, 28 beta log-covariance coordinates at the identity, +2 to +3 s after cue. Stieger includes cursor feedback.",
    "Stability": "Cosine of the future direction with the same person's source direction. A shared response can also produce stability.",
    "Sharing": "Cosine with the normalized mean source direction of all other eligible people in the same dataset. No follow-up features enter the reference.",
    "Personal component": "Self minus peer cosine after projecting out the mean source direction of the remaining people. Exclude both people from each reference and average over peers.",
    "Source marker": "First-half C3/C4 Laplacian beta lateralization. Ipsilateral minus contralateral change in dB relative to −1.5 to −0.5 s, 13 to <30 Hz. A positive value can also reflect ipsilateral enhancement.",
    "Quality": "Adjust separately at source and follow-up for pre-cue beta power above fitted background, first-half artifact percentage and harmonic mean of retained counts per hand over the visit.",
    "Sensitivity": "Add one measure at a time. Median EEG peak-to-peak amplitude, auxiliary RMS (OpenBMI EMG or available EOG), split-half contrast agreement or source split BACC.",
    "Interpretation": "Original split-half agreement shares trials with the contrast and may reflect motor physiology. Attenuation cannot identify an artifact. Follow-up controls make this an offline association.",
    "Archive": "Use all source trials and second-half follow-ups from the original study. Average later visits within each person before ranking. Analyze each dataset separately.",
    "Associations": "Partial Spearman correlations on complete rows. Rank both variables and controls, remove linear control effects and correlate residuals. Unadjusted uses the same rows within each model.",
    "Uncertainty": "Approximate two-sided Freedman–Lane tests on marker ranks with 49,999 permutations. Pointwise 95% delete-one jackknife intervals on Fisher z. Associations condition on the fitted references.",
    "Small samples": "Report associations descriptively below 10 participants or 6 residual degrees of freedom. Empty cells indicate unavailable estimates or tests.",
    "Multiplicity": "Holm over 3 outcomes × 4 datasets per design and model, including unavailable tests. Separate sensitivity families are exploratory. Each person contributes once.",
}
TRIAL_GUIDE = {
    "Same visits": "Recompute the original contrasts using exactly the participants, visits and source donors eligible for the balanced analysis. The difference includes both block choice and trial selection.",
    "Paired change": "Balanced minus original on matched visits. Delete the same person in both estimates and refit both references for each interval. Figure p values test the displayed estimates against zero.",
    "Balanced": f"Second half of each visit only, disjoint from the source marker. Sample {balanced.PER_HAND} trials per hand without replacement in each of {balanced.REPEATS} draws. Average cosines over draws and visits.",
    "Amplitude cut": f"Exclude late trials above {balanced.LIMIT_UV} µV peak-to-peak across either window. The original flat-channel flag is unavailable per trial. The visit artifact percentage includes flat channels.",
    "Geometry tests": "Reverse follow-up hand labels together within person for stability. For sharing, reverse source and follow-ups together per person and rebuild all references. This preserves own stability.",
    "Reference uncertainty": "Two-sided label reversals are exact when feasible. Otherwise use 49,999 draws for stability and 9,999 for sharing. Both use the same participant signs across all trial draws.",
    "Geometry intervals": "Delete one participant as both recipient and donor. Pointwise 95% jackknife intervals and the two-sided jackknife t test for the personal component require at least 10 people. Holm across 12 tests per design.",
}


def number(x):
    return "—" if x is None or pd.isna(x) else fig.num(x)


def probability(r):
    if r.get("p_holm") is None:
        return "—"
    return fig.pvalue(r).removeprefix("= ")


def panel(tables, key, design, *, means=False):
    """Use one signed scale across datasets and show pointwise uncertainty."""
    question, label = QUESTIONS[key]
    if means:
        rows = [r for r in tables["Geometry"] if r["outcome"] == key]
        before = {
            r["dataset"]: r["estimate"] for r in rows if r["design"] == "Same visits"
        }
        note = f"Matched visits · Second half · Peak-to-peak ≤{balanced.LIMIT_UV} µV · {balanced.PER_HAND} trials per hand · {balanced.REPEATS} draws"
        caption = {
            "self_cos": "Mean cosine between source and follow-up. The test reverses hand labels at follow-up.",
            "shared_cos": "Mean cosine with the peer reference. The test preserves each person’s stability.",
            "residual_advantage": "Mean self minus peer cosine after removing the shared direction estimated without either person.",
        }[key]
        heading = (
            "Balanced Δ cosine" if key == "residual_advantage" else "Balanced cosine"
        )
    else:
        rows = [
            r
            for r in tables["Associations"]
            if r["outcome"] == key and r["model"] == "Quality"
        ]
        question = f"Is source β lateralization related to {label}?"
        note = f"{design} · Participant ranks adjusted for beta SNR, artifacts and hand counts at both visits."
        caption = (
            "A positive correlation links greater lateralization to a larger future "
            + ("self advantage." if key == "residual_advantage" else "cosine.")
        )
        heading = "Partial Spearman ρ"
    rows = {r["dataset"]: r for r in rows if r["design"] == design}
    name = ("geometry-" if means else "beta-") + key
    p = fig.Panel(name, question, caption, note=note)
    for x, title, anchor in (
        (2, "Dataset", "start"),
        (132, "n", "end"),
        (199, "Original" if means else "Raw ρ", "middle"),
        (451, heading, "middle"),
        (778, "Estimate [95% CI]", "middle"),
        (994, "Holm p", "end"),
    ):
        p.text(x, 13, title, 16, fig.MUTED, True, anchor)
    p.line(0, 29, 1000, 29)

    # A difference of cosines can exceed one. Never crop jackknife intervals.
    extent = max(
        [1]
        + [
            abs(r[k])
            for r in rows.values()
            for k in ("estimate", "lo", "hi")
            if r[k] is not None
        ]
    )
    limit = ceil(extent)

    def coord(value):
        return 451 + 185 * value / limit

    for tick in [-limit, -limit / 2, 0, limit / 2, limit]:
        x = coord(tick)
        p.line(x, 34, x, 193, fig.MUTED if not tick else fig.GRID)
        p.text(x, 209, str(tick).replace("-", "−"), 14, fig.MUTED, anchor="middle")
    descriptions = []
    for i, site in enumerate(recordings.SOURCES):
        y = 51 + 40 * i
        r = rows.get(site)
        p.text(2, y, report.NAMES[site], 17, bold=True)
        if r is None:
            p.text(778, y, "Unavailable", 16, fig.MUTED, anchor="middle")
            continue
        p.text(132, y, r["n"], 16, anchor="end")
        raw = number(before[site] if means else r["unadjusted"])
        p.text(199, y, raw, 17, anchor="middle")
        value = r["estimate"]
        result = number(value)
        color = fig.GREEN if means else fig.BLUE
        if r["lo"] is not None:
            result = fig.interval(r)
            p.line(coord(r["lo"]), y, coord(r["hi"]), y, color, 3)
        if value is not None:
            p.box(coord(value) - 6, y - 6, 12, 12, color, True)
        p.text(778, y, result, 17, anchor="middle")
        p.text(994, y, probability(r), 17, anchor="end")
        descriptions.append(
            f"{report.NAMES[site]}, n = {r['n']}, original {raw}, estimate {result}, Holm p {probability(r)}."
        )
    p.description = " ".join([question, note, *descriptions])
    return p


def publish(path, tables, *, summary):
    has_geometry = bool(tables["Geometry"])
    panels = (
        [panel(tables, k, "Balanced", means=True) for k in QUESTIONS]
        if has_geometry
        else []
    )
    design = "Balanced" if has_geometry else "Archive"
    panels.extend(panel(tables, k, design) for k in QUESTIONS)
    text = "Archive only. Trial-level balancing and reference tests require the local cache."
    if not summary:
        text = "No cohort had three eligible participants. Only archive associations are shown."
        if has_geometry:
            text = "Figures 1–3 compare mean cosines before and after amplitude screening and balancing on matched visits. Figures S1–S3 adjust the associations with β lateralization for signal quality."
    guide = GUIDE if summary else {**GUIDE, **TRIAL_GUIDE}
    html = (
        page.HEAD.split("<body>")[0]
        + f"""<body><main><header>
    <small>EXPLORATORY EEG / PUBLIC COHORTS</small><h1>Hand representations and signal quality</h1>
    <p>{text}</p><nav><a href="#methods">Coverage and controls</a> ·
    <a href="Results.xlsx">Private workbook</a> · <a href="Figures.pptx">Editable figures</a></nav></header>"""
    )
    html += "".join(page.article(p, i) for i, p in enumerate(panels, 1))
    html += '<aside id="methods"><h2>Coverage and original mean cosines</h2>'
    html += page.table(
        [
            "Dataset",
            "People",
            "Later visits",
            "Balanced people",
            "Balanced visits",
            "Self",
            "Peers",
            "Personal Δ",
        ],
        [
            [
                report.NAMES[r["dataset"]],
                r["people"],
                r["visits"],
                *(
                    "—" if r[k] is None else r[k]
                    for k in ("balanced_n", "balanced_visits")
                ),
                *(number(r[k]) for k in QUESTIONS),
            ]
            for r in tables["Cohorts"]
        ],
    )
    if has_geometry:
        html += "<h3>Paired change after trial selection on matched visits</h3>"
        html += page.table(
            ["Dataset", "Outcome", "n", "Original", "Balanced", "Change", "95% CI"],
            [
                [
                    report.NAMES[r["dataset"]],
                    QUESTIONS[r["outcome"]][1],
                    r["n"],
                    number(r["estimate"] - r["change"]),
                    number(r["estimate"]),
                    number(r["change"]),
                    f"[{number(r['change_lo'])}, {number(r['change_hi'])}]"
                    if "change_lo" in r
                    else "—",
                ]
                for r in tables["Geometry"]
                if r["design"] == "Balanced"
            ],
        )
        html += "<p>Change combines the later source block, amplitude screening and equal trial counts. A small change alone cannot establish equivalence.</p>"
    html += (
        "<h3>Source β lateralization and future geometry in the original sample</h3>"
    )
    rows = {
        (r["dataset"], r["outcome"], r["model"]): r
        for r in tables["Associations"]
        if r["design"] == "Archive"
    }
    html += page.table(
        [
            "Dataset",
            "Outcome",
            "n",
            "Raw ρ",
            "Quality ρ",
            "Holm p",
            "n with agreement",
            "+ Agreement ρ",
            "Holm p",
        ],
        [
            [
                report.NAMES[site],
                QUESTIONS[key][1],
                r["n"],
                number(r["unadjusted"]),
                number(r["estimate"]),
                probability(r),
                extra["n"],
                number(extra["estimate"]),
                probability(extra),
            ]
            for (site, key, model), r in rows.items()
            if model == "Quality"
            for extra in [rows[site, key, "Quality + agreement"]]
        ],
    )
    html += (
        f"<p>{GUIDE['Interpretation']}</p>"
        + page.table(["Method", "Definition"], guide.items())
        + page.END
    )
    cleaned = {
        name: [{k: None if pd.isna(v) else v for k, v in row.items()} for row in rows]
        for name, rows in tables.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    links = [
        ("Source β", "Associations", "Rank correlations and quality controls"),
        ("Hand contrasts", "Geometry", "Stability, sharing and the personal component"),
        ("Coverage", "Cohorts", "Participants and visits"),
        ("Trial selection", "Eligibility", "Amplitude exclusions and hand counts"),
    ]
    report.bundle(
        path, cleaned, panels, html, guide, [s for s in links if tables[s[1]]]
    )
