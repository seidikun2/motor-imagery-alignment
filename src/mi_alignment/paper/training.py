"""One private report for matched task phases, practice and donor selection."""

from pathlib import Path

import numpy as np

from ..replication import controls, periods, practice, software
from . import page
from . import validation as plots
from .evidence import NAMES, Study
from .figures import BLUE, GREEN, GRID, INK, MUTED, RUST, Panel, interval, num, pvalue

GUIDE = {
    "Cohort": "One row per participant, phase and visit in Visits. IDs repeat across datasets. Missing values are unavailable. Keep this workbook private.",
    "Timing": "Early = +0.75 to +1.75 s. Late = +2 to +3 s. Only Stieger late is cursor control. Both use identical eligible trials. Times are relative to the cue.",
    "Coverage": "All recorded attempts precede selection. retained_hit_pct uses retained valid outcomes. cursor_hits / cursor_valid gives the corresponding all-trial fraction.",
    "Physiology": "Ipsilateral minus contralateral ERD/ERS in dB. Reference = −1.5 to −0.5 s. Early runs are the training half within either phase.",
    "Geometry": "block_cosine compares hand contrasts across halves. source_cosine compares visits. peer_cosine averages comparisons with other people at the source visit.",
    "Distribution": "hand_distance is the distance between class means. center_shift tracks their midpoint. within_hand_variance averages total feature variance across hands.",
    "Identity": "Tests compares the same people at both visits. own and peer are mean same-person and off-diagonal cosines. Visits uses all available prior peers.",
    "BACC (%)": "personal trains on the first half, tests the second. shared and selected use other datasets and test trials 17 onward. source trains on the prior visit.",
    "Matched scores": "Mixes and personal_matched use a common test set. Second half in S1, trials 17 onward later. The first 16 trials set the decision intercept without labels.",
    "Selection": "Candidate donors meet BACC > 50% and beta lateralization > 0 dB in donor S1 and rank in the top quartile by summed ranks. At least three are required.",
    "Change": "Changes subtract the source visit from the target. target_ fields are levels at the target. Follow-ups are averaged within person before inference.",
    "Tests": "pp = percentage points. rho = Spearman correlation. cos = cosine. Pointwise bootstrap limits and two-sided Holm-adjusted tests within named families.",
}
EXTRA_GUIDE = {
    "Context": "Exploratory S5 to mean follow-up differences. Block cosine and hand distance use both halves of each visit. All attempts includes missing outcomes in the denominator.",
    "Sensitivity": "Spearman rho for early beta vs. late cursor changes. Available uses all available follow-ups. Common requires S7, S9 and S11. Exploratory intervals only.",
    "Prediction": "Mean absolute error in percentage points. Gains subtract the augmented error from the named comparator. Resample people and refit each model.",
    "Forecasts": "Current = first three runs. Observed = last three runs. Predict the latter from S5 plus fitted change, excluding the recipient from training.",
    "Controls": "Post hoc BACC differences. Full minus log variance, all donors minus personal, selected minus mean of random pools. Separate Holm family per contrast.",
    "Pools": "Each random draw uses the same donor count as selection. Quantiles describe the random-pool distribution. Scores uses a single average per person.",
}
EXTRA_SHORTCUTS = [
    ("Q1   Individual persistence", "Tests", "Same person vs. peers"),
    ("Q2   Cursor and EEG", "Changes", "Within-person changes"),
    ("Q3   Transfer", "Scores", "Matched personal and pooled models"),
    ("Prediction", "Prediction", "Error and differences between models"),
    ("Control tests", "Controls", "Three separate exploratory families"),
]
SHORTCUTS = [
    ("Q1   Task timing", "Tests", "Late minus early BACC"),
    ("Q2   Trajectories", "Changes", "Paired changes within each person"),
    ("Q3   Reference selection", "Visits", "Donor criteria and matched models"),
    ("Trial selection", "Coverage", "Availability and early termination"),
]


def run(root, native, cache, validation, *, robustness=False):
    if not root.is_dir() or not native.is_dir():
        raise ValueError("Both input directories are required")
    data, coverage = periods.load(root, native, cache, validation)
    records = practice.prepare(data, coverage, validation)
    tables = practice.summarize(records, coverage, validation)
    if robustness:
        controls.run(records, data, tables)
    info, versions = software()
    tables["Protocol"] = [
        dict(
            **info,
            validation=validation,
            robustness=robustness,
            python=versions[1],
            weight=practice.WEIGHT,
            sensors=" ".join(periods.readers.COMMON),
            calibration=periods.replay.K,
            early_s=periods.WINDOWS["early"],
            late_s=periods.WINDOWS["late"],
            length_s=1,
        )
    ]
    return Study(Path(), info, {}, {}, [], practice=tables)


def _number(value):
    return num(value) if value is not None else "—"


def _effect(row):
    return interval(row) if row.get("lo") is not None else "Unavailable"


def _p(row):
    return pvalue(row).removeprefix("= ") if row.get("p_holm") is not None else "—"


def _paired(tables, donors=False):
    if donors:
        key = "donors"
        panel = Panel(
            "Donors",
            "Does donor selection improve first-visit decoding?",
            "Both models use 75% personal weight. Only the donors supplying the remaining 25% change.",
            note="Late period. Same test trials and calibration. Candidate minus all-donor mixture in percentage points.",
        )
        first, second = "neutral_mix_bacc", "candidate_mix_bacc"
        title = "All → selected"
    else:
        key = "phase"
        panel = Panel(
            "Timing",
            "When is the instructed hand easier to decode in the first visit?",
            "Stieger enters cursor control at +2 s. OpenBMI and BCI IV 2a continue instructed imagery.",
            note="Personal models. Train on the first half, score the second half. Late minus early in percentage points on matched trials.",
        )
        first = second = "personal_bacc"
        title = "Early → late"
    tests = [r for r in tables["Tests"] if r["family"] == key]
    limit = max(
        [5]
        + [
            5 * np.ceil(abs(r[k]) / 5)
            for r in tests
            for k in ("lo", "hi")
            if r.get(k) is not None
        ]
    )
    for x, label in [
        (225, title + " (%)"),
        (510, "Difference (pp)"),
        (782, "Mean [95% CI]"),
        (948, "Holm p"),
    ]:
        panel.text(x, 13, label, 17, INK, True, "middle")
    panel.text(0, 13, "Dataset", 17, INK, True)
    for t in (-1, 0, 1):
        x = 510 + t * 146
        panel.line(x, 48, x, 212, MUTED if not t else GRID)
        panel.text(x, 36, num(t * limit, 0), 15, MUTED, False, "middle")
    for j, test in enumerate(tests):
        site = test["dataset"]
        rows = {
            (r["participant"], r["phase"]): r
            for r in tables["Visits"]
            if r["dataset"] == site and r["session"] == 1
        }
        pairs = [
            (rows[p, "late" if donors else "early"].get(first), r.get(second))
            for (p, k), r in rows.items()
            if k == "late"
        ]
        values = [a for a in pairs if None not in a]
        y = 73 + j * 56
        panel.text(0, y, NAMES[site], 18, INK, True)
        panel.text(0, y + 19, f"n = {len(values)}", 15, MUTED)
        label = " → ".join(num(v) for v in np.mean(values, axis=0)) if values else "—"
        panel.text(225, y, label, 18, INK, False, "middle")
        if test["lo"] is not None:
            a, b, c = (510 + test[k] * 146 / limit for k in ("lo", "hi", "estimate"))
            color = GREEN if c >= 510 else RUST
            panel.line(a, y, b, y, color, 3)
            panel.box(c - 6, y - 6, 12, 12, color, True)
        panel.text(782, y, _effect(test), 17, INK, False, "middle")
        panel.text(948, y, _p(test), 16, MUTED, False, "middle")
        panel.description += (
            f"{NAMES[site]} {label}. Difference {_effect(test)} pp, Holm p {_p(test)}. "
        )
    return panel


def _change(tables, period, *, ordered=False):
    panel = Panel(
        "Changes",
        "Which changes track later cursor accuracy?",
        "Each column represents one person. Increases and decreases are descriptive, without assigning learning types.",
        note="Early-run C3/C4 lateralization and cross-block cosine vs. late-run accuracy. Spearman ρ and pointwise 95% CI.",
    )
    tests = {r["contrast"]: r for r in tables["Tests"] if r["period"] == period}
    group = [
        r for r in tables["Changes"] if r["period"] == period and r["phase"] == "late"
    ]
    if ordered:
        group.sort(
            key=lambda r: (r.get("late_cursor_pct") is None, r.get("late_cursor_pct"))
        )
        panel.caption = "Each column represents one person, ordered by change in cursor performance. Follow-ups are averaged within person."
        panel.question = "Which EEG changes track changes in cursor performance?"
    panel.text(0, 13, period, 18, INK, True)
    panel.text(
        400,
        13,
        f"Changes across participants  (n = {len(group)})",
        17,
        INK,
        True,
        "middle",
    )
    panel.text(778, 13, "ρ [95% CI]", 17, INK, True, "middle")
    panel.text(946, 13, "Holm p", 17, INK, True, "middle")
    dx = 455 / max(1, len(group))
    for j, (key, label) in enumerate(
        zip(
            ("late_cursor_pct", *practice.MARKERS),
            ("Cursor", "Mu", "Beta", "Block cosine"),
            strict=True,
        )
    ):
        y = 52 + 40 * j
        panel.text(0, y, label, 18, INK, True)
        values = [r[key] for r in group]
        limit = max([1e-10] + [abs(v) for v in values if v is not None])
        for i, v in enumerate(values):
            x = 175 + i * dx
            if v is None:
                panel.box(x, y - 11, dx - 0.5, 22, GRID)
            else:
                h = v * 16 / limit
                panel.box(
                    x,
                    y - max(h, 0),
                    dx - 0.5,
                    max(abs(h), 0.6),
                    GREEN if h >= 0 else RUST,
                )
        panel.line(175, y, 630, y, MUTED, 0.65)
        if j:
            r = tests[key]
            panel.text(778, y, _effect(r), 17, BLUE, True, "middle")
            panel.text(946, y, _p(r), 16, MUTED, False, "middle")
            panel.description += (
                f"{label} vs. cursor, n = {r['n']}, rho {_effect(r)}, Holm p {_p(r)}. "
            )
    panel.text(
        175,
        209,
        "Above zero = increase     Below zero = decrease     Each row has its own scale",
        15,
        MUTED,
    )
    return panel


def panels(tables):
    result = [_paired(tables), _change(tables, "S3–S5"), _paired(tables, True)]
    if "Controls" in tables:
        return [
            plots.identity(tables),
            _change(tables, "S5–follow-up", ordered=True),
            plots.transfer(tables),
            *plots.supplementary(tables),
            *result,
        ]
    if tables["Protocol"][0]["validation"]:
        result.append(_change(tables, "S5–follow-up"))
    return result


def write(path, tables, plots):
    doc = page.HEAD.split("<body>")[0].replace(
        "Transfer and motor physiology", "Timing and practice"
    )
    doc += """<body><main><header><small>HAND MOTOR IMAGERY   /   MATCHED TRIALS</small>
    <h1>Task timing, practice and donor selection</h1>
    <p>Early +0.75 to +1.75 s · Late +2 to +3 s · Beta log-covariance · Offline replay</p>
    <nav><a href="#details">Methods and results</a> · <a href="Figures.pptx">Edit figures</a> ·
    <a href="Results.xlsx">Private workbook</a></nav></header>"""
    if "Controls" in tables:
        doc = doc.replace(
            "Task timing, practice and donor selection",
            "Individual patterns, motor physiology and transfer",
        ).replace(
            "Early +0.75 to +1.75 s · Late +2 to +3 s",
            "Stieger, OpenBMI and BCI IV 2a · Late +2 to +3 s",
        )
    doc += "".join(page.article(p, i) for i, p in enumerate(plots[:3], 1))
    doc += """<footer>BACC = mean of left and right recall. Chance = 50%. Intervals use participant bootstraps.
    Holm adjustment applies within each family. Short Stieger trials cannot contribute a full second of control.
    The controller and visual feedback can both affect EEG.</footer>
    <aside id="details"><h2>Numerical results and methods</h2>"""
    if "Controls" in tables:
        doc += "<h3>Temporal validation · Post hoc checks</h3><p>S5 weights stay fixed across S7–S11. These follow-ups have already been inspected. The new comparisons are exploratory.</p>"
        doc += "".join(page.article(p, i) for i, p in enumerate(plots[3:], 4))
        doc += "<h3>Reference sensitivity</h3><p>Changes in central beta and late-run cursor performance. Common requires S7, S9 and S11. Available includes every recorded follow-up.</p>"
        doc += page.table(
            ["Contrast", "n", "Spearman ρ [95% CI]"],
            [[r["period"], r["n"], _effect(r)] for r in tables["Sensitivity"]],
        )
        if tables["Prediction"]:
            doc += "<h3>Prediction error</h3><p>Gains subtract the cursor plus beta error from current early performance or from the cursor change model. Other people’s S3–S5 changes train both models. Bootstrap draws refit both models.</p>"
            doc += page.table(
                [
                    "Model or contrast",
                    "People",
                    "Visits",
                    "Error or gain [95% CI] (pp)",
                ],
                [
                    [r["model"], r["n"], r["visits"], _effect(r)]
                    for r in tables["Prediction"]
                ],
            )
        doc += "<h3>Control definitions</h3><p>Recover seven log variances from the covariance matrix and refit the same personal decoder. Compare the all-donor mixture with personal decoding. Compare the candidate mixture with 10,000 random pools of equal size shared across recipients per draw. See Scores and Pools for matched accuracies and pool distributions.</p>"
        doc += "<h3>Original comparisons</h3>"
    elif len(plots) > 3:
        doc += (
            "<h3>Temporal validation · S5 reference and available S7–S11 visits</h3>"
            + page.article(plots[3], 4)
        )
        doc += "<p>S5 weights stay fixed across follow-ups. Changes use the mean available follow-up per participant. Selective return may influence results.</p>"
    doc += page.table(
        ["Dataset", "Period", "Contrast", "n", "Estimate [95% CI]", "Unit", "Holm p"],
        [
            [
                NAMES[r["dataset"]],
                r["period"],
                r["contrast"].replace("_", " "),
                r["n"],
                _effect(r),
                r["unit"],
                _p(r),
            ]
            for r in tables["Tests"]
        ],
    )
    doc += """<details open><summary>Which trials remained?</summary>
    <p>Each retained attempt contributes both windows. Stieger horizontal trials must last to +3 s. Success never selects trials.
    Faster trials can be missing systematically. Compare valid hit rates before and after selection. The separate behavioral endpoint averages runs before EEG selection.</p>"""
    summary = []
    for site, day in sorted({(r["dataset"], r["session"]) for r in tables["Coverage"]}):
        rows = [
            r
            for r in tables["Coverage"]
            if r["dataset"] == site and r["session"] == day and r.get("recorded")
        ]
        if not rows:
            continue

        def total(k, rows=rows):
            return sum(r.get(k, 0) for r in rows)

        def rate(a, b, total=total):
            return num(100 * total(a) / total(b)) if total(b) else "—"

        summary.append(
            [
                NAMES[site],
                day,
                len(rows),
                total("recorded"),
                total("retained"),
                rate("retained", "recorded"),
                rate("cursor_hits", "cursor_valid"),
                rate("retained_hits", "retained_valid"),
            ]
        )
    doc += page.table(
        [
            "Dataset",
            "Visit",
            "Files",
            "Trials",
            "Retained",
            "Coverage (%)",
            "All hits (%)",
            "Retained hits (%)",
        ],
        summary,
    )
    doc += """</details><details><summary>Geometry and reference selection</summary>
    <p>Contrasts are mean right minus mean left in fixed log-covariance coordinates at seven common sensors.
    Positive cosines indicate similar orientations. Only score offsets use the first 16 unlabeled trials.
    The original features and all physiological markers stay unchanged. A match to a reference is not an improvement criterion.</p>
    <p>OpenBMI supplies donors for Stieger and 2a. Stieger supplies donors for OpenBMI.
    Candidate donors rank in the upper quartile of the sum of ranks for personal BACC and C3/C4 beta lateralization
    in the first visit, with BACC above 50% and positive lateralization. At least three candidates and a larger neutral pool are required.
    Each model combines a personal direction with the donor mean. This exploratory rule cannot establish expertise.</p>"""
    doc += page.table(
        [
            "Dataset",
            "Visits",
            "Paired n",
            "Own cosine",
            "Peer cosine",
            "Difference [95% CI]",
            "Holm p",
        ],
        [
            [
                NAMES[r["dataset"]],
                r["period"],
                r["n"],
                _number(r.get("own")),
                _number(r.get("peer")),
                _effect(r),
                _p(r),
            ]
            for r in tables["Tests"]
            if r["test"] == "identity_permutation"
        ],
    )
    doc += """<p>The identity test permutes matches between people across sessions. Follow-up visits stay together.
    Cosines use unaltered hand contrasts. The paired intervals condition on the earlier peer set.
    Distances between class centers, changes in their midpoint and spread within hands are available in Visits.</p>"""
    initial = {
        s: [
            r
            for r in tables["Visits"]
            if r["dataset"] == s and r["session"] == 1 and r["phase"] == "late"
        ]
        for s in periods.SITES
    }
    donor_rows = []
    for site, donors in practice.DONORS.items():
        pool = initial[donors]
        scores = [
            _number(practice.average(initial[site], k))
            for k in ("shared_bacc", "selected_bacc", "personal_matched_bacc")
        ]
        donor_rows.append(
            [
                NAMES[site],
                NAMES[donors],
                len(pool),
                sum(v["selected_donor"] for v in pool),
                *scores,
            ]
        )
    doc += page.table(
        [
            "Target",
            "Donor site",
            "S1 donors",
            "Selected",
            "Shared BACC (%)",
            "Selected BACC (%)",
            "Personal matched (%)",
        ],
        donor_rows,
    )
    doc += """<p>Shared and selected scores use trials 17 onward. Personal and mixed scores use the second half in S1.
    Compare only on a common test set. Visits includes both phases, all model scores and source vs. peer cosines.</p>
    </details><details><summary>Longitudinal interpretation and tests</summary>
    <p>ERD/ERS is 10 log₁₀(active power / pre-cue power), using −1.5 to −0.5 s as reference. Lateralization is ipsilateral minus contralateral change, averaged over hands.
    The original cursor used lateralized alpha. Feedback, attention and the controller can contribute to associations.</p>
    <p>Stieger S1 preceded an eight-week intervention or waiting period. Changes across that gap are descriptive.
    Use the Visits and Changes sheets for individual time courses. Visit numbers do not specify days elapsed.</p>
    <p>The phase and donor comparisons use one observation per participant, 10,000 bootstrap resamples and two-sided sign flips or Spearman rank permutations,
    exact when feasible and otherwise 49,999 random draws. Transfer intervals condition on fixed donors. Adjusted tests are grouped by family in Tests.
    Results.xlsx contains pseudonymous records. Keep it private.</p></details>"""
    path.write_text(doc + page.END, encoding="utf-8")
