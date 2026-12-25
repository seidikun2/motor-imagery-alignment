"""One private report. Use the same editable figures and workbook as the hand study."""

from html import escape

from ..extensive.report import bundle
from ..paper import figures as fig
from ..paper import page, validation
from .analysis import progression

LABEL = {"update_pp": "Recent − first", "center_pp": "Centered − recent"}
GUIDE = {
    "Design": "Left vs right leg cue. Trn1 is training. BarTrn1 is bar feedback. Test every day after two qualifying Trn1 days. No training on the test day.",
    "Audit": "One row per GDF. Record links to the local private audit. Only OK files enter Visits. Counts of repair, marker loss and window rejection refer to individual recordings.",
    "Trial QC": "Before file exclusions, compare accepted cue and task pairs under each rule. A single trial may fail both windows. The Audit sheet separates the reasons.",
    "Decoder": "14 channels, 8–30 Hz, OAS log covariance, 105 features. L2 logistic regression with intercept and C = 1. Train on the first 10 valid trials per side on a single earlier day.",
    "Transfer": "Score identical trials after the first eight. BACC is the mean of left and right recalls in %. Fixed uses the first Trn1 day. Recent uses the last earlier Trn1 day.",
    "Centering": "Subtract the first eight unlabelled target vectors' mean and add the recent training mean. Translation adjusts the intercept only. No rotation or subspace selection.",
    "Timing": "One second starting 250 ms after event 781. Cue control starts at 769/770. Overlap counts flagged trials before amplitude checks. Feedback and visual activity can contribute.",
    "Physiology": "Medial FCz, Cz and CPz power in dB relative to verified attention from −1.1 to −0.1 s. Negative means suppression. No ERD if a medial channel was repaired. Equal weight per side.",
    "Geometry": "Right minus left centroid direction. Cosine across halves (agreement) or days (fixed_cos and recent_cos). Separation divides centroid distance by pooled within-class scatter.",
    "Baseline": "First Trn1 day, 10 per side. Compare the first and last five per side. Day 2 gives the cosine against day 1 and BACC from the day 1 model. Both precede testing.",
    "Progression": "First ten and last ten common test dates per person. At least 20 paired days. Compare fixed BACC with physiology and, where available, recorded scores. Check valid counts.",
    "People": "Day means within person and task. Spearman rho relates early mu, beta and separation to recent BACC on later trials of those days. At least five days. Descriptive only.",
    "Effects": "One vote per person. Paired 95% bootstrap intervals, two-sided sign flips, Holm over four tests. Gains10 and losses10 count people changing by at least 10 percentage points.",
    "Review": "First five qualifying training targets. Check timing, individual maps and muscle activity before considering any reference. A screen cannot certify an expert.",
    "Controls": "Fixed cue and native high-frequency power (40–<90 Hz excluding ±2 Hz around 50/60 Hz) use the same test suffix as fixed BACC. Neither identifies a specific artifact.",
    "Without flags": "Reported possible muscle use blocks reference candidacy. All such participants remain in the main replay. Omission is a separate descriptive sensitivity analysis.",
    "Sensitivity": "Recompute means on targets with at least 10 matched trials per side. Compare coverage with People. Descriptive only.",
    "Behavior": "Optional unique date matches to recorded task scores. Separate from offline BACC. Empty entries represent unavailable information. No score selects trials or changes the decoder.",
}
LINKS = [
    ("Decision", "Effects", "Paired BACC changes"),
    ("Initial profile", "Baseline", "Two earlier training days"),
    ("Review", "Review", "Reference screening only"),
    ("Change", "Progression", "Matched training and feedback days"),
    ("Profiles", "People", "One row per person and task"),
    ("Test days", "Transfer", "Training days and paired scores"),
    ("Signal retention", "Trial QC", "Paired windows before file exclusions"),
    ("Coverage", "Audit", "Recording exclusions"),
]


def trajectories(tables):
    """Two tasks side by side, in the order of the initial EEG agreement."""
    periods = tables["Progression"]
    if periods.empty:
        return
    order = tables["Baseline"].sort_values("agreement", ascending=False)
    ids = list(order.loc[order.person.isin(periods.person), "person"])
    for start in range(0, len(ids), 6):
        panel = fig.Panel(
            f"Trajectories-{start // 6 + 1}",
            "Change within each person on the same test days",
            "Open circle = first ten paired days. Filled circle = last ten. Same personal decoder throughout.",
            note="Fixed BACC (%). Vertical line at 50%. Rows follow the first training day's split-half cosine. At least 20 paired days.",
        )
        for x, label in [
            (0, "Person"),
            (145, "Days"),
            (220, "Training"),
            (620, "Bar feedback"),
        ]:
            panel.text(x, 12, label, 16, fig.INK, True)
        for x in (220, 620):
            for tick in (0, 25, 50, 75, 100):
                col = x + 3.35 * tick
                panel.line(col, 30, col, 191, fig.MUTED if tick == 50 else fig.GRID)
                panel.text(col, 208, tick, 14, fig.MUTED, False, "middle")
        for i, person in enumerate(ids[start : start + 6]):
            y = 44 + i * 27
            frame = periods[periods.person == person]
            panel.text(0, y, person, 15, fig.INK)
            panel.text(155, y, frame.paired_days.iloc[0], 15, fig.INK)
            for x, task in [(220, "Trn1"), (620, "BarTrn1")]:
                a, b = frame.loc[frame.task == task, "fixed_pct"]
                left, right = x + 3.35 * a, x + 3.35 * b
                color = fig.GREEN if b >= a else fig.RUST
                panel.line(left, y, right, y, color, 2)
                panel.box(left - 6, y - 6, 12, 12, color, True)
                panel.box(left - 4, y - 4, 8, 8, "#FFFFFF", True)
                panel.box(right - 4, y - 4, 8, 8, color, True)
                panel.description += f"{person} {task} from {a:.1f} to {b:.1f}%. "
        yield panel


def absolute(people, effects):
    for _, r in effects:
        if not r["n"]:
            continue
        group = people[people.task == r["task"]]
        a, b = (
            ("fixed_pct", "recent_pct")
            if r["contrast"] == "update_pp"
            else ("recent_pct", "aligned_pct")
        )
        yield [
            r["task"],
            LABEL[r["contrast"]],
            r["n"],
            f"{group[a].mean():.1f}%",
            f"{group[b].mean():.1f}%",
            r["gains10"],
            r["losses10"],
        ]


def write(output, tables, *, relative=False):
    guide = GUIDE.copy()
    if relative:
        guide["Analysis"] = (
            "Exploratory sensitivity. Both amplitude screening and the representation differ from the original protocol. No physical gain correction. Template selection suspended."
        )
        guide["Relative QC"] = (
            "Within each file, interval and channel, reject log10 peak-to-peak deviations above five scaled MADs (floor 0.1). Bad, flat and incomplete windows remain excluded."
        )
        guide["Decoder"] += (
            " Divide OAS covariance by its trace before projection. Global power is removed from this feature."
        )
        guide["Power control"] = (
            "Compare fixed_pct (unit trace) to full_cov_pct (full covariance) on identical relative-QC trials. Descriptive only."
        )
        guide["Controls"] += (
            " Center log power across channels per trial. Audit also shows side-specific global high-frequency levels in nominal dB."
        )
    tables["Progression"] = progression(tables)
    people, tests, visits = (tables[k] for k in ("People", "Transfer", "Visits"))
    strict = tests[tests.target10.eq(True)]
    if not strict.empty:
        tables["Sensitivity"] = strict.groupby(["person", "task"], as_index=False).agg(
            visits=("day", "size"),
            update_pp=("update_pp", "mean"),
            center_pp=("center_pp", "mean"),
        )
    rows = {
        k: v.astype(object).where(v.notna(), None).to_dict("records")
        for k, v in tables.items()
    }
    effects = [
        (f"{r['task']}   {LABEL[r['contrast']]}   n={r['n']}", r)
        for r in rows["Effects"]
    ]
    panels = [
        validation.effects(
            "Legs",
            "Relative QC · personal calibration across days"
            if relative
            else "Personal calibration across days",
            "Paired BACC change. Both training days contribute ten trials per side. The same test trials score every strategy.",
            "Mean across participants with 95% bootstrap intervals. Holm correction over four contrasts. pp = percentage points.",
            effects,
            "BACC gain (pp)",
        )
    ]
    html = page.HEAD.split("<body>")[0].replace(
        "Hand imagery EEG | Transfer and motor physiology", "MI-12 | Leg imagery"
    )
    mode = "RELATIVE QC SENSITIVITY" if relative else "ABSOLUTE QC"
    html += f"""<body><main><header><small>MI-12 / LEFT AND RIGHT LEG IMAGERY / {mode}</small>
    <h1>Transfer to later training and feedback days</h1>
    <p>{visits.person.nunique()} people with usable EEG · {len(visits)} usable recordings · {len(tests)} matched tests</p>
    <p>Trn1 denotes training and BarTrn1 denotes bar feedback. Whole-recording quality control and filtering make this an offline replay.</p>
    <a href="Results.xlsx">Open workbook</a> · <a href="Figures.pptx">Edit figures</a></header>"""
    if relative:
        html += f"<p><strong>{guide['Analysis']}</strong></p>"
    if "Trial QC" in tables:
        keys = [
            "task",
            "timed",
            "integrity_reject",
            "absolute_amplitude_reject",
            "absolute_kept",
            "relative_amplitude_reject",
            "relative_kept",
            "both_kept",
        ]
        html += "<h2>Trial retention before file exclusions</h2>"
        html += page.table(
            [
                "Task",
                "Timed trials",
                "Failed integrity",
                "Lost to 200 µV",
                "Pass 200 µV",
                "Lost to relative QC",
                "Pass relative QC",
                "Pass both",
            ],
            tables["Trial QC"][keys].values,
        )
        html += "<p>Integrity excludes flat, marked bad or invalid windows first. Each amplitude rule then checks the same remaining cue and task pairs independently. Amplitude values are nominal.</p>"
    html += page.article(panels[0], 1)
    if people.empty:
        html += "<p>No eligible test days. Check the recording audit and source-day counts.</p>"
    else:
        html += "<h2>Absolute performance and individual changes</h2>"
        html += page.table(
            [
                "Task",
                "Comparison",
                "People",
                "Reference BACC",
                "New BACC",
                "≥10 pp higher",
                "≥10 pp lower",
            ],
            absolute(people, effects),
        )
        if relative:
            control = people.groupby("task")[["fixed_pct", "full_cov_pct"]].mean()
            control["difference"] = control.fixed_pct - control.full_cov_pct
            html += "<h2>Total power control</h2><p>First-day decoders on the same trials. Equal weight per person.</p>"
            html += page.table(
                ["Task", "Unit trace %", "Full covariance %", "Difference (pp)"],
                control.round(2).reset_index().values,
            )
        for panel in trajectories(tables):
            panels.append(panel)
            html += page.article(panel, len(panels))
        html += "<h2>Initial EEG and later decoding</h2>"
        profiles = people.merge(tables["Baseline"], on="person", validate="many_to_one")
        profiles = profiles.sort_values(
            ["agreement", "person", "task"], ascending=[False, True, True]
        )
        cols = [
            "person",
            "task",
            "visits",
            "agreement",
            "between_days_cos",
            "mu_db",
            "beta_db",
            "day2_pct",
            "fixed_pct",
            "update_pp",
            "center_pp",
        ]
        html += page.table(
            [
                "Person",
                "Task",
                "Tests",
                "Split cos",
                "Day 1–2 cos",
                "Mu dB",
                "Beta dB",
                "Day 2 %",
                "Fixed %",
                "Update pp",
                "Center pp",
            ],
            profiles[cols].round(2).astype(object).fillna("—").values,
        )
        n_paired = len(tables["Progression"]) // 4
        html += f"<p>{n_paired} people had at least 20 matched training and feedback test days. No future outcome defines the initial profile.</p>"
        html += "<h2>Reference screening</h2><p>No candidate is automatically approved. Muscle activity and imagery can coexist.</p>"
        cols = [
            "person",
            "status",
            "n",
            "fixed_pct",
            "fixed_cue_pct",
            "hf_pct",
            "cos_positive",
            "mu_suppressed",
            "beta_suppressed",
        ]
        html += page.table(
            [
                "Person",
                "Review",
                "Days",
                "Fixed %",
                "Cue %",
                "HF %",
                "Cos > 0",
                "Mu < 0",
                "Beta < 0",
            ],
            tables["Review"][cols].round(2).astype(object).fillna("—").values,
        )
        if rows.get("Without flags"):
            html += "<h3>Sensitivity to reported muscle use</h3>"
            cols = [
                "task",
                "sample",
                "n",
                "fixed_pct",
                "recent_pct",
                "aligned_pct",
                "update_pp",
                "center_pp",
            ]
            html += page.table(
                [
                    "Task",
                    "Sample",
                    "People",
                    "Fixed %",
                    "Recent %",
                    "Centered %",
                    "Update pp",
                    "Center pp",
                ],
                tables["Without flags"][cols]
                .round(2)
                .astype(object)
                .fillna("—")
                .values,
            )
    html += "<aside><h2>Recording audit</h2>"
    html += page.table(
        ["Status", "Files"], tables["Audit"].status.value_counts().items()
    )
    html += "<p>" + escape(rows["Run"][0]["behavior"]) + "</p>"
    html += "".join(
        f"<p><strong>{k}</strong> · {escape(v)}</p>" for k, v in guide.items()
    )
    bundle(output, rows, panels, html + page.END, guide, LINKS)


def _within_profiles(people):
    ids = sorted(people.person.unique())
    for start in range(0, len(ids), 6):
        panel = fig.Panel(
            f"Profiles-{start // 6 + 1}",
            "Cue and task decoding by participant",
            "Open circle = cue. Filled square = task. Each point averages the same held-out blocks for both windows.",
            note="Mean balanced accuracy (%). Vertical line at 50%. The cue can already elicit imagery. A blank indicates no eligible block.",
        )
        panel.text(0, 12, "Person", 16, fig.INK, True)
        for x, task, title in [
            (155, "Trn1", "Training"),
            (605, "BarTrn1", "Bar feedback"),
        ]:
            panel.text(x, 12, title, 16, fig.INK, True)
            for tick in (0, 25, 50, 75, 100):
                col = x + 3.6 * tick
                panel.line(col, 30, col, 191, fig.MUTED if tick == 50 else fig.GRID)
                panel.text(col, 208, tick, 14, fig.MUTED, False, "middle")
            for i, person in enumerate(ids[start : start + 6]):
                y = 44 + i * 27
                if task == "Trn1":
                    panel.text(0, y, person, 15, fig.INK)
                rows = people[(people.person == person) & (people.task == task)]
                if rows.empty:
                    continue
                r = rows.iloc[0]
                cue, active = x + 3.6 * r.cue_pct, x + 3.6 * r.task_pct
                panel.line(cue, y, active, y, fig.MUTED, 2)
                panel.box(cue - 7, y - 7, 14, 14, fig.BLUE, True)
                panel.box(cue - 5, y - 5, 10, 10, "#FFFFFF", True)
                panel.box(active - 4, y - 4, 8, 8, fig.GREEN)
                panel.description += f"{person} {title}, {r.blocks} blocks, cue {r.cue_pct:.1f}%, task {r.task_pct:.1f}%. "
        yield panel


def write_within(output, tables):
    rows = {
        key: frame.astype(object).where(frame.notna(), None).to_dict("records")
        for key, frame in tables.items()
    }
    labels = {
        "above_chance_pp": "Task − 50%",
        "task_cue_pp": "Task − cue",
        "task_hf_pp": "Task − HF",
    }
    effects = [
        (f"{r['task']}   {labels[r['contrast']]}   n={r['n']}", r)
        for r in rows["Effects"]
        if r["contrast"] in labels
    ]
    panels = [
        validation.effects(
            "Within",
            "Left versus right leg decoding within a block",
            "Train on the first three trials per leg in the early half. Test on every retained trial in the late half.",
            "Participant means with 95% bootstrap intervals. Holm correction over eight tests. HF uses matched blocks only.",
            effects,
            "Balanced accuracy difference (pp)",
        ),
        *_within_profiles(tables["People"]),
    ]
    guide = {
        "Design": "Trn1 is training. BarTrn1 is bar feedback. Split retained trials in acquisition order at floor(n/2). Both halves need at least three trials per leg. Fit a new decoder per block.",
        "Trials": "Eligible blocks only. Trial numbers start at 1 after QC. Left = 0, right = 1. Trained and expanded mark calibration rows. Predictions appear only on late trials.",
        "Decoder": "14 channels, 8–30 Hz, OAS covariance divided by trace, 105 tangent features at identity. L2 logistic regression with intercept, C = 1, LBFGS. BACC averages both recalls (%).",
        "Timing": GUIDE["Timing"],
        "Controls": "Cue uses the same decoder. HF uses spatially centered log power at 40–<90 Hz excluding ±2 Hz around 50/60 Hz. Compare hf_pct with matched_task_pct on the same blocks. HF cannot identify muscle activity.",
        "Sensitivity": "Expanded uses the largest balanced sample in the early half, taking the earliest trials per leg. Parity uses only odd/even retained trial order. Unflagged omits reported muscle use. All are descriptive.",
        "Order": "Switch_pct counts leg changes between consecutive retained trials (%). Parity only checks alternation after QC. Other temporal structure and drift can remain.",
        "Geometry": "Compare the six training trials with 256 late draws of three trials per leg. Average valid cosines of right-minus-left directions and late separations within block. Zero-length directions have no cosine.",
        "Physiology": GUIDE["Physiology"],
        "Markers": "Early ERD uses calibration trials. Late ERD uses all test trials. Medial mu and beta suppression alone cannot establish side specificity. Separation divides centroid distance by pooled scatter.",
        "Inference": "Average paired differences by participant and task. Two-sided sign flips, 10,000 participant bootstrap draws, 95% intervals. Holm correction across three BACC contrasts and cosine per task. Descriptive only below three people.",
        "Limits": "Whole-recording preprocessing and relative QC use the full file. Timing, movement and feedback can contribute to decoding. Keep this exploratory offline report private.",
    }
    shortcuts = [
        (
            "Overview",
            "Summary",
            "All participants and sensitivity to reported muscle use",
        ),
        ("Tests", "Effects", "BACC contrasts and directional cosine"),
        ("Profiles", "People", "Participant means within each task"),
        (
            "Coverage",
            "Blocks",
            "Chronological counts, exclusions, scores and physiology",
        ),
        ("Predictions", "Trials", "Calibration flags and held-out predictions"),
        ("Provenance", "Run", "Feature version, settings and hashes"),
    ]
    blocks, trials = tables["Blocks"], tables["Trials"]
    html = page.HEAD.split("<body>")[0].replace(
        "Hand imagery EEG | Transfer and motor physiology",
        "MI-12 | Within-block decoding",
    )
    html += f"""<body><main><header><small>MI-12 / LEG IMAGERY / CHRONOLOGICAL OFFLINE TEST</small>
    <h1>From early calibration to later trials</h1>
    <p>{trials.person.nunique()} participants · {blocks.status.eq("OK").sum()} of {len(blocks)} approved blocks eligible · {trials.phase.eq("late").sum()} held-out trials</p>
    <p>Each block starts a new calibration. The target is the instructed leg. Decoding can reflect preparation, movement or feedback as well as imagery.</p>
    <a href="Results.xlsx">Open workbook</a> · <a href="Figures.pptx">Edit figures</a></header>"""
    html += page.article(panels[0], 1)
    cols = [
        "task",
        "sample",
        "n",
        "blocks",
        "task_pct",
        "cue_pct",
        "matched_task_pct",
        "hf_pct",
        "parity_pct",
        "expanded_pct",
    ]
    html += "<h3>Mean balanced accuracy by participant group (%)</h3>"
    html += page.table(
        [
            "Task",
            "Sample",
            "People",
            "Blocks",
            "Task EEG",
            "Cue",
            "Task with HF",
            "HF",
            "Parity",
            "Expanded",
        ],
        tables["Summary"][cols].round(2).astype(object).fillna("—").values,
    )
    html += "<p>Task with HF and HF use only blocks with high-frequency data. Expanded uses more early trials when available. The late test stays fixed.</p>"
    html += "".join(page.article(p, i) for i, p in enumerate(panels[1:], 2))
    html += "<aside><h2>Stability of the right-minus-left EEG pattern</h2><p>Positive cosine indicates a consistent direction across halves. Near zero indicates little directional agreement. Negative values indicate reversal.</p>"
    cosine = tables["Effects"].query("contrast == 'cosine'")
    html += page.table(
        ["Task", "People", "Mean cosine", "Lower 95%", "Upper 95%", "Holm p"],
        cosine[["task", "n", "estimate", "lo", "hi", "p_holm"]]
        .round(4)
        .astype(object)
        .fillna("—")
        .values,
    )
    html += "<h3>Methods and interpretation</h3>" + "".join(
        f"<p><strong>{k}</strong> · {escape(v)}</p>" for k, v in guide.items()
    )
    bundle(output, rows, panels, html + page.END, guide, shortcuts)
