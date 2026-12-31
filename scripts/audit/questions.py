"""Evidence selected retrospectively for nine questions. No refitting, pooling or new tests."""

import hashlib
import json

import pandas as pd
from tables import SITES
from window_evidence import TESTS

VERSION = "MI9-1"


def rule_version(tables):
    return "MI9-2" if "W Comparisons" in tables else VERSION


HAND = ["Stieger", "OpenBMI", "BCI IV 2a", "Zhou"]
LEG = ["MI-12 training", "MI-12 bar"]
TASKS = [*HAND, "Farabbi", *LEG]
KEYS = {v: k for k, v in SITES.items()}
REVIEW = {
    "Questions": (
        "review",
        "Evidence links",
        "Retrospective question, empirical result, interpretation limit and next decision. See MI9 rules.",
    ),
    "Evidence links": (
        "review",
        "Named rows of the other worksheets",
        "Excel row includes header. Decisions use the unrounded recorded Holm p. Signs refer to the numerator shown. No recorrection here.",
    ),
}

# A review criterion organizes prior comparisons. It does not create a confirmatory endpoint.
PLAN = [
    (
        "Can the EEG contrast be reproduced?",
        "Axes",
        "A class contrast cannot determine intrinsic neural dimension.",
        "Estimate stability in separate runs and inspect the whole training spectrum.",
    ),
    (
        "Does it recur across cohorts?",
        "Personal cosine",
        "Repeated hand patterns do not validate separate-leg imagery.",
        "Repeat with matched task, windows and numbers of trials.",
    ),
    (
        "Is it linked to motor rhythms?",
        "Adjusted beta",
        "Quality and repeatability may share signal with the marker.",
        "Test incremental value in disjoint windows. Record EMG and eye activity.",
    ),
    (
        "Does it predict performance?",
        "Forecast gain",
        "Between-person association, cursor control and individual forecasts are different outcomes.",
        "Evaluate future error against history on unseen visits.",
    ),
    (
        "Does alignment help within a person?",
        "EA",
        "The six-trial adaptation differs from the historical 16-trial comparison.",
        "Compare with no adaptation on identical later trials.",
    ),
    (
        "Does transfer between people help?",
        "External",
        "An external model, a within-cohort pool and a mixture are different interventions.",
        "Hold the recipient out of donor selection and match training budgets.",
    ),
    (
        "Does a selected reference add value?",
        "Selection gain",
        "A rank on beta and BACC cannot verify skilled imagery or exclude muscle use.",
        "Require independent physiology, performance and artifact checks before designating an expert.",
    ),
    (
        "What should a new recording test?",
        "Timing",
        "Offline cue-locked results cannot demonstrate voluntary online activation.",
        "Counterbalance cues, verify units and timing, include comparable idle periods and report false activations per minute.",
    ),
    (
        "Which other methods improve decoding?",
        "CBraMod pretraining",
        "Different data budgets and random-weight controls answer separate questions.",
        "Compare on the same trials and lock the pipeline before independent confirmation.",
    ),
]


def validation_questions():
    """Prospective selectors for validation-v1. The earlier MI9 record stays frozen."""
    selection = [
        (
            "performance",
            "public / split_cosine by model",
            "The held-out contrast is descriptive and uses test labels.",
        ),
        (
            "effects",
            "pretraining and donors by dataset",
            "Keep tasks separate. Repeated participants do not constitute independent replication.",
        ),
        (
            "effects",
            "phase / power and physiology by channel",
            "Power changes also reflect attention, sensory inputs and artifacts.",
        ),
        (
            "associations",
            "first_block and within_person",
            "Prediction within a block differs from prediction of future visits.",
        ),
        (
            "effects",
            "phase / transfer / motor vs previous",
            "The previous decoder is frozen. This tests recalibration, without spatial alignment.",
        ),
        (
            "effects",
            "public / donors / high vs oas",
            "A projection learned from donors still needs six labelled recipient trials.",
        ),
        (
            "effects",
            "public / donors / high vs unselected",
            "Shared donors give descriptive estimates. Profiles cannot certify expertise.",
        ),
        (
            "effects",
            "phase / timing and controls",
            "Cue-locked decisions cannot establish intentional activation or the idle false-alarm rate.",
        ),
        (
            "effects",
            "public / pretraining / cb vs cb_random and oas",
            "Frozen representations and fixed training budgets cannot establish the value of fine-tuning.",
        ),
    ]
    return pd.DataFrame(
        [
            {
                "id": f"Q{i}",
                "question": prior[0],
                "table": table,
                "measurement": measurement,
                "limit": limit,
            }
            for i, (prior, (table, measurement, limit)) in enumerate(
                zip(PLAN, selection, strict=True), 1
            )
        ]
    )


def decision(estimate, p):
    if pd.isna(estimate) or pd.isna(p):
        return "descriptive"
    if not 0 <= p <= 1:
        raise ValueError("Invalid adjusted probability")
    if p >= 0.05 or estimate == 0:
        return "uncertain"
    return "positive" if estimate > 0 else "negative"


def links(tables):
    out = []

    def add(q, measure, site, sheet, unit, *, stat="estimate", **match):
        df = tables[sheet]
        for col, value in match.items():
            df = df[df[col].eq(value)]
        if len(df) != 1:
            raise ValueError(f"Ambiguous evidence for {sheet} {match}, got {len(df)}")
        r = df.iloc[0]
        x = r[stat]
        p = r.get("p_holm")
        out.append(
            {
                "question": f"Q{q}",
                "measure": measure,
                "dataset": site,
                "unit": unit,
                "estimate": x,
                "lo": r.get("lo"),
                "hi": r.get("hi"),
                "p_holm": p,
                "direction": decision(x, p),
                "n": r.get("n", r.get("people")),
                "visits": r.get("visits"),
                "source": sheet,
                "excel_row": int(df.index[0]) + 2,
                "field": stat,
                "filters": json.dumps(match, sort_keys=True, ensure_ascii=False),
            }
        )

    for s in HAND:
        code = KEYS[s]
        add(
            1,
            "Axes",
            s,
            "Axes",
            "log²",
            dataset=code,
            task="Hands",
            phase="Task",
            contrast="cv_1",
        )
        if s != "OpenBMI":
            for i in [1, 2, 3]:
                add(
                    1,
                    f"Four classes {i}",
                    s,
                    "Axes",
                    "log²",
                    dataset=code,
                    task="2D control" if s == "Stieger" else "Four classes",
                    phase="Task",
                    contrast=f"cv_{i}",
                )
        for measure, outcome in [
            ("Personal cosine", "self_cos"),
            ("Group cosine", "shared_cos"),
        ]:
            add(
                2,
                measure,
                s,
                "Geometry",
                "cosine",
                dataset=s,
                design="Balanced",
                outcome=outcome,
            )
        for measure, model in [
            ("Beta", "Unadjusted"),
            ("Quality", "Quality"),
            ("Adjusted beta", "Quality + agreement"),
        ]:
            add(
                3,
                measure,
                s,
                "Signal quality",
                "rho",
                dataset=s,
                design="Balanced",
                outcome="self_cos",
                model=model,
            )
        for marker in ("mu", "beta", "cosine"):
            add(
                4,
                marker,
                s,
                "Associations",
                "rho",
                dataset=s,
                predictor=marker,
                outcome="future_bacc",
            )
            if s == "Stieger":
                add(
                    4,
                    "Cursor " + marker,
                    s,
                    "Associations",
                    "rho",
                    dataset=s,
                    predictor=marker,
                    outcome="future_cursor",
                )
        add(6, "External", s, "Axes", "pp", dataset=code, contrast="external_bacc")
    for s in HAND + LEG:
        add(
            4,
            "Forecast gain",
            s,
            "Forecast",
            "pp",
            dataset=s,
            sample="Main",
            reference="Performance",
            model="Combined",
        )
        add(
            4,
            "Later minus earlier",
            s,
            "Power and time",
            "pp",
            cohort=s,
            family="Time",
            contrast="Offline BACC",
        )
    for s in TASKS:
        for q, name, contrast, reference in [
            (5, "EA", "ea", "previous"),
            (5, "Shift", "shift", "previous"),
            (6, "Peers", "peers", "previous"),
            (6, "Peer EA", "peers_ea", "peers"),
        ]:
            add(
                q,
                name,
                s,
                "Study contrasts",
                "pp",
                dataset=KEYS[s],
                contrast=contrast,
                reference=reference,
            )
        add(
            7,
            "Physiology selector",
            s,
            "Selection",
            "pp",
            dataset=s,
            panel="six",
            sample="all",
            contrast="physiology",
            reference="quality",
        )
        add(9, "More calibration", s, "Calibration", "pp", dataset=KEYS[s])
        for name, reference in [
            ("CBraMod pretraining", "cbramod_random"),
            ("CBraMod vs power", "power"),
        ]:
            add(
                9,
                name,
                s,
                "Models",
                "pp",
                dataset=s,
                contrast="cbramod",
                reference=reference,
            )
    for s in ("Stieger", "Zhou", *LEG):
        add(
            5,
            "Historical centering",
            s,
            "Alignment",
            "pp",
            cohort=s,
            endpoint="mean",
            contrast="Center vs recent" if s in LEG else "Center vs fixed",
        )
    for q, title, key in [
        (6, "All donors", "All donors vs personal"),
        (7, "Selection gain", "Selected vs all"),
        (7, "Full rotation", "full full / Selected vs center"),
        (7, "Selected vs peers", "full full / Selected vs peers"),
    ]:
        add(
            q,
            title,
            "Stieger",
            "Alignment",
            "pp",
            cohort="Stieger",
            endpoint="mean",
            contrast=key,
        )
    for s in HAND[:2]:
        add(
            7,
            "Profile gap",
            s,
            "Profiles",
            "pp",
            stat="difference",
            dataset=KEYS[s],
            metric="split_bacc",
        )
    add(
        7,
        "Cursor gap",
        "Stieger",
        "Profiles",
        "pp",
        stat="difference",
        dataset="stieger",
        metric="cursor_pct",
    )
    add(
        7,
        "Interaction",
        "Stieger",
        "Profile interaction",
        "pp",
        stat="difference",
        method="selected_all",
    )
    for key, ref, alt in [
        ("Timing", "500 to 1500", "1000 to 2000"),
        ("Duration", "1000 to 2000", "500 to 2000"),
        ("Longer and later", "500 to 1500", "500 to 2000"),
    ]:
        add(
            8,
            key,
            "Stieger",
            "Window changes",
            "pp",
            task="LR",
            reference_ms=ref,
            alternative_ms=alt,
        )
    for s in LEG:
        for contrast in ("cue", "start0", "start500"):
            add(
                8,
                contrast,
                s,
                "Study contrasts",
                "pp",
                dataset=KEYS[s],
                family="timing",
                contrast=contrast,
                reference="power",
            )
    for size in ("xtiny", "tiny", "small", "base"):
        key = f"Trn_to_Bar/{size}"
        add(
            9,
            "UBM " + size,
            LEG[1],
            "Models",
            "pp",
            dataset=LEG[1],
            contrast=key + "-pretrained",
            reference=key + "-random",
        )
    for model in ("eegnex", "conformer"):
        add(
            9,
            model,
            LEG[1],
            "Models",
            "pp",
            dataset=LEG[1],
            contrast=model,
            reference="pool_oas",
        )
    for model in ("svm", "lda", "oas"):
        add(
            9,
            model,
            LEG[1],
            "Study contrasts",
            "pp",
            dataset=KEYS[LEG[1]],
            contrast=model,
            reference="power",
        )
    if "W Comparisons" in tables:
        # Keep the original question anchors and index every planned window test.
        questions = {
            "transfer": 5,
            "timing": 8,
            "calibration": 8,
            "control": 8,
            "feeding": 9,
            "selection": 9,
            "representation": 9,
            "first_eligible_block": 4,
            "within_person": 4,
            "phase": 8,
        }
        for source in TESTS:
            frame = tables[source]
            fields = [
                "dataset",
                "source",
                "sample",
                "family",
                "endpoint",
                "contrast",
                "reference",
            ]
            for record in frame.to_dict("records"):
                match = {k: record[k] for k in fields if k in record}
                q = questions[record["family"]]
                if record["family"] == "phase" and record["unit"] == "dB":
                    q = 3
                name = [match[k] for k in fields[2:] if k in match]
                add(
                    q,
                    "Windows / " + " / ".join(name),
                    record["dataset"],
                    source,
                    record["unit"],
                    **match,
                )
                out[-1]["visits"] = record.get("blocks")
                if pd.isna(record["estimate"]):
                    out[-1]["direction"] = "unavailable"

    data = pd.DataFrame(out).sort_values("question", kind="stable", ignore_index=True)
    if data.duplicated(["question", "measure", "dataset"]).any():
        raise ValueError("Duplicate evidence key")
    return data


def review(tables):
    values = links(tables)
    rows = []
    for i, (question, focus, limit, next_step) in enumerate(PLAN, 1):
        key = f"Q{i}"
        highlights = values[(values.question == key) & (values.measure == focus)]
        if highlights.empty:
            raise ValueError(f"No reference for {key}")
        results = " | ".join(
            f"{r.dataset} {r.estimate:+.3f} {r.unit} ({r.direction})"
            for r in highlights.itertuples()
        )
        rows.append(
            {
                "question": key,
                "objective": question,
                "focus": focus,
                "result": results,
                "interpretation_limit": limit,
                "next_test": next_step,
                "rule_version": rule_version(tables),
            }
        )
    return {"Questions": pd.DataFrame(rows), "Evidence links": values}


def analysis_id(doc):
    """Fingerprint the data, displayed decision rules and input files, independent of prose layout."""
    values = {name: meta["rows"] for name, meta in doc["tables"].items()}
    hashes = {
        k: v["sha256"]
        for k, v in doc["inputs"].items()
        if v.get("use") == "calculation"
    }
    content = json.dumps(
        [rule_version(values), hashes, values],
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(content.encode()).hexdigest()


def calibration_questions():
    """Trace future-day estimates to their comparisons without rewriting earlier decisions."""
    rows = [
        ("effects", "geometry", "Held-out labels describe class direction only."),
        (
            "effects",
            "align vs center by dataset",
            "Do not pool different tasks or overlapping samples.",
        ),
        (
            "physiology",
            "left and right task vs fixation by channel",
            "A power change cannot establish motor intent.",
        ),
        (
            "effects",
            "forecast",
            "Earlier measurements only. Repeated people limit generalization.",
        ),
        (
            "effects",
            "align vs center and align vs fixed",
            "Distinguish calibration costs from accuracy gains.",
        ),
        ("unavailable", "No donor training", "Personal transfer only."),
        (
            "unavailable",
            "No expert selection",
            "A calibration gain cannot establish expertise.",
        ),
        (
            "unavailable",
            "No continuous no-command observations",
            "Cued EEG cannot establish voluntary activation.",
        ),
        ("effects", "models", "Frozen probes do not estimate fine-tuning benefits."),
    ]
    table = validation_questions()[["id", "question"]].copy()
    table[["table", "measurement", "limit"]] = rows
    return table


def trajectory_questions():
    """Stage 32 uses the same questions and documents which decisions remain open."""
    table = validation_questions()[["id", "question"]].copy()
    table[["table", "measurement", "limit"]] = [
        (
            "trajectories",
            "repeat, crossnobis and dispersion",
            "A contrast in tangent space cannot establish intrinsic dimension.",
        ),
        (
            "effects",
            "history and adaptation within each cohort",
            "Keep hands, legs, training and feedback separate.",
        ),
        (
            "same_day",
            "Trn power or geometry and BarTrn BACC",
            "Motor imagery, attention and muscle signals can coexist.",
        ),
        (
            "profile_effects",
            "later change, persistence and future prediction",
            "A flat or uncertain slope cannot establish a learning ceiling.",
        ),
        (
            "effects",
            "current vs frozen and historical alignment vs centering",
            "The primary frozen comparison uses current Trn quality limits.",
        ),
        (
            "unavailable",
            "No new cross-person transfer",
            "Prior donor comparisons remain exploratory.",
        ),
        (
            "unavailable",
            "No expert ranking",
            "Performance alone cannot establish motor skill.",
        ),
        (
            "performance",
            "phase, command, wrong and miss",
            "Fixation is cued attention. Free control needs new continuous measurements.",
        ),
        (
            "effects",
            "models, capacity and calibration",
            "EEGNet updates test training duration. Archived probes do not test fine-tuning.",
        ),
    ]
    return table
