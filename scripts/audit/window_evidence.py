"""Audit the aggregate six-task window workbook without refitting any EEG model."""

import warnings
from hashlib import sha256
from io import BytesIO

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from mi_alignment.comparison.window_plan import CHOICES, CONTRASTS, OVERVIEW

LEGS = ("mi12_Trn1", "mi12_BarTrn1")
TASKS = (*LEGS, "stieger_LR", "stieger_UD", "stieger_2D", "bnci2a")
SUBSET = "no_reported_muscle_use"
FILE = "windows.xlsx"
NOTES = {
    "Audit": "Counts at each stage. The original workbook may leave exclusions unspecified.",
    "Overview": "Seven planned comparisons per task. Also present in W Comparisons.",
    "Comparisons": "First minus reference on common blocks, in pp. Each person has equal weight.",
    "Performance": "Both class recalls and BACC (%). Eligibility varies by model. Training counts examples used to fit the classifier.",
    "Physiology": "Class contrasts, distance, dispersion and agreement in the calibration period.",
    "Associations": "Across people in the first eligible block. The test data come later in the same block.",
    "Longitudinal": "Mean within-person rank correlation adjusted for visit order and calibration count. Requires eight visits.",
    "Choices": "Number of blocks per method chosen from earlier visits.",
    "Fixation vs imagery": "Paired periods of the same trials. The contrast is task minus fixation in dB or BACC minus 50 in pp.",
}
WINDOWS = {"W " + k: ("aggregate", FILE + " / " + k, v) for k, v in NOTES.items()}
TESTS = ("W Comparisons", "W Associations", "W Longitudinal", "W Fixation vs imagery")
FIELDS = "contrast n unit seed test estimate lo hi p p_holm boot_valid exact permutations family family_size"
COLUMNS = {
    "Audit": "status count",
    "Overview": "source contrast reference n blocks bacc reference_bacc estimate lo hi p_holm gain10 loss10",
    "Comparisons": FIELDS
    + " source sample reference blocks bacc reference_bacc median gain10 loss10",
    "Performance": "source sample model people blocks test_trials bacc recall0 recall1 training constant_pct end_ms",
    "Physiology": "source marker people mean median",
    "Associations": FIELDS + " source endpoint",
    "Longitudinal": FIELDS + " source endpoint",
    "Choices": "source model blocks",
    "Fixation vs imagery": FIELDS + " blocks test_pairs mean fixation_pct imagery_pct",
}
MARKERS = ("cosine", "mu_contrast_db", "beta_contrast_db")
PHASE = ("bacc", "mu_change_db", "beta_change_db")
PAIRS = {(f, x, y) for f, pairs in CONTRASTS.items() for x, y in pairs}
MODELS = {m for _, x, y in PAIRS for m in (x, y)} - {"chance"}


def require(ok, msg):
    if not ok:
        raise ValueError(f"Window audit failed: {msg}")


def check_schema(name, frame):
    expected = {"dataset", *COLUMNS[name].split()}
    if "p" in expected and "reason" in frame:
        expected.add("reason")
    require(set(frame) == expected and len(frame) > 0, name + " columns")
    require(
        set(frame.dataset) == set(LEGS if name == "Fixation vs imagery" else TASKS),
        name + " tasks",
    )
    labels = {
        "dataset": TASKS,
        "model": MODELS,
        "marker": (*MARKERS, "centroid_distance", "dispersion", "cross_product"),
        "reference": MODELS | {"chance"},
        "sample": ("all", SUBSET),
        "contrast": (*MODELS, *PHASE, *MARKERS),
        "endpoint": ("bacc", "increment"),
        "unit": ("pp", "dB", "pp over 50", "rho", "mean rho"),
        "test": ("paired_sign_flip", "spearman_permutation"),
        "family": (*CONTRASTS, "phase", "within_person", "first_eligible_block"),
        "reason": ("constant_ranks", "n_below_3"),
    }
    for col, allowed in labels.items():
        if col in frame:
            require(
                (col == "reason" or frame[col].notna().all())
                and frame[col].dropna().isin(allowed).all(),
                name + " " + col,
            )
    if "source" in frame:
        require(
            (
                frame.source == np.where(frame.dataset.isin(LEGS), "native", "public")
            ).all(),
            name + " sources",
        )
    if "status" in frame:
        require(
            frame.status.str.fullmatch(
                r"[a-zA-Z0-9_]+_(blocks|trials|unavailable)"
            ).all(),
            "audit codes",
        )
    for col in expected - labels.keys() - {"source", "status"}:
        require(
            pd.api.types.is_numeric_dtype(frame[col])
            and np.isfinite(frame[col].dropna()).all(),
            name + " " + col,
        )


def adjusted(p):
    """Missing tests keep their slots in the Holm family."""
    require(p.dropna().between(0, 1).all(), "invalid probability")
    return pd.Series(multipletests(p.fillna(1), method="holm")[1], index=p.index).where(
        p.notna()
    )


def equal(left, right, label):
    require(np.allclose(left, right, atol=1e-10, rtol=0, equal_nan=True), label)


def check_test(key, frame):
    """Distinguish planned but unavailable tests from missing statistical output."""
    test = "spearman_permutation" if key == "W Associations" else "paired_sign_flip"
    units = {
        "W Comparisons": "pp",
        "W Associations": "rho",
        "W Longitudinal": "mean rho",
    }
    unit = units.get(key, np.where(frame.contrast.eq("bacc"), "pp over 50", "dB"))
    require(
        frame.test.eq(test).all() and (frame.unit == unit).all(), key + " test or units"
    )
    reason = frame.get("reason", pd.Series("", index=frame.index)).fillna("")
    invalid = frame.n.lt(3)
    require(
        (reason.eq("n_below_3") == invalid).all()
        and (key == "W Associations" or not reason.eq("constant_ranks").any()),
        key + " missing reason",
    )
    missing = reason.ne("")
    cols = [
        "estimate",
        "lo",
        "hi",
        "p",
        "p_holm",
        "boot_valid",
        "exact",
        "permutations",
    ]
    require(
        frame[cols].isna().eq(missing, axis="index").all().all(),
        key + " incomplete test",
    )
    require(
        (frame.loc[~missing, "lo"] <= frame.loc[~missing, "hi"]).all(),
        key + " interval",
    )
    require(
        frame.seed.eq(731125).all()
        and frame.loc[~missing, "boot_valid"].between(1, 10000).all(),
        key + " resampling",
    )


def corrections(tables):
    combined = pd.concat([tables[k].p for k in TESTS], keys=TESTS)
    wide = adjusted(combined)
    for k in TESTS:
        frame = tables[k]
        check_test(k, frame)
        keys = [c for c in ("dataset", "source", "sample", "family") if c in frame]
        for _, g in frame.groupby(keys):
            require(g.family_size.eq(len(g)).all(), k + " family size")
            equal(adjusted(g.p), g.p_holm, k + " Holm")
        yield k, wide.loc[k]


def check_scores(c, p, keys):
    """A matched subset can be checked against its full model only at equal coverage."""
    scores = p.set_index(keys + ["model"]).add_suffix("_model")
    for model, value in [("contrast", "bacc"), ("reference", "reference_bacc")]:
        merged = c.join(scores, on=keys + [model], validate="many_to_one")
        chance = merged[model].eq("chance")
        require(merged.loc[chance, value].eq(50).all(), "chance level")
        valid = merged.loc[~chance & merged.blocks.gt(0)]
        require((valid.blocks <= valid.blocks_model).all(), "unavailable performance")
        common = valid[valid.blocks.eq(valid.blocks_model)]
        equal(common.n, common.people_model, "people at equal coverage")
        equal(common[value], common.bacc_model, "BACC at equal coverage")


def unexplained_blocks(audit, dataset):
    """Count gaps in the native-only roster before the duplicate check."""
    rows = audit[audit.dataset.eq(dataset)].set_index("status")["count"]
    known = [
        "native_blocks",
        "invalid_round4_blocks",
        "no_unrepaired_trials_blocks",
        "native_unverified_blocks",
        "native_header_error_blocks",
        "native_order_error_blocks",
        "native_timing_error_blocks",
        "native_rate_error_blocks",
    ]
    require(
        not {"matched_cache_blocks", "independent_views_blocks"}.intersection(
            rows.index
        ),
        "mixed input sources",
    )
    gap = int(rows["round4_roster_blocks"] - rows.reindex(known, fill_value=0).sum())
    require(gap >= 0, "roster count")
    return gap


def check_values(t, *, importing=False):
    c, p, a = t["W Comparisons"], t["W Performance"], t["W Audit"]
    keys = ["dataset", "source", "sample"]
    require(not p.duplicated(keys + ["model"]).any(), "duplicate performance")
    require(not a.duplicated(["dataset", "status"]).any(), "duplicate count")
    require(
        p[["recall0", "recall1", "bacc", "constant_pct"]]
        .apply(lambda x: x.between(0, 100))
        .all()
        .all(),
        "percentages",
    )
    equal((p.recall0 + p.recall1) / 2, p.bacc, "class recalls")
    check_scores(c, p, keys)
    equal((c.bacc - c.reference_bacc).where(c.n >= 3), c.estimate, "paired differences")
    require(((c.gain10 + c.loss10 <= c.n) & (c.n <= c.blocks)).all(), "paired counts")
    expected = {(d, "all") for d in TASKS} | {(d, SUBSET) for d in LEGS}
    for df in (c, p):
        require(set(zip(df.dataset, df["sample"])) == expected, "task samples")
    for _, g in c.groupby(keys):
        require(
            len(g) == len(PAIRS)
            and set(zip(g.family, g.contrast, g.reference)) == PAIRS,
            "planned contrasts",
        )
    focus = c.loc[
        c["sample"].eq("all")
        & pd.MultiIndex.from_frame(c[["contrast", "reference"]]).isin(OVERVIEW)
    ]
    overview = t["W Overview"]
    pd.testing.assert_frame_equal(
        overview,
        focus[overview.columns].reset_index(drop=True),
        check_dtype=False,
        rtol=0,
        atol=1e-10,
    )
    main = p.loc[p["sample"].eq("all")].set_index(["dataset", "model"])
    audit = a.set_index(["dataset", "status"])["count"]
    for d in LEGS:
        unexplained_blocks(a, d)
    choices = t["W Choices"]
    require(choices.model.isin(CHOICES).all(), "choices")
    for d in TASKS:
        m = main.loc[(d, "middle"), :]
        require(
            m.blocks == audit[d, "tested_blocks"]
            and m.test_trials == audit[d, "tested_trials"],
            "test totals",
        )
        require(
            choices.loc[choices.dataset == d, "blocks"].sum()
            == main.loc[(d, "past_choice"), "blocks"],
            "chosen blocks",
        )
    for _, g in t["W Physiology"].groupby("dataset"):
        require(
            len(g) == 6
            and set(g.marker)
            == {*MARKERS, "centroid_distance", "dispersion", "cross_product"},
            "physiology markers",
        )
    for key in ("W Associations", "W Longitudinal"):
        for _, g in t[key].groupby("dataset"):
            require(
                len(g) == 6
                and set(zip(g.endpoint, g.contrast))
                == {(e, m) for e in ("bacc", "increment") for m in MARKERS},
                key,
            )
    for _, g in t["W Fixation vs imagery"].groupby("dataset"):
        require(len(g) == 3 and set(g.contrast) == set(PHASE), "phase contrasts")
        require(
            g[["blocks", "test_pairs", "n", "fixation_pct", "imagery_pct"]]
            .nunique()
            .eq(1)
            .all(),
            "phase sample",
        )
        equal(g["mean"] - 50 * g.contrast.eq("bacc"), g.estimate, "phase differences")
        b = g[g.contrast.eq("bacc")]
        equal((b.fixation_pct + b.imagery_pct) / 2, b["mean"], "phase recalls")
    for key, wide in corrections(t):
        if importing:
            t[key]["p_workbook"] = wide
        else:
            require("p_workbook" in t[key], key + " missing sensitivity")
            equal(wide, t[key].p_workbook, key + " sensitivity")


def read_windows(path):
    raw = path.read_bytes()
    # openpyxl ignores the overview data bars. We read only cell values.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="(Unknown|Conditional Formatting) extension is not supported",
            module="openpyxl.*",
        )
        book = pd.read_excel(BytesIO(raw), sheet_name=None)
    require(set(book) == set(NOTES), "expected a complete six-task export")
    for name, frame in book.items():
        check_schema(name, frame)
    tables = {"W " + name: book[name] for name in NOTES}
    check_values(tables, importing=True)
    return tables, {"sha256": sha256(raw).hexdigest(), "use": "calculation"}
