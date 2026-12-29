"""Build aggregate evidence tables from score exports. Never publish trial ledgers."""

import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import decoding
import pandas as pd
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
SITES = {
    "stieger": "Stieger",
    "openbmi": "OpenBMI",
    "bnci2a": "BCI IV 2a",
    "zhou": "Zhou",
    "farabbi": "Farabbi",
    "mi12_Trn1": "MI-12 training",
    "mi12_BarTrn1": "MI-12 bar",
    "zuo": "Zuo",
    "imu": "IMU-MI_A",
}
REQUIRED = (
    "report.zip",
    "study-audit.zip",
    "overnight.zip",
    "study.zip",
    "learning.zip",
    "extensive.zip",
    "quality.zip",
    "practice-robustness.zip",
    "templates-farabbi.zip",
    "mi12-relative.zip",
    "mi12-within.zip",
    "mi12-calibration.xlsx",
    "mi12-calibration.private.zip",
)
HISTORY = (
    "full.zip",
    "profiles.zip",
    "s3-s5.zip",
    "mechanisms.zip",
    "transfer.zip",
    "practice-validation.zip",
    "longitudinal-local.zip",
    "longitudinal-partial.zip",
    "profiles-overnight.zip",
    "mi12.zip",
    "mi12-matched.xlsx",
    "MI12-round4-review.zip",
)
# Each row states the most granular input actually used, not an assertion of raw EEG validation.
SOURCES = {
    "Coverage": (
        "export",
        "learning / coverage + controls",
        "Read, retained and test trials. Six examples for fitting. OAS and power vs chance.",
    ),
    "Study coverage": (
        "export",
        "study / coverage",
        "Earlier model comparison. Denominators differ from learning.",
    ),
    "Consistency": (
        "scores",
        "extensive / Visits",
        "Stieger. Exceeding 70% cursor success once or repeatedly. Wilson interval.",
    ),
    "Profile counts": (
        "scores",
        "practice-robustness + extensive / Visits",
        "Overlap of the first-session ranking with a BACC-only screen.",
    ),
    "Checks": (
        "export",
        "learning / checks",
        "Event, timing, mapping, gain and cache checks by task.",
    ),
    "Signal checks": (
        "export",
        "learning / validation",
        "Recorded block counts and amplitude summaries.",
    ),
    "Transfer": (
        "scores",
        "report / scores.csv",
        "Transfer across dates. BACC in percent. AUC from 0 to 1.",
    ),
    "BCI IV 2a": (
        "scores",
        "report / scores.csv",
        "Two-hand filter bank. Sorted scores, no participant identifiers.",
    ),
    "Bank minus alternative": (
        "scores",
        "report / scores.csv",
        "Six contrasts in BCI IV 2a, differences in pp.",
    ),
    "Calibration": (
        "export",
        "study / effects + accuracy",
        "Larger balanced calibration minus six examples. Median total training size.",
    ),
    "Study contrasts": (
        "export",
        "study / effects",
        "All matched study comparisons. See unit, reference and family.",
    ),
    "Rest": (
        "scores",
        "overnight / transfer.csv",
        "Bilateral imagery versus instructed rest. Both class recalls in percent.",
    ),
    "Rest gains": (
        "scores",
        "overnight / transfer.csv",
        "Centering minus fixed model, in pp.",
    ),
    "Windows": (
        "scores",
        "study-audit / T scores + T temporal",
        "Stieger time windows in ms. Matched trial support follows the scoring code.",
    ),
    "Window changes": (
        "scores",
        "study-audit / T scores + T temporal",
        "Alternative window minus reference in pp. Shared donor models held fixed.",
    ),
    "Sequence control": (
        "export",
        "study-audit / A statistics",
        "Effects relative to chance or another timing condition, in pp.",
    ),
    "Rest geometry": (
        "scores",
        "extensive / B Geometry",
        "Equal hand mixture vs rest. Cross-product in squared log coordinates.",
    ),
    "Geometry changes": (
        "scores",
        "extensive / B Geometry",
        "Differences between phases. These values are not decoding accuracies.",
    ),
    "Six vs eight": (
        "predictions",
        "mi12-within / Trials + Blocks",
        "Only blocks with exactly four usable early examples in the smaller class.",
    ),
    "Axes": (
        "export",
        "extensive / B Tests",
        "Cross-validated class axes. K class means span at most K minus one directions.",
    ),
    "Geometry": (
        "export",
        "quality / Geometry",
        "Personal and leave-one-out group similarity. Balanced uses 16 trials per hand.",
    ),
    "Signal quality": (
        "export",
        "quality / Associations",
        "Beta lateralization vs geometry, unadjusted and partial Spearman correlations.",
    ),
    "Power and time": (
        "scores",
        "extensive / Visits + mi12-within / Blocks and Trials",
        "Task power vs pre-cue in dB, side and time effects. Outcomes are distinct.",
    ),
    "Individual changes": (
        "scores",
        "extensive / Visits + mi12-within / Blocks",
        "Late minus early in pp. Ranks are independent, never join across metrics.",
    ),
    "Associations": (
        "scores",
        "extensive / Visits",
        "Session one features vs later outcomes. Between-person Spearman rho.",
    ),
    "Errors": (
        "scores",
        "extensive / Visits + mi12-within / Blocks and Trials",
        "Ridge prediction error in pp. External hand cohorts and chronological MI-12.",
    ),
    "Forecast": (
        "scores",
        "extensive / Visits + mi12-within / Blocks and Trials",
        "Reference minus model absolute error. Positive favors the new predictor.",
    ),
    "Profiles": (
        "scores",
        "practice-robustness / Visits + extensive / Visits",
        "Initial ranks in BACC and beta. Later group means and differences.",
    ),
    "Profile interaction": (
        "scores",
        "practice-robustness + templates-farabbi / Visits",
        "S5 recipient stratum interaction. Positive cosine, beta and BACC above chance.",
    ),
    "Alignment": (
        "scores",
        "practice-robustness + templates-farabbi / Visits + mi12-relative / Transfer",
        "Matched strategies. Mean BACC, lower quartile and absolute change in pp.",
    ),
    "Bar calibration": (
        "predictions",
        "mi12-calibration / Effects + private Scores + mi12-relative",
        "Previous training, centering, threshold and full refit. See A to D in methods.",
    ),
    "Bar models": (
        "predictions",
        "mi12-calibration / Models + private Scores",
        "Rates and AUC checked from trial scores. Use identical denominators.",
    ),
    "Order and physiology": (
        "predictions",
        "mi12-calibration.private / Scores + mi12-relative",
        "Parity is a sensitivity analysis. Marker counts do not verify unrecorded events.",
    ),
    "Prior associations": (
        "export",
        "study / associations",
        "Power classifier at next visit. Distinguish within from between participants.",
    ),
    "Retention": (
        "export",
        "learning / retention",
        "Separation, dispersion and changes in log power across dates. Check the unit.",
    ),
    "Controls": (
        "export",
        "learning / controls",
        "BACC minus chance. Cue, order, high band, power, covariance and sensitivities.",
    ),
    "Models": (
        "export",
        "learning / benchmarks",
        "Inspect the reference and test set. Training budgets differ across panels.",
    ),
    "Calibration labels": (
        "export",
        "learning / label_budget",
        "Budget counts total known task examples. Earlier minus current where specified.",
    ),
    "Selection": (
        "export",
        "learning / decoder_selection",
        "Selection using prior visits. Panels and samples have separate eligibility.",
    ),
    "Fixed axis": (
        "export",
        "learning / fixed_axis",
        "Simulation under a stable direction. A control, separate from human results.",
    ),
    "Multiplicity": (
        "check",
        "learning / retention",
        "Sensitivity only. Broader Holm adjustment pooling two MI-12 tasks, full sample.",
    ),
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def locate(root, name, expected=None):
    paths = [p for p in root.rglob(name) if p.is_file()]
    if expected:
        paths = [p for p in paths if sha(p) == expected]
    if not paths:
        return None
    if len({sha(p) for p in paths}) != 1:
        raise ValueError(f"Conflicting versions of {name}. Supply one export set.")
    return min(paths)


def read(root, book, sheets, header=1):
    with ZipFile(root / (book + ".zip")) as arc:
        return pd.read_excel(
            io.BytesIO(arc.read("Results.xlsx")), sheet_name=sheets, header=header
        )


def stage(root, temp, expected=None):
    """Copy only uniquely identified files into private temporary storage."""
    records = {}
    for name in REQUIRED:
        file = locate(root, name, expected[name]["sha256"] if expected else None)
        if file is None:
            raise ValueError(f"Missing or changed input {name}")
        dest = temp / name
        shutil.copyfile(file, dest)
        records[name] = {"sha256": sha(dest), "use": "calculation"}
        if expected and records[name]["sha256"] != expected[name]["sha256"]:
            raise ValueError(f"File changed while staging {name}")
    with ZipFile(temp / "report.zip") as z:
        hashes = json.loads(z.read("manifest.json"))["checksums"]
        if not hashes or any(
            hashlib.sha256(z.read(k)).hexdigest() != v for k, v in hashes.items()
        ):
            raise ValueError("report.zip does not match its internal checksums")
        records["report.zip"]["members_checked"] = len(hashes)
    ledger = read(temp, "study-audit", "E sources").dropna(subset=["sha256"])
    for row in ledger.itertuples():
        name = row.archive + ".zip"
        if name in records:
            if row.sha256 != records[name]["sha256"]:
                raise ValueError(f"Study audit source mismatch in {name}")
            records[name]["lineage"] = "matched"
        else:
            good = locate(root, name, row.sha256)
            records[name] = {
                "lineage": "matched" if good else "unavailable",
                "use": "historical",
                "expected_sha256": row.sha256,
                "sha256": row.sha256 if good else None,
            }
        records[name]["commit"] = row.commit
    for name in HISTORY:
        if name in records:
            continue
        path = locate(root, name)
        records[name] = {"sha256": sha(path) if path else None, "use": "inventory only"}
    return records


def collect(root, temp):
    t = decoding.get_tables(root)
    data = read(
        root,
        "learning",
        [
            "coverage",
            "checks",
            "validation",
            "controls",
            "benchmarks",
            "decoder_selection",
            "retention",
            "label_budget",
            "fixed_axis",
        ],
        0,
    )
    q = read(root, "quality", ["Geometry", "Associations"])
    t["Geometry"], t["Signal quality"] = q["Geometry"], q["Associations"]
    t["Axes"] = read(root, "extensive", "B Tests")
    s = read(root, "study", ["coverage", "associations"], 0)
    t["Study coverage"] = s["coverage"]
    t["Prior associations"] = s["associations"].query("target=='next_power'")
    for name, key in zip(
        [
            "Checks",
            "Signal checks",
            "Controls",
            "Models",
            "Selection",
            "Retention",
            "Calibration labels",
            "Fixed axis",
        ],
        [
            "checks",
            "validation",
            "controls",
            "benchmarks",
            "decoder_selection",
            "retention",
            "label_budget",
            "fixed_axis",
        ],
        strict=True,
    ):
        t[name] = data[key]
    controls = t["Controls"].query("sample=='all' and contrast in ['power','oas']")
    a = controls.pivot(index="dataset", columns="contrast", values=["bacc", "p_holm"])
    a.columns = ["_".join(x) for x in a.columns]
    t["Coverage"] = data["coverage"].merge(
        a, how="left", on="dataset", validate="one_to_one"
    )
    r = t["Retention"]
    m = r[
        (r.dataset.str.startswith("mi12_")) & (r["sample"] == "all") & r.p.notna()
    ].copy()
    m["p_wide"] = multipletests(m.p, method="holm")[1]
    t["Multiplicity"] = m
    for name in [
        "Geometry",
        "Signal quality",
        "Prior associations",
        "Controls",
        "Coverage",
        "Models",
        "Selection",
        "Retention",
        "Calibration labels",
        "Multiplicity",
        "Study coverage",
        "Checks",
        "Signal checks",
        "Fixed axis",
    ]:
        g = t[name].copy()
        g["dataset"] = g.dataset.replace(SITES)
        t[name] = g
    for name, file in {
        "Associations": "associations",
        "Errors": "errors",
        "Forecast": "effect",
        "Consistency": "estimates/threshold",
        "Profile counts": "reference_groups",
        "Profiles": "reference_effects",
        "Profile interaction": "estimates/profiles",
        "Order and physiology": "additional",
        "Bar calibration": "calibration",
    }.items():
        t[name] = pd.read_csv(temp / (file + ".csv"))
    t["Bar models"] = pd.read_excel(root / "mi12-calibration.xlsx", sheet_name="Models")
    effects = pd.read_csv(temp / "estimates/effects.csv")
    t["Power and time"] = effects[
        effects.family.isin(["Time", "Side", "Power", "Within block", "Sensitivity"])
    ]
    t["Alignment"] = effects[
        effects.family.isin(["Strategies", "Rotation sensitivity"])
    ]
    traj = pd.read_csv(temp / "estimates/trajectories.csv")
    traj["change_pp"] = traj.late - traj.early
    g = traj.sort_values(["cohort", "measure", "change_pp"])
    g["rank"] = g.groupby(["cohort", "measure"]).cumcount() + 1
    t["Individual changes"] = g[["cohort", "measure", "rank", "change_pp"]]
    if set(t) != set(SOURCES):
        raise AssertionError("Unregistered table")
    return {k: t[k].reset_index(drop=True) for k in SOURCES}


def recalculate(root, expected=None):
    if not __debug__:
        raise ValueError(
            "Audit checks require assertions. Disable Python optimization."
        )
    with tempfile.TemporaryDirectory(prefix="mi-audit-") as tmp:
        temp = Path(tmp)
        inputs = temp / "sources"
        inputs.mkdir()
        records = stage(root, inputs, expected)
        for job in ("forecast", "stability", "reference_audit", "calibration_audit"):
            print(f"Checking {job}", flush=True)
            subprocess.run(
                [sys.executable, str(HERE / f"{job}.py"), str(inputs)],
                cwd=temp,
                check=True,
                stdout=subprocess.DEVNULL,
            )
        from measurements import collect_details

        base = collect(inputs, temp)
        return {**base, **collect_details(inputs)}, records
