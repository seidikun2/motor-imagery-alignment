"""Aggregate-only development report for the paired Stieger decoder experiment."""

import io
import json
import platform
import time
import zipfile
from collections import defaultdict
from importlib.metadata import version

import numpy as np
from matplotlib.figure import Figure
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from . import stieger, study
from .data import SEED
from .report import csv_bytes, provenance, publish, read_csv

FIELDS = ("task", "profile", "k", "selection", "decoder", "method")
ANCHOR = ("LR", study.REF, "8", "fixed", "rbf_svm", "translation")
CONTROL = (*ANCHOR[:4], "lr", "translation")


def group(rows):
    by_cell = defaultdict(dict)
    for r in rows:
        if r.get("ba_pct", "") == "":
            continue
        key = tuple(r[name] for name in FIELDS)
        pid = r["participant"]
        if pid in by_cell[key]:
            raise ValueError("Duplicate participant in study cell")
        by_cell[key][pid] = float(r["ba_pct"])
    return by_cell


def difference(first, second):
    return {p: x - second[p] for p, x in first.items() if p in second}


def estimate(values):
    out = {"participants": len(values)}
    if values:
        x = np.asarray(list(values.values()))
        out["estimate"] = float(x.mean())
        if len(x) > 1:
            draws = np.random.default_rng(SEED).choice(x, (2000, len(x))).mean(1)
            lo, hi = np.percentile(draws, [2.5, 97.5])
            out.update(ci_low=float(lo), ci_high=float(hi))
    return out


def primary(cells):
    delta = difference(cells.get(ANCHOR, {}), cells.get(CONTROL, {}))
    return {
        **dict(zip(FIELDS, ANCHOR, strict=True)),
        "contrast": "minus_lr",
        "unit": "pp",
        **estimate(delta),
        "worse_people": int(sum(v < 0 for v in delta.values())),
    }


def contrasts(cells):
    for key, values in cells.items():
        task, profile, k, selection, decoder, method = key
        meta = dict(zip(FIELDS, key, strict=True))
        yield dict(meta, contrast="bacc", unit="percent", **estimate(values))

        def compare(field, reference, meta=meta, values=values):
            control = dict(meta)
            control[field] = reference
            other = cells.get(tuple(control[f] for f in FIELDS), {})
            diff = difference(values, other)
            return dict(
                meta,
                contrast="minus_" + reference,
                unit="pp",
                **estimate(diff),
                worse_people=sum(v < 0 for v in diff.values()),
            )

        if decoder != "lr":
            yield compare("decoder", "lr")
        if decoder == "rbf_svm":
            yield compare("decoder", "linear_svm")
        if method != "identity":
            yield compare(
                "method", "identity" if method == "translation" else "translation"
            )
        if profile != study.REF:
            yield compare("profile", study.REF)
        if profile in ("bank_low", "bank_high"):
            yield compare("profile", "bank")
        if selection == "tuned":
            yield compare("selection", "fixed")
        if (
            profile == study.REF
            and selection == "fixed"
            and task != study.CROSS
            and k != "full"
        ):
            yield compare("k", "full")


def associations(cells, diagnostics):
    """Between-person Spearman correlations, using S1 physiology only."""
    for task in stieger.CLASSES:
        signals = {r["participant"]: r for r in diagnostics if r["task"] == task}
        for field in (
            "source_beta_lateral",
            "source_mu_lateral",
            "source_beta_bilateral",
            "source_mu_bilateral",
        ):
            for decoder in study.DECODERS:
                key = (task, study.REF, "8", "fixed", decoder, "translation")
                observations = [
                    (signals[p][field], y)
                    for p, y in cells.get(key, {}).items()
                    if field in signals[p]
                ]
                if not observations:
                    continue
                x, y = np.array(observations).T
                result = {
                    "task": task,
                    "predictor": field,
                    "outcome": "S3_translated_BACC",
                    "decoder": decoder,
                    "participants": len(x),
                }
                if len(x) >= 3 and np.ptp(x) and np.ptp(y):
                    result["rho"] = np.corrcoef(rankdata(x), rankdata(y))[0, 1]
                yield result


def display(s):
    if not s["participants"]:
        return "unavailable"
    text = f"{s['estimate']:+.2f} pp"
    if "ci_low" in s:
        text += f" [{s['ci_low']:+.2f}, {s['ci_high']:+.2f}]"
    return text


def narrative(title, cells, result, n, stats, correlations):
    lines = [
        f"# {title} | S1 to S3 | v{version('mi-alignment')}",
        "",
        "Can a nonlinear boundary recover information in the same representation?",
        "Main development comparison on horizontal trials, 5–35 Hz, PCA8, fixed C=1, translation with 16 unlabeled trials.",
        f"RBF SVM minus logistic regression = {display(result)}. Paired coverage {result['participants']}/{n}, worse for {result['worse_people']}.",
        "S1 fits the entire representation. S3 starts scoring after the first 16 eligible examples in each task. Sessions 5–11 remain untouched.",
        "",
        "## How much information transfers?",
        "",
        "Mean BACC (%) after translation, fixed decoders. Compare methods within rows. Chance is 25% for 2D and 50% otherwise.",
        "",
        "| Task | Logistic | Linear SVM | RBF SVM | RBF minus linear SVM (pp) | Paired n |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for task in (*stieger.CLASSES, study.CROSS):
        rows = [
            cells.get((task, study.REF, "8", "fixed", d, "translation"), {})
            for d in study.DECODERS
        ]
        paired = sorted(set.intersection(*(set(r) for r in rows)))
        if paired:
            lr, linear, rbf = [np.mean([r[p] for p in paired]) for r in rows]
            lines.append(
                f"| {task} | {lr:.2f} | {linear:.2f} | {rbf:.2f} | {rbf - linear:+.2f} | {len(paired)} |"
            )
    lines.extend(
        [
            "",
            "## What changes horizontal decoding?",
            "",
            "Paired S3 BACC differences in percentage points with exploratory 95% intervals. Each row changes one component of the PCA8 reference unless indicated. Positive favors the first condition.",
            "",
            "| Comparison | Logistic | Linear SVM | RBF SVM |",
            "|---|---:|---:|---:|",
        ]
    )
    for label, profile, k, selection, method, contrast in (
        (
            "Translation vs identity",
            study.REF,
            "8",
            "fixed",
            "translation",
            "minus_identity",
        ),
        (
            "Half rotation vs translation",
            study.REF,
            "8",
            "fixed",
            "half",
            "minus_translation",
        ),
        (
            "Full rotation vs translation",
            study.REF,
            "8",
            "fixed",
            "rotation",
            "minus_translation",
        ),
        ("PCA8 vs full tangent", study.REF, "8", "fixed", "translation", "minus_full"),
        ("2–45 vs 5–35 Hz", "2-45", "8", "fixed", "translation", "minus_5-35"),
        ("Four bands vs 5–35 Hz", "bank", "8", "fixed", "translation", "minus_5-35"),
        (
            "Add 2–5 Hz to four bands",
            "bank_low",
            "8",
            "fixed",
            "translation",
            "minus_bank",
        ),
        (
            "Add 35–45 Hz to four bands",
            "bank_high",
            "8",
            "fixed",
            "translation",
            "minus_bank",
        ),
        ("S1 tuning vs fixed", study.REF, "8", "tuned", "translation", "minus_fixed"),
    ):
        scores = {
            r["decoder"]: r
            for r in stats
            if (
                r["task"],
                r["profile"],
                r["k"],
                r["selection"],
                r["method"],
                r["contrast"],
            )
            == ("LR", profile, k, selection, method, contrast)
        }
        summary = [
            display(scores[d]) + f" (n={scores[d]['participants']})"
            if d in scores
            else "unavailable"
            for d in study.DECODERS
        ]
        lines.append("| " + " | ".join([label, *summary]) + " |")
    lines.extend(
        [
            "",
            "## Does earlier physiology track later BACC?",
            "",
            "Exploratory Spearman correlations across participants. S1 right-minus-left log power at C4 minus C3 vs S3 horizontal BACC after translation. The two sessions share a participant, with no shared test trials.",
            "",
        ]
    )
    for row in correlations:
        if row["task"] == "LR" and "rho" in row:
            lines.append(
                f"- {row['predictor']} / {row['decoder']} = {row['rho']:+.2f} (n={row['participants']})"
            )
    if not any(r["task"] == "LR" and "rho" in r for r in correlations):
        lines.append("Insufficient independent participants or variation.")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- LR denotes the horizontal task. The decoder code lr means logistic regression. UD means both hands versus instructed rest. LR_to_2D_LR changes both session and task context and reuses a subset of 2D trials.",
            "- Check RBF against both linear baselines. Identity uses no target calibration. Translation uses no labels. Half and full rotations use labeled prefixes only on binary tasks.",
            "- See contrasts.csv for paired changes by method, band, dimension and tuning. Negative effects and predicted class collapse matter. Empty estimates mean insufficient coverage. Intervals use participant resampling and are exploratory, without multiplicity adjustment.",
            "- associations.csv relates earlier S1 sensor contrasts to later S3 performance. Descriptive C3/C4 powers have no pre-cue baseline. Test powers never enter model fitting.",
            "- This offline cue window may contain visual and eye-movement information. The original quality flags can use future data. This does not measure cursor success, a shared cortical code or online performance.",
            "- Inspect manifest.json for dropped trials, time offsets and channels. sessions.csv records per-class recall, selected parameters and unavailable settings. A failure at an earlier stage covers its downstream settings.",
        ]
    )
    if title == "SIMULATION":
        lines.append(
            "- Synthetic software control only. No human recordings or physiological conclusions."
        )
    return "\n".join(lines) + "\n"


def plot(title, cells):
    fig = Figure(figsize=(11, 4.4), layout="constrained")
    a, b = fig.subplots(1, 2)
    fig.suptitle(f"{title}  |  S1 to S3  ·  16 calibration trials  ·  fixed models")
    for kind, label, color in zip(
        study.DECODERS,
        ("Logistic", "Linear SVM", "RBF SVM"),
        ("#006862", "#426792", "#a54325"),
        strict=True,
    ):

        def series(keys):
            return [
                np.mean(list(cells[k].values())) if cells.get(k) else np.nan
                for k in keys
            ]

        a.plot(
            study.DIMS,
            series(
                [("LR", study.REF, k, "fixed", kind, "translation") for k in study.DIMS]
            ),
            "o-",
            label=label,
            color=color,
        )
        methods = ["identity", "translation", "half", "rotation"]
        b.plot(
            methods,
            series([("LR", study.REF, "8", "fixed", kind, m) for m in methods]),
            "o-",
            label=label,
            color=color,
        )
    a.set(
        title="Horizontal task · translation",
        xlabel="Source PCA dimensions or full tangent",
    )
    b.set(title="Horizontal task · PCA8", xlabel="Alignment")
    b.set_xticks(range(4), ["None", "Translation", "Half angle", "Full angle"])
    if title == "SIMULATION":
        a.text(
            0.02,
            0.05,
            "64 unavailable with eight synthetic channels",
            transform=a.transAxes,
            fontsize=8,
            color="0.35",
        )
    for ax in (a, b):
        ax.axhline(50, ls="--", color="0.7")
        ax.set_ylabel("Mean BACC (%)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140)
    return buf.getvalue()


def verify(path):
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if archive.testzip() or manifest["zip_bytes"] != path.stat().st_size:
            raise ValueError("Invalid archive or size")
        result = primary(group(read_csv(archive, "sessions.csv")))
        if result != manifest["primary"]:
            raise ValueError("Mismatched primary result")
        return result


def investigate(path, root, n, overwrite):
    title = "SIMULATION" if root is None else "Stieger2021"
    start = time.monotonic()
    audit, diagnostics, rows = [], [], []
    with threadpool_limits(limits=1):
        for person in range(1, n + 1):
            print(f"{title} S1 to S3 · participant {person}/{n}", flush=True)
            rows.extend(study.participant(person, root, audit, diagnostics))
        cells = group(rows)
        result = primary(cells)
        stats = list(contrasts(cells))
        correlations = list(associations(cells, diagnostics))
        files = {
            "sessions.csv": csv_bytes(rows),
            "contrasts.csv": csv_bytes(stats or [result]),
            "diagnostics.csv": csv_bytes(
                diagnostics or [{"reason": "no_eligible_pairs"}]
            ),
            "associations.csv": csv_bytes(
                correlations or [{"reason": "no_eligible_pairs"}]
            ),
            "README.md": narrative(title, cells, result, n, stats, correlations),
            "overview.png": plot(title, cells),
        }
        manifest = dict(
            dataset=title,
            source=1,
            targets=[3],
            reserved=list(range(5, 12)),
            participants_planned=n,
            provenance="synthetic control"
            if root is None
            else "Stieger et al. 10.1038/s41597-021-00883-1, local MAT, Figshare revision unverified",
            **provenance(),
            python=platform.python_version(),
            versions={
                p: version(p)
                for p in (
                    "mi-alignment",
                    "numpy",
                    "scipy",
                    "scikit-learn",
                    "mne",
                    "pyriemann",
                    "matplotlib",
                )
            },
            primary=result,
            session_audit=audit,
            tasks=stieger.TASKS,
            targets_by_task=stieger.CLASSES,
            methods=["identity", "translation", "half", "rotation"],
            binary_only=["half", "rotation"],
            physiology="Source and test separately. C4 minus C3 right-minus-left and bilateral mean rest-minus-both, ln power in mu [8,13), beta [13,30) Hz",
            fixed="C=1. RBF gamma=1/(number of features times source variance over all entries)",
            reference="as stored, no additional reference or baseline"
            if root is not None
            else "synthetic",
            trial_selection="task then valid target, exclude nonzero artifact flags, validate clock, result index and finite crop. No selection by cursor outcome"
            if root is not None
            else "generated",
            events=stieger.EVENTS,
            cross_context="S1 LR to horizontal targets in S3 2D, subset before splitting",
            order="generated"
            if root is None
            else "MAT cell order, acquisition order unverified",
            prefix=study.PREFIX,
            window_s=[0.5, 2],
            native_hz=stieger.NATIVE_HZ,
            fs=stieger.OUTPUT_HZ,
            filter="Crop, interpolate marked EEG, order 4 Butterworth SOS forward-backward pad 27, polyphase 1:5",
            profiles=study.PIPELINES,
            dimensions=study.DIMS,
            decoders=study.DECODERS,
            representation="OAS, source Riemannian tangent and z-score per band, concatenate, optional unwhitened source PCA",
            tuning="5-35 PCA8, first three S1 runs train and last three validate. C = 1, 0.1, 10. RBF scale factors = 1, 0.25, 4. Refit on S1.",
            seed=SEED,
            bootstrap=2000,
            elapsed_seconds=round(time.monotonic() - start, 3),
            zip_bytes=0,
        )
        result = publish(path, files, manifest, overwrite, verify)
    print(
        f"{title} {path}  {path.stat().st_size} bytes, {manifest['elapsed_seconds']:.1f} s"
    )
    print(
        f"RBF SVM minus LR {display(result)}, {result['participants']}/{n} participants",
        flush=True,
    )
    if not result["participants"]:
        raise SystemExit(
            f"No primary pairs. Inspect sessions.csv and manifest.json in {path}."
        )
