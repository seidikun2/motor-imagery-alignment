"""Audit chronological MI-12 predictions from mi12-relative.zip and its local cache.

From the repository root, run uv run --locked python scripts/audit/calibration.py.
Whole-recording preprocessing was used. This is an offline diagnostic.
"""

import argparse
import os
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from mi_alignment import replay_stats
from mi_alignment.mi12 import analysis, workflow

K = analysis.PREFIX
KEY = ["person", "task", "day"]


def archived(report, index):
    """Match the archived scores to the private cache by record before dropping IDs."""
    with ZipFile(report) as z:
        book = pd.read_excel(
            BytesIO(z.read("Results.xlsx")), sheet_name=["Audit", "Transfer"], header=1
        )
    ids = book["Audit"].query("status == 'OK'")[["record", *KEY]]
    source = book["Transfer"][[*KEY, "recent_day", "recent_pct", "aligned_pct"]]
    link = source.merge(ids, on=KEY, validate="1:1")
    ready = index[index.status == "OK"]
    rows = ready.merge(
        link.drop(columns="person"), on=["record", "day", "task"], validate="1:1"
    )
    if rows.empty or not len(rows) == len(source) == len(ready):
        raise ValueError("Transfer keys differ from the approved cache.")
    return rows


def calibrate(source, target, k=K):
    """Produce scores without access to any test label. A,B share a direction."""
    x, y = source
    prefix, test = target.x[:k], target.x[k:]
    labels = target.y[:k]
    model = analysis.fit_decoder(x, y)
    shift = x.mean(axis=0) - prefix.mean(axis=0)
    a = model.decision_function(test)
    b = model.decision_function(test - prefix.mean(axis=0) + x.mean(axis=0))
    if not np.allclose(b - a, model.coef_[0] @ shift, atol=1e-9, rtol=1e-10):
        raise ValueError("Centering changed more than the intercept.")
    scores = {"A": a, "B": b}
    if np.unique(labels).size == 2:
        # The two supervised controls see the same 20 source + 8 current labels.
        features = np.vstack((x, prefix))
        train = np.concatenate((y, labels))
        base = model.decision_function(features)
        offset = brentq(
            lambda d: expit(base + d).mean() - train.mean(),
            -base.max() - 40,
            -base.min() + 40,
        )
        scores["C"] = a + offset
        scores["D"] = analysis.fit_decoder(features, train).decision_function(test)
    return scores


def evaluate(test, scores):
    """The two recalls are based on the exact same accepted test trials."""
    out = []
    for name, values in scores.items():
        pred = (values > 0).astype(int)
        left = 100 * np.mean(pred[test == 0] == 0)
        right = 100 * np.mean(pred[test == 1] == 1)
        out.append(
            {
                "model": name,
                "bacc": (left + right) / 2,
                "left_recall": left,
                "right_recall": right,
                "auc": roc_auc_score(test, values),
                "constant_pct": 100 * int(np.ptp(pred) == 0),
            }
        )
    results = pd.DataFrame(out).set_index("model")
    if not np.allclose(
        results.drop(index="D", errors="ignore").auc,
        results.loc["A", "auc"],
        rtol=0,
        atol=1e-10,
    ):
        raise ValueError(
            "Within-visit AUC changed after an intercept shift. Inspect ties."
        )
    return results


def replay(index, rows):
    lookup = {t.record: t for t in index.itertuples()}
    sources = {}
    for person, group in index.query("task=='Trn1' and target10==True").groupby(
        "person"
    ):
        sources[person] = {r.day: r.record for r in group.itertuples()}

    @lru_cache(maxsize=32)
    def training(record):
        visit = workflow.cached_visit(lookup[record])
        take = analysis._training_rows(visit)
        return visit.x[take], visit.y[take]

    tables, trials = [], []
    for i, row in enumerate(rows.itertuples(), 1):
        days = [d for d in sources.get(row.person, {}) if d < row.day]
        if len(days) < 2 or max(days) != row.recent_day:
            raise ValueError("Training chronology differs from the original report.")
        t = workflow.cached_visit(lookup[row.record])
        y = t.y[K:]
        if (
            min(analysis._counts(t.y)) < analysis.TARGET_PER_SIDE
            or min(analysis._counts(y)) < 3
        ):
            raise ValueError("Target eligibility differs from the original report.")
        scores = calibrate(training(sources[t.person][max(days)]), t)
        result = evaluate(y, scores)
        if not np.allclose(
            result.loc[["A", "B"], "bacc"],
            [row.recent_pct, row.aligned_pct],
            rtol=0,
            atol=1e-6,
        ):
            raise ValueError(
                f"Replayed BACC mismatch in anonymous block {i}. Check versions and cache."
            )
        meta = {
            "person": t.person,
            "task": t.task,
            "day": t.day,
            "source_day": max(days),
        }
        tables.append(
            result.reset_index().assign(**meta, flagged=row.flagged, tests=len(y))
        )
        log = pd.DataFrame(
            dict(position=np.arange(K + 1, len(t.y) + 1), true_leg=y, **meta)
        )
        for label, v in scores.items():
            log[label + "_score"] = v
            log[label + "_pred"] = (v > 0).astype(int)
        trials.append(log)
        if i % 200 == 0:
            print(f"{i}/{len(rows)} tests verified.", flush=True)
    return pd.concat(tables, ignore_index=True), pd.concat(trials, ignore_index=True)


def summarize(blocks):
    """No pooled trial inference. Differences are matched before averaging by person."""
    metrics = ["bacc", "auc", "left_recall", "right_recall", "constant_pct"]
    people = (
        blocks.groupby(["task", "person", "flagged", "model"])[metrics]
        .mean()
        .reset_index()
    )
    counts = blocks.groupby(["task", "person", "model"]).size().rename("visits")
    people = people.merge(
        counts.reset_index(), on=["task", "person", "model"], validate="1:1"
    )
    tests = []
    for task, g in blocks.groupby("task"):
        for metric, pairs in [
            ("bacc", ["BA", "CA", "DC"]),
            ("auc", ["A0", "DA"]),
            ("constant_pct", ["BA"]),
        ]:
            p = g.pivot(
                index=["person", "day", "flagged"], columns="model", values=metric
            ).reindex(columns=list("ABCD"))
            if metric == "auc":
                p["0"] = 0.5
            for pair in pairs:
                a, b = pair
                family = (
                    "Historical replay"
                    if task == "BarTrn1" and pair == "BA" and metric == "bacc"
                    else "Secondary"
                )
                complete = p[[a, b]].dropna()
                for name, data in [
                    ("All", complete),
                    (
                        "Without reported muscle use",
                        complete[~complete.index.get_level_values("flagged")],
                    ),
                ]:
                    means = data.groupby(level="person").mean()
                    delta = means[a] - means[b]
                    unit = "AUC" if metric == "auc" else "pp"
                    contrast = "A minus chance" if b == "0" else f"{a} minus {b}"
                    r = replay_stats.estimate(contrast, delta.to_numpy(), unit)
                    if 0 < len(delta) < 3:
                        r["estimate"] = delta.mean()
                    tests.append(
                        dict(
                            **r,
                            task=task,
                            sample=name,
                            metric=metric,
                            visits=len(data),
                            mean=means[a].mean(),
                            reference=means[b].mean(),
                            group=family if name == "All" else "Sensitivity",
                        )
                    )
    effects = []
    for name in ["Historical replay", "Secondary", "Sensitivity"]:
        effects.extend(
            replay_stats.holm([r for r in tests if r["group"] == name], name)
        )
    return people, pd.DataFrame(effects)


def write_book(path, tables):
    with pd.ExcelWriter(
        path,
        engine="xlsxwriter",
        engine_kwargs={
            "options": {"strings_to_formulas": False, "strings_to_urls": False}
        },
    ) as writer:
        head = writer.book.add_format(
            {"bg_color": "#165162", "font_color": "white", "bold": True}
        )
        for name, frame in tables.items():
            frame.to_excel(
                writer, sheet_name=name, index=False, header=False, startrow=1
            )
            sheet = writer.sheets[name]
            sheet.freeze_panes(1, 1)
            sheet.autofilter(0, 0, len(frame), len(frame.columns) - 1)
            for j, col in enumerate(frame):
                sheet.write(0, j, col, head)
                sheet.set_column(
                    j,
                    j,
                    max(
                        13,
                        len(col) + 3,
                        min(100, max(frame[col].astype(str).map(len), default=0) + 2),
                    ),
                )


def model_summary(blocks):
    metrics = ["bacc", "auc", "left_recall", "right_recall", "constant_pct"]
    frames = []
    paired = blocks.merge(blocks.loc[blocks.model == "D", KEY], on=KEY, validate="m:1")
    for sample, g in [("Eligible blocks", blocks), ("Common A-D", paired)]:
        means = g.groupby(["task", "model", "person"])[metrics].mean()
        summary = means.groupby(["task", "model"]).mean()
        summary["people"] = means.groupby(["task", "model"]).size()
        summary["blocks"] = g.groupby(["task", "model"]).size()
        frames.append(summary.reset_index().assign(sample=sample))
    return pd.concat(frames, ignore_index=True)


def run(report, output, overwrite=False):
    private = output.with_suffix(".private.zip")
    if output.resolve() == report.resolve() or private.resolve() == report.resolve():
        raise ValueError("Choose a separate output for the calibration report.")
    if not overwrite and (output.exists() or private.exists()):
        raise ValueError(
            "Report already exists. Use --output for a new name or --overwrite."
        )
    index, version = workflow.relative_index(report)
    # The private audit status precedes the transfer eligibility column after merging.
    if "status_y" in index:
        if not index["status_x"].eq("OK").all():
            raise ValueError("The private visit index includes an unapproved file.")
        index = index.drop(columns="status_x").rename(columns={"status_y": "status"})
    rows = archived(report, index)
    blocks, log = replay(index, rows)
    people, effects = summarize(blocks)
    guide = {
        "Design": "Historical offline replay only. Whole-file quality screening. No new expert selection.",
        "A": "Previous eligible training day, first 10 per leg, L2 logistic regression C=1.",
        "B": "A with intercept shifted using the first eight unlabelled target trials.",
        "C": "Fixed A direction, intercept fitted with the same 20 source and 8 labelled target trials.",
        "D": "Full refit with the same 28 labels as C. Both C and D require both sides in the prefix.",
        "Test": "All remaining accepted trials. Original cue parity cannot be recovered from this cache.",
        "Checks": "A and B reproduced the archive. Within-block AUC unchanged for intercept-only shifts.",
        "Units": "BACC and recall in percent. Constant rate is the percentage of single-answer tests.",
        "Inference": "Paired visits, then equal people. Bootstrap 95% CI and participant sign flips. Holm per family.",
        "AUC": "ROC area per test. 0.5 indicates chance ordering. A, B and C must agree within each block.",
        "Privacy": "Trial scores, flags and individual summaries stay in the separate private archive.",
        "Signal": "The cache cannot verify raw gain, EMG, acquisition map or causality. No online inference.",
        "Version": version,
        "Input SHA256": sha256(report.read_bytes()).hexdigest(),
        "Script SHA256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    coverage = index.groupby(["task", "status"]).size().reset_index(name="blocks")
    models = model_summary(blocks)
    tables = {
        "Guide": pd.DataFrame(guide.items(), columns=["Item", "Description"]),
        "Effects": effects,
        "Coverage": coverage,
        "Models": models,
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        write_book(folder / "summary.xlsx", tables)
        with ZipFile(folder / "personal.zip", "w", ZIP_DEFLATED) as z:
            for name, data in [("People", people), ("Visits", blocks), ("Scores", log)]:
                z.writestr(name + ".csv", data.to_csv(index=False))
        (folder / "personal.zip").replace(private)
        (folder / "summary.xlsx").replace(output)
    print(
        f"{len(rows)} matched tests. Saved {output}. Keep the .private.zip file local."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path, default=Path("results/mi12-relative.zip")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/mi12-calibration.xlsx")
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output.suffix != ".xlsx":
        parser.error("Select a separate .xlsx output.")
    os.umask(0o077)
    with threadpool_limits(limits=1):
        try:
            run(args.report, args.output, args.overwrite)
        except (ValueError, FileNotFoundError, BadZipFile, KeyError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
