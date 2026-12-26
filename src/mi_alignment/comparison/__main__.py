"""One local run across hand and leg datasets. No automatic data downloads."""

import argparse
import os
import tempfile
from collections import Counter, defaultdict
from dataclasses import replace
from functools import partial
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from mi_alignment import checkpoints

from . import analysis, cache, decoding, encoders, neural, sources
from .features import balanced


def arguments(argv):
    cli = argparse.ArgumentParser(prog="mi-study", description=__doc__)
    cli.add_argument(
        "--foundation",
        type=Path,
        default=Path.cwd().parent / "motor-imagery-foundation-models",
    )
    cli.add_argument("--results", type=Path, default=Path("results"))
    cli.add_argument("--native", type=Path, help="Stieger recording directory")
    for name in ("root", "zhou", "farabbi", "zuo", "imu"):
        cli.add_argument(
            "--" + name, type=Path, help="Override local dataset directory"
        )
    cli.add_argument(
        "--datasets", nargs="+", choices=sources.SITES, default=sources.SITES
    )
    cli.add_argument(
        "--models",
        nargs="*",
        choices=neural.OPTIONS,
        default=neural.OPTIONS,
        help="Optional models. Specify --models alone for classical methods only.",
    )
    cli.add_argument(
        "--cb-weights",
        type=Path,
        help="Local directory with Braindecode CBraMod model.safetensors",
    )
    args = cli.parse_args(argv)
    if args.native is None:
        args.native = sources.stieger_directory()
    args.datasets = tuple(dict.fromkeys(args.datasets))
    args.models = tuple(dict.fromkeys(args.models))
    return args


def strict_results(v):
    """Repeat within-visit calibration using only unrepaired trials within 200 µV."""
    early = v.early[v.clean[v.early]]
    test = v.test[v.clean[v.test]]
    try:
        train = balanced(v.y, early, 3)
        balanced(v.y, test, 3)
    except ValueError:
        return None
    subset = replace(v, test=test, train=train, early=early)
    scores, failures = {}, []
    for name in ("power", "oas", "relative", "svm", "lda", "dynamics"):
        feature, clf = ("power", name) if name in ("lda", "svm") else (name, "lr")
        try:
            scores[name] = decoding.fit(subset, feature, [(subset, train)], clf)
        except decoding.ERRORS as error:
            failures.append("strict_" + name + "_" + type(error).__name__)
    return {
        "person": v.person,
        "day": v.day,
        "ids": test.tolist(),
        "scores": scores,
        "issues": failures,
    }


def cohort(site, jobs, folder, version, predictions, seeds, issues, suite):
    roster, by_person = {}, defaultdict(list)
    counts, seen = Counter(), set()

    def issue(reason):
        issues.append({"dataset": site, "reason": reason})

    for i, (p, day, paths, token, load) in enumerate(
        sorted(jobs, key=lambda j: j[:2]), 1
    ):
        if i == 1 or i % 50 == 0 or i == len(jobs):
            print(f"{site} · {i}/{len(jobs)} recordings", flush=True)
        roster.setdefault(p, day)
        try:
            v, qc = cache.visit(folder, version, (site, p, day, token), paths, load)
        except sources.ERRORS as error:
            reason = (
                str(error)
                if str(error)
                in ("ambiguous_recording", "trial_identity", "trial_order", "timing")
                else type(error).__name__
            )
            issue("read / " + reason)
            continue
        if qc["fingerprint"] in seen:
            issue("Repeated EEG payload")
            continue
        seen.add(qc["fingerprint"])
        counts.update({k: n for k, n in qc.items() if isinstance(n, int)})
        counts["recordings_read"] += 1
        if v:
            by_person[p].append(v)
        else:
            issue("Fewer than three trials per class in a half")
    initial = {p: g[0] for p, g in by_person.items() if roster[p] == g[0].day}
    rows, strict = [], []
    # A participant checkpoint includes the donor cohort and the actual predictions.
    signature = checkpoints.digest(
        [
            version,
            site,
            seeds,
            suite.signature,
            [
                (
                    p,
                    v.day,
                    v.qc["input_token"],
                    v.qc["reported"],
                    v.qc["report_known"],
                    v.markers,
                    v.early.tolist(),
                    v.test.tolist(),
                    v.clean.tolist(),
                )
                for p, g in by_person.items()
                for v in g
            ],
            [(p, v.day) for p, v in initial.items()],
        ]
    )
    for n, (p, g) in enumerate(sorted(by_person.items()), 1):
        print(f"{site} · participant {n}/{len(by_person)}", flush=True)
        pred = [
            (day, k, y.tolist(), score)
            for (person, day), values in predictions.items()
            if person == p
            for k, (y, score) in values.items()
        ]
        token = checkpoints.digest([signature, p, pred])

        def compute(_root, _person, g=g):
            score = decoding.participant(
                g, initial, predictions, seeds, partial(neural.assess, suite)
            )
            return score, [row for v in g if (row := strict_results(v))]

        try:
            result, sens = checkpoints.part(folder, None, n, token, False, compute)
        except sources.ERRORS as error:
            issue("participant / " + type(error).__name__)
            continue
        rows.extend(result)
        strict.extend(sens)
        for r in result + sens:
            for reason in r["issues"]:
                issue(reason)
    summary = dict(
        dataset=site,
        found=len(jobs),
        people=len({r["person"] for r in rows}),
        visits=len(rows),
        strict_visits=len(strict),
        fit_errors=sum(len(r["issues"]) for r in rows + strict),
        test_trials=sum(len(r["ids"]) for r in rows),
        **counts,
    )
    tables = {}
    if rows:
        print(f"{site} · participant inference", flush=True)
        tables, profiles = analysis.summarize(rows, site.startswith("mi12"))
        tables["focus"] = analysis.focus(tables, site)
        profiles.to_csv(folder / (site + "-private.csv"))
        if strict:
            tests = analysis.effects(analysis.panel(strict), False, infer=False)
            strict_table = pd.DataFrame(tests).assign(sample="strict")
            tables["sensitivity"] = pd.concat(
                [tables["sensitivity"], strict_table], ignore_index=True
            )
    return summary, tables


def run(args):
    folder = args.results / "study.parts"
    folder.mkdir(parents=True, exist_ok=True)
    version = cache.software(args.foundation)
    print("Checking local caches and data directories", flush=True)
    jobs, issues, predictions, seeds = sources.inventory(args)
    tables = (
        encoders.archived(args.results, args.foundation) if "ubm" in args.models else {}
    )
    selected = set(args.datasets)
    if any(s.startswith("mi12") for s in selected):
        selected.add("MI-12")
    for key in list(tables):
        tables[key] = tables[key][tables[key].dataset.isin(selected)]
        if tables[key].empty:
            del tables[key]
    if "ubm" in args.models and not tables and not predictions:
        issues.append(
            {
                "dataset": "models",
                "reason": "No archived UBM results or compatible predictions",
            }
        )
    suite = (
        neural.setup(args.models, args.cb_weights, issues, args.foundation)
        if jobs
        else neural.Suite()
    )
    tables["models"] = pd.DataFrame(
        [{"requested": " ".join(args.models) or "classical", **suite.metadata}]
    )
    output = defaultdict(list)
    coverage = []
    for site in args.datasets:
        items = jobs.get(site, [])
        if not items:
            print(site, "· no local recordings")
            coverage.append(
                {
                    "dataset": site,
                    "found": 0,
                    "people": 0,
                    "visits": 0,
                    "status": "absent",
                }
            )
            continue
        try:
            row, frames = cohort(
                site,
                items,
                folder,
                version,
                predictions.get(site, {}),
                seeds,
                issues,
                suite,
            )
        except sources.ERRORS as error:
            print(site, "· failed", type(error).__name__, flush=True)
            issues.append(
                {"dataset": site, "reason": "cohort / " + type(error).__name__}
            )
            coverage.append(
                {
                    "dataset": site,
                    "found": len(items),
                    "people": 0,
                    "visits": 0,
                    "status": "failed",
                }
            )
            continue
        row["status"] = (
            "complete"
            if row["visits"] == row["found"]
            and not row["fit_errors"]
            and not row.get("missing_reference", 0)
            else "partial"
            if row["visits"]
            else "unusable"
        )
        coverage.append(row)
        for name, frame in frames.items():
            if not frame.empty:
                frame.insert(0, "dataset", site)
                output[name].append(frame)
    tables.update(
        {key: pd.concat(parts, ignore_index=True) for key, parts in output.items()}
    )
    tables["coverage"] = pd.DataFrame(coverage)
    if issues:
        tables["issues"] = pd.DataFrame(issues).value_counts().reset_index(name="count")
    from .report import write

    usable = any(r["visits"] for r in coverage)
    path = args.results / ("study.zip" if usable else "study-diagnostic.zip")
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        tmp = Path(temp) / path.name
        write(tmp, tables, version)
        tmp.replace(path)
    print(
        tables["coverage"][["dataset", "people", "visits", "status"]].to_string(
            index=False
        )
    )
    print(path, flush=True)
    if not usable:
        raise SystemExit(
            "No usable trial cache. See coverage and issues in study-diagnostic.zip."
        )


def main(argv=None):
    os.umask(0o077)
    with threadpool_limits(limits=1):
        run(arguments(argv))


if __name__ == "__main__":
    main()
