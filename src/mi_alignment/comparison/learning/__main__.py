"""Run the three analyses on one verified cohort and task at a time."""

import os
import tempfile
from collections import defaultdict
from io import StringIO
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from mi_alignment import checkpoints, replay_stats

from .. import analysis, cache, neural, sources
from ..__main__ import arguments
from . import replay, retention, selection, validation


def controls(rows, matrix, mi):
    """Separate an order effect from selection of blocks with all parity cells."""
    samples = {"all": matrix}
    if mi:
        balanced = analysis.panel(rows, "order_balanced")
        samples.update(
            order_matched=matrix.where(balanced.notna()), order_balanced=balanced
        )
        reviewed = [r for r in rows if r["report_known"] and not r["reported"]]
        if reviewed:
            samples["no_report"] = analysis.panel(reviewed)

    for sample, data in samples.items():
        tests = []
        for name in ("order", "cue", "high", "aux", "emg", "power", "oas"):
            values = data.reindex(columns=[name])[name].dropna()
            means = values.groupby(level=0).mean()
            test = replay_stats.estimate(name, means - 50, "pp")
            test.update(sample=sample, reference="chance", visits=len(values))
            if len(means) >= 3:
                test.update(bacc=means.mean())
            tests.append(test)
        yield from (r for r in replay_stats.holm(tests, "controls") if r["n"])


def summarize(visits, rows, mi):
    matrix = analysis.panel(rows)
    tables, trajectories = retention.summarize(visits, matrix)
    tables["fixed_axis"] = retention.fixed_axis(visits)
    tables["controls"] = pd.DataFrame(controls(rows, matrix, mi))
    # Keep archived training budgets separate from the new matched comparisons.
    tables["benchmarks"] = pd.DataFrame(
        r
        for r in analysis.effects(matrix, mi)
        if r["n"] >= 3
        and r["family"]
        in ("neural", "transfer", "Previous_to_Trn", "Trn_to_Bar", "LOSO")
    )
    selected, policies = selection.summarize(visits, rows)
    return dict(
        tables, **selected, private_geometry=trajectories, private_decoders=policies
    )


def _cached_tables(folder, version, site, visits, rows):
    """An interrupted run can resume at the last completed cohort."""
    key = checkpoints.digest(
        [
            version,
            site,
            [(v.qc["input_token"], v.markers) for v in visits],
            [(r["ids"], r["scores"], r["reported"], r["report_known"]) for r in rows],
        ]
    )

    def compute(_root, _person):
        tables = summarize(visits, rows, site.startswith("mi12_"))
        return {
            name: frame.to_json(orient="split", double_precision=15)
            for name, frame in tables.items()
            if not frame.empty
        }

    saved = checkpoints.part(folder, None, 0, key, False, compute)
    return {
        k: pd.read_json(StringIO(v), orient="split", dtype=False)
        for k, v in saved.items()
    }


def run(args):
    study = args.results / "study.parts"
    folder = args.results / "learning.parts"
    for root in (study, folder):
        root.mkdir(parents=True, exist_ok=True)
    base = cache.software(args.foundation)
    code = sorted(
        p for p in Path(__file__).parent.glob("*.py") if p.name != "report.py"
    )
    version = checkpoints.digest([base, pd.__version__, [cache.sha(p) for p in code]])
    print("Checking local inputs and previous study checkpoints", flush=True)
    jobs, issues, predictions, seeds = sources.inventory(args)
    output, coverage, suite = defaultdict(list), [], None

    def collect(site, name, frame):
        if frame.empty:
            return
        if name.startswith("private_"):
            frame.to_csv(folder / f"{site}-{name}.csv", index=False)
        else:
            output[name].append(frame.assign(dataset=site))

    for site in sorted(args.datasets, key=lambda s: not s.startswith("mi12_")):
        items = jobs.get(site, [])
        row = {
            "dataset": site,
            "found": len(items),
            "people": 0,
            "visits": 0,
            "status": "absent",
        }
        coverage.append(row)
        if not items:
            continue

        def issue(reason, site=site):
            issues.append({"dataset": site, "reason": reason})

        try:
            groups, initial, counts, audit = replay.recordings(
                site, items, study, folder, base, issue
            )
            row.update(
                read=counts["read"],
                trials=counts["trials"],
                retained=counts["retained"],
                strict_trials=counts["strict_trials"],
                incompatible=counts["incompatible"],
                unverified=counts["unverified"],
                extracted=counts["extracted"],
                status="unusable",
            )
            if audit:
                frame = pd.DataFrame(audit)
                collect(site, "private_audit", frame)
                for key, df in validation.summarize(frame).items():
                    collect(site, key, df)
                print(
                    f"{site} · {len(audit)} audited, {counts['incompatible']} mismatches, "
                    f"{counts['unverified']} without full native checks",
                    flush=True,
                )
            if not groups:
                continue
            if suite is None:
                suite = neural.setup(
                    args.models, args.cb_weights, issues, args.foundation
                )
            visits, rows, refits = replay.replay(
                site,
                study,
                base,
                predictions.get(site, {}),
                seeds,
                suite,
                groups,
                initial,
                issue,
            )
            if not visits:
                continue
            print(f"{site} · longitudinal analysis and matched comparisons", flush=True)
            frames = _cached_tables(folder, version, site, visits, rows)
            for name, df in frames.items():
                collect(site, name, df)
            row.update(
                people=len({v.person for v in visits}),
                visits=len(visits),
                test_trials=sum(len(v.test) for v in visits),
                refits=refits,
                fit_errors=sum(len(r["issues"]) for r in rows),
            )
            row["status"] = (
                "partial"
                if len(visits) < len(items) or row["unverified"] or row["fit_errors"]
                else "complete"
            )
        except sources.ERRORS as exc:
            row["status"] = "failed"
            issue("analysis / " + type(exc).__name__)
            print(f"{site} · analysis failed ({type(exc).__name__})", flush=True)

    tables = {"coverage": pd.DataFrame(coverage)}
    for key, parts in output.items():
        df = pd.concat(parts, ignore_index=True)
        df.insert(0, "dataset", df.pop("dataset"))
        tables[key] = df
    if issues:
        tables["issues"] = pd.DataFrame(issues).value_counts().reset_index(name="count")
    tables["models"] = pd.DataFrame(
        [
            {
                "requested": " ".join(args.models) or "classical",
                **(suite.metadata if suite else {}),
            }
        ]
    )
    from .report import write

    usable = any(row["visits"] for row in coverage)
    path = args.results / ("learning.zip" if usable else "learning-diagnostic.zip")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        temp = Path(tmp) / path.name
        write(temp, tables, base, version)
        temp.replace(path)
    print(tables["coverage"].to_string(index=False))
    print(path, flush=True)
    if not usable:
        raise SystemExit(
            "No usable visits. Inspect coverage and issues in the diagnostic archive."
        )
    if any(row["status"] == "failed" for row in coverage):
        raise SystemExit(
            "Partial analysis. Inspect coverage and issues, then rerun to resume."
        )
    if any(r["dataset"].startswith("mi12_") and not r["visits"] for r in coverage):
        print(
            "MI-12 incomplete. Check the Round 4 cache and the native recording drive."
        )
    return tables


def main(argv=None):
    os.umask(0o077)
    with threadpool_limits(limits=1):
        run(arguments(argv))


if __name__ == "__main__":
    main()
