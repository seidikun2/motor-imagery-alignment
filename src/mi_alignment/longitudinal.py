"""Opt-in Stieger follow-up through S5. Keep the S3 to S5 pair independent of S1."""

import json
import time
import zipfile

import numpy as np
from threadpoolctl import threadpool_limits

from . import profiles, stieger
from .report import csv_bytes, publish, read_csv

DAYS = stieger.LONGITUDINAL_DAYS
ODD = (1, 3, 5)
PAIRS = ((3, 5), (1, 3), (1, 5), (2, 4))
PRIMARY = "S5-S3"
PCA16 = "bacc_pca16_pct"
DECODERS = (PCA16, "bacc_pct", "bacc_full_pct", "bacc_pca4_pct")
MARKERS = ("separation", "mu_lateral", "beta_lateral")
EARLY = ("early_mu_lateral", "early_beta_lateral")
METRICS = (
    *profiles.METRICS,
    "early_cursor_pct",
    "coverage_pct",
    "hits_all_pct",
    "run_sd_pp",
    "retained_pca4",
    "retained_pca8",
    "retained_pca16",
)
COMPARISONS = (
    ("cursor_pct", (*DECODERS, *MARKERS, "coverage_pct")),
    (PCA16, (*MARKERS, *EARLY)),
    ("bacc_pct", (*MARKERS, *EARLY)),
    ("late_cursor_pct", EARLY),
)
RUN_FIELDS = (
    "participant",
    "session",
    "run",
    "trials",
    "hits",
    "errors",
    "valid",
    "missing",
    "empty_or_absent",
    "nan",
    "invalid",
    "cursor_pct",
    "hit_timed",
    "hit_mean_s",
    "error_timed",
    "error_mean_s",
    "missing_timed",
    "missing_mean_s",
)


def run_table(audit):
    """Fixed columns even for the EEG-only synthetic control."""
    rows = []
    for rec in audit:
        for run in rec.get("cursor_runs", []):
            row = {"participant": rec["participant"], "session": rec["session"], **run}
            rows.append({k: row.get(k, "") for k in RUN_FIELDS})
    return csv_bytes(rows) if rows else (",".join(RUN_FIELDS) + "\r\n").encode()


def selected_series(rows, days):
    selected = [r for r in rows if int(r["session"]) in days]
    return list(profiles.series(selected, allowed_days=days, metrics=METRICS))


def paired_rows(grouped, first, last):
    """Describe the two visits for each ID, including those lost to follow-up."""
    people = {}
    for pid, metric, values, reason in grouped:
        row = people.setdefault(pid, {"participant": pid, "pair": f"S{last}-S{first}"})
        if reason:
            row["sensor_reason"] = reason
        if first in values and last in values:
            row[metric] = values[last] - values[first]
    return list(people.values())


def matched_models(paired):
    """Compare change correlations on the intersection of all four decoder samples."""
    sample = [r for r in paired if all(k in r for k in ("cursor_pct", *DECODERS))]
    cursor = np.array([r["cursor_pct"] for r in sample])
    for key in DECODERS:
        scores = np.array([r[key] for r in sample])
        row = {"pair": PRIMARY, "metric": key, **profiles.association(scores, cursor)}
        if len(sample):
            row.update(
                mean_change_pp=float(scores.mean()),
                both_increased=int(((cursor > 0) & (scores > 0)).sum()),
                cursor_up_bacc_down=int(((cursor > 0) & (scores < 0)).sum()),
            )
        yield row


def coverage(rows, primary_pairs):
    """Track S3 composition both with and without a usable S5 comparison."""
    s3 = {r["participant"]: r for r in rows if int(r["session"]) == 3}
    for metric in ("cursor_pct", PCA16, "separation"):
        for retained in (True, False):
            values = [
                float(s3[r["participant"]][metric])
                for r in primary_pairs
                if ("cursor_pct" in r and PCA16 in r) == retained
                and s3.get(r["participant"], {}).get(metric, "") != ""
            ]
            row = {"metric": metric, "primary_pair": retained, "s3_n": len(values)}
            if values:
                row["s3_mean"] = float(np.mean(values))
            yield row


def stages(trajectories):
    """Compare successive changes on the same people observed on all three days."""
    for key in METRICS:
        complete = [r for r in trajectories if r["metric"] == key and r["n"] == 3]
        row = {"metric": key, "participants": len(complete)}
        if complete:
            for column in ("s1", "s3", "s5", "s3_minus_s1", "s5_minus_s3"):
                row[column] = float(np.mean([r[column] for r in complete]))
            row["both_increased"] = sum(
                r["s3_minus_s1"] > 0 and r["s5_minus_s3"] > 0 for r in complete
            )
            row["reversals"] = sum(r["direction_reversal"] for r in complete)
            delta = profiles.estimate(
                {r["participant"]: r["second_minus_first"] for r in complete}
            )
            row["second_minus_first"] = delta["estimate"]
            if "ci_low" in delta:
                row.update(ci_low=delta["ci_low"], ci_high=delta["ci_high"])
        yield row


def tables(rows):
    changes, associations, individual = [], [], []
    for first, last in PAIRS:
        # Sensor consistency for an interval depends only on its two endpoints.
        grouped = selected_series(rows, (first, last))
        stats, correlations = profiles.summarize(
            grouped, pairs=((first, last),), metrics=METRICS, comparisons=COMPARISONS
        )
        for stat in stats:
            pairs = [
                (s[first], s[last])
                for _, k, s, _ in grouped
                if k == stat["metric"] and first in s and last in s
            ]
            if pairs:
                start, end = np.mean(pairs, axis=0)
                stat.update(start_mean=float(start), end_mean=float(end))
        changes.extend(stats)
        associations.extend(correlations)
        individual.extend(paired_rows(grouped, first, last))

    primary_pairs = [r for r in individual if r["pair"] == PRIMARY]
    primary = next(
        r
        for r in associations
        if r["pair"] == PRIMARY
        and r["outcome_change"] == "cursor_pct"
        and r["metric_change"] == PCA16
    )
    odd = selected_series(rows, ODD)
    trajectories = list(profiles.trajectories(odd))
    for tr, (_, _, values, _) in zip(trajectories, odd, strict=True):
        tr.update({f"s{day}": value for day, value in values.items()})
        if len(values) == 3:
            before, after = values[3] - values[1], values[5] - values[3]
            tr.update(
                s3_minus_s1=before, s5_minus_s3=after, second_minus_first=after - before
            )
    return {
        "changes.csv": changes,
        "associations.csv": associations,
        "individual_changes.csv": individual,
        "trajectories.csv": trajectories,
        "stages.csv": list(stages(trajectories)),
        "matched_models.csv": list(matched_models(primary_pairs)),
        "coverage.csv": list(coverage(rows, primary_pairs)),
    }, primary


def interval(r):
    if "ci_low" not in r:
        return "unavailable"
    return f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]"


def narrative(title, results, primary):
    lines = [
        f"# {title} | Longitudinal follow-up through session 5",
        "",
        "Does a change in valid cursor accuracy from S3 to S5 track a change in within-session PCA16 balanced accuracy (BACC)?",
        "",
    ]
    if title == "SIMULATION":
        lines.append("Synthetic EEG control only. No cursor results are simulated.")
    elif "rho" in primary:
        lines.append(
            f"Paired change correlation (Spearman) {primary['rho']:+.3f}, "
            f"95% interval {interval(primary)}, n = {primary['participants']}."
        )
    else:
        lines.append(
            f"Change correlation unavailable (n = {primary['participants']}). Check missingness and constant changes."
        )
    lines.extend(
        [
            "",
            "## S5 minus S3",
            "",
            "| Measure | People | S3 | S5 | Mean change | 95% interval | Median change | Increased |",
            "|---|---:|---:|---:|---:|---|---:|---:|",
        ]
    )
    for r in results["changes.csv"]:
        if r["pair"] == PRIMARY and r["participants"]:
            lines.append(
                "| {metric} | {participants} | {start_mean:.3f} | {end_mean:.3f} | "
                "{estimate:+.3f} | {ci} | {median:+.3f} | {increased} |".format(
                    **r, ci=interval(r)
                )
            )
    lines.extend(
        [
            "",
            "## Same participants across three visits",
            "",
            "| Measure | People | S1 | S3 | S5 | Both changes positive | Direction reversals |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in results["stages.csv"]:
        if r["participants"] and r["metric"] in (
            "cursor_pct",
            PCA16,
            *MARKERS,
            "coverage_pct",
        ):
            lines.append(
                "| {metric} | {participants} | {s1:.3f} | {s3:.3f} | {s5:.3f} | {both_increased} | {reversals} |".format(
                    **r
                )
            )
    if not any(r["participants"] for r in results["stages.csv"]):
        lines.append("No complete three-visit series.")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Percentages change in percentage points. Each row uses its own paired sample. See matched_models.csv for the same people across all four decoders. bacc_pct is PCA8.",
            "- Cursor accuracy weights the six valid-result run percentages equally. Compare coverage_pct and hits_all_pct with cursor_pct. Missing outcomes have unknown causes. See runs.csv for denominators and recorded durations.",
            "- BACC uses the first three horizontal runs for training and the last three for testing within each session. The cue window may contain visual information. The original controller itself uses lateralized alpha.",
            "- Separation measures agreement and magnitude of two right-minus-left log covariance contrasts. Mu and beta measure right minus left differences of C4 minus C3 log power.",
            "- Check coverage.csv for S3 differences by follow-up availability. Use trajectories.csv for S1, S3 and S5, with the original session numbers and no substitutions. S2 and S4 are a separate secondary comparison.",
            "- Two changes share S3. Reversals can reflect noise. Neither near-zero change nor a wide interval establishes a plateau. This observational analysis cannot identify a causal training effect.",
            "- Intervals resample people 2,000 times and are unadjusted. S3 already informed the PCA16 hypothesis. S6 is unused and S7 onward remains reserved for validation. See docs/longitudinal.md.",
        ]
    )
    return "\n".join(lines) + "\n"


def verify(path):
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read("manifest.json"))
        if z.testzip() or meta["zip_bytes"] != path.stat().st_size:
            raise ValueError("Invalid longitudinal archive")
        if (
            meta["sessions"] != list(DAYS)
            or meta["reserved"] != list(range(6, 12))
            or meta["validation_sessions"] != list(range(7, 12))
            or any(r["session"] not in DAYS for r in meta["session_audit"])
        ):
            raise ValueError("Unexpected longitudinal session boundary")
        rows = read_csv(z, "sessions.csv")
        expected = {
            (f"P{p:03}", d) for p in range(1, meta["planned"] + 1) for d in DAYS
        }
        if (
            len(rows) != len(expected)
            or {(r["participant"], int(r["session"])) for r in rows} != expected
        ):
            raise ValueError("Missing or repeated longitudinal session rows")
        results, primary = tables(rows)
        if primary != meta["primary"] or results["changes.csv"] != meta["changes"]:
            raise ValueError("Primary estimate or changes differ")
        for name, records in results.items():
            if csv_bytes(records) != z.read(name):
                raise ValueError(f"Inconsistent {name}")
        if z.read("runs.csv") != run_table(meta["session_audit"]):
            raise ValueError("Run summaries differ")
        return primary


def run_longitudinal(path, root, n, overwrite):
    title = "SIMULATION" if root is None else stieger.TITLE
    start = time.monotonic()
    audit, rows = [], []
    with threadpool_limits(limits=1):
        for p in range(1, n + 1):
            print(f"{title} · longitudinal {p}/{n}", flush=True)
            rows.extend(profiles.sessions(root, p, audit, longitudinal=True))
        write_report(path, root, n, overwrite, start, rows, audit)


def write_report(path, root, n, overwrite, start, rows, audit, *, extension=None):
    title = "SIMULATION" if root is None else stieger.TITLE
    results, primary = tables(rows)
    files = {
        "README.md": narrative(title, results, primary),
        "sessions.csv": csv_bytes(rows),
        "runs.csv": run_table(audit),
        **{name: csv_bytes(records) for name, records in results.items()},
        "overview.png": profiles.overview(
            selected_series(rows, ODD),
            title,
            days=ODD,
            decoder=PCA16,
            label="Within-day PCA16 BACC (%)",
        ),
    }
    changes = results["changes.csv"]
    meta = profiles.profile_manifest(
        title, n, DAYS, root is None, audit, changes, start
    )
    meta.update(
        mode="longitudinal",
        primary=primary,
        validation_sessions=list(range(7, 12)),
        pipeline="Horizontal 0.5 to 2 s cue, 5-35 Hz, 200 Hz, OAS, early-fit tangent and z-score, PCA16 and L2 logistic regression C=1. Compare PCA4, PCA8 and full tangent.",
        interpretation="S5-S3 follow-up of a hypothesis selected using S3. S1 baseline. S6 unused. S7 onward reserved.",
    )
    validate = verify
    if extension is not None:
        extra_files, settings, validate = extension
        meta.update(mode="overnight", overnight=settings)
        files.update(extra_files)
        files["README.md"] += (
            "\nSee transfer.md for the extended decoder, alignment and frequency comparisons.\n"
        )
    publish(path, files, meta, overwrite, validate)
    print(f"{title} {path}  {meta['elapsed_seconds']} s")
    for r in changes:
        if (
            r["pair"] == PRIMARY
            and r["metric"] in ("cursor_pct", PCA16)
            and r["participants"]
        ):
            print(
                "{metric} S5-S3 mean {estimate:+.2f} pp, n={participants}".format(**r)
            )
    if root is not None:
        if not primary["participants"]:
            raise SystemExit(
                f"No valid S3/S5 cursor and PCA16 pairs. Check diagnostics in {path}."
            )
        rho = f"{primary['rho']:+.3f}" if "rho" in primary else "unavailable"
        print(
            f"Cursor vs PCA16 change, Spearman rho {rho}, n={primary['participants']}"
        )
