"""Within-session LR measurements and longitudinal development contrasts."""

import io
import json
import time
import zipfile
from collections import defaultdict
from importlib.metadata import version

import numpy as np
from matplotlib.figure import Figure
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from . import stieger, study
from .data import SEED, Unavailable
from .model import features
from .report import csv_bytes, provenance, publish, read_csv
from .study_report import estimate

DAYS = stieger.PROFILE_DAYS
PAIRS = ((1, 3), (2, 4))
PCA_METRICS = {4: "bacc_pca4_pct", 8: "bacc_pct", 16: "bacc_pca16_pct"}
MULTICHANNEL = (*PCA_METRICS.values(), "bacc_full_pct", "separation", "block_cosine")
METRICS = (
    "cursor_pct",
    "bacc_pct",
    "separation",
    "mu_lateral",
    "beta_lateral",
    "late_cursor_pct",
    "early_mu_lateral",
    "early_beta_lateral",
    "block_cosine",
    "bacc_pca4_pct",
    "bacc_pca16_pct",
    "bacc_full_pct",
)


def geometry(cov, y, early):
    """Signed cross-product and cosine of disjoint-block contrasts in log space."""
    vals, vectors = np.linalg.eigh(cov)
    if np.any(vals <= 0):
        raise Unavailable("nonpositive_covariance")
    logs = (vectors * np.log(vals)[:, None, :]) @ vectors.transpose(0, 2, 1)

    def contrast(block):
        return logs[block & (y == 1)].mean(0) - logs[block & (y == 2)].mean(0)

    first, last = contrast(early), contrast(~early)
    product = float(np.sum(first * last))
    norms = np.linalg.norm(first), np.linalg.norm(last)
    result = {"separation": product, "early_norm": norms[0], "late_norm": norms[1]}
    if min(norms) > 1e-10:
        result["block_cosine"] = float(np.clip(product / np.prod(norms), -1, 1))
    return result


def measure(x, names, y, runs):
    """A fresh LR decoder for every session. Earlier runs train, later runs test."""
    cov, power = features(
        stieger.filter_epochs(x), names, prepared_hz=stieger.OUTPUT_HZ
    )
    t = study.Trials({study.REF: cov}, y, runs, power)
    return measure_trials(t)


def measure_trials(t):
    cov, power, y, runs = t.cov[study.REF], t.power, t.y, t.runs
    order = np.unique(runs)
    if len(order) != 6 or np.any(np.diff(runs) < 0):
        raise Unavailable("need_six_ordered_runs")
    early = runs < order[3]
    if any(np.sum(mask & (y == i)) < 2 for mask in (early, ~early) for i in (1, 2)):
        raise Unavailable("insufficient_class_in_block")
    first = study.Trials(
        {}, y[early], runs[early], {k: v[early] for k, v in power.items()}
    )
    result = {
        "early_n": int(early.sum()),
        "late_n": int((~early).sum()),
        **geometry(cov, y, early),
        **study.physiology(t, 0),
        **{"early_" + k: v for k, v in study.physiology(first, 0).items()},
    }
    try:
        train, test, pca, rank, _ = study.project(t, t, (study.REF,), early, ~early)
    except Unavailable as exc:
        result["decoder_reason"] = str(exc)
        return result

    def decode(a, b):
        pred = study.classifier("lr", a, y[early]).predict(b)
        return study.scores(y[~early], pred, (1, 2))["ba_pct"]

    result["rank"] = rank
    result["bacc_full_pct"] = decode(train, test)
    a, b = pca.transform(train), pca.transform(test)
    for k, metric in PCA_METRICS.items():
        if rank >= k:
            result[metric] = decode(a[:, :k], b[:, :k])
            result[f"retained_pca{k}"] = pca.explained_variance_ratio_[:k].sum()
    if rank < 8:
        result["decoder_reason"] = "rank_below_8"
    return result


def sessions(root, person, audit, *, longitudinal=False, transfer=None):
    """Keep every expected row, even if S1 or one of the middle sessions is absent."""
    pid = f"P{person:03}"
    days = stieger.LONGITUDINAL_DAYS if longitudinal else DAYS
    for day in days:
        row = {"participant": pid, "session": day}
        expand = transfer is not None and day in (1, 3, 5)
        try:
            if root is None:
                crops, names = study.synthetic(person, day)
                row["cursor_reason"] = "no_synthetic_behavior"
            else:
                crops, names = stieger.read_crops(
                    root,
                    person,
                    day,
                    audit=audit,
                    tasks=(1, 2, 3) if expand else (1,),
                    with_cursor=True,
                    longitudinal=longitudinal,
                )
                row["central_interpolated"] = bool(
                    {"C3", "C4"}.intersection(audit[-1]["interpolated"])
                )
            row["sensors"] = " ".join(names)
            if expand:
                errors = {}
                data = study.prepare(crops, names, errors=errors)
                if errors and root is not None:
                    audit[-1]["feature_errors"] = errors
                transfer[day] = data, names
                if "LR" not in data:
                    raise Unavailable("missing_horizontal_task")
                row.update(measure_trials(data["LR"]))
            else:
                x, y, runs = crops["LR"]
                row.update(measure(x, names, y, runs))
        except Unavailable as exc:
            row["eeg_reason"] = str(exc)
        if root is not None:
            row.update(audit[-1].get("cursor", {}))
        yield row


def series(rows, *, allowed_days=DAYS, metrics=METRICS):
    """Group measurements by participant and metric. Preserve the native session IDs."""
    data = defaultdict(dict)
    for r in rows:
        pid, day = r["participant"], int(r["session"])
        if day not in allowed_days or day in data[pid]:
            raise ValueError("Unexpected or duplicate profile session")
        data[pid][day] = r
    for pid, days in sorted(data.items()):
        for metric in metrics:
            available = [d for d in sorted(days) if days[d].get(metric, "") != ""]
            values = {d: float(days[d][metric]) for d in available}
            if (
                metric in MULTICHANNEL
                and len({days[d]["sensors"] for d in available}) > 1
            ):
                yield pid, metric, {}, "sensor_mismatch"
            else:
                yield pid, metric, values, ""


def trajectories(grouped):
    for pid, metric, s, reason in grouped:
        row = {"participant": pid, "metric": metric, "n": len(s), "reason": reason}
        if s:
            days = np.array(list(s))
            x = np.array(list(s.values()))
            row.update(
                first_session=days[0], last_session=days[-1], first=x[0], last=x[-1]
            )
            if len(s) >= 2:
                row.update(change=x[-1] - x[0], span=np.ptp(x))
            if len(s) >= 3:
                row["slope_per_session"] = np.polyfit(days, x, 1)[0]
                row["direction_reversal"] = bool(
                    np.any(np.diff(x) > 0) and np.any(np.diff(x) < 0)
                )
        yield row


def spearman(x, y):
    a, b = rankdata(x, axis=-1), rankdata(y, axis=-1)
    a -= a.mean(-1, keepdims=True)
    b -= b.mean(-1, keepdims=True)
    with np.errstate(invalid="ignore"):
        return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))


def association(x, y):
    """Participant-level Spearman association with a paired bootstrap."""
    row = {"participants": len(x)}
    if len(x) >= 3 and np.ptp(x) and np.ptp(y):
        row["rho"] = float(spearman(x, y))
        idx = np.random.default_rng(SEED).integers(len(x), size=(2000, len(x)))
        draws = spearman(x[idx], y[idx])
        row["valid_draws"] = int(np.isfinite(draws).sum())
        if row["valid_draws"] >= 1800:
            row["ci_low"], row["ci_high"] = np.nanpercentile(draws, [2.5, 97.5])
    return row


COMPARISONS = (
    ("cursor_pct", ("separation", "mu_lateral", "beta_lateral", "bacc_pct")),
    ("bacc_pct", ("separation", "mu_lateral", "beta_lateral")),
    ("late_cursor_pct", ("early_mu_lateral", "early_beta_lateral")),
    ("bacc_pct", ("early_mu_lateral", "early_beta_lateral")),
)


def summarize(grouped, *, pairs=PAIRS, metrics=METRICS, comparisons=COMPARISONS):
    changes, associations = [], []
    for first, last in pairs:
        delta = {k: {} for k in metrics}
        for pid, metric, s, _ in grouped:
            if first in s and last in s:
                delta[metric][pid] = s[last] - s[first]
        pair = f"S{last}-S{first}"
        for key, vals in delta.items():
            row = dict(pair=pair, metric=key, **estimate(vals))
            if vals:
                row.update(
                    median=float(np.median(list(vals.values()))),
                    increased=sum(x > 0 for x in vals.values()),
                )
            changes.append(row)
        for outcome, predictors in comparisons:
            for predictor in predictors:
                ids = sorted(delta[outcome].keys() & delta[predictor].keys())
                x, y = (
                    np.array([delta[key][p] for p in ids])
                    for key in (predictor, outcome)
                )
                row = {
                    "pair": pair,
                    "outcome_change": outcome,
                    "metric_change": predictor,
                    **association(x, y),
                }
                associations.append(row)
    return changes, associations


def overview(
    grouped, title, *, days=DAYS, decoder="bacc_pct", label="Within-day BACC (%)"
):
    fig = Figure(figsize=(12, 6), layout="constrained")
    fig.suptitle(f"{title}  |  Within-person observations • one line per participant")
    axes = fig.subplots(2, 3).ravel()
    for ax, k, heading in zip(
        axes,
        (METRICS[0], decoder, *METRICS[2:6]),
        (
            "Cursor result (%)",
            label,
            "Cross-block separation",
            "Mu lateralization",
            "Beta lateralization",
            "Late cursor result (%)",
        ),
        strict=True,
    ):
        traces = [s for _, metric, s, _ in grouped if metric == k and s]
        for s in traces:
            ax.plot(
                days,
                [s.get(day, np.nan) for day in days],
                "o-",
                ms=3,
                lw=1,
                alpha=0.4,
                color="#157477",
            )
        if not traces:
            ax.text(0.5, 0.5, "Unavailable", ha="center", transform=ax.transAxes)
        ax.set(title=heading, xticks=days, xlim=(days[0] - 0.2, days[-1] + 0.2))
        ax.set_xticklabels([f"S{d}" for d in days])
        ax.spines[["top", "right"]].set_visible(False)
    stream = io.BytesIO()
    fig.savefig(stream, format="png", dpi=140)
    return stream.getvalue()


def narrative(title, changes):
    lines = [
        f"# {title} | Within-person profiles",
        "",
        "Do changes in the recorded cursor outcome track changes in decoding, reproducible separation and central rhythms?",
        "S3 minus S1 is the main development comparison. S4 minus S2 is a smaller sensitivity analysis. Session numbers preserve gaps. Each metric uses its own matched participants.",
        "",
        "| Pair | Measure | n | Mean change | Median change | Increased |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in changes:
        if row["participants"]:
            lines.append(
                "| {pair} | {metric} | {participants} | {estimate:+.3f} | {median:+.3f} | {increased} |".format(
                    **row
                )
            )
    lines.extend(
        [
            "",
            "- Cursor percentages average valid binary outcomes per run, equally weighting six runs before EEG rejection. Check missing outcomes and result coding. Synthetic data have no cursor outcomes.",
            "- Within-day BACC trains on the first three LR runs and tests on the last three. bacc_pct uses PCA8. Compare its trajectory to PCA4, PCA16 and full tangent on the same trials. Changes in percentages are in percentage points.",
            "- Separation is the signed inner product of the two right-minus-left contrasts of log covariance matrices. Negative values are retained. Mu and beta are C4 minus C3 log-power lateralization, right minus left.",
            "- Profiles use available days. A slope needs three observations. Similar endpoints can hide a reversal. A small change alone cannot establish stability.",
            "- Associations correlate changes between the same two sessions across people. Early physiology versus late outcomes separates trial blocks. The decoder still trains on early trials. Shared labels, signal quality and the original alpha controller can induce associations.",
            "- A session number does not encode elapsed time. These exploratory data do not identify learning, training effects or natural subgroups. See docs/profiles.md for definitions and limits.",
        ]
    )
    return "\n".join(lines) + "\n"


def verify(path):
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read("manifest.json"))
        if z.testzip() or meta["zip_bytes"] != path.stat().st_size:
            raise ValueError("Invalid profile archive")
        rows = read_csv(z, "sessions.csv")
        expected = {
            (f"P{p:03}", d) for p in range(1, meta["planned"] + 1) for d in DAYS
        }
        if {(r["participant"], int(r["session"])) for r in rows} != expected:
            raise ValueError("Missing session rows")
        changes, _ = summarize(list(series(rows)))
        if changes != meta["changes"]:
            raise ValueError("Paired profile estimates differ")
        return changes


def profile_manifest(title, n, days, simulated, audit, changes, start):
    return dict(
        dataset=title,
        planned=n,
        sessions=days,
        reserved=list(range(max(days) + 1, 12)),
        **provenance(),
        session_audit=audit,
        changes=changes,
        seed=SEED,
        bootstrap=2000,
        versions={
            lib: version(lib)
            for lib in (
                "mi-alignment",
                "numpy",
                "scipy",
                "scikit-learn",
                "pyriemann",
                "mne",
            )
        },
        pipeline="LR only, 0.5 to 2 s cue, 5-35 Hz, 200 Hz, OAS, early-fit tangent, z-score, PCA8 and logistic regression C=1. Sensitivity with PCA4, PCA16 and full tangent.",
        geometry="Inner product and cosine of early and late mean log-covariance contrasts (right minus left), full matrices",
        physiology="Right minus left of C4 minus C3 ln power, mu [8,13), beta [13,30) Hz",
        behavior="No outcomes generated"
        if simulated
        else "Mean of six run-level valid binary result percentages before EEG exclusions. Local coding unverified.",
        provenance="Synthetic rhythm control"
        if simulated
        else "Local MAT, Stieger et al. 10.1038/s41597-021-00883-1, Figshare version unverified",
        interpretation="Offline development. No session substitution or imposed clusters.",
        elapsed_seconds=round(time.monotonic() - start, 2),
        zip_bytes=0,
    )


def profile(path, root, n, overwrite):
    title = "SIMULATION" if root is None else "Stieger2021 LR"
    start = time.monotonic()
    audit, rows = [], []
    with threadpool_limits(limits=1):
        for p in range(1, n + 1):
            print(f"{title} · profiles {p}/{n}", flush=True)
            rows.extend(sessions(root, p, audit))
        grouped = list(series(rows))
        changes, associations = summarize(grouped)
        files = {
            "README.md": narrative(title, changes),
            "sessions.csv": csv_bytes(rows),
            "trajectories.csv": csv_bytes(list(trajectories(grouped))),
            "changes.csv": csv_bytes(changes),
            "associations.csv": csv_bytes(associations),
            "overview.png": overview(grouped, title),
        }
        manifest = profile_manifest(title, n, DAYS, root is None, audit, changes, start)
        publish(path, files, manifest, overwrite, verify)
    print(f"{title} {path}  {manifest['elapsed_seconds']} s")
    if not any("bacc_pct" in r for r in rows):
        raise SystemExit(f"No valid within-session BACC. Check diagnostics in {path}.")
    for r in changes:
        if (
            r["pair"] == "S3-S1"
            and r["metric"] in ("cursor_pct", "bacc_pct")
            and r["participants"]
        ):
            print(
                "{metric} S3-S1 mean {estimate:+.2f} pp, median {median:+.2f} pp, n={participants}".format(
                    **r
                )
            )
