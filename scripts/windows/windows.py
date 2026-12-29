"""Chronological motor imagery experiments. Each prediction belongs to one trial."""

import argparse
import os
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.stats import median_abs_deviation
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from window_data import add_arguments, blocks

from mi_alignment.comparison.features import balanced, covariance, tangent
from mi_alignment.replay_stats import estimate, holm

# Relative to the available segment (ms). Same decision time for the last four.
SEGMENTS = {
    "early": (0, 1000),
    "middle": (250, 1250),
    "late": (500, 1500),
    "half": (1000, 1500),
    "short": (750, 1500),
    "full": (0, 1500),
}
CROPS = ("early", "middle", "late")
REFERENCE = "middle"
CHOICES = (REFERENCE, "late", "crop_both", "power", "bank", "rbf", "lda")
# Reserve all planned comparisons in Holm correction even if data are missing.
CONTRASTS = {
    "timing": [
        ("early", "middle"),
        ("late", "middle"),
        ("half", "late"),
        ("short", "late"),
        ("full", "late"),
        ("full", "early"),
    ],
    "feeding": [
        ("crop_train", "middle"),
        ("crop_test", "late"),
        ("crop_both", "late"),
        ("crop_both", "crop_test"),
        ("crop_both", "full"),
        ("concatenate", "late"),
    ],
    "representation": [
        (s, REFERENCE) for s in ("power", "diagonal", "bank", "beta", "rbf", "lda")
    ],
    "calibration": [
        ("eight", "six"),
        ("twelve", "six"),
        ("middle", "six"),
        ("middle", "eight"),
    ],
    "selection": [("past_choice", REFERENCE), ("past_choice", "late")],
    "transfer": [
        ("previous", "middle"),
        ("centered", "previous"),
        ("pooled", "middle"),
        ("centered", "middle"),
    ],
    "control": [("high", "chance"), ("middle", "chance"), ("middle", "high")],
}


def windows(b):
    if b.views is not None:
        return dict(zip(CROPS, b.views, strict=True))
    return {
        k: b.x[:, :, round(a * b.fs / 1000) : round(c * b.fs / 1000)]
        for k, (a, c) in SEGMENTS.items()
    }


def retained(b):
    """Fit the range screen with early trials only, across common signal support."""
    data = windows(b)
    valid = np.ones(len(b.y), bool)
    for x in data.values():
        valid &= (np.ptp(x, axis=2) > 0).all(axis=1) & np.isfinite(x).all(axis=(1, 2))
        seen = set()
        for i in np.flatnonzero(valid):
            digest = sha256(np.ascontiguousarray(x[i])).digest()
            if digest in seen:
                valid[i] = False
            seen.add(digest)
    ranges = np.hstack([np.ptp(data[k], axis=2) for k in CROPS])
    z = np.log10(np.maximum(ranges, 1e-30))
    ref = z[b.early & valid]
    if len(ref) < 6:
        return np.zeros(len(b.y), bool)
    limit = 5 * np.maximum(median_abs_deviation(ref, axis=0, scale="normal"), 0.1)
    return valid & (np.abs(z - np.median(ref, axis=0)) <= limit).all(axis=1)


def bp(data, fs, lo, hi):
    sos = butter(4, [lo, hi], fs=fs, btype="bandpass", output="sos")
    return sosfiltfilt(sos, data, axis=-1)


def feature_arrays(b, idx):
    """Filter each crop independently. No samples beyond its end enter features."""

    def power(x):
        return 10 * np.log10(np.maximum(x.var(axis=-1), 1e-24))

    raw = windows(b)
    if b.source == "native":
        raw = {k: v - v.mean(axis=1, keepdims=True) for k, v in raw.items()}
    cov = {k: covariance(bp(v[idx], b.fs, 8, 30)) for k, v in raw.items()}
    f = {k: tangent(c) for k, c in cov.items()}
    x = raw[REFERENCE][idx]
    mu, beta, high = [bp(x, b.fs, *band) for band in ((8, 13), (13, 30), (35, 45))]
    f["diagonal"] = np.log(cov[REFERENCE].diagonal(axis1=1, axis2=2))
    f["power"] = np.hstack([power(mu), power(beta)])
    f["high"] = power(high)
    f["beta"] = tangent(covariance(beta))
    f["bank"] = np.hstack((tangent(covariance(mu)), f["beta"]))
    f["concatenate"] = np.hstack([f[k] for k in CROPS])
    return f


def decision(train_views, test_views, y, train, test, model="lr"):
    """Multiple views share a trial's weight. Reduce logits before scoring."""
    decoder = {
        "lr": LogisticRegression(C=1, max_iter=1500),
        "rbf": SVC(C=1, gamma="scale"),
        "lda": LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    }[model]
    pipe = make_pipeline(StandardScaler(), decoder)
    x = np.vstack([view[train] for view in train_views])
    weights = {}
    if len(train_views) > 1:
        if model != "lr":
            raise ValueError("Multi-view training requires logistic regression")
        weights["logisticregression__sample_weight"] = np.full(
            len(x), 1 / len(train_views)
        )
    pipe.fit(x, np.tile(y[train], len(train_views)), **weights)
    return np.mean([pipe.decision_function(v[test]) for v in test_views], axis=0)


def accuracy(scores, truth, n, stop):
    pred = (scores > 0).astype(int)
    r0, r1 = [100 * (pred[truth == k] == k).mean() for k in (0, 1)]
    return {
        "bacc": (r0 + r1) / 2,
        "recall0": r0,
        "recall1": r1,
        "constant_pct": 100 * int(np.ptp(pred) == 0),
        "training": n,
        "tests": len(truth),
        "end_ms": stop,
    }


def transfer(x, y, train, early, previous):
    """Previous eligible block only. Center its model with the current early mean."""
    old, labels = previous
    target = x[~early]
    shifted = target - x[early].mean(0) + old.mean(0)

    def score(data, classes, test):
        logits = decision(
            [data], [test], classes, np.arange(len(classes)), np.arange(len(test))
        )
        return accuracy(logits, y[~early], len(classes), 1250)

    return {
        "previous": score(old, labels, target),
        "centered": score(old, labels, shifted),
        "pooled": score(np.vstack([old, x[train]]), np.r_[labels, y[train]], target),
    }


def evaluate(f, y, early):
    """Chronological holdout for one visit. All conditions share the same test trials."""
    start, test = np.flatnonzero(early), np.flatnonzero(~early)
    n = min(np.bincount(y[start], minlength=2))
    if n < 3 or min(np.bincount(y[test], minlength=2)) < 2:
        return {}, None
    train = balanced(y, start, n)
    mid = [f[REFERENCE]]
    crops = [f[k] for k in CROPS]
    out = {}

    def add(key, tr, te, ids=train, model="lr", stop=1250):
        scores = decision(tr, te, y, ids, test, model)
        out[key] = accuracy(scores, y[test], len(ids), stop)

    for name, v in f.items():
        end = (
            SEGMENTS[name][1]
            if name in SEGMENTS
            else (1500 if name == "concatenate" else 1250)
        )
        add(name, [v], [v], stop=end)
    for name in ("rbf", "lda"):
        add(name, mid, mid, model=name)
    add("crop_train", crops, mid)
    add("crop_test", mid, crops, stop=1500)
    add("crop_both", crops, crops, stop=1500)
    for each, key in [(3, "six"), (4, "eight"), (6, "twelve")]:
        if n >= each:
            add(key, mid, mid, balanced(y, start, each))
    return out, train


def physiology(b, f, y, ids):
    """Use only the calibration period to define physiology and repeatability."""
    left, right = [ids[y[ids] == k] for k in (0, 1)]

    def contrast(x):
        return x[right].mean(0) - x[left].mean(0)

    x = f["beta"]

    def diff(a):
        return x[right[a]].mean(0) - x[left[a]].mean(0)

    k = len(left) // 2
    a, c = diff(slice(None, k)), diff(slice(-k, None))
    norm = np.linalg.norm(a) * np.linalg.norm(c)
    dispersion = np.mean([x[i].var(axis=0, ddof=1).sum() for i in [left, right]])
    z = {
        "cosine": (a @ c) / norm if norm else np.nan,
        "cross_product": a @ c,
        "centroid_distance": np.linalg.norm(contrast(x)),
        "dispersion": dispersion,
    }
    # These are task contrasts, without a pre-cue power reference.
    ch = b.channels
    for band, v in zip(("mu", "beta"), np.split(f["power"], 2, axis=1), strict=True):
        d = contrast(v)
        if b.dataset in ("stieger_UD", "stieger_2D"):
            z[band + "_contrast_db"] = d[
                [ch.index(c) for c in ("C3", "CZ", "C4")]
            ].mean()
        else:
            pairs = (
                [("FC1", "FC2"), ("C1", "C2"), ("CP1", "CP2")]
                if "C1" in ch
                else [("C3", "C4")]
            )
            z[band + "_contrast_db"] = (
                np.mean([d[ch.index(r)] - d[ch.index(l)] for l, r in pairs]) / 2
            )
    return z


def phase_control(b):
    """Native MI-12 only. Contrast fixation with instructed imagery in the same trials."""
    if b.fixation is None:
        return None
    task = windows(b)[REFERENCE]
    rest = b.fixation
    if task.shape != rest.shape:
        raise ValueError("Different phase durations")
    # Both phases of a trial share the original split and exclusion mask.
    ok = retained(b)
    ok &= np.isfinite(rest).all(axis=(1, 2)) & (np.ptp(rest, axis=-1) > 0).all(axis=1)
    if (ok & b.early).sum() < 6:
        return None
    z = np.log10(np.maximum(np.ptp(rest, axis=2), 1e-30))
    ref = z[ok & b.early]
    limit = 5 * np.maximum(median_abs_deviation(ref, axis=0, scale="normal"), 0.1)
    ok &= (np.abs(z - np.median(ref, axis=0)) <= limit).all(axis=1)
    early = b.early[ok]
    if early.sum() < 6 or (~early).sum() < 4:
        return None
    n = len(early)
    data = np.concatenate((rest[ok], task[ok]))
    data -= data.mean(axis=1, keepdims=True)
    y = np.repeat([0, 1], n)
    train = np.flatnonzero(np.tile(early, 2))
    test = np.flatnonzero(np.tile(~early, 2))
    features = tangent(covariance(bp(data, b.fs, 8, 30)))
    pred = decision([features], [features], y, train, test) > 0
    rest_acc, task_acc = 100 * np.mean(np.split(pred == y[test], 2), axis=1)
    out = {
        "dataset": b.dataset,
        "person": b.subject,
        "pairs": int((~early).sum()),
        "bacc": (rest_acc + task_acc) / 2,
        "fixation_pct": rest_acc,
        "imagery_pct": task_acc,
    }
    midline = [b.channels.index(s) for s in ("FCZ", "CZ", "CPZ")]
    for name, band in [("mu", (8, 13)), ("beta", (13, 30))]:
        power = bp(data[:, midline], b.fs, *band).var(axis=-1)
        pre, active = np.split(10 * np.log10(np.maximum(power, 1e-24)), 2)
        out[name + "_change_db"] = (active - pre)[~early].mean()
    return out


def phase_table(rows):
    results = []
    for site, g in pd.DataFrame(rows).groupby("dataset"):
        means = g.groupby("person").mean(numeric_only=True)
        tests = []
        for name in ["bacc", "mu_change_db", "beta_change_db"]:
            x = means[name]
            e = estimate(
                name,
                x.to_numpy() - 50 if name == "bacc" else x.to_numpy(),
                "pp over 50" if name == "bacc" else "dB",
            )
            tests.append(
                dict(
                    dataset=site,
                    blocks=len(g),
                    test_pairs=g.pairs.sum(),
                    mean=x.mean(),
                    **e,
                    fixation_pct=means.fixation_pct.mean(),
                    imagery_pct=means.imagery_pct.mean(),
                )
            )
        results.extend(holm(tests, "phase"))
    return pd.DataFrame(results)


def run_block(b, history, audit):
    keep = retained(b)
    site = b.dataset
    audit[site, "signal_or_duplicate_excluded_trials"] += int((~keep).sum())
    y, early = b.y[keep], b.early[keep]
    if any(
        min(np.bincount(y[m], minlength=2)) < limit
        for m, limit in [(early, 3), (~early, 2)]
    ):
        audit[site, "insufficient_class_counts_blocks"] += 1
        return [], None
    f = feature_arrays(b, keep)
    scores, train = evaluate(f, y, early)
    markers = physiology(b, f, y, train)
    ident = (site, b.source, b.subject, b.fs)
    prior = history[ident]
    day = int(b.visit)
    if prior and day <= prior[-1][0]:
        raise ValueError("Visits out of order")
    # Every candidate has the same 1.5 s maximum response deadline.
    if prior:
        chosen = max(CHOICES, key=lambda k: np.mean([s[k] for _, s in prior]))
        scores["past_choice"] = dict(scores[chosen], selected=chosen)
        scores.update(
            transfer(f[REFERENCE], y, train, early, history[ident + ("last",)])
        )
    history[ident + ("last",)] = (f[REFERENCE][train], y[train])
    prior.append((day, {k: scores[k]["bacc"] for k in CHOICES}))
    key = {
        "dataset": site,
        "source": b.source,
        "person": b.subject,
        "visit": day,
        "flag": b.flagged,
    }
    audit[site, "tested_blocks"] += 1
    audit[site, "tested_trials"] += int((~early).sum())
    return [dict(**key, model=k, **v) for k, v in scores.items()], dict(
        **key,
        **markers,
        bacc=scores[REFERENCE]["bacc"],
        calibrated=len(train),
        increment=scores["crop_both"]["bacc"] - scores["late"]["bacc"],
    )


def comparisons(g, key):
    """Match both methods by person and day before averaging, with equal person weight."""
    p = g.pivot(index=["person", "visit"], columns="model", values="bacc")
    p["chance"] = 50.0
    rows = []
    for family, pairs in CONTRASTS.items():
        tests = []
        for a, b in pairs:
            z = p.reindex(columns=[a, b]).dropna()
            if family == "calibration" and a == "middle":
                count = g[g.model == a].set_index(["person", "visit"]).training
                z = z.loc[count.reindex(z.index) > (6 if b == "six" else 8)]
            m = z.groupby(level=0).mean()
            d = m[a] - m[b]
            e = estimate(a, d.to_numpy(), "pp")
            tests.append(
                dict(
                    **key,
                    reference=b,
                    blocks=len(z),
                    **e,
                    bacc=m[a].mean(),
                    reference_bacc=m[b].mean(),
                    median=d.median() if len(d) else None,
                    gain10=int((d >= 10).sum()),
                    loss10=int((d <= -10).sum()),
                )
            )
        rows.extend(holm(tests, family))
    return rows


def adjusted_rank(df, marker, endpoint):
    """Partial rank association within a person. Adjust for day and trial count."""
    z = df[[marker, endpoint, "visit", "calibrated"]].dropna().rank()
    if len(z) < 8:
        return np.nan
    design = np.column_stack([np.ones(len(z)), z[["visit", "calibrated"]]])
    y = z[[marker, endpoint]].to_numpy()
    r = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    if np.min(r.std(axis=0)) < 1e-8:
        return np.nan
    return np.corrcoef(r.T)[0, 1]


def report(scores, signals, audit):
    output = {"Audit": pd.DataFrame(audit)}
    if not scores:
        return output
    s = pd.DataFrame(scores)
    phys = pd.DataFrame(signals)
    totals = []
    paired = []
    associations = []
    repeated = []
    choices = []
    signs = []
    for (site, src), g in s.groupby(["dataset", "source"]):
        base = {"dataset": site, "source": src}
        cuts = {"all": g}
        if site.startswith("mi12"):
            cuts["no_reported_muscle_use"] = g[g.flag.eq(False)]
        for label, df in cuts.items():
            if df.empty:
                continue
            key = dict(**base, sample=label)
            paired.extend(comparisons(df, key))
            for model, d in df.groupby("model"):
                m = d.groupby("person")[
                    ["bacc", "recall0", "recall1", "training", "constant_pct", "end_ms"]
                ].mean()
                totals.append(
                    dict(
                        **key,
                        model=model,
                        people=len(m),
                        blocks=len(d),
                        test_trials=int(d.tests.sum()),
                        **m.mean().to_dict(),
                    )
                )
        if "selected" in g:
            for model, n in g.selected.value_counts().items():
                choices.append(dict(**base, model=model, blocks=n))
        z = phys[(phys.dataset == site) & (phys.source == src)].sort_values("visit")
        persons = z.groupby("person")
        # No current test data enter predictors. One earliest visit per person.
        first = persons.head(1)
        means = persons.mean(numeric_only=True)
        for name in (
            "mu_contrast_db",
            "beta_contrast_db",
            "cosine",
            "cross_product",
            "centroid_distance",
            "dispersion",
        ):
            signs.append(
                dict(
                    **base,
                    marker=name,
                    people=int(means[name].count()),
                    mean=means[name].mean(),
                    median=means[name].median(),
                )
            )
        tests = []
        for endpoint in ["bacc", "increment"]:
            for marker in ("cosine", "mu_contrast_db", "beta_contrast_db"):
                effect = estimate(
                    marker,
                    first[marker].to_numpy(),
                    "rho",
                    y=first[endpoint].to_numpy(),
                )
                tests.append(dict(**base, endpoint=endpoint, **effect))
        associations.extend(holm(tests, "first_eligible_block"))
        tests = []
        for endpoint in ("bacc", "increment"):
            for marker in ("cosine", "mu_contrast_db", "beta_contrast_db"):
                correlations = [adjusted_rank(g, marker, endpoint) for _, g in persons]
                effect = estimate(marker, np.asarray(correlations), "mean rho")
                tests.append(dict(**base, endpoint=endpoint, **effect))
        repeated.extend(holm(tests, "within_person"))
    effects = pd.DataFrame(paired)
    pairs = [
        ("eight", "six"),
        ("full", "late"),
        ("crop_both", "late"),
        ("bank", "middle"),
        ("centered", "previous"),
        ("pooled", "middle"),
        ("past_choice", "middle"),
    ]
    selected = [
        (a, b) in pairs
        for a, b in zip(effects.contrast, effects.reference, strict=True)
    ]
    focus = effects.loc[
        np.asarray(selected) & effects["sample"].eq("all"),
        [
            "dataset",
            "source",
            "contrast",
            "reference",
            "n",
            "blocks",
            "bacc",
            "reference_bacc",
            "estimate",
            "lo",
            "hi",
            "p_holm",
            "gain10",
            "loss10",
        ],
    ]
    output.update(
        Overview=focus,
        Comparisons=effects,
        Performance=pd.DataFrame(totals),
        Physiology=pd.DataFrame(signs),
        Associations=pd.DataFrame(associations),
        Longitudinal=pd.DataFrame(repeated),
        Choices=pd.DataFrame(choices),
    )
    return output


def write(workbook, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream, pd.ExcelWriter(stream, engine="xlsxwriter") as x:
        header = x.book.add_format(
            {"bold": 1, "font_color": "white", "bg_color": "#153649"}
        )
        dec = x.book.add_format({"num_format": "0.0000"})
        pv = x.book.add_format({"num_format": "[<0.0001]0.00E+00;0.0000"})
        for sheet, df in workbook.items():
            if df.empty:
                continue
            df.to_excel(x, sheet_name=sheet, index=False)
            sh = x.sheets[sheet]
            if sheet == "Overview":
                col = df.columns.get_loc("estimate")
                sh.conditional_format(
                    1,
                    col,
                    len(df),
                    col,
                    {
                        "type": "data_bar",
                        "bar_color": "#B4D9D4",
                        "bar_negative_color": "#E4B59D",
                        "bar_solid": True,
                        "bar_axis_position": "middle",
                    },
                )
            sh.freeze_panes(1, 2)
            sh.autofilter(0, 0, len(df), len(df.columns) - 1)
            for i, column in enumerate(df):
                sh.write(0, i, column, header)
                sh.set_column(
                    i,
                    i,
                    max(
                        len(column) + 4,
                        16,
                        min(35, max(df[column].map(lambda v: len(str(v)))) + 2),
                    ),
                    pv
                    if column in ("p", "p_holm")
                    else dec
                    if pd.api.types.is_float_dtype(df[column])
                    else None,
                )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    path = args.output or args.results / datetime.now().strftime(
        "windows-%Y%m%d-%H%M%S.xlsx"
    )
    if path.exists():
        parser.error("Output exists. Choose another --output.")
    audit = []
    counts = Counter()
    history = defaultdict(list)
    scores = []
    signals = []
    phase = []
    with threadpool_limits(limits=1):
        for j, b in enumerate(blocks(args, audit), 1):
            if j == 1 or j % 25 == 0:
                print(f"{j} blocks read", flush=True)
            if b.fixation is not None:
                try:
                    with np.errstate(divide="raise", invalid="raise", over="raise"):
                        control = phase_control(b)
                    if control is not None:
                        phase.append(control)
                    else:
                        counts[b.dataset, "insufficient_phase_pairs_blocks"] += 1
                except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                    counts[b.dataset, "failed_phase_control_blocks"] += 1
            try:
                with np.errstate(divide="raise", invalid="raise", over="raise"):
                    rows, z = run_block(b, history, counts)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as err:
                counts[b.dataset, "failed_blocks_" + type(err).__name__] += 1
                continue
            if rows:
                scores.extend(rows)
                signals.append(z)
        audit.extend(
            {"dataset": k, "status": s, "count": v} for (k, s), v in counts.items()
        )
        tables = report(scores, signals, audit)
        if phase:
            tables["Fixation vs imagery"] = phase_table(phase)
        write(tables, path)
    print(path, flush=True)
    if not scores and not phase:
        parser.error(
            "No eligible blocks. Check Audit for missing data or failed checks."
        )
    for site in dict.fromkeys(args.datasets):
        print(
            f"{site}   {counts[site, 'tested_blocks']} blocks   {counts[site, 'tested_trials']} trials"
        )
    if any(not counts[site, "tested_blocks"] for site in args.datasets):
        print("Partial coverage. See Audit for missing datasets and exclusions.")
