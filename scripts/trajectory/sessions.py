"""Fit on the last complete Trn. Test each subsequent BarTrn without adapting."""

from collections import Counter, defaultdict
from datetime import date

import activation
import calibration as cal
import capacity
import control
import experiment
import native
import numpy as np
import pairing
import quality
from quality import DATASET, ERRORS
from sklearn.covariance import OAS
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from mi_alignment.comparison import mi12
from mi_alignment.comparison.decoding import cosine
from mi_alignment.comparison.features import balanced, tangent


def _markers(x, z, y, pairs):
    """Estimate geometry and power on Trn only. Equal weight for each leg."""
    a = balanced(y, np.arange(len(y)), 3)
    b = balanced(y, np.arange(len(y))[::-1], 3)
    other = np.setdiff1d(np.arange(len(y)), np.r_[a, b])
    left, right = (z[other[y[other] == k]] for k in (0, 1))
    noise = np.vstack([left - left.mean(0), right - right.mean(0)])
    precision = OAS(assume_centered=True).fit(noise).precision_
    u = cal.contrast(z[a], y[a])
    v = cal.contrast(z[b], y[b])
    out = {
        "repeat": cosine(u, v),
        "crossnobis": float(u @ precision @ v / len(u)),
        "dispersion": float(np.mean([z[y == k].var(0, ddof=1).mean() for k in (0, 1)])),
        "training_pairs": len(pairs),
    }
    for name in ("mu", "beta"):
        data = x[name][pairs][:, native.CENTER].mean(1)
        labels = x["y"][pairs]
        if cal.enough(labels, 3) and np.isfinite(data).all():
            sides = [data[labels == k].mean() for k in (0, 1)]
            out[name + "_db"] = float(np.mean(sides))
            out[name + "_right_minus_left_db"] = float(sides[1] - sides[0])
    return out


def _ordered(x, ids):
    p = x["position"][ids]
    return np.column_stack((p, p % 2))


def calibrate(item, x, day):
    """All model fitting, artifact limits and source markers precede BarTrn."""
    envelope = quality.limits(x, "ptp", np.arange(min(8, len(x["y"]))))
    ids = quality.eligible(item, x, envelope)
    z = tangent(x["cov"][ids])
    y = x["y"][ids]
    if not cal.enough(y, item["minimum_per_leg"]):
        raise native.Rejected("insufficient_train_per_side")
    fixation = quality.limits(x, "fixation_ptp", ids)
    paired = quality.keep(x, "fixation_ptp", fixation)[ids]
    pairs = ids[paired]
    order = _ordered(x, ids)
    models = {
        "refit": activation.fit(z, y),
        "svm": make_pipeline(StandardScaler(), SVC(C=1, gamma="scale")).fit(z, y),
        "order": activation.fit(order, y),
        "joint": activation.fit(np.c_[z, order], y),
    }
    for n in experiment.PREFIXES:
        if n < len(y) and cal.enough(y[:n]):
            models[f"prefix{n}"] = activation.fit(z[:n], y[:n])
    phase = None
    if cal.enough(y[paired], 3):
        phases = np.vstack((x["fixation"][pairs], z[paired]))
        phase = activation.fit(phases, np.repeat([0, 1], len(pairs)))
    return {
        "day": day,
        "token": item["token"],
        "rate": item["sfreq_hz"],
        "ids": ids,
        "train": x["position"][ids].tolist(),
        "phase_ids": x["position"][pairs].tolist(),
        "truth": y,
        "digests": set(x["digests"]),
        "models": models,
        "phase": phase,
        "z": z,
        "markers": _markers(x, z, y, pairs),
        "duration": {
            "calibration_s": float(x["window_end_s"][ids[-1]]),
            **{
                f"prefix{n}_s": float(x["window_end_s"][ids[n - 1]])
                for n in experiment.PREFIXES
                if f"prefix{n}" in models
            },
        },
        "envelope": envelope,
        "fixation": fixation,
    }


def _commands(row, x, ids, z, model, fixed):
    """Retain omissions in the denominator of instructed command trials."""
    valid = quality.keep(x, "fixation_ptp", model["fixation"])[ids]
    test = ids[valid]
    y = x["y"][test]
    if model["phase"] is None or not cal.enough(y):
        return
    row["phase_pairs"] = len(test)
    log = row["decisions"] = {"ids": x["position"][test].tolist(), "truth": y.tolist()}
    for prefix, m in (("", model), ("frozen_", fixed)):
        if m is None or m["phase"] is None:
            continue
        scores = m["phase"].decision_function(
            np.vstack([x["fixation"][test], z[valid]])
        )
        before, active = np.split(scores > 0, 2)
        side = m["models"]["refit"].decision_function(z[valid])
        pred = np.where(active, side > 0, -1)
        log[prefix + "phase"] = scores.tolist()
        log[prefix + "side"] = side.tolist()
        row[prefix + "phase"] = 50 * ((~before).mean() + active.mean())
        row[prefix + "command"] = control._balanced(pred == y, y)
        row[prefix + "wrong"] = control._balanced((pred >= 0) & (pred != y), y)
        row[prefix + "miss"] = control._balanced(pred == -1, y)
        if not prefix:
            row["paired_side"] = control._balanced((side > 0) == y, y)
            row["fixation_calls"] = 100 * before.mean()
            row["task_calls"] = 100 * active.mean()


def evaluate(train, bar, x, target, model, frozen, neural):
    """Apply a common BarTrn test set to all decoders. No target fitting."""
    if model["rate"] != bar["sfreq_hz"]:
        raise native.Rejected("sampling_rate_mismatch")
    if model["token"] != train["token"] or not model["digests"].isdisjoint(
        target["digests"]
    ):
        raise native.Rejected("repeated_epoch")
    if frozen is not None and not frozen["digests"].isdisjoint(target["digests"]):
        raise native.Rejected("repeated_frozen_epoch")
    ids = quality.eligible(bar, target, model["envelope"])
    z = tangent(target["cov"][ids])
    y = target["y"][ids]
    bar["retention_bacc"] = cal.metrics(
        y, model["models"]["refit"].decision_function(z)
    )["bacc"]
    if not cal.enough(y, bar["minimum_per_leg"]):
        bar["retention_log"] = {
            "ids": target["position"][ids].tolist(),
            "truth": y.tolist(),
            "scores": model["models"]["refit"].decision_function(z).tolist(),
            "train": model["train"],
        }
        raise native.Rejected("insufficient_bar_per_side")
    pos = _ordered(target, ids)
    order = {"order": pos, "joint": np.c_[z, pos]}
    scores = {
        name: m.decision_function(order.get(name, z))
        for name, m in model["models"].items()
    }
    if frozen is not None:
        scores["frozen_side"] = frozen["models"]["refit"].decision_function(z)
    row = dict(
        **model["markers"],
        **model["duration"],
        failures=[],
        tests=len(ids),
        train_n=len(model["truth"]),
        raw_opportunities=bar["raw_cues"],
    )
    for key, method in (("bank", cal.fbcsp), ("eeg", neural)):
        if method is None:
            continue
        try:
            values = method(
                np.concatenate((x[key][model["ids"]], target[key][ids])), model["truth"]
            )
            scores.update({"fbcsp": values} if key == "bank" else values)
        except ERRORS as error:
            row["failures"].append(key + "_" + type(error).__name__)
    row["cosine"] = cosine(cal.contrast(model["z"], model["truth"]), cal.contrast(z, y))
    row["trial_log"] = {
        "source": train["token"],
        "train": model["train"],
        "train_truth": model["truth"].tolist(),
        "phase_train": model["phase_ids"],
        "frozen_source": frozen["token"] if frozen else None,
        "test": target["position"][ids].tolist(),
        "truth": y.tolist(),
        "scores": {k: v.tolist() for k, v in scores.items()},
        "metrics": {k: cal.metrics(y, v) for k, v in scores.items()},
    }
    row.update({name: m["bacc"] for name, m in row["trial_log"]["metrics"].items()})
    row["all_opportunities_pct"] = (
        100 * ((scores["refit"] > 0) == y).sum() / bar["raw_cues"]
    )
    row["strict_n"] = int(target["strict"][ids].sum())
    if x["strict"][model["ids"]].all() and target["strict"][ids].all():
        row["strict_refit"] = row["refit"]
    if all(r["wap_absolute_kept"] == r["raw_cues"] for r in (train, bar)):
        row["absolute_refit"] = row["refit"]
    if not train["wap_review"] and not bar["wap_review"]:
        row["no_review_refit"] = row["refit"]
    if bar["muscle_report"] == "negative":
        row["negative_refit"] = row["refit"]
    _commands(row, target, ids, z, model, frozen)
    return row


def replay(items, folder, behavior, neural, counts):
    rows, records = [], []
    people = defaultdict(lambda: defaultdict(list))
    for item in items:
        people[item["subject"]][item["date"]].append(item)
    for n, subject in enumerate(sorted(people), 1):
        person = f"S{n:03}"
        print(f"MI-12 · replay {n}/{len(people)}", flush=True)
        dates = people[subject]
        origin = min((d for d in dates if d), default=None)
        fixed, previous = {}, {}
        for d in sorted(dates, key=lambda d: d or ""):
            day = (date.fromisoformat(d) - date.fromisoformat(origin)).days if d else -1
            visits = dates[d]
            today = {}
            stamp = {"dataset": DATASET, "person": person, "day": day}
            known = sorted({v["start"] for v in visits if v.get("start") is not None})
            for v in visits:
                if v.get("start") is not None:
                    v["run"] = known.index(v["start"]) + 1
                    v["onset_s"] = v["start"] - known[0]
                    if v.get("end") is not None:
                        v["end_s"] = v["end"] - known[0]
            combinations = pairing.select(visits)
            for number, (bar, train, reason) in enumerate(combinations, 1):
                bar.update(pair=reason, bar=number)
                if train is None:
                    continue
                train["selected"] = True
                bar["source"] = train.get("token")
                bar["selected_run"] = train["run"]
                if train["status"] != "checked":
                    bar["pair"] = "training_qc"
                    continue
                try:
                    x = quality.arrays(folder, train)
                    model = calibrate(train, x, day)
                    # Lock the reference before considering any BarTrn signal or score.
                    first = fixed.setdefault(model["rate"], model)
                    today[model["rate"]] = model
                    if bar["status"] != "checked":
                        bar["pair"] = "test_qc"
                        continue
                    target = quality.arrays(folder, bar)
                    result = evaluate(
                        train,
                        bar,
                        x,
                        target,
                        model,
                        first if first["day"] < day else None,
                        neural,
                    )
                    old = previous.get(model["rate"])
                    if old is not None and old["digests"].isdisjoint(model["digests"]):
                        a = cal.contrast(old["z"], old["truth"])
                        b = cal.contrast(model["z"], model["truth"])
                        result["previous_trn_cosine"] = cosine(a, b)
                        result["gap_days"] = day - old["day"]
                    if len(combinations) == 1 and (subject, d) in behavior:
                        result["recorded_pct"] = behavior[subject, d]
                    rows.append(dict(**stamp, bar=number, token=bar["token"], **result))
                    counts.update(result["failures"])
                    bar["pair"] = "tested"
                except native.Rejected as error:
                    bar["pair"] = str(error)
                except ERRORS as error:
                    bar["pair"] = "replay_" + type(error).__name__
            previous.update(today)
            for item in visits:
                private = {"path", "subject", "date", "start", "end", "fingerprint"}
                records.append(
                    {**stamp, **{k: v for k, v in item.items() if k not in private}}
                )
    return rows, records


def run(args, identity, checkpoint, issues):
    counts = Counter()
    try:
        items, cfg = quality.project(args, identity)
        if not items:
            raise ValueError("No MI-12 inventory")
    except ERRORS as error:
        issues.append(
            {
                "dataset": DATASET,
                "reason": f"Check --wap, --wap-root and --foundation / {type(error).__name__}",
            }
        )
        print(
            f"MI-12 acquisition unavailable · check --wap, --wap-root and --foundation ({type(error).__name__})",
            flush=True,
        )
        return [], [], counts
    flags = mi12.reported_codes(args.results)
    behavior = pairing.behavior(args.results)
    if not behavior:
        issues.append(
            {"dataset": DATASET, "reason": "No verified date-level recorded scores"}
        )
    quality.inspect(items, cfg, identity, args.results, checkpoint, counts, flags)
    folder = args.results / "trajectory.parts"
    neural = (
        capacity.predictor(folder, identity["network_version"], checkpoint, counts)
        if identity["network"]
        else None
    )
    rows, records = replay(items, folder, behavior, neural, counts)
    print(
        f"MI-12 · {len(rows)} BarTrn blocks tested · {dict(Counter(r['pair'] for r in records if 'pair' in r))}",
        flush=True,
    )
    return rows, records, counts
