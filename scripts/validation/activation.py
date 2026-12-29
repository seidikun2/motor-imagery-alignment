"""Chronological native MI-12 controls. Keep every period of a trial on one side."""

import numpy as np
from native import BANDS, CENTER, CHANNELS
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mi_alignment.comparison import decoding
from mi_alignment.comparison.features import balanced


def fit(x, y):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1500)).fit(
        x, y
    )


def record(row, name, truth, pred):
    a, b = [float(100 * np.mean(pred[truth == k] == k)) for k in (0, 1)]
    row["scores"][name] = {
        "bacc": (a + b) / 2,
        "recall0": a,
        "recall1": b,
        "constant_pct": 100 * int(np.ptp(pred) == 0),
    }
    row["predictions"][name] = [pred.tolist()]


def base(x, train, test, kind):
    return {
        "kind": kind,
        "train_n": len(train),
        "test_n": len(test),
        "train_ids": x["position"][train].tolist(),
        "ids": x["position"][test].tolist(),
        "predictions": {},
        "scores": {},
        "markers": {},
    }


def side(x, mode, high):
    y = x["y"]
    mask = x["task_strict" if mode == "strict" else "task_ok"].copy()
    if mode == "processed":
        mask &= x["cache_ok"]
    start = np.flatnonzero(mask & x["early"])
    test = np.flatnonzero(mask & ~x["early"])
    n = min(np.bincount(y[start], minlength=2))
    if n < 3 or min(np.bincount(y[test], minlength=2)) < 2:
        return None
    train = balanced(y, start, n)
    row = base(x, train, test, "side")
    row["truth"] = y[test].tolist()
    order = x["position"]
    models = {"motor": x["task_motor"]}
    if mode == "all":
        models.update(slow=x["task_slow"], order=np.column_stack([order, order % 2]))
        if high:
            models["high"] = x["task_high"]
    if mode == "processed":
        models["cache"] = x["cache_motor"]
    for name, v in models.items():
        pred = fit(v[train], y[train]).predict(v[test])
        record(row, name, y[test], pred)
    left, right = [
        np.array([CHANNELS.index(ch) for ch in chs])
        for chs in (("FC1", "C1", "CP1"), ("FC2", "C2", "CP2"))
    ]
    for b in ("mu", "beta"):
        z = x["task_" + b][train]
        d = z[y[train] == 1].mean(0) - z[y[train] == 0].mean(0)
        row["markers"][b + "_lateral_db"] = float((d[right] - d[left]).mean() / 2)
    a, b = [train[y[train] == k] for k in (0, 1)]
    feature = x["task_motor"]

    def contrast(index):
        return feature[b[index]].mean(0) - feature[a[index]].mean(0)

    k = len(a) // 2
    cosine = decoding.cosine(contrast(slice(0, k)), contrast(slice(-k, None)))
    row["markers"]["repeat_cosine"] = (
        float(cosine) if cosine is not None and np.isfinite(cosine) else None
    )
    return row


def phase(x, mode, high, previous):
    suffix = "_strict" if mode == "strict" else "_ok"
    mask = x["task" + suffix] & x["fixation" + suffix]
    train = np.flatnonzero(mask & x["early"])
    test = np.flatnonzero(mask & ~x["early"])
    if len(train) < 6:
        return None, None
    row = base(x, train, test, "phase")
    row["truth"] = np.repeat([0, 1], len(test)).tolist()
    truth = np.asarray(row["truth"], int)
    current = None
    for b in BANDS:
        if b == "high" and not high:
            continue

        def pairs(index, band=b):
            return np.concatenate(
                [x[name + "_" + band][index] for name in ("fixation", "task")]
            )

        model = fit(pairs(train), np.repeat([0, 1], len(train)))
        if b == "motor":
            current = model
        if len(test) >= 4:
            record(row, b, truth, model.predict(pairs(test)))
            if b == "motor" and previous is not None:
                day, earlier, source_n = previous
                row["source_day"] = day
                row["source_n"] = source_n
                record(row, "previous", truth, earlier.predict(pairs(test)))
    if len(test) < 4:
        return None, (current, len(train))
    # The cue has no role in training, rejection or testing of the main phase comparison.
    triple = test[x["cue_ok"][test]]
    if len(triple) >= 4 and mode == "all":
        row["cue_ids"] = x["position"][triple].tolist()
        for name in ("fixation", "cue", "task"):
            pred = current.predict(x[name + "_motor"][triple])
            row[name + "_positive_pct"] = 100 * float(pred.mean())
            row[name + "_calls"] = pred.tolist()
    for b in ("mu", "beta"):
        delta = x["task_" + b] - x["fixation_" + b]
        row["markers"][b + "_change_db"] = float(delta[train][:, CENTER].mean())
        row[b + "_change_db"] = float(delta[test][:, CENTER].mean())
        row[b + "_by_channel"] = delta[test].mean(0).tolist()
    return row, (current, len(train))


def evaluate(x, checks, history, day):
    if any(day <= prior[0] for prior in history.values()):
        raise ValueError("Non-increasing visit order")
    high = checks["lowpass_hz"] >= 45
    for mode in ("all", "strict", "processed"):
        result = side(x, mode, high)
        if result:
            yield dict(result, sample=mode)
    for mode in ("all", "strict"):
        row, current = phase(x, mode, high, history.get(mode))
        if current is not None:
            history[mode] = (day, *current)
        if row:
            yield dict(row, sample=mode)
