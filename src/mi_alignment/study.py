"""Exploratory paired S1 to S3 study. Original MATLAB target codes throughout."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.signal import butter
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from . import stieger
from .data import SEED, Unavailable
from .model import (
    EPS,
    features,
    reduce_space,
    rotate,
    tangent_coordinates,
)

PREFIX = 16
REF = "5-35"
BANK = ("5-8", "8-13", "13-30", "30-35")
PIPELINES = {
    REF: (REF,),
    "2-45": ("2-45",),
    "bank": BANK,
    "bank_low": ("2-5", *BANK),
    "bank_high": (*BANK, "35-45"),
}
DIMS = ("4", "8", "16", "32", "64", "full")
DECODERS = ("lr", "linear_svm", "rbf_svm")
CROSS = "LR_to_2D_LR"


@dataclass
class Trials:
    cov: dict
    y: np.ndarray
    runs: np.ndarray
    power: dict


def synthetic(person, session):
    """Small deterministic control for all three task routes, with no imported EEG."""
    rng = np.random.default_rng([SEED, person, session])
    names = ["C3", "C4", "CZ", "FC1", "FC2", "CP1", "CP2", "PZ"]
    time = np.arange(1500) / stieger.NATIVE_HZ
    runs = np.repeat(np.arange(6), 16)
    crops = {}
    for task, classes in stieger.CLASSES.items():
        y = np.concatenate([rng.permutation(np.resize(classes, 16)) for _ in range(6)])
        x = rng.normal(size=(len(y), len(names), time.size))
        waves = np.sin(
            2 * np.pi * 11 * time + rng.uniform(0, 2 * np.pi, (len(y), 2, 1))
        )
        amplitude = rng.lognormal(-1.3, 0.45, (len(y), 2))
        amplitude += 0.15 * np.isin(y, [2, 4])[:, None] * [1, 0]
        amplitude += 0.15 * np.isin(y, [1, 4])[:, None] * [0, 1]
        x[:, :2] += amplitude[:, :, None] * waves
        crops[task] = x, y, runs
    return crops, names


def load(root, person, session, audit):
    if session not in (1, 3):
        raise ValueError("This study uses only S1 and S3")
    if root is None:
        crops, names = synthetic(person, session)
    else:
        crops, names = stieger.read_crops(
            root, person, session, audit=audit, tasks=(1, 2, 3)
        )
    return prepare(crops, names), names


def prepare(crops, names, *, errors=None):
    """Build the five horizontal profiles and reference-band vertical and 2D data."""
    data = {}
    for task in tuple(crops):
        x, y, runs = crops.pop(task)
        bands = (
            dict.fromkeys(b for group in PIPELINES.values() for b in group)
            if task == "LR"
            else [REF]
        )
        cov = {}
        for band in bands:
            sos = butter(
                4,
                tuple(map(int, band.split("-"))),
                fs=stieger.NATIVE_HZ,
                btype="bandpass",
                output="sos",
            )
            epochs = stieger.filter_epochs(x, sos)
            try:
                cov[band], power = features(
                    epochs, names, prepared_hz=stieger.OUTPUT_HZ
                )
            except Unavailable as exc:
                if errors is None:
                    raise
                errors[f"{task}_{band}"] = str(exc)
                continue
            if band == REF:
                reference_power = power
        if REF in cov:
            data[task] = Trials(cov, y, runs, reference_power)
    return data


def horizontal_subset(trials):
    mask = np.isin(trials.y, (1, 2))
    return Trials(
        {REF: trials.cov[REF][mask]},
        trials.y[mask],
        trials.runs[mask],
        {k: v[mask] for k, v in trials.power.items()},
    )


def project(source, target, bands, train=slice(None), test=slice(None)):
    """Learn a common chart per band from the training rows only, then concatenate."""
    left, right = [], []
    for band in bands:
        if band not in source.cov or band not in target.cov:
            raise Unavailable("missing_frequency_band")
        transform, z = tangent_coordinates(source.cov[band][train])
        left.append(z)
        right.append(transform(target.cov[band][test]))
    a, b = np.hstack(left), np.hstack(right)
    pca, rank, pr = reduce_space(a)
    return a, b, pca, rank, pr


def classifier(kind, x, y, c=1.0, factor=1.0):
    if kind == "lr":
        clf = LogisticRegression(C=c, max_iter=2000)
    elif kind == "linear_svm":
        clf = SVC(C=c, kernel="linear")
    elif kind == "rbf_svm":
        gamma = factor / (x.shape[1] * x.var()) if x.var() > 0 else 1.0
        clf = SVC(C=c, kernel="rbf", gamma=gamma)
    else:
        raise ValueError(kind)
    return clf.fit(x, y)


def scores(y, pred, classes):
    """Require the planned classes, even when a test suffix omits one."""
    if not all(np.any(y == label) for label in classes):
        raise Unavailable("missing_test_class")
    recall = {
        stieger.EVENTS[i]: float(100 * np.mean(pred[y == i] == i)) for i in classes
    }
    return dict(
        ba_pct=float(np.mean(list(recall.values()))),
        predicted_classes=len(np.unique(pred)),
        **recall,
    )


def tune(trials, classes, k=8):
    """Single forward validation in the source session. Refit the entire chart per split."""
    runs = np.unique(trials.runs)
    if len(runs) != 6 or np.any(np.diff(trials.runs) < 0):
        raise Unavailable("need_six_ordered_source_runs")
    train = trials.runs < runs[3]
    if not all(
        np.any(trials.y[train] == i) and np.any(trials.y[~train] == i) for i in classes
    ):
        raise Unavailable("missing_source_split_class")
    a, b, pca, rank, _ = project(trials, trials, (REF,), train, ~train)
    if rank < k:
        raise Unavailable(f"validation_rank_below_{k}")
    a, b = pca.transform(a)[:, :k], pca.transform(b)[:, :k]
    chosen = {}
    for kind in DECODERS:
        best = -1
        for c in (1.0, 0.1, 10.0):
            for factor in (1.0, 0.25, 4.0) if kind == "rbf_svm" else (1.0,):
                pred = classifier(kind, a, trials.y[train], c, factor).predict(b)
                score = scores(trials.y[~train], pred, classes)["ba_pct"]
                if score > best:
                    best = score
                    chosen[kind] = (c, factor, score)
    return chosen


def axis(x, y, classes):
    if any(np.sum(y == i) < 2 for i in classes):
        raise Unavailable("insufficient_class_count")
    v = x[y == classes[0]].mean(0) - x[y == classes[1]].mean(0)
    if np.linalg.norm(v) <= EPS:
        raise Unavailable("null_contrast")
    return v / np.linalg.norm(v)


def align(a, y, prefix, labels, test, classes, method):
    """Fit on source and prefix only. A binary half turn goes to the unit bisector."""
    if method == "identity":
        return test, {}
    origin = a.mean(0)
    centered = test - prefix.mean(0)
    if method == "translation":
        return centered + origin, {}
    if len(classes) != 2 or method not in ("half", "rotation"):
        raise ValueError("Unsupported rotation")
    u, v = axis(prefix, labels, classes), axis(a, y, classes)
    angle = np.degrees(np.arccos(np.clip(u @ v, -1, 1)))
    if method == "half":
        if np.linalg.norm(u + v) <= EPS:
            raise Unavailable("antiparallel")
        v = (u + v) / np.linalg.norm(u + v)
    return rotate(centered, u, v) + origin, {
        "turn_deg": angle * (0.5 if method == "half" else 1)
    }


def physiology(trials, start):
    """Native labels. Right-minus-left lateralization and rest-minus-both bilateral power."""
    y = trials.y[start:]
    result = {}
    for band in ("mu", "beta"):
        c3, c4 = (
            trials.power[channel + "_" + band][start:] for channel in ("C3", "C4")
        )
        for key, x, i, j in (
            ("lateral", c4 - c3, 1, 2),
            ("bilateral", (c4 + c3) / 2, 4, 3),
        ):
            if np.any(y == i) and np.any(y == j):
                value = x[y == i].mean() - x[y == j].mean()
                if np.isfinite(value):
                    result[band + "_" + key] = value
    return result


def describe(trials, start):
    return {
        f"n_{stieger.EVENTS[i]}": int(np.sum(trials.y[start:] == i))
        for i in stieger.EVENTS
    }


def contrast_cosines(source, y, test, labels, classes):
    """Test labels enter these descriptors only, never the alignment or classifier."""
    values = {}
    for i, j in combinations(classes, 2):
        try:
            a = axis(source, y, (i, j))
            b = axis(test, labels, (i, j))
        except Unavailable:
            continue
        values[f"cos_{stieger.EVENTS[i]}_{stieger.EVENTS[j]}"] = float(a @ b)
    return values


def evaluate(
    source, target, task, profile, base, *, budgets=(PREFIX,), tuned_dims=("8",)
):
    """Keep the test suffix fixed across nested calibration budgets."""
    start = max(budgets)
    if min(budgets) <= 0 or len(set(budgets)) != len(budgets):
        raise ValueError("Expected distinct positive calibration sizes")
    classes = stieger.CLASSES["LR" if task == CROSS else task]
    if not all(np.any(source.y == i) for i in classes):
        raise Unavailable("missing_source_class")
    if len(target.y) <= start:
        raise Unavailable("short_target")
    test_y = target.y[start:]
    if not all(np.any(test_y == i) for i in classes):
        raise Unavailable("missing_test_class")
    a, b, pca, rank, pr = project(source, target, PIPELINES[profile])
    base.update(rank=rank, participation_ratio=pr, full_dim=a.shape[1])
    dims = DIMS if profile == REF and task != CROSS else ("8", "16")
    methods = ["identity", "translation"]
    if len(classes) == 2:
        methods.extend(["half", "rotation"])
    projected_a, projected_b = pca.transform(a), pca.transform(b)
    for k in dims:
        meta = dict(base, k=k)
        if k != "full" and int(k) > rank:
            yield dict(meta, reason="rank_below_k")
            continue
        x, t = (
            (a, b)
            if k == "full"
            else (projected_a[:, : int(k)], projected_b[:, : int(k)])
        )
        meta["retained"] = (
            1.0 if k == "full" else pca.explained_variance_ratio_[: int(k)].sum()
        )
        # The maximum number of centered class directions is one in LR/UD, three in 2D.
        centers = np.stack([x[source.y == i].mean(0) for i in classes])
        meta["centroid_rank"] = int(
            np.linalg.matrix_rank(centers - centers.mean(0), tol=EPS)
        )
        meta.update(contrast_cosines(x, source.y, t[start:], test_y, classes))
        variants = {(kind, "fixed"): (1.0, 1.0, None) for kind in DECODERS}
        if k in tuned_dims and profile == REF and task != CROSS:
            try:
                variants.update(
                    {
                        (kind, "tuned"): v
                        for kind, v in tune(source, classes, int(k)).items()
                    }
                )
            except Unavailable as exc:
                yield dict(meta, selection="tuned", reason=str(exc))
        configs = []
        for budget in budgets:
            details = (
                {} if budgets == (PREFIX,) else {"budget": budget, "test_start": start}
            )
            for method in methods:
                try:
                    aligned, info = align(
                        x,
                        source.y,
                        t[:budget],
                        target.y[:budget],
                        t[start:],
                        classes,
                        method,
                    )
                    configs.append((method, aligned, {**details, **info}))
                except Unavailable as exc:
                    yield dict(meta, method=method, reason=str(exc), **details)
        for (kind, selection), (c, factor, validation) in variants.items():
            clf = classifier(kind, x, source.y, c, factor)
            params = {
                "decoder": kind,
                "selection": selection,
                "C": c,
                "source_validation_pct": validation,
            }
            if kind == "rbf_svm":
                params.update(gamma_factor=factor, gamma=clf.gamma)
            for method, aligned, info in configs:
                yield dict(
                    meta,
                    method=method,
                    **params,
                    **info,
                    **scores(test_y, clf.predict(aligned), classes),
                )


def participant(person, root, audit, diagnostics):
    pid = f"P{person:03}"
    for day in (1, 3):
        try:
            data, names = load(root, person, day, audit)
        except Unavailable as exc:
            yield {"participant": pid, "reason": f"S{day}_{exc}"}
            return
        if day == 1:
            source, channels = data, names
        elif names != channels:
            yield {"participant": pid, "reason": "channel_mismatch"}
            return
    for task in (*stieger.CLASSES, CROSS):
        origin, dest = ("LR", "2D") if task == CROSS else (task, task)
        meta = {"participant": pid, "task": task}
        if origin not in source or dest not in data:
            yield dict(meta, reason="missing_task")
            continue
        a, b = source[origin], data[dest]
        if task == CROSS:
            b = horizontal_subset(b)
        diagnostic = dict(meta)
        for key, trials, start in (("source", a, 0), ("test", b, PREFIX)):
            values = {**describe(trials, start), **physiology(trials, start)}
            diagnostic.update({key + "_" + k: v for k, v in values.items()})
        diagnostic.update(
            {
                f"prefix_n_{stieger.EVENTS[i]}": int(sum(b.y[:PREFIX] == i))
                for i in stieger.EVENTS
            }
        )
        diagnostics.append(diagnostic)
        for profile in PIPELINES if task == "LR" else (REF,):
            base = dict(meta, profile=profile)
            try:
                yield from evaluate(a, b, task, profile, base)
            except Unavailable as exc:
                yield dict(base, reason=str(exc))
