"""Chronological, within-person comparisons on common held-out trial positions."""

from dataclasses import dataclass

import activation
import calibration as cal
import native
import numpy as np
import prospective
from sklearn.covariance import OAS
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from mi_alignment.comparison.decoding import ERRORS, cosine
from mi_alignment.comparison.features import balanced, tangent

HISTORY = (cal.PER_SIDE, 20, 40, 80)
PREFIXES = (cal.PREFIX, 12, 16, 32)


def _trials(y, pos):
    if (
        y.ndim != 1
        or y.dtype.kind not in "biu"
        or not np.isin(y, (0, 1)).all()
        or pos.shape != y.shape
        or pos.dtype.kind not in "iu"
        or (pos < 0).any()
        or (pos[1:] <= pos[:-1]).any()
    ):
        raise ValueError("Invalid trial order or labels")


@dataclass
class Block:
    stamp: dict
    x: dict

    def __post_init__(self):
        x = self.x
        y = x["y"]
        _trials(x["day_y"], x["day_pos"])
        self.pairs = 0
        if not len(y):
            return
        pos = x["position"]
        _trials(y, pos)
        idx = np.searchsorted(x["day_pos"], pos)
        digests, cov = x["digests"], x["day_cov"]
        if (
            digests.shape != x["day_y"].shape
            or digests.dtype.kind != "U"
            or (digests == "").any()
            or cov.ndim != 3
            or cov.shape[0] != len(digests)
            or cov.shape[1] != cov.shape[2]
            or cov.dtype.kind != "f"
            or not np.isfinite(cov).all()
            or x["strict"].shape != y.shape
            or x["strict"].dtype != bool
            or np.any(idx >= len(digests))
            or not np.array_equal(x["day_pos"][idx], pos)
            or not np.array_equal(x["day_y"][idx], y)
            or not np.array_equal(cov[idx], x["cov"])
        ):
            raise ValueError("Cache trial mismatch")
        if len(set(digests)) != len(digests):
            raise native.Rejected("repeated_epoch_within_day")
        self.pairs = int(min(np.bincount(y.astype(int), minlength=2)))
        self.digests = digests[idx]
        self.features = tangent(x["cov"])
        if not np.isfinite(self.features).all():
            raise ValueError("Invalid tangent features")
        self.order = np.column_stack((pos, pos % 2))


def _history(history, target, site):
    """Require one earlier recording per date in acquisition order."""
    previous = None
    tokens = {target.stamp["token"]}
    for src in history:
        day = src.stamp["day"]
        if (
            day >= target.stamp["day"]
            or (previous is not None and day <= previous)
            or src.stamp["person"] != target.stamp["person"]
            or src.stamp["dataset"] != site
            or src.stamp["token"] in tokens
            or src.stamp.get("rate") != target.stamp.get("rate")
            or (src.pairs and src.features.shape[1] != target.features.shape[1])
        ):
            raise ValueError("Source chronology or identity")
        tokens.add(src.stamp["token"])
        previous = day


def _source_site(target):
    site = target.stamp["dataset"]
    return prospective.TRAIN if site == prospective.BAR else site


def _disjoint(selected, target):
    # Include valid target trials removed by the relative range screen, as in calibration-v1.
    seen = set(target.x["digests"])
    for source, ids in selected:
        hashes = source.digests[ids]
        if not seen.isdisjoint(hashes):
            raise native.Rejected("repeated_epoch_across_days")
        seen.update(hashes)


def earlier(history, target):
    """Combine the newest eligible sources first. Never include a same-day source."""
    _history(history, target, _source_site(target))
    pool = []
    remaining = max(HISTORY)
    for src in reversed(history):
        if src.pairs < HISTORY[0]:
            continue
        take = min(remaining, src.pairs)
        y = src.x["y"]
        pairs = np.stack([np.flatnonzero(y == k)[:take] for k in (0, 1)], axis=1)
        pool.extend((src, pair) for pair in pairs)
        remaining -= take
        if not remaining:
            break
    if pool:
        # A duplicate in the extended history must not exclude the shorter comparison.
        _disjoint(select(pool, HISTORY[0]), target)
    return pool


def select(pool, n):
    """Cut after n pairs. Restore chronological order inside each contributing visit."""
    if not 0 < n <= len(pool):
        raise ValueError("Insufficient history")
    selected = {}
    for src, pair in pool[:n]:
        block, ids = selected.setdefault(src.stamp["day"], (src, []))
        if block is not src:
            raise ValueError("Ambiguous source date")
        ids.extend(pair)
    ordered = []
    for src, ids in selected.values():
        ids = np.sort(ids)
        if (
            ids[0] < 0
            or ids[-1] >= len(src.x["y"])
            or np.any(ids[1:] == ids[:-1])
            or 2 * src.x["y"][ids].sum() != len(ids)
        ):
            raise ValueError("Invalid source pairs")
        ordered.append((src, ids))
    return ordered


def positions(block, ids):
    return block.x["position"][ids].tolist()


def representation(src, target):
    """Two independent estimates per side. The precision fit uses separate older trials."""
    y = target.x["y"]
    old = src.x["y"]
    a = balanced(old, np.arange(len(old)), 2)
    ref = np.setdiff1d(cal.source_indices(src.x), a)
    test = balanced(y, np.arange(cal.PREFIX, len(y)), 2)
    prior = cal.contrast(src.features[a], old[a])
    post = cal.contrast(target.features[test], y[test])
    z = target.features[cal.PREFIX :]
    labels = y[cal.PREFIX :]
    dispersion = np.mean([z[labels == k].var(axis=0, ddof=1).mean() for k in (0, 1)])
    out = {"cosine": cosine(prior, post), "dispersion": float(dispersion)}
    if not cal.enough(y[: cal.PREFIX]):
        return out
    before = balanced(y, np.arange(cal.PREFIX), 2)
    pre = cal.contrast(target.features[before], y[before])
    residuals = np.vstack(
        [
            src.features[ref[old[ref] == k]] - src.features[ref[old[ref] == k]].mean(0)
            for k in (0, 1)
        ]
    )
    precision = OAS(assume_centered=True).fit(residuals).precision_
    out.update(
        repeat=cosine(pre, post),
        crossnobis=float(pre @ precision @ post / len(post)),
        prior_distance=float(prior @ precision @ post / len(post)),
    )
    for band in ("mu", "beta"):
        if band not in target.x:
            continue
        p = target.x[band]
        if np.isfinite(p[np.r_[before, test]]).all():
            out[band + "_separation"] = float(
                cal.contrast(p[before], y[before])
                @ cal.contrast(p[test], y[test])
                / p.shape[1]
            )
    return out


def markers(target):
    """Only prefix physiology can enter profile forecasts. Keep test changes separate."""
    x = target.x
    out = {}
    for period, indices in (
        ("", np.arange(cal.PREFIX)),
        ("later_", np.arange(cal.PREFIX, len(x["y"]))),
    ):
        for band in ("mu", "beta"):
            if band in x:
                values = x[band][:, native.CENTER].mean(1)
                sign = 1
            elif band + "_asymmetry_db" in x:
                values = x[band + "_asymmetry_db"]
                sign = -1
            else:
                continue
            idx = indices[np.isfinite(values[indices])]
            y = x["y"][idx]
            if cal.enough(y):
                out[period + band + "_db"] = float(
                    (values[idx[y == 1]].mean() + sign * values[idx[y == 0]].mean()) / 2
                )
                out[period + band + "_pairs"] = len(y)
    return out


def same_context(target, train, feedback):
    """Contrast two source tasks at the same earlier date and on identical targets."""
    if target.stamp["dataset"] != prospective.BAR:
        raise ValueError("Expected feedback target")
    _history(train, target, prospective.TRAIN)
    _history(feedback, target, prospective.BAR)
    previous = {v.stamp["day"]: v for v in train if v.pairs >= 2}
    for b in reversed(feedback):
        d = b.stamp["day"]
        if d not in previous or b.pairs < 2:
            continue
        a = previous[d]
        sides = target.x["y"]
        test = balanced(sides, np.arange(cal.PREFIX, len(sides)), 2)
        post = cal.contrast(target.features[test], sides[test])
        out = {"context_day": d}
        seen = set(target.x["digests"])
        if a.stamp["token"] == b.stamp["token"]:
            return {}
        for name, src in (("train_cosine", a), ("bar_cosine", b)):
            y = src.x["y"]
            ids = balanced(y, np.arange(len(y)), 2)
            if not seen.isdisjoint(src.digests[ids]):
                return {}
            seen.update(src.digests[ids])
            out[name] = cosine(cal.contrast(src.features[ids], y[ids]), post)
        return out
    return {}


def fit_set(selected, target, n, *, models=False, neural=None, prior=None):
    """No suffix labels here. Standardization and spatial filters use training only."""
    if not selected or n not in PREFIXES or n >= len(target.x["y"]):
        raise ValueError("Invalid training split")
    _history((s for s, _ in reversed(selected)), target, _source_site(target))
    _disjoint(selected, target)
    parts = [*selected, (target, np.arange(n))]
    y = np.concatenate([b.x["y"][i] for b, i in parts])
    z = np.vstack([b.features[i] for b, i in parts])
    pos = np.vstack([b.order[i] for b, i in parts])
    test = target.features[n:]
    order = target.order[n:]
    scores = {"refit": activation.fit(z, y).decision_function(test)}
    failures = []
    if not models and n == cal.PREFIX:
        return scores, failures
    scores["order"] = activation.fit(pos, y).decision_function(order)
    scores["joint"] = activation.fit(np.c_[z, pos], y).decision_function(
        np.c_[test, order]
    )
    if not models:
        return scores, failures
    scores["svm"] = (
        make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1, gamma="scale"))
        .fit(z, y)
        .decision_function(test)
    )

    def inputs(key):
        for b, _ in parts:
            channels = b.x["cov"].shape[1]
            shape = (
                (channels, 200) if key == "eeg" else (len(cal.BANK), channels, channels)
            )
            if key not in b.x or b.x[key].shape != (len(b.x["y"]), *shape):
                raise ValueError("Unmatched model trials")
        return np.concatenate([*(b.x[key][i] for b, i in selected), target.x[key]])

    if prior is not None:
        for name in ("order", "refit"):
            archived = np.asarray(prior["scores"][name])
            if (
                not cal.valid_score(archived, len(test))
                or not np.allclose(scores[name], archived, rtol=0, atol=1e-8)
                or not np.array_equal(scores[name] > 0, archived > 0)
            ):
                raise ValueError("Calibration replay mismatch")
        for name in ("cb", "cb_random", "eegnet", "fbcsp"):
            if name in prior["scores"]:
                scores["archived_" + name if name == "eegnet" else name] = np.asarray(
                    prior["scores"][name]
                )
    if "fbcsp" not in scores:
        try:
            scores["fbcsp"] = cal.fbcsp(inputs("bank"), y)
        except ERRORS as error:
            failures.append("fbcsp_" + type(error).__name__)
    if neural is not None:
        try:
            scores.update(neural(inputs("eeg"), y))
        except (*ERRORS, ImportError, OSError, AttributeError) as error:
            failures.append("eegnet_" + type(error).__name__)
    return scores, failures


def summarize(target, start, scores, selected):
    truth = target.x["y"][start:]
    if any(not cal.valid_score(v, len(truth)) for v in scores.values()):
        raise ValueError("Invalid trial scores")
    return {
        "source": [
            {
                "day": b.stamp["day"],
                "token": b.stamp["token"],
                "ids": positions(b, i),
                "truth": b.x["y"][i].tolist(),
            }
            for b, i in selected
        ],
        "prefix": target.x["position"][:start].tolist(),
        "prefix_y": target.x["y"][:start].tolist(),
        "test": target.x["position"][start:].tolist(),
        "truth": truth.tolist(),
        "scores": {k: z.tolist() for k, z in scores.items()},
        "metrics": {k: cal.metrics(truth, z) for k, z in scores.items()},
    }


def parity_balance(y, pos):
    cells = [
        np.flatnonzero((y == side) & (pos % 2 == parity))
        for side in (0, 1)
        for parity in (0, 1)
    ]
    n = min(map(len, cells))
    return np.sort(np.concatenate([c[:n] for c in cells]))


def evaluate(pool, target, *, neural=None, prior=None):
    """Generate fixed protocol variants. Re-score the small prefix on the common suffix."""
    base = cal.PREFIX
    x = target.x
    y = x["y"]
    if len(pool) < HISTORY[0] or not cal.enough(y[base:]):
        return {}
    src = pool[0][0]
    row = {
        **markers(target),
        **representation(src, target),
        "variants": {},
        "failures": [],
    }

    def add(key, selected, n, *, models=False, old=None):
        scores, failures = fit_set(
            selected, target, n, models=models, neural=neural, prior=old
        )
        row["failures"].extend(failures)
        row["variants"][key] = summarize(target, n, scores, selected)
        return scores

    selected = select(pool, HISTORY[0])
    main = add("h10", selected, base, models=True, old=prior)
    row["tests"] = len(y) - base
    row.update(
        {name: m["bacc"] for name, m in row["variants"]["h10"]["metrics"].items()}
    )
    row["joint_auc"] = row["variants"]["h10"]["metrics"]["joint"]["auc"]
    row["order_auc"] = row["variants"]["h10"]["metrics"]["order"]["auc"]
    row["calibration_s"] = float(x["calibration_s"]) if "calibration_s" in x else None
    row["prefix_span"] = int(x["position"][base - 1] + 1)
    for n in HISTORY[1:]:
        if len(pool) < n:
            break
        chosen = select(pool, n)
        try:
            add(f"h{n}", chosen, base, models=n == 40)
        except native.Rejected as error:
            # Larger histories contain these same trials. Skip their spread controls too.
            row["failures"].append(f"h{n}_{error}")
            break
        # A low-volume control spread over the same source interval.
        spread = [pool[j] for j in np.linspace(0, n - 1, HISTORY[0], dtype=int)]
        add(f"spread{n}", select(spread, HISTORY[0]), base)
    # Hold the source model fixed to isolate the amount of unlabelled target data.
    previous, ids = selected[0]
    fixed = activation.fit(previous.features[ids], previous.x["y"][ids])
    for n in PREFIXES:
        if cal.enough(y[n:]):
            key = "h10" if n == base else f"p{n}"
            if n > base:
                add(key, selected, n)
            entry = row["variants"][key]
            predicted = {
                "fixed": fixed.decision_function(target.features[n:]),
                "center": fixed.decision_function(
                    target.features[n:]
                    - target.features[:n].mean(0)
                    + previous.features[ids].mean(0)
                ),
                "align": fixed.decision_function(
                    tangent(
                        cal.align(previous.x["cov"][ids], x["cov"][:n], x["cov"][n:])
                    )
                ),
            }
            for name, score in predicted.items():
                entry["scores"][name] = score.tolist()
                entry["metrics"][name] = cal.metrics(y[n:], score)
            if n > base:
                reference = row["variants"]["h10"]
                if (
                    reference["test"][n - base :] != entry["test"]
                    or reference["truth"][n - base :] != entry["truth"]
                ):
                    raise ValueError("Mismatched common suffix")
                for name in ("refit", "joint", "order", "fixed", "center", "align"):
                    earlier_scores = reference["scores"][name]
                    row[f"p{n}_reference_{name}"] = cal.metrics(
                        y[n:], earlier_scores[n - base :]
                    )["bacc"]
                row[f"p{n}_span"] = int(x["position"][n - 1] + 1)
    for key, v in row["variants"].items():
        row[key + "_tests"] = len(v["test"])
        for method, metrics in v["metrics"].items():
            row[key + "_" + method] = metrics["bacc"]
    truth = y[base:]
    negative = all(b.stamp.get("muscle_report") == "negative" for b in (src, target))
    strict = src.x["strict"][selected[0][1]].all() and x["strict"][:base].all()
    masks = {
        "parity": parity_balance(truth, x["position"][base:]),
        "strict": np.flatnonzero(x["strict"][base:]) if strict else [],
        "negative": np.arange(len(truth)) if negative else [],
    }
    for key, idx in masks.items():
        if len(idx) and cal.enough(truth[idx]):
            row[key + "_n"] = len(idx)
            row[key + "_ids"] = positions(target, idx + base)
            for name in ("joint", "order"):
                row[key + "_" + name] = cal.metrics(truth[idx], main[name][idx])["bacc"]
    return row
