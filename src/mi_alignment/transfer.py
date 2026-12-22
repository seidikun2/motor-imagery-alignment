"""Cross-person Stieger transfer. All supervised fits precede the S5 stage."""

from dataclasses import dataclass

import numpy as np
from pyriemann.tangentspace import TangentSpace
from pyriemann.utils.tangentspace import tangent_space
from scipy.signal import butter, sosfilt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import mechanisms, model, replay, study
from .data import Unavailable

TRAIN = (1, 2, 3, 4)
TEST = 5
K = replay.K
ELECTRODES = ("C3", "C4", "O1", "O2")
# Milliseconds from the cue. A moving, one-second probe, separate from the main fit.
STARTS = (-1500, -1000, 0, 250, 500, 750, 1000)
PROBES = tuple(f"t{start}" for start in STARTS)
FILTERS = {
    key: np.vstack(
        [
            butter(4, band, btype="bandpass", fs=replay.FS, output="sos"),
            butter(8, 55, fs=replay.FS, output="sos"),
        ]
    )
    for key, band in replay.BANDS.items()
}


def contexts(root, person, day):
    if day not in (*TRAIN, TEST):
        raise ValueError("outside transfer study")
    if root is not None:
        return replay.load_contexts(root, person, day, include_2d=day == TEST)
    result = {"LR": replay.demo(day, person)}
    if day == TEST:
        # Independent noise and right/left examples. Distractors are only to
        # exercise the all-target prefix and the post-prediction task mask.
        extra = replay.demo(day, person + 100)
        rng = np.random.default_rng(5150 + person)
        ix = np.arange(0, len(extra.x), 2)
        extra.labels[ix] = rng.choice([3, 4], len(ix))
        extra.x[ix] = rng.normal(0, 3, extra.x[ix].shape)
        result["2D"] = extra
    return result


def _unit(w):
    norm = np.linalg.norm(w)
    if not np.isfinite(norm) or norm < 1e-12:
        raise Unavailable("degenerate direction")
    return w / norm


def _features(cov, n, *, align=True):
    """Fixed symmetric whitening in named sensor axes, then a prefix-only origin."""
    if align:
        values = tangent_space(cov, cov[:n].mean(0), metric="riemann")
    else:
        # Log-Euclidean coordinates, same translation without whitening.
        values = tangent_space(cov, np.eye(cov.shape[1]), metric="riemann")
    return values - values[:n].mean(0)


def _filtered(x, band):
    # Each trial starts from rest. No temporal filter sees another trial.
    return np.stack([sosfilt(FILTERS[band], row, axis=-1)[:, ::5].copy() for row in x])


def features(x, channels, *, training):
    """No metadata or target labels. Each suffix row only sees itself and 1..16."""
    n = len(x) if training else K
    if n < 2 or (not training and len(x) <= n):
        raise Unavailable("short recording")
    beta = _filtered(x, "beta")
    active = beta[:, :, 500:800]  # 0.5 to <2 s on the 200 Hz grid
    cov = mechanisms._oas(active)
    z = {
        "beta": _features(cov, n),
        "log_shift": _features(cov, n, align=False),
        "pre": _features(mechanisms._oas(beta[:, :, 100:400]), n),
        "mu": _features(mechanisms._oas(_filtered(x, "mu")[:, :, 500:800]), n),
    }
    # Recompute OAS from scratch, including shrinkage, after sensor removal.
    keep = [i for i, c in enumerate(channels) if c not in ELECTRODES]
    if len(keep) >= 2:
        z["omit_four"] = _features(mechanisms._oas(active[:, keep]), n)
    for probe, ms in zip(PROBES, STARTS, strict=True):
        i = (2000 + ms) // 5
        z[probe] = _features(mechanisms._oas(beta[:, :, i : i + 200]), n)
    return z, cov


def _anchor(cov, y):
    """Compress the previous S3 beta PCA16 decoder to an affine tangent score."""
    ts = TangentSpace(metric="riemann", tsupdate=False).fit(cov)
    tangent = ts.transform(cov)
    scaler = StandardScaler().fit(tangent)
    x = scaler.transform(tangent)
    pca, rank, _ = model.reduce_space(x)
    if rank < 16:
        return None
    z = pca.transform(x)[:, :16]
    clf = study.classifier("lr", z, y)
    w = (clf.coef_[0] @ pca.components_[:16]) / scaler.scale_
    return {
        "reference": ts.reference_.tolist(),
        "weight": w.tolist(),
        "mean_score": float(clf.decision_function(z).mean()),
    }


def _anchor_scores(anchor, cov):
    x = tangent_space(cov, np.asarray(anchor["reference"]), metric="riemann")
    return (x[K:] - x[:K].mean(0)) @ anchor["weight"] + anchor["mean_score"]


def _responses(x, channels):
    raw = x[:, [channels.index(c) for c in ELECTRODES]]
    return 10 * np.log10(
        replay.band_power(raw[:, :, 2750:3750]) / replay.band_power(raw[:, :, 500:1500])
    )


def _lateralization(session, start):
    """Balanced ipsilateral minus contralateral ERD/ERS. For reporting only."""
    y = session.labels[start:]
    db = _responses(session.x[start:], session.channels)
    row = {}
    for band_idx, band in enumerate(replay.BANDS):
        for j, site in ((0, "central"), (2, "posterior")):
            diff = db[:, j, band_idx] - db[:, j + 1, band_idx]
            if mechanisms._both(y):
                row[f"{site}_{band}_db"] = (
                    diff[y == 2].mean() - diff[y == 1].mean()
                ) / 2
    return row


def train_day(root, person, *, day):
    if day not in TRAIN:
        raise ValueError("not a training day")
    s = contexts(root, person, day)["LR"]
    if not mechanisms._both(s.labels):
        raise Unavailable("missing training class")
    z, cov = features(s.x, s.channels, training=True)
    directions = {}
    for key, x in z.items():
        decoder = LogisticRegression(
            C=1, class_weight="balanced", fit_intercept=False, max_iter=2000
        )
        # Positive scores mean target 2 (left) for every participant and visit.
        directions[key] = _unit(decoder.fit(x, s.labels).coef_[0]).tolist()
    return {
        "channels": s.channels,
        "directions": directions,
        "anchor": _anchor(cov, s.labels) if day == 3 else None,
        "visit": dict(session=day, task="LR", **s.counts, **_lateralization(s, 0)),
    }


@dataclass
class Source:
    channels: list
    directions: dict
    anchor: dict | None
    days: tuple


def combine(days):
    """Each available session has one vote inside the person's template."""
    if not days or not set(days) <= set(TRAIN):
        raise ValueError("invalid training days")
    first = next(iter(days.values()))
    if any(v["channels"] != first["channels"] for v in days.values()):
        raise Unavailable("montage changed across training days")
    return Source(
        first["channels"],
        {
            key: _unit(np.mean([v["directions"][key] for v in days.values()], axis=0))
            for key in first["directions"]
        },
        days.get(3, {}).get("anchor"),
        tuple(sorted(days)),
    )


def donors_for(sources, person, channels):
    donors = {
        i: s for i, s in sources.items() if i != person and s.channels == channels
    }
    if not donors:
        raise Unavailable("no other participant with the same montage")
    return donors


def templates(donors):
    """One unit direction per external person. No selection by performance."""
    first = next(iter(donors.values()))
    return {
        key: _unit(np.mean([s.directions[key] for s in donors.values()], axis=0))
        for key in first.directions
    }


def predict(x, channels, group, own):
    """Return all suffix scores before looking at instructed hands or runs."""
    z, cov = features(x, channels, training=False)
    test = {k: v[K:] for k, v in z.items()}
    scores = {k: a @ group[k] for k, a in test.items() if k not in PROBES}
    if own is not None:
        scores["personal"] = test["beta"] @ own.directions["beta"]
        scores["hybrid"] = 0.5 * (scores["personal"] + scores["beta"])
        if own.anchor is not None:
            scores["s3_pca16"] = _anchor_scores(own.anchor, cov)
    # Apply each time-specific external axis to all seven target windows.
    axes = np.stack([group[k] for k in PROBES])
    temporal = np.stack([test[k] @ axes.T for k in PROBES], axis=-1)
    return scores, temporal, test["beta"]


def _within_corr(scores, asymmetry, y, runs):
    """Remove hand × run means before testing covariation among like trials."""
    centered = np.column_stack((scores, asymmetry))
    for run, label in np.unique(np.column_stack((runs, y)), axis=0):
        ix = (runs == run) & (y == label)
        centered[ix] -= centered[ix].mean(0)
    if np.min(np.linalg.norm(centered, axis=0)) < 1e-10:
        return None
    return float(np.corrcoef(centered.T)[0, 1])


def score_context(session, scores, temporal, mask):
    y = session.labels[K:][mask]
    rows = []
    for method, v in scores.items():
        margin = v[mask]
        result = mechanisms.Decision(margin, np.where(margin > 0, 2, 1))
        rows.append(dict(method=method, n_test=len(y), **mechanisms._score(result, y)))
    # Axes are trial, training time and testing time, respectively.
    left = temporal[mask] > 0
    grid = 50 * (left[y == 2].mean(0) + (~left[y == 1]).mean(0))
    times = [
        {"train_ms": a, "test_ms": b, "bacc": grid[i, j]}
        for i, a in enumerate(STARTS)
        for j, b in enumerate(STARTS)
    ]
    physiology = {}
    if "omit_four" in scores:
        beta = _responses(session.x[K:][mask], session.channels)[:, :, 1]
        for j, site in ((0, "central"), (2, "posterior")):
            physiology[site + "_r"] = _within_corr(
                scores["omit_four"][mask],
                beta[:, j] - beta[:, j + 1],
                y,
                session.runs[K:][mask],
            )
    return rows, times, physiology


def evaluate(root, person, *, sources):
    sessions = contexts(root, person, TEST)
    channels = sessions["LR"].channels
    donors = donors_for(sources, person, channels)
    group = templates(donors)
    own = sources.get(person)
    if own is not None and own.channels != channels:
        own = None
    result = {
        "visits": [],
        "scores": [],
        "temporal": [],
        "local": {},
        "donors": list(donors),
        "own_days": own.days if own is not None else (),
    }
    for task, s in sessions.items():
        if s.channels != channels:
            raise Unavailable("inconsistent S5 channels")
        visit = dict(session=TEST, task=task, **s.counts, n_test=0)
        result["visits"].append(visit)
        if len(s.x) <= K:
            visit["reason"] = "short_prefix"
            continue
        scores, temporal, beta = predict(s.x, channels, group, own)
        # All 2D targets entered the unlabeled calibration and were decoded.
        # Only now restrict scoring to right and left on trials 17 onward.
        mask = np.isin(s.labels[K:], mechanisms.HANDS)
        y = s.labels[K:][mask]
        if not mechanisms._both(y):
            visit["reason"] = "missing_suffix_hand"
            continue
        rows, grid, physiology = score_context(s, scores, temporal, mask)
        visit.update(
            n_test=len(y),
            n_right=int((y == 1).sum()),
            n_left=int((y == 2).sum()),
            **_lateralization(s, K),
            **physiology,
        )
        result["scores"].extend(dict(task=task, **r) for r in rows)
        result["temporal"].extend(dict(task=task, **r) for r in grid)
        # Linear projections allow joint donor/recipient bootstrap without
        # retaining any target EEG. These arrays never leave the local cache.
        matrix = np.stack([d.directions["beta"] for d in donors.values()])
        result["local"][task] = {
            "y": y.tolist(),
            "margins": (beta[mask] @ matrix.T).tolist(),
            "personal": scores["personal"][mask].tolist() if own is not None else None,
        }
    if "2D" not in sessions:
        result["visits"].append(
            {"session": TEST, "task": "2D", "n_test": 0, "reason": "no_eligible_2d"}
        )
    if "LR" not in result["local"]:
        raise Unavailable("S5 horizontal trials insufficient")
    return result
