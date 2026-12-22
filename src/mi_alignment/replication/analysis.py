"""One signal pass per visit, frozen source decoders and separate cross-site axes."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, periodogram, sosfilt
from sklearn.linear_model import LogisticRegression

from .. import mechanisms as mech
from .. import model, replay, study, transfer
from ..data import Unavailable
from . import readers

K = replay.K
BANDS = {"broad": (5, 35), **mech.BANDS}
MODELS = {
    "broad": ("broad",),
    "bank": mech.BANK["bank"],
    "bank_no_beta": mech.BANK["bank_no_beta"],
    "beta": ("beta",),
    "mu": ("mu",),
}


def _window(x, fs, cue, band, rate=250):
    if fs not in (250, 1000) or fs % rate:
        raise Unavailable("unsupported sampling rate")
    sos = np.vstack(
        [
            butter(4, band, btype="bandpass", fs=fs, output="sos"),
            butter(8, 55, fs=fs, output="sos"),
        ]
    )
    # Trial-local and causal. The Stieger temporal test keeps the original 200 Hz grid.
    return np.stack(
        [
            sosfilt(sos, trial, axis=-1)[:, cue + fs // 2 :: fs // rate].copy()
            for trial in x
        ]
    )


def physiology(session):
    """Balanced ipsilateral minus contralateral log-power change in dB."""
    if not session.cue:
        return {}
    fs = session.fs

    def power(raw):
        f, p = periodogram(raw, fs=fs, window="hann", axis=-1, detrend="constant")
        return np.stack(
            [p[..., (f >= lo) & (f < hi)].sum(-1) for lo, hi in replay.BANDS.values()],
            axis=-1,
        )

    result = {}
    for region, names in mech.REGIONS.items():
        if not set(names) <= set(session.channels):
            continue
        x = session.x[:, [session.channels.index(ch) for ch in names]]
        # One-second windows. Round half-samples down at 250 Hz.
        start = session.cue + 3 * fs // 4
        active = power(x[:, :, start : start + fs])
        base = power(x[:, :, fs // 2 : fs // 2 + fs])
        y = session.labels
        for k, band in enumerate(replay.BANDS):
            a, b = active[:, :, k], base[:, :, k]
            if np.any(a <= 0) or np.any(b <= 0):
                continue
            change = 10 * np.log10(a / b)
            diff = change[:, 0] - change[:, 1]
            result[f"{region}_{band}_db"] = float(
                (diff[y == 2].mean() - diff[y == 1].mean()) / 2
            )
    return result


@dataclass
class Features:
    day: int
    channels: list
    y: np.ndarray
    covariance: dict
    summary: dict
    common: np.ndarray | None


def extract(s, *, bridge, rate=250):
    cov = {}
    common = None
    for name, band in BANDS.items():
        windows = _window(s.x, s.fs, s.cue, band, rate)
        cov[name] = mech._oas(windows)
        if name == "beta" and bridge:
            keep = [s.channels.index(c) for c in readers.COMMON]
            common = mech._oas(windows[:, keep])
    summary = {
        "session": s.day,
        "n_recorded": s.recorded,
        "retained": len(s.labels),
        "n_hands": int(np.isin(s.labels, mech.HANDS).sum()),
        "n_eeg": len(s.channels),
        **physiology(s),
    }
    return Features(s.day, s.channels, s.labels, cov, summary, common)


def source_fit(features):
    eligible = np.isin(features.y, mech.HANDS)
    y = features.y[eligible]
    transforms = {}
    train = {}
    for k, c in features.covariance.items():
        transforms[k], train[k] = model.tangent_coordinates(c[eligible])
    fitted = {}
    for key, bands in MODELS.items():
        z = np.column_stack([train[k] for k in bands])
        pca, rank, _ = model.reduce_space(z)
        x = pca.transform(z)[:, : min(rank, 16)]
        fitted[key] = (pca, x, study.classifier("lr", x, y))
    return transforms, fitted, y


def predict(source, cov):
    """No target labels. The prefix contains all target types, including 2a."""
    transforms, fitted, _ = source
    values = {k: f(cov[k]) for k, f in transforms.items()}
    predictions = {}
    for key, bands in MODELS.items():
        pca, x, clf = fitted[key]
        z = pca.transform(np.column_stack([values[k] for k in bands]))[:, : x.shape[1]]
        if len(z) <= K:
            raise Unavailable("not enough trials for calibration")
        scores, checks = mech.decide(clf, x, z[:K], z[K:])
        predictions[key] = (z[K:], scores, checks)
    return predictions


def score_pair(source, a, b):
    if a.channels != b.channels:
        raise Unavailable("changed montage")
    outputs = predict(source, b.covariance)
    mask = np.isin(b.y[K:], mech.HANDS)
    y = b.y[K:][mask]
    if not mech._both(y):
        raise Unavailable("missing hand after calibration")
    base = {"source": a.day, "target": b.day, "n_test": len(y)}
    pair = {**base, **{k: v for k, v in a.summary.items() if k.endswith("_db")}}
    scores = []
    for key, (z, decisions, checks) in outputs.items():
        for method, d in decisions.items():
            if key != "broad" and method != "translation":
                continue
            result = mech._score(mech.Decision(d.margin[mask], d.predicted[mask]), y)
            scores.append(
                {
                    **base,
                    "model": key,
                    "method": method,
                    "dimension": z.shape[1],
                    **result,
                }
            )
            if key == "broad":
                pair[
                    {
                        "raw": "raw_pct",
                        "threshold": "threshold_pct",
                        "translation": "target_pct",
                    }[method]
                ] = result["bacc"]
            else:
                pair[key] = result["bacc"]
        if key == "broad":
            pair["threshold_disagreements"] = checks["prediction_disagreements"]
            train = source[1][key][1]
            try:
                pair["cosine"] = float(
                    np.clip(
                        model.direction(train, source[2], 2)
                        @ model.direction(z[mask], y, 2),
                        -1,
                        1,
                    )
                )
            except Unavailable:
                pair["cosine"] = None
    pair["beta_removed"] = pair["bank"] - pair["bank_no_beta"]
    pair["translation_gain"] = pair["target_pct"] - pair["raw_pct"]
    return pair, scores


def bridge_train(cov, labels):
    keep = np.isin(labels, mech.HANDS)
    z = transfer._features(cov[keep], int(keep.sum()))
    clf = LogisticRegression(
        C=1, class_weight="balanced", fit_intercept=False, max_iter=2000
    )
    return transfer._unit(clf.fit(z, labels[keep]).coef_[0])


def bridge_data(w, cov, labels):
    z = transfer._features(cov, K)[K:]
    # Keep every target type until the frozen direction has been applied.
    if not mech._both(labels[K:]):
        raise Unavailable("no hands for transfer")
    return {"direction": w.tolist(), "test": z.tolist(), "labels": labels[K:].tolist()}


def _stieger_common(session):
    if np.any(np.diff(session.runs) < 0):
        raise Unavailable("reversed Stieger run order")
    ix = [session.channels.index(n) for n in readers.COMMON]
    return mech._oas(_window(session.x[:, ix], replay.FS, 2000, replay.BANDS["beta"]))


def _temporal_features(day, session):
    if np.any(np.diff(session.runs) < 0):
        raise Unavailable("reversed Stieger run order")
    visit = readers.Visit(
        day,
        session.x,
        session.labels,
        session.channels,
        replay.FS,
        2000,
        session.counts["recorded"],
    )
    v = extract(visit, bridge=False, rate=200)
    v.summary.update(
        {
            k: session.counts.get(k)
            for k in ("cursor_pct", "late_cursor_pct", "coverage_pct", "cursor_reason")
        }
    )
    try:
        # Keep the original three early runs separate from the late cursor readout.
        early, _ = replay.halves(session)
        if all(np.sum(visit.labels[early] == h) >= 2 for h in mech.HANDS):
            visit.x, visit.labels = visit.x[early], visit.labels[early]
            v.summary.update(
                {"early_" + k: val for k, val in physiology(visit).items()}
            )
    except ValueError:
        v.summary["physiology_reason"] = "need_six_ordered_runs"
    return v


def stieger_participant(root, person, *, files):
    """One S5 read if both the seven-channel and temporal tests are enabled."""
    result = {"paired": [], "scores": [], "visits": [], "local": None}
    if 3 in files:
        train = replay.load_contexts(root, person, 3)["LR"]
        w = bridge_train(_stieger_common(train), train.labels)
        del train
    targets = [day for day in readers.VALIDATION if day in files]
    s5 = replay.load_contexts(root, person, 5, cursor=bool(targets))["LR"]
    if 3 in files:
        result["local"] = bridge_data(w, _stieger_common(s5), s5.labels)
    if targets:
        a = _temporal_features(5, s5)
        del s5
        source = source_fit(a)
        result["visits"].append(a.summary)
        for day in targets:
            b = _temporal_features(day, readers.heldout(files[day][0], day, a.channels))
            row, tests = score_pair(source, a, b)
            row["condition"] = "main"
            keys = ("late_cursor_pct", "early_central_mu_db", "early_central_beta_db")
            if all(
                a.summary.get(k) is not None and b.summary.get(k) is not None
                for k in keys
            ):
                for key in keys:
                    row["delta_" + key] = b.summary[key] - a.summary[key]
            result["visits"].append(b.summary)
            result["paired"].append(row)
            result["scores"].extend(tests)
    return result


def participant(root, person, *, dataset, files):
    paired, scores, visits = [], [], []
    local = None
    source = None
    bridge = dataset in ("openbmi", "bnci2a")
    for s in readers.visits(root, dataset, person, files):
        v = extract(s, bridge=bridge)
        visits.append(v.summary)
        if v.day == 1 or (dataset == "bnci2b" and v.day == 3):
            source = source_fit(v)
            a = v
            if bridge:
                w = bridge_train(a.common, a.y)
        else:
            if source is None:
                raise Unavailable("missing source session")
            row, tests = score_pair(source, a, v)
            row["condition"] = (
                "feedback" if dataset == "bnci2b" and a.day == 3 else "main"
            )
            paired.append(row)
            scores.extend(tests)
            if bridge:
                local = bridge_data(w, v.common, v.y)
    if not paired:
        raise Unavailable("missing session pair")
    return {"paired": paired, "scores": scores, "visits": visits, "local": local}


def across_sites(samples):
    """Each training site yields one template. Never pool a test site into it."""
    rows = []
    for dataset, people in samples.items():
        for person, local in people.items():
            x, y = np.asarray(local["test"]), np.asarray(local["labels"])
            own = x @ local["direction"]
            for site, subjects in samples.items():
                donors = [
                    r["direction"]
                    for pid, r in subjects.items()
                    if site != dataset or pid != person
                ]
                if not donors:
                    continue
                group = x @ transfer._unit(np.mean(donors, axis=0))
                keep = np.isin(y, mech.HANDS)
                row = {
                    "dataset": dataset,
                    "participant": person,
                    "trained_on": site,
                    "scope": "cross_dataset" if dataset != site else "leave_person_out",
                    "donors": len(donors),
                    "n_test": int(keep.sum()),
                }
                for method, margin in (
                    ("external", group),
                    ("personal", own),
                    ("hybrid", 0.5 * (group + own)),
                ):
                    decision = mech.Decision(
                        margin[keep], np.where(margin[keep] > 0, 2, 1)
                    )
                    row.update(
                        {
                            f"{method}_{k}": v
                            for k, v in mech._score(decision, y[keep]).items()
                        }
                    )
                row["gain"] = row["hybrid_bacc"] - row["personal_bacc"]
                rows.append(row)
    return rows
