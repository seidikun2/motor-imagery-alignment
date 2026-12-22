"""Stieger horizontal S3/S5. Pre-feedback replay and offline EEG diagnostics."""

import itertools
import time
from dataclasses import dataclass

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, periodogram, sosfilt
from sklearn.covariance import oas
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from . import model, study
from . import stieger as st

FS = st.NATIVE_HZ
END = 4000  # cue is sample 2000, feedback starts at 4000
K = 16
DAYS = (3, 5)
BANDS = {"mu": (8, 13), "beta": (13, 30)}
WINS = [(-1500, -500)] + [(s, s + 1000) for s in range(0, 1001, 200)]
MODELS = [
    ("logistic16", "lr", 16),
    ("logistic_full", "lr", None),
    ("rbf_full", "rbf_svm", None),
]
# An anti-alias lowpass precedes subsampling in the optional streaming arm.
SOS = np.vstack(
    [
        butter(4, [5, 35], btype="bandpass", fs=FS, output="sos"),
        butter(8, 55, btype="lowpass", fs=FS, output="sos"),
    ]
)


@dataclass
class Session:
    x: np.ndarray
    labels: np.ndarray
    runs: np.ndarray
    channels: list
    counts: dict


def load_session(root, person, day):
    """Truncate raw signals before deriving any signal-based decision.
    Trial selection uses the task code, never success, result time or artifact flag.
    """
    if day not in DAYS:
        raise ValueError("only sessions 3 and 5")
    return load_contexts(root, person, day, cursor=True)["LR"]


def load_contexts(root, person, day, *, include_2d=False, cursor=False):
    """Read each MAT once. Keep all four 2D targets until after prediction."""
    import mne

    if day not in st.LONGITUDINAL_DAYS:
        raise ValueError("outside development")
    tasks = (1, 3) if include_2d else (1,)
    f = st.session_path(root, person, day, longitudinal=True)
    b = loadmat(f, variable_names=["BCI"], squeeze_me=True, struct_as_record=False)[
        "BCI"
    ]
    if b.SRATE != FS:
        raise ValueError("expected 1000 Hz")
    # Map by fixed channel names only. Do not query session-wide bad-channel lists.
    labs = [str(k).strip().upper() for k in np.ravel(b.chaninfo.label)]
    if len(set(labs)) != len(labs):
        raise ValueError("duplicate channels")
    names = [
        k.upper()
        for k in mne.channels.make_standard_montage(st.MONTAGE).ch_names
        if k.upper() in labs
    ]
    if not {"C3", "C4", "O1", "O2"} <= set(names):
        raise ValueError("C3/C4 and O1/O2 required")
    idx = [labs.index(k) for k in names]
    data = {t: [] for t in tasks}
    recorded = {t: 0 for t in tasks}

    def flat(v):
        return np.atleast_1d(v).ravel(order="F")

    for t, arr, times in zip(
        flat(b.TrialData), flat(b.data), flat(b.time), strict=True
    ):
        task = st.optional_scalar(t, "tasknumber")
        if task not in tasks:
            continue
        recorded[task] += 1
        if arr.ndim != 2 or len(arr) != len(labs):
            raise ValueError("unexpected trial shape")
        if arr.shape[1] < END or times.size < END:
            continue
        st.time_unit(times.ravel()[:END])
        raw = np.asarray(arr[idx, :END], dtype=np.float64)
        if not np.all(np.isfinite(raw)) or np.any(np.ptp(raw, axis=1) == 0):
            continue
        # Evaluation metadata are separate. No target, run, ID or outcome reaches predict().
        label = st.optional_scalar(t, "targetnumber")
        number = st.optional_scalar(t, "runnumber")
        if label not in st.CLASSES[st.TASKS[task]] or not number.is_integer():
            raise ValueError("invalid evaluation labels/run IDs")
        data[task].append((raw, int(label), int(number)))
    if not data[1]:
        raise ValueError("no eligible pre-feedback trials")
    result = {}
    for task, records in data.items():
        if not records:
            continue
        x, y, blocks = zip(*records, strict=True)
        total = recorded[task]
        info = {"recorded": total, "retained": len(x), "invalid_prefix": total - len(x)}
        if cursor and task == 1:
            rr = st.cursor_summary(b.TrialData, runs=[])
            info["cursor_reason"] = rr.get("cursor_reason")
            info.update(
                {
                    k: rr.get(k)
                    for k in (
                        "cursor_pct",
                        "late_cursor_pct",
                        "coverage_pct",
                        "hits_all_pct",
                    )
                }
            )
        result[st.TASKS[task]] = Session(
            np.asarray(x), np.asarray(y), np.asarray(blocks), names, info
        )
    return result


def demo(day, person=1):
    """No human data. Explicit 10/20-Hz suppression and an inter-day offset."""
    rng = np.random.default_rng(20260 + day + (person - 1) * 100)
    strength = 0.52 if person == 1 else rng.uniform(0.08, 0.40)
    names = ["C3", "C4", "FC3", "FC4", "CP3", "CP4", "O1", "O2"]
    runs = np.repeat([1, 2, 3, 10, 11, 12], 20)
    y = np.hstack([rng.permutation([1, 2] * 10) for _ in range(6)])
    time = np.arange(-2000, 2000) / 1000
    x = rng.normal(size=(len(y), len(names), END)) * 3
    for i, hand in enumerate(y):
        for j in range(2):
            for f, a, delay in [(10, 3, 0.1), (20, 2, 0.55)]:
                envelope = np.clip(time - delay, 0, 1.15) / 1.15
                env = 1 - envelope * (strength if j == hand - 1 else 0.08)
                wave = (
                    a
                    * rng.lognormal(0, 0.14)
                    * env
                    * np.sin(2 * np.pi * f * time + rng.uniform(-np.pi, np.pi))
                )
                x[i, j] += wave
                x[i, j + 2] += 0.35 * wave
        x[i, 5] += np.sin(2 * np.pi * 14 * time + rng.uniform(-np.pi, np.pi)) * (
            1.3 if day == 5 else 1
        )
    return Session(
        x, y, runs, names, {"recorded": len(y), "retained": len(y), "invalid_prefix": 0}
    )


def halves(s):
    if len(np.unique(s.runs)) != 6 or (np.diff(s.runs) < 0).any():
        raise ValueError("six ordered horizontal runs required")
    early = s.runs < np.unique(s.runs)[3]
    return early, ~early


def band_power(raw):
    """Raw one-second, equal-length non-straddling, Hann-windowed estimates."""
    hz, p = periodogram(raw, fs=FS, window="hann", axis=-1, detrend="constant")
    v = np.stack(
        [
            p[..., (hz >= l) & (hz < h)].sum(-1) * (hz[1] - hz[0])
            for l, h in BANDS.values()
        ],
        axis=-1,
    )
    if not np.all(np.isfinite(v)) or np.any(v <= 0):
        raise ValueError("zero spectral power")
    return v


def markers(s, day):
    # C3 is contralateral to right imagery, C4 to left. Same indexing for O1/O2.
    indices = [s.channels.index(c) for c in ("C3", "C4", "O1", "O2")]
    raw = s.x[:, indices, :]
    ref = band_power(raw[:, :, 500:1500])
    active = band_power(raw[:, :, 2750:3750])
    base_alt = band_power(raw[:, :, 1000:2000])
    out = []
    for base, bname in [(ref, "primary"), (base_alt, "sensitivity")]:
        effect = 10 * np.log10(active / base)
        for block, mask in zip(
            ("early", "late", "all"), (*halves(s), np.ones(len(s.labels), bool))
        ):
            for region, j in [("central", 0), ("posterior", 2)]:
                for k, band in enumerate(BANDS):
                    contrasts = []
                    for label in (1, 2):
                        valid = mask & (s.labels == label)
                        if valid.sum() < 2:
                            raise ValueError("insufficient examples per hand")
                        contra = j + label - 1
                        ipsi = j + 2 - label
                        change = effect[valid, :, k]
                        L = change[:, ipsi] - change[:, contra]
                        contrasts.append(L.mean())
                        out.append(
                            {
                                "session": day,
                                "baseline": bname,
                                "block": block,
                                "roi": region,
                                "band": band,
                                "hand": st.EVENTS[label],
                                "n": int(valid.sum()),
                                "contra_base_uv2": base[valid, contra, k].mean(),
                                "ipsi_base_uv2": base[valid, ipsi, k].mean(),
                                "contra_task_uv2": active[valid, contra, k].mean(),
                                "ipsi_task_uv2": active[valid, ipsi, k].mean(),
                                "contra_db": change[:, contra].mean(),
                                "ipsi_db": change[:, ipsi].mean(),
                                "L_db": L.mean(),
                            }
                        )
                    for row in out[-2:]:
                        row["L_balanced_db"] = float(np.mean(contrasts))
    return out


def detail(s, day):
    """Time courses are descriptive and overlap. Never count them as new trials."""
    leads = ["C3", "C4", "O1", "O2"]
    raw = s.x[:, [s.channels.index(c) for c in leads], :]
    base = band_power(raw[:, :, 500:1500])
    active = band_power(raw[:, :, 2750:3750])
    trial_db = 10 * np.log10(active / base)
    trials = []
    for i, hand in enumerate(s.labels):
        row = {
            "session": day,
            "trial": i + 1,
            "run": int(s.runs[i]),
            "hand": st.EVENTS[hand],
        }
        for k, band in enumerate(BANDS):
            for j, c in enumerate(leads):
                row[f"{c}_{band}_db"] = trial_db[i, j, k]
        trials.append(row)
    path = []
    for start, stop in WINS[1:]:
        v = 10 * np.log10(band_power(raw[:, :, 2000 + start : 2000 + stop]) / base)
        for group, mask in zip(["early", "late"], halves(s), strict=True):
            for y in [1, 2]:
                test = mask & (s.labels == y)
                row = {
                    "session": day,
                    "block": group,
                    "hand": st.EVENTS[y],
                    "start_ms": start,
                    "end_ms": stop,
                    "n": test.sum(),
                }
                for k, band in enumerate(BANDS):
                    for j, c in enumerate(leads):
                        row[f"{c}_{band}_db"] = v[test, j, k].mean()
                path.append(row)
    return trials, path


def causal_window(prefix, sos=SOS):
    """Single forward pass up to the decision. Start fresh on every trial."""
    if prefix.ndim != 2 or prefix.shape[1] != END:
        raise ValueError("unexpected decision prefix")
    return sosfilt(sos, prefix, axis=-1)[:, 2500:4000:5]


def matrix_at_decision(prefix, mode):
    """One trial and no state. In both modes only [-2,+2) is visible."""
    if prefix.ndim != 2 or prefix.shape[1] != END:
        raise ValueError("unexpected decision prefix")
    if mode == "causal":
        v = causal_window(prefix)
    elif mode == "closed":
        # The existing zero-phase filter is only used on a fully observed crop.
        v = st.filter_epochs(prefix[:, 2500:4000])
    else:
        raise ValueError("unknown mode")
    return oas(v.T)[0]


class Replay:
    """Fixed source, identity and translation on identical examples, predict then update."""

    def __init__(self, source, mode):
        self.mode = mode
        cov = np.stack([matrix_at_decision(q, mode) for q in source.x])
        self.transform, z = model.tangent_coordinates(cov)
        self.pca, rank, _ = model.reduce_space(z)
        if rank < 16:
            raise ValueError("source rank below 16")
        self.evals = []
        for name, kind, k in MODELS:
            a = self.pca.transform(z)[:, :k] if k else z
            self.evals.append((name, k, study.classifier(kind, a, source.labels)))
        self.origin = z.mean(axis=0, keepdims=True)
        self.reset()

    def reset(self):
        self.history = []
        self.shift = np.zeros_like(self.origin)

    def predict(self, prefix):
        v = self.transform(matrix_at_decision(prefix, self.mode)[None])
        d = np.vstack([v, v + self.shift])
        pcs = self.pca.transform(d)[:, :16]
        preds = {
            name: clf.predict(pcs if k else d).tolist() for name, k, clf in self.evals
        }
        if len(self.history) < K:
            self.history.append(v)
            if len(self.history) == K:
                self.shift = self.origin - np.mean(self.history, axis=0)
        return preds


def stream(replay, signals):
    replay.reset()
    preds = []
    timings = []
    for prefix in signals:
        start = time.perf_counter()
        preds.append(replay.predict(prefix))
        timings.append(1000 * (time.perf_counter() - start))
    return preds, timings


def score(preds, times, y, mode):
    rows = []
    for name, _, _ in MODELS:
        responses = np.asarray([p[name] for p in preds])
        if not np.array_equal(responses[:K, 0], responses[:K, 1]):
            raise RuntimeError("prefix invariant")
        for start in [0, K, 32]:
            a, b = y[start:], responses[start:]
            if not np.all(np.isin([1, 2], a)):
                if start == 32:
                    rows.append(
                        {
                            "mode": mode,
                            "model": name,
                            "first_trial": 33,
                            "n_test": len(a),
                            "reason": "missing_test_class",
                        }
                    )
                    continue
                raise ValueError("missing test class")
            scores = [study.scores(a, pp, (1, 2)) for pp in b.T]
            rows.append(
                {
                    "mode": mode,
                    "model": name,
                    "first_trial": start + 1,
                    "n_test": len(a),
                    "unchanged": scores[0]["ba_pct"],
                    "shifted": scores[1]["ba_pct"],
                    "delta_pp": scores[1]["ba_pct"] - scores[0]["ba_pct"],
                    "sensitivity_right": scores[1]["right"],
                    "sensitivity_left": scores[1]["left"],
                    "unique_predictions": scores[1]["predicted_classes"],
                    "unshifted_right": scores[0]["right"],
                    "unshifted_left": scores[0]["left"],
                    "unshifted_classes": scores[0]["predicted_classes"],
                    "paired_compute_p95_ms": float(np.percentile(times, 95)),
                }
            )
    return rows


def contrast_cosine(source, source_labels, target, target_labels):
    """Compare right-minus-left means in fixed S3 coordinates after calibration."""
    result = study.contrast_cosines(
        source, source_labels, target[K:], target_labels[K:], (1, 2)
    )
    value = result.get("cos_right_left")
    return None if value is None else float(np.clip(value, -1.0, 1.0))


def representation_diagnostics(source, target):
    """Post hoc diagnostic only, never used for decoding.

    Fit S3 -> test S5. Each marker is the right minus left electrode response
    in dB. The reference regression includes the instructed hand and baseline
    log powers of the four sensors. Regress the residuals on residualized
    train-only, unshifted causal features. Repeat with all four sensors withheld.
    """

    leads = ["C3", "C4", "O1", "O2"]

    def response(s):
        raw = s.x[:, [s.channels.index(c) for c in leads], :]
        ref = band_power(raw[:, :, 500:1500])
        active = band_power(raw[:, :, 2750:3750])
        db = 10 * np.log10(active / ref)
        control = np.column_stack(
            [np.ones(len(raw)), s.labels == 1, np.log10(ref).reshape(len(raw), -1)]
        )
        return control, (db[:, 1::2] - db[:, ::2]).reshape(len(raw), 4)

    u, y = response(source)
    v, t = response(target)
    cy = np.linalg.lstsq(u, y, rcond=None)[0]
    residual = y - u @ cy
    error = t - v @ cy
    mse_ref = np.mean(error**2, axis=0)
    out = []
    cosine = None
    for omit in (True, False):
        ix = [i for i, c in enumerate(source.channels) if not omit or c not in leads]
        if len(ix) < 2:
            continue

        def matrices(s, ix=ix):
            return np.stack([matrix_at_decision(q[ix], "causal") for q in s.x])

        transform, a = model.tangent_coordinates(matrices(source))
        b = transform(matrices(target))
        pca, rank, _ = model.reduce_space(a)
        k = min(rank, 16)
        x, z = pca.transform(a)[:, :k], pca.transform(b)[:, :k]
        # Reuse the full-sensor, unshifted PCA16 scores before residualization.
        # The target labels enter only after the replay predictions are fixed.
        if not omit:
            cosine = contrast_cosine(x, source.labels, z, target.labels)
        cx = np.linalg.lstsq(u, x, rcond=None)[0]
        scaler = StandardScaler().fit(x - u @ cx)
        head = Ridge(alpha=len(x), fit_intercept=False).fit(
            scaler.transform(x - u @ cx), residual
        )
        pred = head.predict(scaler.transform(z - v @ cx))
        mse = np.mean((error - pred) ** 2, axis=0)
        for i, (roi, band) in enumerate(
            itertools.product(("central", "posterior"), BANDS)
        ):
            out.append(
                {
                    "source": 3,
                    "test": 5,
                    "omit_four": int(omit),
                    "k": k,
                    "n_test": len(t),
                    "roi": roi,
                    "band": band,
                    "mse_reference": mse_ref[i],
                    "mse_extended": mse[i],
                    "fraction_reduced": (
                        1 - mse[i] / mse_ref[i] if mse_ref[i] > 1e-12 else None
                    ),
                }
            )
    return out, cosine


def states(s):
    """Exploratory time-resolved log-covariances. No across-window filtering."""
    idx = np.triu_indices(len(s.channels))
    weights = np.where(idx[0] == idx[1], 1, np.sqrt(2))
    seq = []
    for a, b in WINS:
        crop = st.filter_epochs(s.x[:, :, 2000 + a : 2000 + b])
        cov = np.stack([oas(epoch.T)[0] for epoch in crop])
        val, vec = np.linalg.eigh(cov)
        if np.any(val <= 0):
            raise ValueError("invalid SPD matrix")
        logcov = (vec * np.log(val)[:, None, :]) @ vec.transpose(0, 2, 1)
        seq.append(logcov[:, idx[0], idx[1]] * weights)
    return np.stack(seq, axis=1)


def map_points(a, b):
    v = states(a)
    early, _ = halves(a)
    p = PCA(n_components=2, svd_solver="full").fit(v[early].reshape(-1, v.shape[2]))
    means = {}
    for day, s, z in [(3, a, v), (5, b, states(b))]:
        test = halves(s)[1]
        q = p.transform(z.reshape(-1, z.shape[2])).reshape(len(s.x), len(WINS), 2)
        for label in (1, 2):
            sel = test & (s.labels == label)
            means[day, label] = q[sel].mean(axis=0)
    return means, p.explained_variance_ratio_


def projection(source, target):
    means, explained = map_points(source, target)
    return [
        {
            "session": day,
            "hand": st.EVENTS[label],
            "start_ms": start,
            "end_ms": stop,
            "pc1": point[0],
            "pc2": point[1],
            "variance1": explained[0],
            "variance2": explained[1],
        }
        for (day, label), trajectory in means.items()
        for (start, stop), point in zip(WINS, trajectory, strict=True)
    ]


def participant(root, person):
    source, target = (
        demo(day, person) if root is None else load_session(root, person, day)
        for day in DAYS
    )
    if source.channels != target.channels:
        raise ValueError("channel mismatch")
    scores = []
    for mode in ("causal", "closed"):
        predictions, timings = stream(Replay(source, mode), target.x)
        scores.extend(score(predictions, timings, target.labels, mode))

    # No label-dependent or whole-visit diagnostic is fed back to the replay.
    readout, cosine = representation_diagnostics(source, target)
    phys = markers(source, 3) + markers(target, 5)
    it3, path3 = detail(source, 3)
    it5, path5 = detail(target, 5)
    return {
        "physiology": phys,
        "readout": readout,
        "geometry": [
            {
                "source": 3,
                "target": 5,
                "first_trial": K + 1,
                "n_source": len(source.x),
                "n_target": len(target.x) - K,
                "cos_right_left": cosine,
            }
        ],
        "timecourse": path3 + path5,
        "replay": scores,
        "projection": projection(source, target),
        "visits": [dict(session=d, **s.counts) for d, s in ((3, source), (5, target))],
        "local_trials": it3 + it5,
    }
