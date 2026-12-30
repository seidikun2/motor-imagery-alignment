"""One-second EEG windows, chronological calibration and fixed-budget decoders."""

from hashlib import sha256
from math import gcd

import activation
import native
import numpy as np
from pyriemann.spatialfilters import CSP
from pyriemann.utils.base import invsqrtm, sqrtm
from scipy.optimize import brentq
from scipy.signal import resample_poly, welch
from scipy.special import expit
from sklearn.metrics import recall_score, roc_auc_score

from mi_alignment.comparison import decoding
from mi_alignment.comparison.features import balanced, covariance, tangent

PREFIX = 8
PER_SIDE = 10
BANK = ((8, 13), (13, 20), (20, 30))
SEEDS = (42, 43, 44)


def prepare(data, epochs, checks):
    """Fit the relative range limits on the first eight ledger entries only."""
    task = epochs["task"]
    y = np.asarray(data["y"])
    fs = int(checks["sfreq_hz"])
    pos = data.get("position", np.arange(len(y)))
    early = np.arange(len(y)) < PREFIX
    intact = ~data.get("repair", np.zeros(len(y), bool))
    if (
        task.ndim != 3
        or task.shape[::2] != (len(y), fs)
        or not np.isin(y, [0, 1]).all()
        or pos.shape != y.shape
        or np.any(np.diff(pos) <= 0)
    ):
        raise native.Rejected("invalid_trial_order_or_shape")
    if checks.get("lowpass_hz", fs / 2) < 30:
        raise native.Rejected("insufficient_bandwidth")
    ok, audit, valid = native.screen(task, early, intact, return_valid=True)
    checks.update(
        audit,
        trials=len(y),
        repaired=int((~intact).sum()),
    )
    if "raw_cues" in data:
        checks["raw_cues"] = int(data["raw_cues"])
    if "cache" in epochs:
        common = (
            intact
            & np.isfinite(task).all((1, 2))
            & np.isfinite(epochs["cache"]).all((1, 2))
        )
        checks.update(native.waveform(task, epochs["cache"], fs, common))
        checks["muscle_report"] = (
            ("reported" if data["reported"] else "negative")
            if data["report_known"]
            else "unknown"
        )
    # The full-day forecast starts on trial one and uses no fitted target limits.
    out = {"y": y[ok], "day_y": y[valid], "day_pos": pos[valid]}
    if not valid.any():
        return out
    raw = task[valid]
    out["digests"] = np.asarray(
        [sha256(np.ascontiguousarray(epoch)).hexdigest() for epoch in raw]
    )
    car = raw - raw.mean(1, keepdims=True)
    motor = native.band(car, fs, (8, 30))
    out["day_cov"] = covariance(motor)
    if not ok.any():
        return out
    idx = np.flatnonzero(ok)
    if "window_end_s" in data and len(idx) >= PREFIX:
        out["calibration_s"] = data["window_end_s"][idx[PREFIX - 1]]
    selected = ok[valid]
    raw, car, motor = raw[selected], car[selected], motor[selected]
    repeated = (
        ((raw == raw.min(-1, keepdims=True)) | (raw == raw.max(-1, keepdims=True)))
        .mean(-1)
        .max(1)
    )
    strict = (np.ptp(motor, axis=-1).max(1) <= 200) & (repeated <= 0.05)
    if checks.get("samples_at_limits", 0) or checks.get("samples_outside_limits", 0):
        strict[:] = False
    checks["strict_retained"] = int(strict.sum())
    factor = gcd(fs, 200)
    out.update(
        position=pos[idx],
        strict=strict,
        cov=out["day_cov"][selected],
        bank=np.stack([covariance(native.band(car, fs, b)) for b in BANK], axis=1),
        eeg=resample_poly(
            motor, 200 // factor, fs // factor, axis=-1, padtype="edge"
        ).astype("float32"),
    )
    if "fixation" in epochs:
        baseline = epochs["fixation"]
        pre_ok, _ = native.screen(baseline, early, intact)
        good = pre_ok[idx]
        out["baseline"] = good
        checks["baseline_pairs"] = int(good.sum())
        if good.any():
            pre = baseline[idx[good]]
            pre = pre - pre.mean(1, keepdims=True)
            freq, psd = welch(pre[:, native.CENTER], fs=fs, nperseg=fs)

            def density(lo, hi):
                return (
                    psd[..., (freq >= lo) & (freq < hi)].mean(axis=(1, 2)).clip(1e-24)
                )

            # Local spectral contrast, not an instrument noise measurement.
            snr = 10 * np.log10(
                density(8, 13) / ((density(5, 8) + density(13, 16)) / 2)
            )
            out["snr"] = np.full(len(idx), np.nan)
            out["snr"][good] = snr
            for b, limits in (("mu", (8, 13)), ("beta", (13, 30))):
                delta = native.db(native.band(car[good], fs, limits)) - native.db(
                    native.band(pre, fs, limits)
                )
                out[b] = np.full((len(idx), len(native.CHANNELS)), np.nan)
                out[b][good] = delta
    return out


def source_indices(x):
    return balanced(x["y"], np.arange(len(x["y"])), PER_SIDE)


def enough(y, n=2):
    return min(np.bincount(y.astype(int), minlength=2)) >= n


def align(source, prefix, test):
    """Map the current arithmetic mean covariance to the earlier training mean."""
    a = sqrtm(source.mean(0)) @ invsqrtm(prefix.mean(0))
    return a @ test @ a.T


def contrast(x, y):
    return x[y == 1].mean(0) - x[y == 0].mean(0)


def markers(target, prior_axis):
    """Past-to-test similarity is descriptive. Forecast inputs come from the prefix."""
    y = target["y"]
    z = tangent(target["cov"])
    out = {"cosine": decoding.cosine(prior_axis, contrast(z[PREFIX:], y[PREFIX:]))}
    early = y[:PREFIX]
    if enough(early):
        pairs = [np.flatnonzero(early == k) for k in (0, 1)]
        m = min(map(len, pairs)) // 2
        a, b = (
            np.concatenate([p[s] for p in pairs])
            for s in (slice(0, m), slice(-m, None))
        )
        out["repeat"] = decoding.cosine(contrast(z[a], y[a]), contrast(z[b], y[b]))
    if "snr" in target:
        before = np.flatnonzero(target["baseline"][:PREFIX])
        if enough(y[before]):
            out["mu_snr_db"] = float(target["snr"][before].mean())
            for band in ("mu", "beta"):
                power = target[band][before][:, native.CENTER].mean(1)
                out[band + "_db"] = float(
                    np.mean([power[y[before] == k].mean() for k in (0, 1)])
                )
        for k, side in enumerate(("left", "right")):
            sel = target["baseline"] & (y == k) & (np.arange(len(y)) >= PREFIX)
            if sel.sum() >= 2:
                for band in ("mu", "beta"):
                    out[side + "_" + band] = target[band][sel].mean(0).tolist()
    return out


def conventional(source, target, fixed):
    """Return continuous scores. No test label enters any fit or transform."""
    ids = source_indices(source)
    cov = source["cov"][ids]
    a, b = tangent(cov), tangent(target["cov"])
    start, test = b[:PREFIX], b[PREFIX:]
    y = source["y"][ids]
    labels = np.r_[y, target["y"][:PREFIX]]
    train = np.vstack((a, start))
    base = fixed(train)
    offset = brentq(
        lambda d: expit(base + d).mean() - labels.mean(),
        -base.max() - 40,
        -base.min() + 40,
    )
    mapped = align(cov, target["cov"][:PREFIX], target["cov"][PREFIX:])
    aligned = tangent(mapped)
    pos = target["position"]
    order = np.c_[pos, pos % 2]
    xp = source["position"][ids]
    scores = {
        "fixed": fixed(test),
        "center": fixed(test - start.mean(0) + a.mean(0)),
        "align": fixed(aligned),
        "intercept": fixed(test) + offset,
        "refit": activation.fit(train, labels).decision_function(test),
        "order": activation.fit(
            np.vstack((np.c_[xp, xp % 2], order[:PREFIX])), labels
        ).decision_function(order[PREFIX:]),
    }
    for method in ("center", "intercept"):
        if np.ptp(scores[method] - scores["fixed"]) > 1e-7:
            raise ValueError("A constant feature translation changed the ranking")
    return scores, contrast(a, y), aligned


def fbcsp(bank, labels):
    """Learn supervised spatial filters on training trials in each band."""
    n = len(labels)
    xx = []
    for band in bank.transpose(1, 0, 2, 3):
        model = CSP(nfilter=4, metric="euclid", log=True).fit(band[:n], labels)
        xx.append(model.transform(band))
    features = np.hstack(xx)
    return activation.fit(features[:n], labels).decision_function(features[n:])


def eegnet(epochs, labels):
    """EEGNet on a fixed training set. Return one logit difference per test trial."""
    import torch
    from braindecode.models import EEGNet

    torch.set_num_threads(1)
    x = torch.tensor(epochs, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)
    n = len(y)
    x = (x - x[:n].mean((0, 2), keepdim=True)) / x[:n].std(
        (0, 2), keepdim=True
    ).clamp_min(1e-6)
    differences = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = EEGNet(n_chans=x.shape[1], n_times=200, sfreq=200, n_outputs=2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        model.train()
        for _ in range(12):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x[:n]), y)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite EEGNet loss")
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            logits = model.eval()(x[n:])
            differences.append((logits[:, 1] - logits[:, 0]).numpy())
    return np.mean(differences, axis=0), sum(p.numel() for p in model.parameters())


def competitors(source, target, models, suite, on_failure):
    """Keep resource-dependent models optional. Fit all probes with the same labels."""
    ids = source_indices(source)
    y = np.r_[source["y"][ids], target["y"][:PREFIX]]

    def inputs(name):
        return np.concatenate([source[name][ids], target[name]])

    scores, meta = {}, {}
    try:
        scores["fbcsp"] = fbcsp(inputs("bank"), y)
    except decoding.ERRORS as e:
        on_failure("fbcsp", e)
    if "eegnet" in models:
        try:
            scores["eegnet"], meta["eegnet_parameters"] = eegnet(inputs("eeg"), y)
        except (*decoding.ERRORS, ImportError, AttributeError, OSError) as e:
            on_failure("eegnet", e)
    if suite.frozen:
        try:
            probes = []
            epochs = inputs("eeg")
            for model in suite.frozen:
                model.eval()
                train, _ = suite.backend.embed(model, epochs[: len(y)])
                test, _ = suite.backend.embed(model, epochs[len(y) :])
                probes.append(activation.fit(train, y).decision_function(test))
            if len(probes) != 4:
                raise ValueError("Incomplete checkpoint controls")
            scores["cb"] = probes[0]
            scores["cb_random"], scores["cb_random2"], scores["cb_random3"] = probes[1:]
        except (*decoding.ERRORS, ImportError, AttributeError, OSError) as e:
            on_failure("cbramod", e)
    for name in list(scores):
        if not valid_score(scores[name], len(target["y"]) - PREFIX):
            on_failure(name, ValueError("Invalid score"))
            del scores[name]
    return scores, meta


def valid_score(z, n):
    z = np.asarray(z)
    return z.shape == (n,) and z.dtype.kind in "fiu" and np.isfinite(z).all()


def metrics(truth, scores):
    y = np.asarray(truth)
    z = np.asarray(scores)
    if (
        y.shape != z.shape
        or set(y) != {0, 1}
        or not enough(y)
        or not np.isfinite(z).all()
    ):
        raise ValueError("Invalid common test trials")
    pred = z > 0
    left, right = 100 * recall_score(y, pred, average=None, labels=[0, 1])
    return {
        "bacc": (left + right) / 2,
        "recall0": left,
        "recall1": right,
        "auc": roc_auc_score(y, z),
        "constant": 100 * int(np.unique(pred).size == 1),
    }
