"""Subject-level tests for a source marker and later hand-contrast geometry."""

from itertools import product

import numpy as np
from scipy.stats import rankdata, t

from .. import replay_stats as stats
from ..data import Unavailable
from . import balanced

OUTCOMES = ("self_cos", "shared_cos", "residual_advantage")
MARKER = "beta_laplacian_db"
QUALITY = ("beta_snr_db", "artifact_pct", "hand_count")
MODELS = {
    "Unadjusted": (),
    "Quality": QUALITY,
    "Quality + amplitude": (*QUALITY, "eeg_ptp_uv"),
    "Quality + auxiliary": (*QUALITY, "aux_rms_uv"),
    "Quality + agreement": (*QUALITY, "agreement"),
    "Quality + source BACC": (*QUALITY, "split_bacc"),
}
MIN_N = 10
MIN_DF = 6
SIGN_DRAWS = 9999


def columns(controls):
    return [
        side + "_" + c
        for c in controls
        for side in ("source", "future")
        if c != "split_bacc" or side == "source"
    ]


def partial(values):
    """Residualize both ranked variables against the same ranked nuisance space."""
    ranks = rankdata(values, axis=0)
    design = np.column_stack((np.ones(len(ranks)), ranks[:, 2:]))
    u, s, _ = np.linalg.svd(design, full_matrices=False)
    q = u[:, s > s[0] * 1e-10]
    xy = ranks[:, :2] - q @ (q.T @ ranks[:, :2])
    lengths = np.linalg.norm(xy, axis=0)
    if min(lengths) < 1e-9:
        return None, q, None
    xy /= lengths
    return float(np.clip(xy[:, 0] @ xy[:, 1], -1, 1)), q, xy


def permute(rho, q, xy, draws=stats.PERMUTATIONS):
    """Freedman–Lane on source ranks, conditional on fixed outcome templates.

    Re-project the permuted residuals. The fitted nuisance component cancels.
    """
    rng = np.random.default_rng(stats.SEED)
    x, y = xy.T
    hits = valid = 0
    for start in range(0, draws, 512):
        m = min(512, draws - start)
        z = rng.permuted(np.broadcast_to(x, (m, len(x))), axis=1)
        z -= (z @ q) @ q.T
        norm = np.linalg.norm(z, axis=1)
        ok = norm > 1e-10
        hits += np.sum(abs(z[ok] @ y) >= (abs(rho) - 1e-12) * norm[ok])
        valid += ok.sum()
    return float((hits + 1) / (valid + 1)) if valid else None


def interval(estimate, deleted, *, fisher=False):
    """Delete one person, recomputing ranks and nuisance fits on each subset."""
    n = len(deleted)
    z = np.r_[estimate, deleted]
    if fisher:
        z = np.arctanh(np.clip(z, -1 + 1e-10, 1 - 1e-10))
    se = np.sqrt(n - 1) * np.std(z[1:])
    bounds = z[0] + np.array([-1, 1]) * t.ppf(0.975, n - 1) * se
    if fisher:
        bounds = np.tanh(bounds)
    return dict(lo=bounds[0], hi=bounds[1])


def association(frame, outcome, model, *, draws=stats.PERMUTATIONS):
    keys = columns(MODELS[model])
    data = frame[[MARKER, outcome, *keys]].to_numpy(float)
    valid = np.isfinite(data).all(axis=1)
    data = data[valid]
    n = len(data)
    row = dict(
        model=model,
        outcome=outcome,
        n=n,
        missing=len(frame) - n,
        estimate=None,
        unadjusted=None,
        lo=None,
        hi=None,
        p=None,
        p_holm=None,
        controls=", ".join(keys),
        status="Descriptive",
    )
    if n < 3:
        return dict(row, status="Insufficient complete observations")
    raw = partial(data[:, :2])[0]
    rho, q, xy = partial(data)
    df = n - q.shape[1] - 1
    row.update(unadjusted=raw, effective_controls=q.shape[1] - 1, df=df)
    if rho is None or df < 1:
        return dict(row, status="No independent variation")
    row.update(estimate=rho)
    if n < MIN_N or df < MIN_DF or abs(rho) >= 1 - 1e-10:
        return row
    deleted = [partial(np.delete(data, i, axis=0))[0] for i in range(n)]
    if None in deleted:
        return dict(row, status="Degenerate jackknife")
    row.update(interval(rho, deleted, fisher=True))
    row.update(p=permute(rho, q, xy, draws), status="OK", permutations=draws)
    return row


def simultaneous_flips(source, future, signs):
    """Flip both visits of each person together and rebuild every peer mean.

    The same signs apply to all subsamples. The self cosine is invariant.
    `future` is the mean of unit visit directions, without a second normalization.
    """
    result = np.zeros(len(signs))
    for src, end in zip(
        source.transpose(1, 0, 2), future.transpose(1, 0, 2), strict=True
    ):
        total = signs @ src
        # The peer sum for subject i is total minus sign_i times source_i.
        length2 = np.sum(total**2, axis=1)[:, None] + 1 - 2 * signs * (total @ src.T)
        if np.any(length2 < 1e-12):
            raise Unavailable("Degenerate signed peer template")
        dots = signs * (total @ end.T) - np.sum(src * end, axis=1)
        result += np.mean(dots / np.sqrt(length2), axis=1)
    return result / source.shape[1]


def orientation(source, future, observed):
    """Two-sided test of a common left/right orientation, one sign per identity."""
    n = len(source)
    exact = 2 ** (n - 1) <= SIGN_DRAWS
    if exact:
        # Reversing all participants together leaves the statistic unchanged.
        signs = np.array([(1, *s) for s in product((-1, 1), repeat=n - 1)], float)
    else:
        rng = np.random.default_rng(stats.SEED)
        signs = rng.choice([-1.0, 1.0], size=(SIGN_DRAWS, n))
    null = simultaneous_flips(source, future, signs)
    hits = np.sum(np.abs(null) >= abs(observed) - 1e-10)
    p = hits / len(null) if exact else (hits + 1) / (len(null) + 1)
    return dict(p=p, permutations=len(null), exact=exact, null_mean=null.mean())


def geometry_tests(source, future, data, reference=None):
    """Test mean similarity, keeping people as the independent sampling units."""
    n = len(source)
    rows = {
        key: dict(
            outcome=key,
            n=n,
            estimate=float(data[key].mean()),
            lo=None,
            hi=None,
            p=None,
            p_holm=None,
            test=test,
        )
        for key, test in zip(
            OUTCOMES,
            ("Reverse follow-ups", "Reverse whole participant", "Jackknife t"),
            strict=True,
        )
    }
    # Invert all follow-ups of one person together, leaving their source fixed.
    own = stats.estimate("self_cos", data.self_cos, "cosine")
    rows["self_cos"].update({k: own[k] for k in ("p", "permutations", "exact")})
    peers = rows["shared_cos"]
    end = np.stack([visits.mean(axis=0) for visits in future])
    try:
        peers.update(orientation(source, end, peers["estimate"]))
    except Unavailable as exc:
        peers["test"] = str(exc)
    estimates = {key: np.array([row["estimate"]]) for key, row in rows.items()}
    if n >= MIN_N:
        # Removing a person changes both the observations and all donor means.
        deleted = [
            balanced.geometry(
                np.delete(source, i, axis=0), future[:i] + future[i + 1 :]
            )
            for i in range(n)
        ]
        for key, row in rows.items():
            leave_one = np.array([sample[key].mean() for sample in deleted])
            estimates[key] = np.r_[row["estimate"], leave_one]
            row.update(interval(row["estimate"], leave_one))
            if key == "residual_advantage":
                se = np.sqrt(n - 1) * leave_one.std()
                if se > 1e-10:
                    row["p"] = float(2 * t.sf(abs(row["estimate"]) / se, df=n - 1))
    else:
        rows["residual_advantage"]["test"] = "Descriptive"
    if reference is not None:
        # Both designs use the same participants in the same order, including donors.
        for key, row in rows.items():
            difference = estimates[key] - reference[key]
            row["change"] = difference[0]
            if n >= MIN_N:
                limits = interval(difference[0], difference[1:])
                row.update(change_lo=limits["lo"], change_hi=limits["hi"])
    return list(rows.values()), estimates
