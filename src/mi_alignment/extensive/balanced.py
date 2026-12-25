"""Equal-trial hand contrasts from blocks disjoint from the physiological marker."""

import numpy as np

from ..data import Unavailable

REPEATS = 128
PER_HAND = 16
LIMIT_UV = 200


def sample(x, y, first, ptp, seed):
    """Sample each hand independently, without replacement within a draw.

    The cache retains the maximum peak-to-peak amplitude across the two
    measurement windows. This cut cannot recover the original flat-channel flag.
    """
    x, y, first, ptp = map(np.asarray, (x, y, first, ptp))
    if (
        y.ndim != 1
        or x.shape != (len(y), 28)
        or first.dtype != bool
        or first.shape != y.shape
        or ptp.shape != y.shape
    ):
        raise ValueError("Expected synchronized 28-feature trials and boolean halves")
    late = ~first & np.isin(y, (1, 2))
    if not np.isfinite(ptp[late]).all() or np.any(ptp[late] < 0):
        raise ValueError("Invalid late hand amplitude")
    keep = late & (ptp <= LIMIT_UV)
    if not np.isfinite(x[keep]).all():
        raise ValueError("Nonfinite retained hand features")
    audit = {
        "status": "OK",
        "late_flagged_pct": float(100 * (~keep[late]).mean()) if late.any() else None,
    }
    rng = np.random.default_rng(seed)
    means = []
    for label, hand in ((1, "right"), (2, "left")):
        indices = np.flatnonzero(keep & (y == label))
        audit[hand + "_late"] = int(np.sum(late & (y == label)))
        audit[hand + "_clean"] = len(indices)
        if len(indices) < PER_HAND:
            audit["status"] = f"Fewer than {PER_HAND} retained trials per hand"
            continue
        draws = rng.permuted(np.broadcast_to(indices, (REPEATS, len(indices))), axis=1)
        means.append(x[draws[:, :PER_HAND]].mean(axis=1, dtype=float))
    if len(means) != 2:
        return None, audit
    delta = means[0] - means[1]
    length = np.linalg.norm(delta, axis=1, keepdims=True)
    if np.any(length < 1e-12):
        audit["status"] = "Degenerate hand contrast"
        return None, audit
    return delta / length, audit


def _length(squared):
    # Squared norms computed by subtraction lose precision near zero.
    if np.min(squared) <= 1e-12:
        raise Unavailable("Degenerate peer reference or projected hand direction")
    return np.sqrt(squared)


def _check(x, shape):
    if (
        x.ndim != 3
        or x.shape[1:] != shape
        or not len(x)
        or not np.allclose(np.linalg.norm(x, axis=2), 1, atol=1e-10, rtol=0)
    ):
        raise ValueError("Expected unit directions per draw with matching dimensions")


def geometry(source, future):
    """Rebuild the template after any participant deletion.

    Source is person × draw × 28. Each future entry is visit × draw × 28.
    Keep each visit separate until normalizing its projected direction.
    Return one value per participant, averaging donors, visits and draws.
    """
    source = np.asarray(source, dtype=float)
    n = len(source)
    if n < 3:
        raise Unavailable("Need at least three people for pair-excluded references")
    if len(future) != n or source.ndim != 3 or not source.shape[1]:
        raise ValueError("Mismatched or empty cohort")
    _check(source, (source.shape[1], 28))

    # Inner products avoid materializing a 28-vector for every donor pair.
    s = source.swapaxes(0, 1)
    gram = s @ s.swapaxes(1, 2)
    sums = gram.sum(axis=-1)
    total = sums.sum(axis=-1, keepdims=True)
    result = np.empty((3, n))
    for i, visits in enumerate(future):
        visits = np.asarray(visits, dtype=float)
        _check(visits, source.shape[1:])
        donors = np.arange(n) != i
        cos = visits.swapaxes(0, 1) @ s.swapaxes(1, 2)
        own = cos[:, :, i, None]
        peers = cos[:, :, donors]
        overlap = gram[:, i, donors]

        # Products of self, donor and future with the source sum excluding i.
        u = sums[:, i, None] - 1
        v = sums[:, donors] - overlap
        w = peers.sum(axis=-1, keepdims=True)
        norm2 = total - 2 * u - 1
        result[0, i] = own.mean()
        result[1, i] = (w / _length(norm2)[:, None, :]).mean()

        # Remove donor j too. Each array broadcasts to draw × visit × donor.
        length = _length(norm2 + 1 - 2 * v)
        a = ((u - overlap) / length)[:, None, :]
        b = ((v - 1) / length)[:, None, :]
        c = (w - peers) / length[:, None, :]
        # Project out this common axis, then renormalize all three residuals.
        personal = (own - a * c) / _length(1 - a * a)
        other = (peers - b * c) / _length(1 - b * b)
        result[2, i] = ((personal - other) / _length(1 - c * c)).mean()
    return dict(
        zip(("self_cos", "shared_cos", "residual_advantage"), result, strict=True)
    )
