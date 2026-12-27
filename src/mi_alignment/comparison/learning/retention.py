"""Persistence of the left–right log-power contrast in fixed sensor coordinates.

One cohort and task at a time. H compares changes on two later visits relative
to independent initial estimates. It measures recurrence, not a causal effect
of training. A common shift of both classes cancels from each contrast.
"""

from itertools import groupby

import numpy as np
import pandas as pd
from scipy.stats import theilslopes

from mi_alignment.extensive.quality_stats import partial
from mi_alignment.replay_stats import _interval, estimate, holm

BANDS = ("beta", "mu")
FAMILIES = {
    "persistence": ("h4", "h3"),
    "geometry": ("h4_axis", "separation", "change", "drift"),
    "trend": ("separation_slope", "dispersion_slope"),
    "next_power": ("separation_next_power", "dispersion_next_power"),
}


def _dot(a, b):
    return np.mean(a * b, axis=-1)


def _persistence(a, b, t, r):
    """Use each reference once per product, then swap their roles."""
    return (_dot(t - a, r - b) + _dot(t - b, r - a)) / 2


def _axis_control(a, b, t, r):
    """Symmetric product of oriented areas, using four distinct dates.

    Under a fixed axis with arbitrary gains the expectation is zero, assuming
    independent, centered errors across dates. For collinear baseline vectors
    this is (a·b) times the product of the orthogonal parts of t and r, scaled
    by the squared channel count. A weak baseline leaves this test inconclusive.
    """
    cross = (_dot(a, t) * _dot(b, r) + _dot(a, r) * _dot(b, t)) / 2
    return _dot(a, b) * _dot(t, r) - cross


def _parity_contrast(v, x):
    """Same early observations, equal mass for each side × original cue parity."""
    cells = v.cells[v.early]
    if not np.array_equal(cells // 2, v.y[v.early]):
        raise ValueError("Invalid trial order cells")
    parts = [v.early[cells == k] for k in range(4)]
    if any(not len(p) for p in parts):
        return np.full(x.shape[1:], np.nan)
    a, b, c, d = (x[p].mean(axis=0) for p in parts)
    return (a + b - c - d) / 2


def _halves(v):
    """Equal class and half weights. Every retained trial stays in its own half."""
    if min(len(v.early), len(v.test)) < 6:
        return None
    idx = np.r_[v.early, v.test]
    if idx[0] < 0 or idx[-1] >= len(v.y) or np.any(idx[1:] <= idx[:-1]):
        raise ValueError("Invalid chronological split")
    if not np.isin(v.y[idx], (0, 1)).all():
        raise ValueError("Expected binary class labels")
    cells = [part[v.y[part] == k] for part in (v.early, v.test) for k in (0, 1)]
    if min(map(len, cells)) < 3:
        return None
    # Class means equal the expectations over balanced subsamples of each half.
    x = np.stack([v.x[band] for band in BANDS], axis=1)
    if x.ndim != 3 or not x.shape[-1] or not np.isfinite(x[idx]).all():
        raise ValueError("Invalid retained channel powers")
    x = x.astype(float) * (10 / np.log(10))
    samples = [x[cell] for cell in cells]
    means = np.stack([z.mean(axis=0) for z in samples])
    left, right = means[::2], means[1::2]
    variance = np.mean([z.var(axis=0, ddof=1) for z in samples], axis=(0, 2))
    order = None if np.array_equal(v.cells, v.y) else _parity_contrast(v, x)
    return left - right, (left + right) / 2, variance, order


def _trajectory(visits):
    """Index each estimate by its last contributing date. Dates may be irregular."""
    usable = [(v, m) for v in visits if (m := _halves(v)) is not None]
    if not usable:
        return
    dates, stats = zip(*usable, strict=True)
    delta, center, variance, order = zip(*stats, strict=True)
    delta, center, variance = map(np.stack, (delta, center, variance))
    early, late = delta[:, 0], delta[:, 1]
    gap = np.diff(delta, axis=0)
    shift = np.diff(center, axis=0)
    measures = {
        "separation": _dot(early, late),
        "dispersion": variance,
        "change": _dot(gap[:, 0], gap[:, 1]),
        "drift": _dot(shift[:, 0], shift[:, 1]),
        "h3": _persistence(early[0], late[0], early[1:-1], early[2:]),
        "h4": np.empty((0, len(BANDS))),
        "h4_axis": np.empty((0, len(BANDS))),
    }
    if len(dates) >= 4:
        args = early[0], early[1], early[2:-1], early[3:]
        measures.update(h4=_persistence(*args), h4_axis=_axis_control(*args))
        if all(x is not None for x in order):
            # Keep the original dates. An incomplete visit invalidates its windows.
            z = np.stack(order)
            measures["order_balanced"] = _persistence(z[0], z[1], z[2:-1], z[3:])
    for i, band in enumerate(BANDS):
        frame = pd.DataFrame(
            {
                "person": dates[0].person,
                "day": [v.day for v in dates],
                "band": band,
                "early_n": [len(v.early) for v in dates],
                "late_n": [len(v.test) for v in dates],
                "reported": any(v.qc.get("reported", False) for v in visits),
                "report_known": all(v.qc.get("report_known", False) for v in visits),
            }
        )
        for key, values in measures.items():
            frame[key] = np.r_[np.full(len(dates) - len(values), np.nan), values[:, i]]
        yield frame


def _participant(frame, name):
    if name.endswith("_slope"):
        if len(frame) < 3:
            return np.nan, 0
        x = frame[name.removesuffix("_slope")]
        return theilslopes(x, frame.day).slope, len(frame)
    if name.endswith("_next_power"):
        cols = [name.removesuffix("_next_power"), "next_power", "power", "day"]
        pairs = frame[cols].dropna()
        if len(pairs) < 6:
            return np.nan, 0
        r, _, _ = partial(pairs.to_numpy())
        return (r, len(pairs)) if r is not None else (np.nan, 0)
    values = frame[name].dropna()
    return values.mean(), len(values)


def _aggregate(frame, sample):
    """Average inside person first. Overlapping visit windows are not replicates."""
    # Dispersion is nonnegative. Report its level without a test against zero.
    for band in BANDS:
        values = frame.loc[frame.band == band, ["person", "dispersion"]]
        people = values.groupby("person").dispersion.mean().to_numpy()
        row = {
            "sample": sample,
            "band": band,
            "contrast": "dispersion",
            "n": len(people),
            "unit": "dB²/channel",
            "visits": len(values),
            "test": "descriptive",
        }
        if len(people) >= 3:
            row.update(estimate=people.mean(), **_interval(people))
        else:
            row.update(reason="n_below_3")
        yield row
    for family, names in FAMILIES.items():
        rows = []
        for band in BANDS:
            groups = frame[frame.band == band].groupby("person")
            for name in names:
                pairs = [_participant(g, name) for _, g in groups]
                unit = {
                    "trend": "dB²/channel/index",
                    "next_power": "mean partial rho",
                }.get(family, "dB⁴/channel²" if name == "h4_axis" else "dB²/channel")
                row = estimate(name, [v for v, _ in pairs], unit)
                row.update(band=band, sample=sample, visits=sum(n for _, n in pairs))
                rows.append(row)
        yield from holm(rows, family)


def _order_sensitivity(local):
    """Original and parity-balanced H4 on the identical four-date windows."""
    valid = local.dropna(subset=["order_balanced"])
    rows = []
    for band in BANDS:
        part = valid[valid.band == band]
        for key in ("h4", "order_balanced"):
            means = part.groupby("person")[key].mean()
            row = estimate("h4", means, "dB²/channel")
            sample = "order_matched" if key == "h4" else key
            row.update(sample=sample, band=band, visits=len(part))
            rows.append(row)
    return holm(rows, "parity")


def summarize(visits, matrix=None):
    """Return cohort estimates and private trajectories for one task only."""
    ordered = sorted(visits, key=lambda v: (v.person, v.day))
    frames = []
    for _, group in groupby(ordered, key=lambda v: v.person):
        series = list(group)
        if len({v.day for v in series}) != len(series):
            raise ValueError("Duplicate participant date")
        frames.extend(_trajectory(series))
    if not frames:
        empty = pd.DataFrame(columns=["band", "person", "dispersion"])
        return {"retention": pd.DataFrame(_aggregate(empty, "all"))}, empty
    local = pd.concat(frames, ignore_index=True)
    if matrix is not None and "power" in matrix:
        power = matrix[["power"]].sort_index().copy()
        power["next_power"] = power.groupby(level=0).power.shift(-1)
        local = local.join(power, on=["person", "day"], validate="m:1")
    else:
        local["power"] = local["next_power"] = np.nan
    rows = list(_aggregate(local, "all"))
    if local.reported.any():
        rows.extend(
            _aggregate(local[local.report_known & ~local.reported], "no_report")
        )
    if "order_balanced" in local:
        rows.extend(_order_sensitivity(local))
    return {"retention": pd.DataFrame(rows)}, local


def _noise(v, rng, draws):
    """Resample multichannel errors jointly in pairs of adjacent early trials."""
    idx = v.early
    x = np.stack([v.x[band][idx] for band in BANDS], axis=1) * (10 / np.log(10))
    for label, sign in ((0, 1), (1, -1)):
        mask = v.y[idx] == label
        n = int(mask.sum())
        x[mask] = sign * (x[mask] - x[mask].mean(0)) / np.sqrt(n * (n - 1))
    blocks = np.add.reduceat(x, np.arange(0, len(idx), 2), axis=0)
    signs = rng.choice([-1.0, 1.0], size=(draws, len(blocks)))
    return (signs @ blocks.reshape(len(blocks), -1)).reshape(draws, *x.shape[1:])


def fixed_axis(visits, draws=2000, seed=731125):
    """Conditional simulation. The late halves provide an offline reference only."""
    rng = np.random.default_rng(seed)
    estimates = []
    ordered = sorted(visits, key=lambda v: (v.person, v.day))
    for _, group in groupby(ordered, key=lambda v: v.person):
        dates = list(group)
        if len(dates) < 4:
            continue
        delta = np.stack([_halves(v)[0] for v in dates])
        axis = delta[:, 1].mean(0)
        length = np.linalg.norm(axis, axis=-1, keepdims=True)
        unit = axis / np.where(length > 0, length, 1)
        actual = delta[:, 0]
        projected = (actual * unit).sum(-1, keepdims=True) * unit
        # Draw a date once per replicate, reusing it across overlapping contrasts.
        simulated = (
            np.stack([_noise(v, rng, draws) for v in dates]) + projected[:, None]
        )
        data = np.concatenate([actual[:, None], simulated], axis=1)
        a, b, t, r = data[0], data[1], data[2:-1], data[3:]
        stats = np.stack(
            [fn(a, b, t, r).mean(0) for fn in (_persistence, _axis_control)]
        )
        stats[:, :, length.ravel() == 0] = np.nan
        estimates.append(stats)
    rows = []
    for i, band in enumerate(BANDS):
        for j, metric in enumerate(("h4", "h4_axis")):
            values = [e[j, :, i] for e in estimates if np.isfinite(e[j, 0, i])]
            row = {
                "band": band,
                "contrast": metric,
                "n": len(values),
                "draws": draws,
                "seed": seed,
            }
            if len(values) >= 3:
                observed, *distribution = np.mean(values, axis=0)
                low, median, high = np.percentile(distribution, [2.5, 50, 97.5])
                row.update(
                    observed=observed,
                    simulated_median=median,
                    simulated_q025=low,
                    simulated_q975=high,
                )
            rows.append(row)
    return pd.DataFrame(rows)
