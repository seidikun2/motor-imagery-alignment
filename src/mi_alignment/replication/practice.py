"""Fixed sensor geometry, subject trajectories and independent donor references."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import islice, permutations
from math import factorial

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

from .. import replay, transfer
from .. import replay_stats as stats
from ..data import Unavailable
from .periods import SITES, WINDOWS
from .readers import VALIDATION

# Each reference is derived entirely outside the test dataset.
DONORS = {"stieger": "openbmi", "openbmi": "stieger", "bnci2a": "openbmi"}
WEIGHT = 0.25
MARKERS = ("early_runs_central_mu_db", "early_runs_central_beta_db", "block_cosine")


def direction(x, y):
    return transfer._unit(x[y == 1].mean(0) - x[y == 2].mean(0))


def fit(x, y):
    use = np.isin(y, (1, 2))
    x = x[use]
    model = LogisticRegression(class_weight="balanced", fit_intercept=False)
    model.fit(x - x.mean(0), y[use] == 1)
    return transfer._unit(model.coef_[0])


def bacc(scores, y):
    if not np.isin([1, 2], y).all():
        return None
    return float(50 * ((scores[y == 1] > 0).mean() + (scores[y == 2] <= 0).mean()))


@dataclass
class Visit:
    row: dict
    axis: np.ndarray
    center: np.ndarray
    weight: np.ndarray | None
    prefix_centered: np.ndarray
    y: np.ndarray
    first: np.ndarray
    early_weight: np.ndarray | None


def visit(site, pid, day, phase, record):
    x = np.asarray(record[phase]["x"])
    y = np.asarray(record["y"])
    first = np.asarray(record["train"])
    a, b = direction(x[first], y[first]), direction(x[~first], y[~first])
    hands = [x[y == label] for label in (1, 2)]
    right, left = [group.mean(0) for group in hands]
    center = (right + left) / 2
    row = dict(
        dataset=site,
        hand_distance=float(np.linalg.norm(right - left)),
        within_hand_variance=float(
            np.mean([group.var(0, ddof=1).sum() for group in hands])
        ),
        participant=pid,
        session=day,
        phase=phase,
        block_cosine=float(a @ b),
        **record[phase]["markers"],
    )
    if site == "stieger":
        for key in ("cursor_pct", "late_cursor_pct", "hits_all_pct"):
            row[key] = record["coverage"].get(key)
    # Follow-ups supply evaluation labels and descriptive geometry only.
    early_weight = weight = None
    if day not in VALIDATION:
        early_weight = fit(x[first], y[first])
        weight = fit(x, y)
        scores = (x[~first] - x[first].mean(0)) @ early_weight
        row["personal_bacc"] = bacc(scores, y[~first])
    return Visit(
        row,
        direction(x, y),
        center,
        weight,
        x - x[: replay.K].mean(0),
        y,
        first,
        early_weight,
    )


def references(pool):
    """Fixed first-visit ranking. Never fill a sparse expert group with ineligible donors."""
    performance = np.array([v.row["personal_bacc"] for v in pool]).round(10)
    beta = np.array([v.row["all_central_beta_db"] for v in pool])
    rank = rankdata(performance) + rankdata(beta)
    # Include ties at the upper quartile. This is a candidate reference, not a diagnosis.
    selected = (rank >= np.quantile(rank, 0.75)) & (performance > 50) & (beta > 0)
    for v, score, eligible in zip(pool, rank, selected, strict=True):
        v.row.update(donor_rank_sum=score, selected_donor=bool(eligible))
    neutral = transfer._unit(np.mean([v.weight for v in pool], axis=0))
    if selected.sum() < 3 or selected.all():
        return neutral, None
    expert = transfer._unit(
        np.mean(
            [v.weight for v, yes in zip(pool, selected, strict=True) if yes], axis=0
        )
    )
    return neutral, expert


def transfer_scores(v, source, refs):
    """Shift the decision intercept only. No test contrast enters a prediction."""
    row = v.row
    neutral, expert = refs
    row["donor_dataset"] = DONORS[row["dataset"]]
    # Identical suffix for all cross-person and cross-session comparisons.
    x, y = v.prefix_centered[replay.K :], v.y[replay.K :]
    row["shared_bacc"] = bacc(x @ neutral, y)
    row["shared_cosine"] = float(v.axis @ neutral)
    if expert is not None:
        row["selected_bacc"] = bacc(x @ expert, y)
        row["selected_cosine"] = float(v.axis @ expert)
    if source is not None:
        row["source"] = source.row["session"]
        row["center_shift"] = float(np.linalg.norm(v.center - source.center))
        row["source_cosine"] = float(v.axis @ source.axis)
        row["source_bacc"] = bacc(x @ source.weight, y)
    # On day one only, both hybrid scores use the same local training half.
    if row["session"] == 1:
        x, y = v.prefix_centered[~v.first], v.y[~v.first]
        weight = v.early_weight
    elif source is not None:
        weight = source.weight
    else:
        return
    row["personal_matched_bacc"] = bacc(x @ weight, y)
    for key, ref in (("neutral", neutral), ("candidate", expert)):
        if ref is not None:
            row[key + "_mix_bacc"] = bacc(x @ ((1 - WEIGHT) * weight + WEIGHT * ref), y)


def difference(a, b):
    if a is None or b is None:
        return None
    return round(float(a) - float(b), 10)


def compare(records):
    """Keep local contrasts untouched. Compare to peers observed at the same prior visit."""
    pools = defaultdict(list)
    for (site, _, day, phase), v in records.items():
        pools[site, day, phase].append(v)
    refs = {(s, k): references(pools[s, 1, k]) for s in SITES for k in WINDOWS}
    for (s, p, d, k), v in sorted(records.items()):
        prior = [day for day in range(1, min(d, 6)) if (s, p, day, k) in records]
        # S5 is the only eligible source in temporal validation.
        previous = 5 if d in VALIDATION else max(prior, default=None)
        source = records.get((s, p, previous, k))
        if source is not None:
            others = [
                u.axis for u in pools[s, previous, k] if u.row["participant"] != p
            ]
            if others:
                v.row["peer_cosine"] = float(v.axis @ np.mean(others, axis=0))
            v.row["session_gap"] = d - previous
        transfer_scores(v, source, refs[DONORS[s], k])
        r = v.row
        r["candidate_gain_pp"] = difference(
            r.get("candidate_mix_bacc"), r.get("neutral_mix_bacc")
        )
        r["candidate_vs_personal_pp"] = difference(
            r.get("candidate_mix_bacc"), r.get("personal_matched_bacc")
        )
        r["own_minus_peer"] = difference(r.get("source_cosine"), r.get("peer_cosine"))
        if k == "late":
            early = records[s, p, d, "early"].row
            r["late_minus_early_pp"] = difference(
                r.get("personal_bacc"), early.get("personal_bacc")
            )
            r["shared_late_minus_early_pp"] = difference(
                r.get("shared_bacc"), early.get("shared_bacc")
            )
    return [records[key].row for key in sorted(records)]


def average(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(vals)) if vals else None


def changes(rows):
    """One change per person and period. Never pool repeated visits as independent."""
    people = defaultdict(dict)
    for r in rows:
        if r["dataset"] == "stieger":
            people[r["participant"], r["phase"]][r["session"]] = r
    result = []
    keys = (
        *MARKERS,
        "hand_distance",
        "within_hand_variance",
        "late_cursor_pct",
        "cursor_pct",
        "hits_all_pct",
        "shared_bacc",
        "selected_cosine",
        "all_central_beta_db",
        "early_runs_posterior_beta_db",
    )
    for (p, phase), visits in sorted(people.items()):
        for start, days, period in [
            (1, [3], "S1–S3"),
            (3, [5], "S3–S5"),
            (5, VALIDATION, "S5–follow-up"),
        ]:
            targets = [visits[d] for d in days if d in visits]
            if start not in visits or not targets:
                continue
            row = {
                "participant": p,
                "phase": phase,
                "period": period,
                "n_targets": len(targets),
            }
            for key in keys:
                row[key] = difference(average(targets, key), visits[start].get(key))
            for key in (
                "source_bacc",
                "source_cosine",
                "peer_cosine",
                "own_minus_peer",
                "candidate_gain_pp",
                "candidate_vs_personal_pp",
            ):
                row["target_" + key] = average(targets, key)
            result.append(row)
    return result


def identity(records, site, start, days, seed):
    """Permute identities across visits. Repeated follow-ups move together."""
    pairs = []
    for (s, p, d, k), v in sorted(records.items()):
        if s != site or d != start or k != "late":
            continue
        targets = [records[s, p, j, k].axis for j in days if (s, p, j, k) in records]
        if targets:
            # Do not renormalize. The dot product then averages the visit cosines.
            pairs.append((v.axis, np.mean(targets, axis=0)))
    n = len(pairs)
    row = {
        "dataset": site,
        "period": f"S{start}–S{days[0]}" if len(days) == 1 else "S5–follow-up",
        "contrast": "own_minus_peer",
        "unit": "cos",
        "n": n,
        "seed": seed,
        "test": "identity_permutation",
        "estimate": None,
        "p": None,
        "p_holm": None,
    }
    if n < 3:
        return dict(row, reason="n_below_3")
    source, target = map(np.stack, zip(*pairs, strict=True))
    matrix = target @ source.T
    own = np.diag(matrix)
    peer = (matrix.sum(1) - own) / (n - 1)
    row.update(
        stats.descriptive(own - peer, seed=seed), own=own.mean(), peer=peer.mean()
    )
    # Holding the column and row sets fixed, each bijection implies one diagonal
    # and its complete off-diagonal complement. Compare their absolute difference.
    rng = np.random.default_rng(seed + 1000)
    total = factorial(n)
    exact = total <= stats.PERMUTATIONS
    size = total if exact else stats.PERMUTATIONS
    index = np.arange(n)
    permutations_iter = permutations(index) if exact else None
    extreme = 0
    for i in range(0, size, 512):
        m = min(512, size - i)
        draws = (
            np.asarray(list(islice(permutations_iter, m)))
            if exact
            else rng.permuted(np.broadcast_to(index, (m, n)), axis=1)
        )
        value = (n * matrix[index, draws].mean(1) - matrix.sum() / n) / (n - 1)
        extreme += int(np.sum(abs(value) >= abs(row["estimate"]) - 1e-12))
    p = extreme / size if exact else (extreme + 1) / (size + 1)
    return dict(row, exact=exact, permutations=size, p=p)


def inference(rows, deltas, validation, records):
    results = []

    def test(group, key, unit, other=None):
        def col(name):
            return np.asarray([r.get(name) for r in group], float)

        return stats.estimate(
            key,
            col(key),
            unit,
            y=col(other) if other else None,
            seed=921000 + len(results) * 10 + len(family),
        )

    # Three first-visit phase tests, then three independent-site donor comparisons.
    for key, group_name in [
        ("late_minus_early_pp", "phase"),
        ("candidate_gain_pp", "donors"),
        ("candidate_vs_personal_pp", "personal"),
    ]:
        family = []
        for site in SITES:
            group = [
                r
                for r in rows
                if r["dataset"] == site and r["session"] == 1 and r["phase"] == "late"
            ]
            family.append(dict(dataset=site, period="S1", **test(group, key, "pp")))
        results.extend(stats.holm(family, group_name))
    results.extend(
        stats.holm(
            [
                identity(
                    records,
                    s,
                    3 if s == "stieger" else 1,
                    [5] if s == "stieger" else [2],
                    942100 + i,
                )
                for i, s in enumerate(SITES)
            ],
            "identity",
        )
    )
    for period in ["S3–S5", "S5–follow-up"] if validation else ["S3–S5"]:
        group = [r for r in deltas if r["period"] == period and r["phase"] == "late"]
        family = []
        for key in MARKERS:
            family.append(
                dict(
                    dataset="stieger",
                    period=period,
                    **test(group, key, "rho", "late_cursor_pct"),
                )
            )
        results.extend(stats.holm(family, "change_" + period))
        if period == "S5–follow-up":
            family = [identity(records, "stieger", 5, VALIDATION, 942103)]
            for key, unit in [
                ("target_candidate_gain_pp", "pp"),
                ("target_candidate_vs_personal_pp", "pp"),
            ]:
                family.append(
                    dict(dataset="stieger", period=period, **test(group, key, unit))
                )
            results.extend(stats.holm(family, "frozen_S5"))
    return results


def prepare(data, coverage, validation):
    records = {}
    for (s, p, d), record in data.items():
        if d not in (VALIDATION if validation else ()) and d not in range(1, 6):
            raise ValueError("Unexpected follow-up")
        try:
            pair = {(s, p, d, k): visit(s, p, d, k, record) for k in WINDOWS}
        except Unavailable as exc:
            next(
                r
                for r in coverage
                if (r["dataset"], r["participant"], r["session"]) == (s, p, d)
            )["reason"] = str(exc)
            continue
        records.update(pair)
    if not all(any(s == site and d == 1 for s, _, d, _ in records) for site in SITES):
        raise ValueError("Missing usable first visit")
    return records


def summarize(records, coverage, validation):
    rows = compare(records)
    deltas = changes(rows)
    return {
        "Tests": inference(rows, deltas, validation, records),
        "Changes": deltas,
        "Visits": rows,
        "Coverage": coverage,
    }


def analyze(data, coverage, validation):
    return summarize(prepare(data, coverage, validation), coverage, validation)
