"""Source-defined profiles, paired calibration controls and donor matching."""

import gzip
import json
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import Ridge

from .. import mechanisms, study
from .. import replay_stats as stats
from ..data import Unavailable
from ..replay import K
from . import practice, prospective

BOOT = 10_000
SEED = 514600
RANDOM = 10_000
GROUPS = ("Lower", "Higher")


def check(valid, error):
    if not valid:
        raise ValueError(error)


def matches(x, y):
    return all(
        np.isclose(x[k], y[k], atol=1e-8, rtol=0)
        for k in ("mu_db", "beta_db", "right_n", "left_n", "separation")
    )


def recover(folder, records):
    """Cache tokens omit dataset names. Require an unambiguous visit fingerprint."""
    wanted = defaultdict(list)
    for key in records:
        site, p, _ = key
        wanted["zhou" if site == "zhou" else "practice", p].append(key)
    data = {}
    for (name, p), keys in sorted(wanted.items()):
        for cache in sorted((folder / (name + ".parts")).glob(p + "-*.json.gz")):
            with gzip.open(cache, "rt") as f:
                saved = json.load(f)
            check(
                cache.name == f"{p}-{saved['token']}.json.gz",
                f"Invalid checkpoint for {p}",
            )
            values = saved["data"]
            for j, item in enumerate(values if name == "zhou" else [values], 1):
                if "late" not in item:
                    continue
                spec = prospective.split(item)
                fit = [
                    k
                    for k in keys
                    if (name != "zhou" or k[2] == j) and matches(spec, records[k])
                ]
                check(len(fit) < 2, f"Ambiguous dates for {p}")
                if not fit:
                    continue
                key = fit[0]
                x = np.array(item["late"]["x"], float)
                y = np.array(item["y"], int)
                first = np.array(item["train"], bool)
                check(
                    x.shape == (len(y), 28)
                    and len(first) == len(y)
                    and np.isfinite(x).all(),
                    f"Invalid features {key}",
                )
                if key in data:
                    check(
                        all(
                            np.array_equal(a, b)
                            for a, b in zip(data[key], (x, y, first), strict=True)
                        ),
                        f"Conflicting copies {key}",
                    )
                data[key] = x, y, first
    missing = set(records) - set(data)
    check(
        not missing,
        f"{len(missing)} checkpoints missing or unmatched. First entries {sorted(missing)[:4]}",
    )
    return data


def evaluate(site, records, data):
    source, targets, _ = prospective.DESIGNS[site]
    roster = sorted({p for s, p, d in records if s == site and d in targets})
    n = len(roster)
    check(n >= 4, f"{site} needs at least four people with test visits")
    basis = []
    for p in roster:
        x, y, a = data[site, p, source]
        hands = np.isin(y, (1, 2))
        agreement = practice.direction(x[a], y[a]) @ practice.direction(x[~a], y[~a])
        basis.append(
            (agreement, practice.direction(x, y), practice.fit(x, y), x[hands].mean(0))
        )
    agreement, axes, weights, origin = map(np.asarray, zip(*basis, strict=True))
    high = agreement > np.median(agreement)
    check(
        min(high.sum(), (~high).sum()) >= 2, f"{site} needs two people per source group"
    )
    # Freeze all source-only assignments before reading the outcomes.
    matrix = np.zeros((n, n, 2))
    changes = np.zeros(n)
    people = []
    for i, p in enumerate(roster):
        visits = []
        for d in targets:
            key = site, p, d
            if key not in records:
                continue
            x, y, _ = data[key]
            pre = x[:K].mean(0)
            z = x[K:] - pre
            margins = z @ weights.T
            own = margins[:, i]
            raw = (x[K:] - origin[i]) @ weights[i]
            pairs = 0.75 * own[:, None] + 0.25 * margins
            # Target hand labels enter only after scoring. Cosine is a retrospective measure.
            t = y[K:]
            calibrated = practice.bacc(own, t)
            check(
                abs(calibrated - records[key]["full_bacc"]) < 1e-7,
                f"Replay mismatch at {key}",
            )
            acc = 50 * ((pairs[t == 1] > 0).mean(0) + (pairs[t == 2] <= 0).mean(0))
            check(abs(acc[i] - calibrated) < 1e-7, "Invalid personal comparison")
            cos = axes @ practice.direction(x, y)
            matrix[i, :, 0] += cos
            matrix[i, :, 1] += acc - calibrated
            visits.append((practice.bacc(raw, t), calibrated))
        check(visits, f"Missing tests for {site} {p}")
        matrix[i] /= len(visits)
        base, after = np.mean(visits, axis=0)
        changes[i] = after - base
        people.append(
            [
                site,
                p,
                source,
                len(visits),
                agreement[i],
                GROUPS[int(high[i])],
                base,
                after,
                changes[i],
                matrix[i, i, 0],
            ]
        )
    return people, high, matrix, changes


def summaries(high, matrix, changes, seed):
    """Resample each ID once for both roles. Never pair a person with any copy of self."""
    n = len(high)
    rng = np.random.default_rng(seed)
    weights = np.ones((BOOT + 1, n))
    for group in (high, ~high):
        m = int(group.sum())
        weights[1:, group] = rng.multinomial(m, np.full(m, 1 / m), size=BOOT)
    results = {}
    w = [weights * (high == j) for j in (0, 1)]

    def avg(mat, a, b):
        # Remove every diagonal entry and its multiplicity from the denominator.
        scores = mat.copy()
        np.fill_diagonal(scores, 0)
        denom = a.sum(1) * b.sum(1) - (a * b).sum(1)
        return np.divide(
            ((a @ scores) * b).sum(1),
            denom,
            out=np.full(len(a), np.nan),
            where=denom > 0,
        )

    for idx, tag in enumerate(("Cosine", "Mix gain (pp)")):
        cells = {}
        for i, r in enumerate(GROUPS):
            for j, d in enumerate(GROUPS):
                cells[i, j] = avg(matrix[:, :, idx], w[i], w[j])
                results[tag, r, d] = cells[i, j]
            results[tag, r, "Higher − lower"] = cells[i, 1] - cells[i, 0]
        results[tag, "Interaction", "Higher − lower"] = (
            results[tag, "Higher", "Higher − lower"]
            - results[tag, "Lower", "Higher − lower"]
        )
    for i, r in enumerate(GROUPS):
        results["Own cosine", r, "Self"] = (
            w[i] @ matrix[:, :, 0].diagonal() / w[i].sum(1)
        )
        results["Centring (pp)", r, "Self"] = w[i] @ changes / w[i].sum(1)
    results["Centring (pp)", "Higher − lower", "Self"] = (
        results["Centring (pp)", "Higher", "Self"]
        - results["Centring (pp)", "Lower", "Self"]
    )
    return results


def eligible_labels(y):
    return min(np.sum(y == k) for k in (1, 2)) >= 2


def calibration(source, target):
    """Reuse a single classifier and score every calibration budget on the same suffix."""
    a, b, _ = source
    x, y, _ = target
    source_hands = np.isin(b, (1, 2))
    train, labels = a[source_hands], b[source_hands]
    w = practice.fit(a, b)
    raw_origin = train.mean(0)
    colour = mechanisms._sqrt_cov(train)[0]
    for k, start in [(16, 16), (8, 32), (16, 32), (32, 32)]:
        row = {
            "prefix": k,
            "first_trial": start + 1,
            "n_hands": int(np.isin(y[start:], (1, 2)).sum()),
        }
        if not eligible_labels(y[start:]):
            yield dict(row, reason="Incomplete test hands")
            continue
        pre = x[:k]
        z = x[start:] - pre.mean(0)
        t = y[start:]
        values = {"raw": (x[start:] - raw_origin) @ w, "centred": z @ w}
        try:
            values["coral"] = (
                z @ mechanisms._sqrt_cov(pre, inverse=True)[0] @ colour @ w
            )
        except Unavailable:
            row["reason"] = "Degenerate calibration covariance"
        # These three controls use prefix labels. No other model gets these labels.
        hands = np.isin(y[:k], (1, 2))
        if eligible_labels(y[:k]):
            for tag in ("half", "rotation"):
                try:
                    # Transform the test and calibration mean together so
                    # rotation and centring always use the same unlabelled offset.
                    aligned, _ = study.align(
                        train,
                        labels,
                        pre[hands],
                        y[:k][hands],
                        np.vstack((x[start:], pre.mean(0))),
                        (1, 2),
                        tag,
                    )
                    values[tag] = (aligned[:-1] - aligned[-1]) @ w
                except Unavailable:
                    row["reason"] = "Degenerate prefix contrast"
            values["target_only"] = (x[start:] - pre[hands].mean(0)) @ practice.fit(
                pre, y[:k]
            )
        else:
            row["reason"] = "Prefix has fewer than two trials per hand"
        for name, score in values.items():
            row[name] = practice.bacc(score, t)
            pos, neg = score[t == 1], score[t == 2]
            row[name + "_auc"] = 100 * (
                (pos[:, None] > neg).mean() + 0.5 * (pos[:, None] == neg).mean()
            )
            row[name + "_gap"] = 100 * abs((pos > 0).mean() - (neg <= 0).mean())
        check(
            abs(row["centred_auc"] - row["raw_auc"]) < 1e-7,
            "Linear threshold changed ranking",
        )
        yield row


def pool_scores(site, people, data, records, seed):
    """Select donors on the completed source session only. Match all subset sizes."""
    ids = [p[1] for p in people]
    day = people[0][2]
    models = []
    for p in ids:
        x, y, h = data[site, p, day]
        val = practice.bacc(
            (x[~h] - x[h & np.isin(y, (1, 2))].mean(0)) @ practice.fit(x[h], y[h]),
            y[~h],
        )
        models.append(
            (
                practice.fit(x, y),
                practice.direction(x, y),
                val,
                records[site, p, day]["beta_db"],
            )
        )
    weights, axes, accuracy, beta = map(np.array, zip(*models, strict=True))
    consistency = np.array([p[4] for p in people])
    rng = np.random.default_rng(seed)
    for i, p in enumerate(ids):
        peers = np.flatnonzero(np.arange(len(ids)) != i)
        n = max(1, int(np.ceil(len(peers) / 4)))
        composite = rankdata(accuracy[peers]) + rankdata(beta[peers])
        similarity = axes[peers] @ axes[i]
        pools = {"All": peers}
        for key, q in (
            ("Consistent", consistency[peers]),
            ("Matched", similarity),
            ("BACC+beta", composite),
        ):
            pools[key] = peers[np.argsort(-q, kind="stable")[:n]]
        random_ids = rng.permuted(np.broadcast_to(peers, (RANDOM, len(peers))), axis=1)[
            :, :n
        ]
        directions = np.vstack(
            [*[weights[k].mean(0) for k in pools.values()], weights[random_ids].mean(1)]
        )
        norms = np.linalg.norm(directions, axis=1, keepdims=True)
        check(np.all(norms > 1e-12), "Degenerate donor pool")
        directions /= norms
        # The same reference draws persist across visits of the recipient.
        predictions = []
        for d in prospective.DESIGNS[site][1]:
            if (site, p, d) not in data:
                continue
            x, y, _ = data[site, p, d]
            z = x[K:] - x[:K].mean(0)
            t = y[K:]
            own = z @ weights[i]
            mixture = 0.75 * own[:, None] + 0.25 * (z @ directions.T)
            bacc = 50 * ((mixture[t == 1] > 0).mean(0) + (mixture[t == 2] <= 0).mean(0))
            predictions.append(bacc)
        mean = np.mean(predictions, axis=0)
        random = mean[len(pools) :]
        for j, (label, who) in enumerate(pools.items()):
            check(i not in who, "Self in donor pool")
            yield {
                "site": site,
                "person": p,
                "profile": people[i][5],
                "rule": label,
                "donors": len(who),
                "bacc": mean[j],
                "gain_pp": mean[j] - people[i][7],
                "vs_all_pp": mean[j] - mean[0],
                "vs_random_pp": None if j == 0 else mean[j] - random.mean(),
                "random_mean": random.mean(),
                "random_p025": np.percentile(random, 2.5),
                "random_p975": np.percentile(random, 97.5),
                "source_ids": " ".join(ids[h] for h in who),
            }


def mean_rows(replays):
    """Each subject contributes once for each available paired comparison."""
    pairs = [("centred", "raw")] + [
        (m, "centred") for m in ("coral", "half", "rotation", "target_only")
    ]
    agg = defaultdict(list)
    for r in replays:
        for model, ref in pairs:
            if model in r and ref in r:
                key = tuple(
                    r[k] for k in ["site", "person", "profile", "prefix", "first_trial"]
                ) + (model, ref)
                agg[key].append(
                    [
                        r[model],
                        r[ref],
                        r[model + "_auc"] - r[ref + "_auc"],
                        r[model + "_gap"] - r[ref + "_gap"],
                    ]
                )
    for key, v in agg.items():
        a, b, auc, gap = np.mean(v, axis=0)
        yield dict(
            zip(
                (
                    "site",
                    "person",
                    "profile",
                    "prefix",
                    "first_trial",
                    "model",
                    "control",
                ),
                key,
                strict=True,
            ),
            visits=len(v),
            bacc=a,
            reference=b,
            gain_pp=round(a - b, 10),
            auc_pp=auc,
            gap_pp=gap,
        )


def profile_tests(items, pools, contrasts):
    """Five primary contrasts at trial 17. Other analyses remain descriptive."""
    for j, s in enumerate(sorted({a[0] for a in items})):
        pp = [a for a in items if a[0] == s]
        c = np.array([a[4] for a in pp])
        tests = []

        def add(name, x, y=None, tests=tests, s=s, j=j):
            tests.append(
                dict(
                    site=s,
                    **stats.estimate(
                        name,
                        x,
                        "pp" if y is None else "rho",
                        y=y,
                        seed=521809 + 100 * j + len(tests),
                    ),
                )
            )

        add("Consistency vs centring", c, [p[8] for p in pp])
        add("Consistency vs own cosine", c, [p[9] for p in pp])
        add("Centring vs raw", [p[8] for p in pp])
        add(
            "Rotation vs centring",
            [
                r["gain_pp"]
                for r in contrasts
                if r["site"] == s
                and r["model"] == "rotation"
                and r["first_trial"] == 17
            ],
        )
        add(
            "Matched vs all donors",
            [
                r["vs_all_pp"]
                for r in pools
                if r["site"] == s and r["rule"] == "Matched"
            ],
        )
        yield from stats.holm(tests, s + "_planned")


def summarize(rows, keys, metrics):
    groups = defaultdict(list)
    for r in rows:
        meta = tuple(r[k] for k in keys)
        for group in ("All", r["profile"]):
            groups[(*meta, group)].append(r)
    rng = np.random.default_rng(SEED + 9000)
    for key, g in groups.items():
        out = dict(zip([*keys, "profile"], key, strict=True), n=len(g))
        draws = rng.integers(len(g), size=(BOOT, len(g)))
        for k in metrics:
            x = np.array([r[k] for r in g], float)
            if np.isfinite(x).all():
                out[k] = x.mean()
                if k.endswith("_pp"):
                    out[k + "_low"], out[k + "_high"] = np.percentile(
                        x[draws].mean(1), [2.5, 97.5]
                    )
                    out[k + "_positive"] = int((x > 1e-8).sum())
        yield out


def held_out(items, pools, records, data):
    """Leave a whole dataset out. Candidate scores are outcomes, never predictors."""
    choice = ["centred", "raw", "all", "matched", "consistent", "ranked"]
    inputs = ["agreement", "beta", "mu", "split_bacc", "strength"]
    grouped = defaultdict(dict)
    for r in pools:
        grouped[r["site"], r["person"]][r["rule"]] = r["bacc"]
    rows = []
    for site, person, source, _, score, profile, raw, centred, *_ in items:
        key = site, person, source
        x, y, h = data[key]
        train = h & np.isin(y, (1, 2))
        test = (x[~h] - x[train].mean(0)) @ practice.fit(x[h], y[h])
        features = records[key]
        donors = grouped[site, person]
        rows.append(
            {
                "site": site,
                "person": person,
                "profile": profile,
                "agreement": score,
                "beta": features["beta_db"],
                "mu": features["mu_db"],
                "split_bacc": practice.bacc(test, y[~h]),
                "strength": features["separation"] ** 2
                - 1 / features["right_n"]
                - 1 / features["left_n"],
                "centred": centred,
                "raw": raw,
                "all": donors["All"],
                "matched": donors["Matched"],
                "consistent": donors["Consistent"],
                "ranked": donors["BACC+beta"],
            }
        )
    x = np.asarray([[r[k] for k in inputs] for r in rows])
    y = np.asarray([[r[k] - r["centred"] for k in choice] for r in rows])
    sites = sorted({r["site"] for r in rows})
    check(len(sites) > 1, "Selecting a strategy requires at least two datasets")
    for site in sites:
        hold = np.array([r["site"] == site for r in rows])
        # Each training dataset receives equal weight. No tuning or held-out scaling.
        train = ~hold
        train_sites = np.asarray([r["site"] for r in rows])[train]
        w = np.asarray([1 / np.sum(train_sites == s) for s in train_sites])
        w /= w.sum()
        mu = w @ x[train]
        scale = np.maximum(np.sqrt(w @ ((x[train] - mu) ** 2)), 1e-8)
        design = (x - mu) / scale
        ridge = Ridge(alpha=1.0).fit(design[train], y[train], sample_weight=w)
        for i, pred in zip(
            np.flatnonzero(hold), ridge.predict(design[hold]), strict=True
        ):
            r = rows[i]
            name = choice[int(np.argmax(pred))]
            r.update(
                selected=name,
                bacc=r[name],
                vs_centre_pp=r[name] - r["centred"],
                vs_all_pp=r[name] - r["all"],
            )
            r.update({"forecast_" + k: v for k, v in zip(choice, pred, strict=True)})
    return rows
