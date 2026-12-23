"""Frozen hand decoders and minimal rotations into explicit training references."""

from collections import Counter

import numpy as np
from scipy.stats import rankdata
from sklearn.svm import SVC

from .. import replay, study
from .. import replay_stats as stats
from ..data import Unavailable
from ..transfer import _unit
from . import effects as fx
from . import matching, practice, prospective

K = replay.K
SPACES = ("full", "pca90", "pca3", "peer3")
REFERENCES = ("own", "peers", "expert")
TURNS = [f"{s}_{t}" for s in REFERENCES for t in ("half", "full")]
FIXED = ["centred", "raw", "personal_rbf", "shared", "residual", "frozen_linear", "frozen_rbf"]
BUDGETS = ((K, K), (K, 32), (32, 32))


def split_score(sample):
    x, y, a = sample
    hands = a & np.isin(y, (1, 2))
    w = practice.fit(x[a], y[a])
    return practice.bacc((x[~a] - x[hands].mean(0)) @ w, y[~a])


def spaces(x, y, other):
    """Fit bases only on training data. Match the two low-rank controls."""
    h = x[np.isin(y, (1, 2))]
    _, d, v = np.linalg.svd(h - h.mean(0), full_matrices=False)
    matching.check(
        len(d) >= 3 and d[2] > 1e-10, "Training features require three independent dimensions"
    )
    k = max(2, int(np.searchsorted(np.cumsum(d * d) / np.sum(d * d), 0.90)) + 1)
    _, s, q = np.linalg.svd(other, full_matrices=False)
    matching.check(
        len(s) >= 3 and s[2] > 1e-10, "Peer contrasts require three independent directions"
    )
    return {"full": np.eye(x.shape[1]), "pca90": v[:k].T, "pca3": v[:3].T, "peer3": q[:3].T}


def references(x, y, peers, selected, basis):
    # Project each donor into the recipient basis, then give each direction unit weight.
    axes = np.stack([_unit(p @ basis) for p in peers])
    return {
        "own": practice.direction(x @ basis, y),
        "peers": _unit(axes.mean(0)),
        "expert": _unit(axes[selected].mean(0)),
    }


def turn(test, w, source, prefix, labels, anchors):
    """Transport both sides into the same frame. Hold the personal decoder fixed."""
    if not matching.eligible_labels(labels):
        raise Unavailable("too few labelled hands")
    current = practice.direction(prefix, labels)
    for name, v in anchors.items():
        for fraction in ("half", "full"):
            left, right = (_unit(current + v), _unit(source + v)) if fraction == "half" else (v, v)
            moved = study.rotate(test, current, left)
            weight = study.rotate(w[None], source, right)[0]
            yield name + "_" + fraction, moved @ weight


def frozen(site, training, data):
    """Same labelled rows for both kernels. Only previously observed external cohorts."""
    blocks = []
    for key in training:
        s = key[0]
        if s == site or s not in prospective.DESIGNS:
            continue
        x, y, _ = data[key]
        z = x - x[np.isin(y, (1, 2))].mean(0)
        for hand in (1, 2):
            a = z[y == hand]
            # Cap contributions deterministically across the entire training visit.
            rows = a[np.linspace(0, len(a) - 1, min(len(a), 24), dtype=int)]
            blocks.append((s, hand, rows))
    if not blocks:
        return {}
    counts = Counter(s for s, _, _ in blocks)
    X = np.vstack([x for s, h, x in blocks])
    y = np.concatenate([np.full(len(x), h == 1) for s, h, x in blocks])
    weights = np.concatenate([np.full(len(x), 1 / (counts[s] * len(x))) for s, h, x in blocks])
    return {
        "frozen_" + kernel: SVC(kernel=kernel, C=1, gamma="scale", cache_size=512).fit(
            X, y, sample_weight=weights / weights.mean()
        )
        for kernel in ("linear", "rbf")
    }


def _residual(axis, shared):
    return axis - (axis @ shared) * shared


def geometry(own, peers, future):
    """Use the same reference for self and the comparator, excluding both identities."""
    common = _unit(peers.sum(0))
    differences = []
    total = peers.sum(0)
    for donor in peers:
        axis = _unit(total - donor)
        a, b, c = (_unit(_residual(v, axis)) for v in (own, donor, future))
        differences.append((a - b) @ c)
    return {
        "shared_cos": common @ future,
        "residual_advantage": np.mean(differences),
        "self_cos": own @ future,
        "shared_fraction": (future @ common) ** 2,
    }


def replay_site(keys, data, records, site, external, donor=None):
    """Generate score tables for one cohort with disjoint participant references."""
    training = [data[k] for k in keys]
    axes = np.array([practice.direction(x, y) for x, y, a in training])
    accuracy = np.array([split_score(item) for item in training])
    beta = np.array([records[k]["beta_db"] for k in keys])
    for i, (_, pid, source) in enumerate(keys):
        x, y, a = training[i]
        h = np.isin(y, (1, 2))
        peers = np.delete(axes, i, axis=0)
        others = np.delete(np.arange(len(keys)), i)
        composite = rankdata(accuracy[others]) + rankdata(beta[others])
        chosen = np.argsort(-composite, kind="stable")[: int(np.ceil(len(peers) / 4))]
        ids = " ".join(keys[j][1] for j in others[chosen])
        agree = practice.direction(x[a], y[a]) @ practice.direction(x[~a], y[~a])
        meta = {
            "dataset": site,
            "participant": pid,
            "source": source,
            "agreement": agree,
            "beta": beta[i],
            "mu": records[keys[i]]["mu_db"],
            "split_bacc": accuracy[i],
            "expert_ids": ids,
        }
        origin = x[h].mean(0)
        model = SVC(C=1, gamma="scale", class_weight="balanced").fit(x[h] - origin, y[h] == 1)
        if donor is not None:
            diagonal = practice.fit(prospective.features(x)["variance"], y)
        bases = spaces(x, y, peers)
        fits = {}
        for name, b in bases.items():
            anchors = references(x, y, peers, chosen, b)
            fits[name] = (practice.fit(x @ b, y), anchors)
            meta[name + "_decoder_cos"] = fits[name][0] @ anchors["own"]
            meta[name + "_dims"] = b.shape[1]
            meta[name + "_variance_pct"] = (
                100 * np.var(x[h] @ b, axis=0).sum() / np.var(x[h], axis=0).sum()
            )
        w, anchors = fits["full"]
        g = anchors["peers"]
        for key in sorted(k for k in records if k[:2] == (site, pid) and k[2] > source):
            u, v, early = data[key]
            matching.check(
                early[:K].all() and not np.any(np.diff(early.astype(int)) > 0),
                f"Invalid early block at {key}",
            )
            z = u - u[:K].mean(0)
            predict = {
                "centred": z[K:] @ w,
                "raw": (u[K:] - origin) @ w,
                "personal_rbf": model.decision_function(z[K:]),
                "shared": z[K:] @ g,
                "residual": z[K:] @ _residual(w, g),
            }
            predict.update({k: m.decision_function(z[K:]) for k, m in external.items()})
            if donor is not None:
                low = prospective.features(u)["variance"]
                predict["variance"] = (low[K:] - low[:K].mean(0)) @ diagonal
                predict["external"] = z[K:] @ donor
                predict["pooled"] = 0.75 * predict["centred"] + 0.25 * predict["external"]
            scores = {k: practice.bacc(score, v[K:]) for k, score in predict.items()}
            row = records[key]
            if "full_bacc" in row:
                matching.check(
                    abs(scores["centred"] - row["full_bacc"]) < 1e-7, f"Score mismatch at {key}"
                )
            future = practice.direction(u[~early], v[~early])
            trial = dict(
                meta,
                target=key[2],
                **scores,
                **geometry(axes[i], peers, future),
                late_bacc=practice.bacc(z[~early] @ w, v[~early]),
                visit_beta=row["beta_db"],
                visit_mu=row["mu_db"],
                cursor=row.get("late_hits_pct"),
                recorded=row.get("recorded"),
                n_trials=len(v),
            )
            for name, b in bases.items():
                weight, refs = fits[name]
                for k, start in BUDGETS:
                    tag = f"{name}_{k}_{start}_"
                    suffix = v[start:]
                    if not matching.eligible_labels(suffix):
                        trial[tag + "excluded"] = "incomplete test"
                        continue
                    test = (u[start:] - u[:k].mean(0)) @ b
                    trial[tag + "centred"] = practice.bacc(test @ weight, suffix)
                    try:
                        for field, values in turn(
                            test, weight, refs["own"], u[:k] @ b, v[:k], refs
                        ):
                            trial[tag + field] = practice.bacc(values, suffix)
                    except Unavailable as exc:
                        trial[tag + "excluded"] = str(exc)
            yield trial


def longitudinal(trials):
    """Estimate slopes on common test visits only, never training vs itself."""
    for site, rows in fx.by(trials, "dataset").items():
        people = fx.by(rows, "participant")
        days = sorted(set.intersection(*[{r["target"] for r in g} for g in people.values()]))
        if len(days) < 3:
            continue
        t = np.array(days) - np.mean(days)
        for pid, visits in people.items():
            ordered = {r["target"]: r for r in visits}
            result = {"dataset": site, "participant": pid, "visits": " ".join(map(str, days))}
            for k in (
                "visit_beta",
                "visit_mu",
                "shared_cos",
                "residual_advantage",
                "late_bacc",
                "cursor",
            ):
                a = [ordered[d][k] for d in days]
                if None not in a:
                    result[k] = t @ a / (t @ t)
            yield result


def analyse(tables, records, data):
    roster = sorted(
        {(s, p, r["source"]) for (s, p, d), r in records.items() if r.get("source") is not None}
    )
    trials = []
    additions = sorted({s for s, p, d in roster if s not in prospective.DESIGNS})
    if additions:
        donor = _unit(
            np.mean([practice.fit(*data[k][:2]) for k in roster if k[0] == "openbmi"], axis=0)
        )
    for site in sorted({s for s, p, d in roster}):
        keys = [key for key in roster if key[0] == site]
        matching.check(len(keys) >= 4, f"{site} needs at least four complete participants")
        print(
            f"{site} · {len(keys)} people · fitting external classifiers and training spaces",
            flush=True,
        )
        models = frozen(site, roster, data)
        trials.extend(
            replay_site(keys, data, records, site, models, donor if site in additions else None)
        )
    tables["Visits"] = trials
    print("Ranking paired effects and checking calibration budgets", flush=True)
    summarize(tables, [t for t in trials if t["dataset"] not in additions])
    for site in additions:
        summarize(tables, [t for t in trials if t["dataset"] == site], replication=True)


def summarize(tables, trials, replication=False):
    """Additional datasets have separate estimands and never alter historical tests."""
    people = {}
    for v in trials:
        people[v["dataset"], v["participant"]] = v

    def aggregate(fields):
        rows = list(fx.paired(trials, fields))
        for r in rows:
            src = people[r["dataset"], r["participant"]]
            r.update({k: src[k] for k in fx.MARKERS})
        return rows

    if replication:
        methods = ["centred", "variance", "external", "pooled"]
        replication_rows = aggregate(methods)
        fx.compare(tables, replication_rows, methods, "Replication")
        for r in replication_rows:
            r["mix_gain"] = r["pooled"] - r["centred"]
        tasks = [(m, y) for m in fx.MARKERS for y in ("centred", "mix_gain")]
        tables.setdefault("Replication markers", []).extend(
            fx.associations(replication_rows, tasks, "Replication")
        )
    fixed = [k for k in FIXED if all(k in r for r in trials)]
    means = aggregate(fixed + ["shared_cos", "residual_advantage", "self_cos", "late_bacc"])
    fx.compare(tables, means, fixed, "Components")
    for r in means:
        r["shared_above_50"] = r["shared"] - 50
        r["residual_above_50"] = r["residual"] - 50
        if "frozen_rbf" in fixed:
            r["kernel_gain"] = r["frozen_rbf"] - r["frozen_linear"]
    fx.contrasts(tables, means, ["shared_cos", "residual_advantage"], "Hand geometry", "cosine")
    fx.contrasts(
        tables,
        means,
        [k for k in ("shared_above_50", "residual_above_50", "kernel_gain") if k in means[0]],
        "Decoding",
    )
    tests = [(m, y) for m in fx.MARKERS for y in ("shared_cos", "residual_advantage", "late_bacc")]
    tables.setdefault("Geometry", []).extend(fx.associations(means, tests, "Geometry"))
    controls = {s: f"{s}_{K}_{K}_centred" for s in SPACES}
    project = aggregate(list(controls.values()))
    for r in project:
        r.update({name: r.pop(k) for name, k in controls.items()})
        r["centred"] = r.pop("full")
    fx.compare(tables, project, ["centred", *SPACES[1:]], "Projection")
    tags = [(s, k, start, f"{s}_{k}_{start}_") for s in SPACES for k, start in BUDGETS]
    # Labelled comparisons share visits across spaces. Budget sensitivities share both
    # visits and the exact trial suffix for the two nested prefixes.
    for start in (K, 32):
        group = [t for t in tags if t[2] == start]
        fields = ["centred", *TURNS]
        complete = aggregate([tag + m for s, k, j, tag in group for m in fields])
        if start == K:
            for r in complete:
                for s in SPACES:
                    stem = f"{s}_{K}_{K}_"
                    r[s + "_turn"] = r[stem + "own_full"] - r[stem + "centred"]
                    r[s + "_template"] = r[stem + "expert_full"] - r[stem + "peers_full"]
                r["expert_own"] = r[f"full_{K}_{K}_expert_full"] - r[f"full_{K}_{K}_own_full"]
                r["PCA interaction"] = r["pca90_turn"] - r["full_turn"]
                r["Basis interaction"] = r["peer3_turn"] - r["pca3_turn"]
            tasks = [(m, y) for m in fx.MARKERS for y in ("full_turn", "pca90_turn", "expert_own")]
            tables.setdefault("Template markers", []).extend(
                fx.associations(complete, tasks, "Template markers")
            )
            fx.contrasts(
                tables,
                complete,
                [
                    "expert_own",
                    "full_template",
                    "pca90_template",
                    "PCA interaction",
                    "Basis interaction",
                ],
                "Template effects",
            )
        for space, k, j, tag in group:
            rows = [
                {
                    **{
                        field: r[field]
                        for field in ("dataset", "participant", "visits", *fx.MARKERS)
                    },
                    **{m: r[tag + m] for m in fields},
                }
                for r in complete
            ]
            block = f"{space} · {k} to {j + 1}"
            if start == K:
                fx.compare(tables, rows, fields, block)
            else:
                for site, g in fx.by(rows, "dataset").items():
                    for method in TURNS:
                        delta = np.array([r[method] - r["centred"] for r in g])
                        tables.setdefault("Budgets", []).append(
                            dict(
                                dataset=site,
                                space=space,
                                prefix=k,
                                method=method,
                                n=len(g),
                                visits=sum(r["visits"] for r in g),
                                gain_pp=delta.mean(),
                                **stats._interval(delta),
                            )
                        )
    slopes = list(longitudinal(trials))
    if slopes:
        tables.setdefault("Slopes", []).extend(slopes)
        outcomes = [
            (x, y)
            for x in ("visit_beta", "visit_mu")
            for y in ("shared_cos", "residual_advantage", "late_bacc", "cursor")
        ]
        tables.setdefault("Changes", []).extend(fx.associations(slopes, outcomes, "Changes"))
