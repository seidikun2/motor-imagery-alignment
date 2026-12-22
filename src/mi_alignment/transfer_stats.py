"""Subject-level contrasts with shared training sets in the transfer study."""

import numpy as np

from . import replay_stats as stats

SEED = 851921
PRIMARY = {
    "shared_lr": "Modelo coletivo em LR − 50%",
    "shared_2d": "Modelo coletivo em 2D, alvos horizontais − 50%",
    "hybrid_gain": "Combinação − pessoal em LR",
}
CONTROLS = {
    "pre_cue": "Pré-pista − 50%",
    "beta_mu": "Beta − mu",
    "whitening": "Branqueamento + translação − translação",
    "coupling": "Correlação central − posterior",
}


def paired(tables):
    scores = {}
    for row in tables["scores"]:
        name = (row["participant"], row["task"], row["method"])
        if name in scores:
            raise ValueError("duplicate transfer score")
        scores[name] = row["bacc"]

    rows = []
    for visit in tables["visits"]:
        if visit["session"] != 5 or visit["task"] != "LR":
            continue
        pid = visit["participant"]
        beta = scores[pid, "LR", "beta"]
        ctx = scores.get((pid, "2D", "beta"))
        me = scores.get((pid, "LR", "personal"))
        both = scores.get((pid, "LR", "hybrid"))
        c, p = visit.get("central_r"), visit.get("posterior_r")
        rows.append(
            {
                "participant": pid,
                "beta_lr": beta,
                "beta_2d": ctx,
                "personal": me,
                "hybrid": both,
                "shared_lr": beta - 50,
                "shared_2d": None if ctx is None else ctx - 50,
                "hybrid_gain": None if both is None else both - me,
                "pre_cue": scores[pid, "LR", "pre"] - 50,
                "beta_mu": beta - scores[pid, "LR", "mu"],
                "whitening": beta - scores[pid, "LR", "log_shift"],
                "coupling": None if c is None or p is None else c - p,
                "central_r": c,
                "posterior_r": p,
                "s3_pca16": scores.get((pid, "LR", "s3_pca16")),
            }
        )
    return rows


def _bacc(left, y):
    return 50 * (left[:, y == 2].mean(1) + (~left[:, y == 1]).mean(1))


def _draws(sources, targets, counts, ids):
    """Refit every external mean in every draw. Remove all copies of self."""
    index = {i: j for j, i in enumerate(ids)}
    total = {key: np.zeros(len(counts)) for key in PRIMARY}
    size = {key: np.zeros(len(counts)) for key in PRIMARY}
    for person, result in targets.items():
        others = result["donors"]
        if person in others:
            raise ValueError("participant leakage")
        weights = counts[:, [index[i] for i in others]]
        own_count = counts[:, index[person]]
        w = np.stack([sources[i].directions["beta"] for i in others])
        # Normalize the resampled mean without a trial × feature recomputation.
        norm = np.sqrt(np.maximum(0, ((weights @ (w @ w.T)) * weights).sum(1)))
        for task, local in result["local"].items():
            y = np.asarray(local["y"])
            z = weights @ np.asarray(local["margins"]).T
            key = "shared_lr" if task == "LR" else "shared_2d"
            weight = np.where(norm > 1e-10, own_count, 0)
            total[key] += weight * (_bacc(z > 0, y) - 50)
            size[key] += weight
            if task == "LR" and local["personal"] is not None:
                me = np.asarray(local["personal"])[None, :]
                gain = _bacc(z + norm[:, None] * me > 0, y) - _bacc(me > 0, y)
                total["hybrid_gain"] += weight * gain
                size["hybrid_gain"] += weight
    return {k: total[k][size[k] > 0] / size[k][size[k] > 0] for k in PRIMARY}


def joint_intervals(sources, targets):
    """Resample whole IDs jointly in both roles, rebuilding the templates."""
    ids = sorted(sources.keys() | targets.keys())
    rng = np.random.default_rng(SEED + 100)
    draws = {key: [] for key in PRIMARY}
    for start in range(0, stats.BOOTSTRAPS, 500):
        n = min(stats.BOOTSTRAPS - start, 500)
        counts = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=n)
        for key, values in _draws(sources, targets, counts, ids).items():
            draws[key].append(values)
    return {k: np.concatenate(v) for k, v in draws.items()}


def inference(rows, sources, targets):
    tests = []
    for family, contrasts in (("primary", PRIMARY), ("secondary", CONTROLS)):
        results = []
        for i, k in enumerate(contrasts):
            unit = "r" if k == "coupling" else "pp"
            results.append(
                stats.estimate(
                    k, [r[k] for r in rows], unit, seed=SEED + len(tests) + i
                )
            )
        tests.extend(stats.holm(results, family))
    intervals = joint_intervals(sources, targets)
    for result in tests:
        key = result["contrast"]
        if key in PRIMARY and result["estimate"] is not None:
            v = intervals[key]
            result.update(
                conditional_lo=result["lo"],
                conditional_hi=result["hi"],
                boot_valid=len(v),
                bootstrap_seed=SEED + 100,
            )
            result["lo"], result["hi"] = (
                np.percentile(v, [2.5, 97.5]) if len(v) else (None, None)
            )
    return tests


def cohort(scores):
    by_method = {}
    for row in scores:
        by_method.setdefault((row["task"], row["method"]), []).append(row)
    for (task, method), rows in by_method.items():
        yield dict(
            task=task,
            method=method,
            n=len(rows),
            trials=sum(r["n_test"] for r in rows),
            **{
                k: np.mean([r[k] for r in rows])
                for k in ("bacc", "auc", "right", "left")
            },
        )
