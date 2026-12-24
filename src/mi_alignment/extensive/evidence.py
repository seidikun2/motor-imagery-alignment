"""One participant per estimate. Cohorts and named test families stay separate."""

from collections import defaultdict

import numpy as np

from .. import replay_stats as stats
from . import foundation, longitudinal, pipeline, recordings


def group(rows, *keys):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in keys)].append(row)
    return out


def paired(rows, key, reference=0):
    """Average only complete pairs within participant, before taking differences."""
    people = defaultdict(list)
    for r in rows:
        a = r.get(key)
        b = r.get(reference) if isinstance(reference, str) else reference
        if a is not None and b is not None and np.isfinite([a, b]).all():
            people[r["participant"]].append([a, b])
    return {p: np.mean(values, axis=0) for p, values in people.items()}


def effect(rows, key, unit, reference=0):
    x = np.array(list(paired(rows, key, reference).values())).reshape(-1, 2)
    delta = x[:, 0] - x[:, 1]
    result = stats.estimate(key, delta, unit)
    result["reference"] = reference
    if len(x):
        result.update(
            estimate=delta.mean(),
            median=np.median(delta),
            mean=x[:, 0].mean(),
            reference_mean=x[:, 1].mean(),
        )
    if unit == "pp" and len(x):
        result.update(
            harmed_pct=100 * np.mean(delta < 0),
            gain_10pp_pct=100 * np.mean(delta >= 10),
            loss_10pp_pct=100 * np.mean(delta <= -10),
        )
    return result


def icc(a):
    """Single-measure absolute agreement, two-way random effects, ICC(A,1)."""
    n = len(a)
    if n < 3:
        return None
    center = a.mean()
    people = a.mean(axis=1, keepdims=True)
    blocks = a.mean(axis=0, keepdims=True)
    ms_people = 2 * np.var(people, ddof=1)
    ms_block = n * np.var(blocks, ddof=1)
    ms_error = np.sum((a - people - blocks + center) ** 2) / (n - 1)
    den = ms_people + ms_error + 2 * (ms_block - ms_error) / n
    return (ms_people - ms_error) / den if den > 0 else None


def physiology(site, rows):
    tests, reliability = [], []
    source = [r for r in rows if r["session"] == recordings.SOURCES[site]]
    for band in ("mu", "beta"):
        for suffix in ("contra_db", "ipsi_db", "db"):
            tests.append(effect(rows, f"{band}_{suffix}", "dB"))
        key = band + "_db"
        x = np.array(list(paired(source, key, band + "_second_db").values())).reshape(
            -1, 2
        )
        r = stats.estimate(key, x[:, 0], "rho", y=x[:, 1])
        reliability.append(
            dict(
                r,
                dataset=site,
                source=recordings.SOURCES[site],
                icc_a1=icc(x),
                mean_gap_db=np.abs(x[:, 0] - x[:, 1]).mean() if len(x) else None,
            )
        )
    return (
        [dict(r, dataset=site) for r in stats.holm(tests, site + " A power")],
        stats.holm(reliability, site + " A split ranks"),
    )


def geometry_tests(site, rows, visits):
    tests = []
    for (task, phase), subset in group(rows, "task", "phase").items():
        count = 1 if task == "Hands" else 3
        for axis in range(1, count + 1):
            tests.append(
                dict(effect(subset, f"cv_{axis}", "log²"), task=task, phase=phase)
            )
    # Compare task vs both earlier windows on exactly the same recorded visits.
    for (task,), subset in group(rows, "task").items():
        trace = [
            dict(participant=pid, **{r["phase"]: r.get("cv_trace") for r in matched})
            for (pid, _), matched in group(subset, "participant", "session").items()
        ]
        for control in ("Pre-cue", "Cue"):
            tests.append(
                dict(
                    effect(trace, "Task", "log²", control),
                    task=task,
                    phase="Trace difference",
                )
            )
    stats.holm(tests, site + " B condition axes")
    transfer = [
        effect(visits, key, unit, base)
        for key, unit, base in (
            ("bacc", "pp", "frozen_bacc"),
            ("peer_bacc", "pp", "bacc"),
            ("external_bacc", "pp", "bacc"),
            ("self_cos", "cosine", "shared_cos"),
            ("residual_advantage", "cosine", 0),
        )
    ]
    stats.holm(transfer, site + " B transfer")
    return [dict(r, dataset=site) for r in tests + transfer]


def classical(visits, coverage):
    rows = [v["row"] for v in visits]
    geometry = [r for v in visits for r in v["geometry"]]
    power, reliability, tests = [], [], []
    for (site,), subset in group(rows, "dataset").items():
        a, b = physiology(site, subset)
        power.extend(a)
        reliability.extend(b)
        tests.extend(
            geometry_tests(site, [r for r in geometry if r["dataset"] == site], subset)
        )
    return {
        "A Power": power,
        "A Repeatability": reliability,
        "B Tests": tests,
        "B Geometry": geometry,
        **longitudinal.analyse(rows),
        "Visits": rows,
        "Coverage": coverage,
    }


def by_visit(matched, metric):
    return [
        dict(
            participant=pid,
            session=day,
            **{r["representation"]: r.get(metric) for r in entries},
        )
        for (pid, day), entries in matched.items()
    ]


def model_tables(rows, audit, metadata):
    """Differences use identical visits and source probes. Positive favours the first arm."""
    comparisons, people, associations = [], [], []
    for (site, size), subset in group(rows, "dataset", "size").items():
        key = {"dataset": site, "size": size}
        matched = group(subset, "participant", "session")
        wide = by_visit(matched, "bacc")
        for name, ref in (
            ("Frozen", "Random"),
            ("Frozen", "Beta"),
            ("Frozen", "Broadband"),
            ("Tuned", "Frozen"),
        ):
            comparisons.append(dict(**key, **effect(wide, name, "pp", ref)))
            for pid, (a, b) in paired(wide, name, ref).items():
                people.append(
                    dict(
                        **key,
                        participant=pid,
                        model=name,
                        reference=ref,
                        bacc=a,
                        reference_bacc=b,
                        gain_pp=a - b,
                    )
                )
        for metric in (
            "cka_excess_mu_asymmetry_db",
            "cka_excess_beta_asymmetry_db",
            "cka_excess_eeg_ptp_uv",
            "cka_excess_aux_rms_uv",
            "agreement",
        ):
            values = by_visit(matched, metric)
            associations.append(
                dict(
                    **key,
                    metric=metric,
                    **effect(
                        values,
                        "Frozen",
                        "cosine" if metric == "agreement" else "CKA",
                        "Random",
                    ),
                )
            )
    # Hold the full family size fixed even if a size is missing from a partial report.
    planned = len(recordings.SOURCES) * len(foundation.SIZES)
    for tests, label, count in (
        (comparisons, "D balanced accuracy", 4),
        (associations, "D geometry", 5),
    ):
        reserved = [{"p": None} for _ in range(planned * count - len(tests))]
        stats.holm(tests + reserved, label)
    settings = [
        {
            "size": size,
            "parameter": k,
            "value": pipeline.dump(v) if isinstance(v, (dict, list)) else v,
        }
        for size, info in metadata.items()
        for k, v in info.items()
    ]
    return {
        "D Comparisons": comparisons,
        "D Participants": people,
        "D Geometry": associations,
        "D Visits": rows,
        "D Runtime": audit,
        "D Settings": settings,
    }
