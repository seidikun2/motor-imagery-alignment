"""Read verified study outputs. Keep historical tests and post hoc estimates distinct."""

import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .. import replay_stats as stats
from ..replication import catalog, history, readers, report
from ..report import read_csv

NAMES = {"openbmi": "OpenBMI", "bnci2a": "BCI IV 2a", "stieger": "Stieger"}
# Source and target are different datasets, except for native leave-one-person-out.
SOURCE = {"openbmi": "bnci2a", "bnci2a": "openbmi", "stieger": "stieger"}
HISTORY = ("full", "profiles", "overnight", "s3-s5", "mechanisms", "transfer")
TABLES = (
    "participants",
    "statistics",
    "transfer",
    "transfer_statistics",
    "stieger/transfer_paired",
    "stieger/transfer_statistics",
    "stieger/transfer_visits",
)


@dataclass
class Study:
    report: Path
    meta: dict
    tables: dict
    archives: dict
    sources: list
    audit: dict | None = None
    practice: dict | None = None

    def transfers(self, site):
        return [
            r
            for r in self.tables["transfer"]
            if r["dataset"] == site and r["trained_on"] == SOURCE[site]
        ]

    def row(self, site, contrast):
        return next(
            r
            for r in self.tables["estimates"]
            if r["dataset"] == site and r["contrast"] == contrast
        )


def load(path, folder):
    meta = report.verify(path)
    if (
        meta["partial"]
        or meta["history_only"]
        or meta["failures"]
        or meta["temporal_validation"]
        or meta["mi12"]
        or meta["calibration"] != 16
        or meta["common_sensors"] != list(readers.COMMON)
        or not set(catalog.PRIMARY) <= set(meta["public_sites"])
        or "transfer" not in meta["history"]
    ):
        raise ValueError(
            "Expected complete development replication with native Stieger transfer"
        )
    with ZipFile(path) as z:
        tables = {name: read_csv(z, name + ".csv") for name in TABLES}
        if "stieger/visits.csv" in z.namelist():
            tables["history_visits"] = read_csv(z, "stieger/visits.csv")
            tables["stages"] = stages(tables["history_visits"])
    archives = {"report": path}
    sources = [
        {
            "archive": "report",
            "status": "verified",
            "sha256": history.digest(path),
            "commit": meta["provenance"]["commit"],
        }
    ]
    for name in HISTORY:
        p = folder / (name + ".zip")
        expected = meta["history"].get(name, {})
        item = {
            "archive": name,
            "status": "embedded tables only" if expected else "unavailable",
            "sha256": expected.get("sha256"),
            "commit": expected.get("commit"),
        }
        if p.is_file():
            digest = history.digest(p)
            with ZipFile(p) as z:
                m = json.loads(z.read("manifest.json"))
                if z.testzip() or m.get("simulated") or m.get("failures"):
                    raise ValueError(f"Unusable study archive {p}")
            if expected:
                if digest != expected["sha256"]:
                    raise ValueError(f"{name}.zip differs from the replication source")
                item["status"] = "matched to report"
            elif (
                name in ("full", "profiles")
                and m["dataset"] == "Stieger2021 LR"
                and m["reserved"] == list(range(5, 12))
                and (name == "profiles") == ("sessions" in m)
            ):
                item["status"] = "standalone historical"
            else:
                raise ValueError(f"Unlinked archive {p}")
            archives[name] = p
            item.update(sha256=digest, commit=m.get("commit", item["commit"]))
        sources.append(item)
    study = Study(path, meta, tables, archives, sources)
    tables["estimates"] = estimates(study)
    return study


def column(rows, key):
    return np.array([float(r[key]) for r in rows])


def estimates(study):
    """Reuse reported intervals. Resample paired participants for additional contrasts."""
    out = []

    def original(site, r, name, values, shift=0):
        point = float(r["estimate"]) + shift
        if len(values) != int(r["n"]) or not np.isclose(
            values.mean(), point, rtol=0, atol=1e-8
        ):
            raise ValueError(f"Inconsistent {site} {name}")
        out.append(
            {
                "dataset": site,
                "contrast": name,
                "unit": "%" if shift else r["unit"],
                "n": len(values),
                "estimate": point,
                "lo": float(r["lo"]) + shift,
                "hi": float(r["hi"]) + shift,
                "p_holm": float(r["p_holm"]) if r["p_holm"] else None,
                "family": r["family"],
                "seed": int(r.get("bootstrap_seed") or r["seed"]),
                "boot_valid": int(r["boot_valid"]),
                "interval": "joint" if r.get("bootstrap_seed") else "fixed",
            }
        )

    def extra(site, key, values, seed, unit="pp"):
        out.append(
            dict(
                dataset=site,
                contrast=key,
                unit=unit,
                **stats.descriptive(values, seed=seed),
                family="post hoc",
                seed=seed,
                interval="fixed",
            )
        )

    native = study.tables["stieger/transfer_paired"]
    source = {r["contrast"]: r for r in study.tables["stieger/transfer_statistics"]}
    pre = column(native, "pre_cue") + 50
    post = column(native, "beta_lr")
    original("stieger", source["pre_cue"], "pre", pre, 50)
    original("stieger", source["shared_lr"], "post", post, 50)
    original(
        "stieger",
        source["hybrid_gain"],
        "hybrid_minus_personal",
        column(native, "hybrid_gain"),
    )
    extra("stieger", "post_minus_pre", post - pre, 460112)
    extra("stieger", "hybrid_minus_external", column(native, "hybrid") - post, 460112)
    for k in ("central_r", "posterior_r"):
        extra("stieger", k, column(native, k), 460112, "r")
    for seed, site in enumerate(catalog.PRIMARY, 460113):
        group = study.transfers(site)
        people = {
            r["participant"]: r
            for r in study.tables["participants"]
            if r["dataset"] == site
        }
        if len(people) != len(group) or set(people) != {
            r["participant"] for r in group
        }:
            raise ValueError("Incomplete participant match")
        source = {
            r["contrast"]: r
            for r in study.tables["transfer_statistics"]
            if r["dataset"] == site and r["trained_on"] == SOURCE[site]
        }
        y = column(group, "external_bacc")
        h = column(group, "hybrid_bacc")
        p = column(group, "personal_bacc")
        original(site, source["external_minus_chance"], "post", y, 50)
        original(site, source["hybrid_minus_personal"], "hybrid_minus_personal", h - p)
        extra(site, "hybrid_minus_external", h - y, seed)
        extra(site, "external_minus_personal", y - p, seed)
        extra(site, "personal", p, seed, "%")
        extra(site, "hybrid", h, seed, "%")
        # Rerank after resampling. Both correlations use the same participant draws.
        ordered = [people[r["participant"]] for r in group]
        ix = np.random.default_rng(seed).integers(
            len(y), size=(stats.BOOTSTRAPS, len(y))
        )

        def ranks(v, ix=ix):
            return stats._rank_unit(np.vstack([v, v[ix]]))

        outcome = ranks(np.round(y, 10))
        central = (ranks(column(ordered, "central_beta_db")) * outcome).sum(-1)
        measures = {"central_rho": central}
        if site == "openbmi":
            posterior = (ranks(column(ordered, "posterior_beta_db")) * outcome).sum(-1)
            measures.update(posterior_rho=posterior, delta_rho=central - posterior)
        for key, v in measures.items():
            valid = v[1:][np.isfinite(v[1:])]
            if not np.isfinite(v[0]) or not len(valid):
                raise ValueError(f"Undefined correlation for {site} {key}")
            lo, hi = np.percentile(valid, [2.5, 97.5])
            out.append(
                {
                    "dataset": site,
                    "contrast": key,
                    "unit": "rho",
                    "n": len(y),
                    "estimate": v[0],
                    "lo": lo,
                    "hi": hi,
                    "family": "post hoc",
                    "seed": seed,
                    "boot_valid": len(valid),
                    "interval": "fixed",
                }
            )
    return out


def stages(rows):
    """Compare two observed periods separately. S1 precedes the intervention gap."""
    index = {(r["participant"], int(r["session"])): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Repeated Stieger visit")
    output = []
    for i, (before, after) in enumerate(((1, 3), (3, 5))):
        for j, key in enumerate(
            ("cursor_pct", "bacc_pca16_pct", "separation", "block_cosine")
        ):
            pairs = [
                (row[key], index[p, after][key])
                for (p, d), row in sorted(index.items())
                if d == before
                and (p, after) in index
                and row.get(key) not in ("", None)
                and index[p, after].get(key) not in ("", None)
            ]
            a, b = np.array(pairs, float).reshape(-1, 2).T
            x = b - a
            r = stats.estimate(
                key,
                x,
                "pp" if j < 2 else "product" if j == 2 else "cos",
                seed=991230 + 4 * i + j,
            )
            output.append(
                dict(
                    source=before,
                    target=after,
                    positive=int((x > 1e-10).sum()),
                    negative=int((x < -1e-10).sum()),
                    **r,
                )
            )
    return stats.holm(output, "exploratory_stages")
