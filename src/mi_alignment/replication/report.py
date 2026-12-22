"""Portable site-level comparisons. No trial arrays, input paths or fitted weights."""

import hashlib
import json
import zipfile

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure

from .. import replay_figures as fig
from ..report import csv_bytes, publish, read_csv
from . import PROTOCOL, inference, readers

NAMES = {
    "stieger": "Stieger S3 → S5",
    "stieger_validation": "Stieger S5 → S7–11",
    "openbmi": "OpenBMI",
    "bnci2a": "BCI IV 2a",
    "bnci2b": "2b without feedback",
    "bnci2b_feedback": "2b with feedback",
    "ma2022": "Ma2022",
}
LABELS = [
    "Bank − no beta (pp)",
    "C3/C4 beta × BACC (ρ)",
    "Shift − raw (pp)",
]


def _num(value):
    return fig._num(value).replace(",", ".")


def _p(value):
    return fig._p(value).replace(",", ".")


def _interval(r):
    if not r or r["estimate"] is None:
        return "—"
    val = _num(r["estimate"])
    if r["lo"] is not None:
        val += f" [{_num(r['lo'])}, {_num(r['hi'])}]"
    return val


def figures(stats, partial):
    sites = [key for key in inference.ORDER if any(r["dataset"] == key for r in stats)]
    if not sites:
        return {}
    with rc_context(fig.STYLE):
        height = 1.35 + 0.65 * len(sites)
        canvas = Figure(figsize=(10.8, height))
        for j, key in enumerate(inference.EFFECTS):
            x = 0.14 + j * 0.29
            ax = canvas.add_axes([x, 0.40 / height, 0.255, 0.65 * len(sites) / height])
            fig._axis_style(ax)
            ax.axvline(0, color=fig.GREY, ls=(0, (3, 3)), lw=0.8, zorder=0)
            ax.set_yticks(range(len(sites)), [NAMES[s] if not j else "" for s in sites])
            ax.set_ylim(len(sites) - 0.46, -0.54)
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0, pad=8)
            canvas.text(
                x,
                1 - 0.6 / height,
                "ABC"[j] + "    " + LABELS[j],
                weight="bold",
                fontsize=9.8,
            )
            for i, site in enumerate(sites):
                r = next(
                    (v for v in stats if v["contrast"] == key and v["dataset"] == site),
                    None,
                )
                if i:
                    ax.axhline(i - 0.50, color="#d9e3e7", lw=0.5)
                if r and r["estimate"] is not None:
                    color = (
                        fig.GREEN
                        if r["family"] == "external"
                        else fig.BLUE
                        if site in ("stieger", inference.TEMPORAL)
                        else "#607883"
                    )
                    if r["lo"] is not None:
                        ax.hlines(i - 0.18, r["lo"], r["hi"], color=color, lw=2)
                    ax.plot(
                        r["estimate"],
                        i - 0.18,
                        "D"
                        if r["family"] == "external"
                        else "s"
                        if r["family"] == "temporal"
                        else "o",
                        color=color,
                        ms=5.1,
                        mec="white",
                        mew=0.45,
                    )
                tail = "" if not r else f"    n = {r['n']}"
                if r and r["p_holm"] is not None:
                    tail += f"   $p_H$ {_p(r['p_holm'])}"
                ax.text(
                    0.5,
                    i + 0.17,
                    _interval(r) + tail,
                    ha="center",
                    va="center",
                    fontsize=7.6,
                    bbox={"facecolor": "white", "pad": 0.5, "edgecolor": "none"},
                    transform=ax.get_yaxis_transform(),
                )
            if key == "beta_performance":
                ax.set_xlim(-1.05, 1.05)
            else:
                ax.margins(x=0.12)
        canvas.text(
            0.012,
            1 - 0.23 / height,
            "PARTIAL RESULTS" if partial else "EEG   /   HAND IMAGERY",
            color=fig.ORANGE if partial else fig.INK,
            weight="bold",
        )
        canvas.text(
            0.976,
            1 - 0.23 / height,
            "95% CI    ·    diamond = external    ·    square = temporal    ·    circle = descriptive"
            if inference.TEMPORAL in sites
            else "95% CI    ·    diamond = external    ·    circle = descriptive",
            ha="right",
        )
        return fig.export(canvas, "figures/comparison", False)


def _summary(tables, manifest):
    lines = ["# Hand imagery · Cross-dataset replication", ""]
    if manifest["partial"]:
        lines += [
            "**Partial run.** Check coverage.csv and failures in manifest.json before interpreting the estimates.",
            "",
        ]
    if manifest["history_only"]:
        lines += [
            "**Historical Stieger results only. External replication is pending.**",
            "",
        ]
    lines += [
        "## Contrasts by dataset",
        "",
        "| Dataset | Measure | n | Estimate [95% CI] | Holm p |",
        "|---|---|---:|---:|---:|",
    ]
    for row in tables["statistics"]:
        if row["contrast"] not in inference.EFFECTS:
            continue
        label = LABELS[inference.EFFECTS.index(row["contrast"])]
        p = _p(row["p_holm"]).removeprefix("= ")
        lines.append(
            f"| {NAMES[row['dataset']]} | {label} | {row['n']} | {_interval(row)} | {p} |"
        )
    lines += [
        "",
        "A compares calibrated balanced accuracy (BACC) with and without beta. B relates training-day central beta lateralization to calibrated test-day broadband BACC. C compares shifted and original BACC. For logistic regression a change in threshold reproduces the shift.",
        "",
        "Pointwise confidence intervals resample participants. The six planned OpenBMI and BCI IV 2a tests form one Holm family. Stieger S3 and S5 informed the hypotheses. Their results and complementary datasets are descriptive. A dash indicates missing or untested quantities. Protocols remain separate.",
        "",
        "BACC measures instructed hand identification. Cursor control is a separate outcome.",
    ]
    if "bnci2a" in manifest["public_sites"]:
        lines += [
            "",
            "In 2a all four targets enter calibration. Binary evaluation uses hand targets only after scoring.",
        ]
    if "bnci2b" in manifest["public_sites"]:
        lines += [
            "",
            "In 2b the two feedback conditions coincide with session order.",
        ]
    if any(r["dataset"] == "ma2022" for r in tables["performance"]):
        lines += ["", "Ma2022 is offline and lacks an ERD/ERS baseline."]
    if tables["performance"]:
        lines += [
            "",
            "## Hand identification (%)",
            "",
            "| Dataset | Raw BACC | Calibrated BACC | Calibrated AUC | Right recall | Left recall |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for site in inference.ORDER:
            arm = {
                r["method"]: r
                for r in tables["performance"]
                if r["dataset"] == site and r["model"] == "broad"
            }
            if "translation" in arm:
                v = arm["translation"]
                numbers = [
                    arm["raw"]["bacc"],
                    v["bacc"],
                    v["auc"],
                    v["right"],
                    v["left"],
                ]
                lines.append(
                    "| "
                    + NAMES[site]
                    + " | "
                    + " | ".join(_num(x) for x in numbers)
                    + " |"
                )
        lines += [
            "",
            "Participant means for the broadband model on matched test trials. Translation changes the threshold and preserves ranking within visits.",
        ]
    if manifest["temporal_validation"]:
        lines += [
            "",
            "## Stieger temporal validation",
            "",
            "The S5 model stays fixed for S7–S11 with separate unlabeled calibration per visit. Each participant contributes one mean across available visits. A–C form a separate Holm family in returning participants.",
            "",
            "Descriptive correlations compare changes from S5 in early central lateralization (first three runs) and late cursor accuracy (last three runs). Each participant contributes one pair of mean changes.",
            "",
        ]
        for r in tables["statistics"]:
            if r["contrast"].startswith("delta_"):
                lines.append(f"- {r['contrast']} · ρ = {_interval(r)} · n = {r['n']}")
    if any(r["trained_on"] != r["dataset"] for r in tables["transfer_statistics"]):
        lines += [
            "",
            "## Cross-dataset transfer",
            "",
            "| Train → test | n | BACC − 50% [95% CI] | Holm p |",
            "|---|---:|---:|---:|",
        ]
        for r in tables["transfer_statistics"]:
            if (
                r["contrast"] == "external_minus_chance"
                and r["trained_on"] != r["dataset"]
            ):
                p = _p(r["p_holm"]).removeprefix("= ")
                lines.append(
                    f"| {NAMES[r['trained_on']]} → {NAMES[r['dataset']]} | {r['n']} | {_interval(r)} | {p} |"
                )
        lines += [
            "",
            "Seven-channel beta transfer excludes the target dataset from supervised fitting. The first 16 test trials calibrate the reference without labels. Inference conditions on fitted directions. Both directions between OpenBMI and 2a form a separate Holm family. See transfer.csv for personal, hybrid and within-site leave-one-person-out estimates.",
        ]
    if tables["stieger/longitudinal"]:
        lines += [
            "",
            "## Stieger · S1–S5",
            "",
            "| Outcome | Predictor | People | Visits | Coefficient [95% CI] |",
            "|---|---|---:|---:|---:|",
        ]
        for r in tables["stieger/longitudinal"]:
            lines.append(
                f"| {r['outcome']} | {r['predictor']} | {r['n']} | {r['visits']} | {_interval(r)} |"
            )
        lines += [
            "",
            "Exploratory random-intercept models use REML and original session numbers. Lateralization is person-centered with adjustment for session and person mean. Overnight power uses natural logs without baseline subtraction. Wald intervals are approximate. Practice effects cannot be inferred causally.",
        ]
    lines += ["", "## Provenance", ""]
    for k, item in manifest["history"].items():
        lines.append(
            f"- {k}.zip · {item['n']} participants · imported from the original analysis."
        )
    if "mechanisms" not in manifest["history"]:
        lines.append(
            "- Without mechanisms.zip the three historical S3 → S5 contrasts are unavailable."
        )
    if "transfer" not in manifest["history"]:
        lines.append("- Native Stieger transfer was unavailable.")
    lines.append(
        "\nSee coverage.csv for missing data, manifest.json for versions and parameters and docs/replication.md for the protocol. MI-12 and Stieger S6 were excluded."
    )
    if not manifest["temporal_validation"]:
        lines.append("S7–S11 remain reserved.")
    return "\n".join(lines).encode()


def verify(path):
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read("manifest.json"))
        if (
            meta["protocol"] != PROTOCOL
            or meta["zip_bytes"] != path.stat().st_size
            or set(z.namelist()) != set(meta["checksums"]) | {"manifest.json"}
            or len(z.namelist()) != len(set(z.namelist()))
        ):
            raise ValueError("invalid replication archive")
        for key, digest in meta["checksums"].items():
            if hashlib.sha256(z.read(key)).hexdigest() != digest:
                raise ValueError("checksum mismatch")
        if "paired.csv" in z.namelist():
            pairs = read_csv(z, "paired.csv")
            keys = {
                (r["dataset"], r["participant"], r["source"], r["target"])
                for r in pairs
            }
            if len(keys) != len(pairs):
                raise ValueError("duplicate pair")
            for site, _, source, target in keys:
                if site == inference.TEMPORAL:
                    if (
                        not meta["temporal_validation"]
                        or int(source) != 5
                        or int(target) not in readers.VALIDATION
                    ):
                        raise ValueError("invalid temporal validation pair")
                elif not 1 <= int(source) < int(target) <= 5:
                    raise ValueError("invalid development pair")
            for r in pairs:
                if not np.allclose(
                    [float(r["beta_removed"]), float(r["translation_gain"])],
                    [
                        float(r["bank"]) - float(r["bank_no_beta"]),
                        float(r["target_pct"]) - float(r["raw_pct"]),
                    ],
                    atol=1e-8,
                    rtol=0,
                ):
                    raise ValueError("invalid contrasts")
            people = inference.participants(pairs)
            if len(people) != len(read_csv(z, "participants.csv")):
                raise ValueError("invalid participant counts")
            for r in read_csv(z, "statistics.csv"):
                if r["contrast"] == "beta_removed" and r["estimate"]:
                    values = [
                        a["beta_removed"]
                        for a in people
                        if a["dataset"] == r["dataset"]
                    ]
                    if len(values) != int(r["n"]) or not np.isclose(
                        np.mean(values), float(r["estimate"])
                    ):
                        raise ValueError("inconsistent effect")
    return meta


def save(path, tables, meta, *, replace=False):
    tables["performance"] = inference.performance(tables.get("scores", []))
    tables["participants"] = inference.participants(tables.get("paired", []))
    tables["statistics"] = inference.estimates(tables["participants"])
    tables["transfer_statistics"] = inference.transfer_estimates(
        tables.get("transfer", [])
    )
    tables["stieger/longitudinal"] = inference.longitudinal(
        tables.get("stieger/visits", [])
    )
    files = {f"{k}.csv": csv_bytes(rows) for k, rows in tables.items() if rows}
    files["README.md"] = _summary(tables, meta)
    files.update(figures(tables["statistics"], meta["partial"]))
    meta.update(
        zip_bytes=0,
        checksums={k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
    )
    return publish(path, files, meta, replace, verify)
