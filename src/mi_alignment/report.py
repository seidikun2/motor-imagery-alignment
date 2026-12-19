"""Compact, aggregate-only output with a round-trip check before publication."""

import csv
import hashlib
import io
import json
import os
import platform
import subprocess
import tempfile
import time
import zipfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from .data import KEEP, SEED
from .protocol import BUDGETS, DIMS, METHODS, PRIMARY, paired, people, summarize


def overview(rows, stats, title):
    fig = Figure(figsize=(12, 4.6), layout="constrained")
    a, b, c = fig.subplots(1, 3)
    fig.suptitle(
        title + " | Within-person transfer · development days 2–4", fontsize=15
    )
    values = people(paired(rows, "8", 16, "own")[PRIMARY])
    if not values:
        a.text(0.5, 0.5, "No eligible pairs", ha="center", transform=a.transAxes)
    a.axvline(0, color="0.6")
    a.scatter(list(values.values()), list(values), color="#12645d")
    a.set(title="PCA 8 · first 16 trials", xlabel="Rotation gain over translation (pp)")
    for k in DIMS:
        series = [
            r.get("estimate", np.nan)
            for r in stats
            if r["k"] == k and r["suffix"] == "common32" and r["contrast"] == "rotation"
        ]
        b.plot(BUDGETS, series, "o-", label=k if k == "full" else "PCA " + k)
    b.set(
        title="Rotation · test after trial 32",
        xlabel="Calibration trials",
        ylabel="Mean balanced accuracy (%)",
        xticks=BUDGETS,
    )
    b.legend(fontsize=8)
    gains = paired(rows, "8", 16, "own")[PRIMARY]
    for r in rows:
        key = r["participant"], r["session"]
        if (
            key in gains
            and r["method"] == "rotation"
            and r["budget"] == 16
            and r["k"] == "8"
            and r["suffix"] == "own"
            and "cos_after" in r
        ):
            c.scatter(
                r["cos_after"] - r["cos_before"], gains[key], color="#a14726", alpha=0.7
            )
    c.axhline(0, color="0.7")
    c.axvline(0, color="0.7")
    c.set(
        title="Exploratory · PCA 8 / 16 by day",
        xlabel="Change in test cosine",
        ylabel="Rotation gain over translation (pp)",
    )
    for ax in (a, b, c):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=145)
    return buf.getvalue()


def provenance():
    root = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.read_bytes())
    info = {"code_sha256": digest.hexdigest()}
    try:

        def git(*args):
            return (
                subprocess.check_output(
                    ["git", *args], cwd=root, stderr=subprocess.DEVNULL
                )
                .decode()
                .strip()
            )

        info["commit"] = git("rev-parse", "HEAD")
        info["dirty"] = bool(
            git(
                "status",
                "--porcelain",
                "--",
                "src",
                "pyproject.toml",
                "uv.lock",
                "tests",
                "README.md",
            )
        )
    except (OSError, subprocess.CalledProcessError):
        info["commit"] = "unknown"
    return info


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
    )
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def read_csv(archive, name):
    return list(csv.DictReader(io.StringIO(archive.read(name).decode())))


def primary(stats):
    return next(
        r
        for r in stats
        if r["k"] == "8"
        and int(r["budget"]) == 16
        and r["suffix"] == "own"
        and r["contrast"] == PRIMARY
    )


def verify(path):
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError("Invalid archive")
        rows = read_csv(archive, "sessions.csv")
        result = primary(read_csv(archive, "contrasts.csv"))
        delta = paired(rows, "8", 16, "own")[PRIMARY]
        values = list(people(delta).values())
        if len(delta) != int(result["days"]) or len(values) != int(
            result["participants"]
        ):
            raise ValueError("Coverage mismatch")
        if values and not np.isclose(
            np.mean(values), float(result["estimate"]), atol=1e-10, rtol=0
        ):
            raise ValueError("Primary contrast mismatch")
        if not values and result.get("estimate"):
            raise ValueError("Unexpected estimate")
        if (
            json.loads(archive.read("manifest.json"))["zip_bytes"]
            != path.stat().st_size
        ):
            raise ValueError("Size mismatch")
        return result


def narrative(title, stats, losses, order):
    lines = [
        f"# {title} | v{version('mi-alignment')}",
        "",
        "Does minimal rotation improve held-out decoding beyond marginal translation?",
        "Day 1 fixed per person, days 2–4 evaluated separately. Day 5 untouched.",
        "OAS, Riemannian tangent, standardized source PCA or full features, L2 LR.",
        "PCA 8, prefix 16, remaining trials. BA in %, paired changes in pp.",
        "Participant means across eligible days, then equal weights. Exploratory 95% bootstrap intervals.",
        "",
    ]
    for r in stats:
        if (r["k"], r["budget"], r["suffix"]) != ("8", 16, "own"):
            continue
        estimate = "unavailable"
        if r["days"]:
            estimate = "{estimate:.2f} [{ci_low:.2f}, {ci_high:.2f}]".format(**r)
        lines.append(
            "- {contrast} = ".format(**r)
            + estimate
            + " ({participants}/{possible_participants} people, {days}/{possible_days} days)".format(
                **r
            )
        )
    p = primary(stats)
    if p["days"]:
        lines.append(
            "\nPrimary deterioration in {worse_people}/{participants} people and {worse_days}/{days} days.".format(
                **p
            )
        )
    if title == "SIMULATION":
        lines.append("Synthetic control only. No human recordings analyzed.")
    else:
        lines.append(
            "Local nm000288 EDF/BIDS. Verify release metadata, units and trial ordering locally. No pre-cue baseline."
        )
    lines.extend(
        [
            "",
            f"Missing method/split rows (repeated across settings) = {dict(losses)}.",
            f"Order = {order}. Offline epoch evaluation only. No causal or cortical inference.",
            "Consistent artifacts can decode. Geometry and C3/C4 log-power differences use test labels only for description.",
            "Check coverage and negative effects before deciding whether to confirm the fixed contrast on day 5.",
            "No parameter selection or confirmatory analysis.",
        ]
    )
    return "\n".join(lines)


def save(path, rows, simulated, n, start, overwrite, release):
    stats = list(summarize(rows, n))
    title = "SIMULATION" if simulated else "Ma2022 SHU"
    order = (
        "generated"
        if simulated
        else "file order only, acquisition chronology unverified"
    )
    grouped = {
        r["participant"]
        for r in rows
        if r.get("source_single_block_per_class")
        or r.get("target_single_block_per_class")
    }
    losses = Counter(r["reason"] for r in rows if r["reason"])
    files = {
        "sessions.csv": csv_bytes(rows),
        "contrasts.csv": csv_bytes(stats),
        "overview.png": overview(rows, stats, title),
        "README.md": narrative(title, stats, losses, order)
        + f"\nPeople with at least one class-blocked session = {len(grouped)}. Do not infer chronological transfer.",
    }
    manifest = dict(
        dataset=title,
        release=release,
        order=order,
        **provenance(),
        provenance="synthetic rhythm"
        if simulated
        else "local nm000288 EDF/BIDS, Ma et al. 10.1038/s41597-022-01647-1, CC BY 4.0 per MOABB",
        python=platform.python_version(),
        versions={
            p: version(p)
            for p in (
                "mi-alignment",
                "numpy",
                "scipy",
                "pyriemann",
                "scikit-learn",
                "edfio",
                "matplotlib",
                "threadpoolctl",
            )
        },
        seed=SEED,
        bootstrap=2000,
        participants_planned=n,
        rows=len(rows),
        losses=losses,
        primary=primary(stats),
        source=1,
        targets=[2, 3, 4],
        reserved=5,
        budgets=BUDGETS,
        dimensions=DIMS,
        methods=METHODS,
        tolerance=1e-10,
        fs=250,
        samples=[125, 875],
        channels="synthetic 8" if simulated else KEEP,
        reference="synthetic" if simulated else "as stored (M1 acquisition)",
        filter="8-30 Hz Butterworth order 4 SOS forward-backward odd pad 27",
        pipeline="OAS / Riemannian tangent / StandardScaler / optional PCA without whitening / L2 LR C=1",
        physiology="right minus left ln power, mu [8,13), beta [13,30) Hz",
        elapsed_seconds=round(time.monotonic() - start, 3),
        zip_bytes=0,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp) / "report.zip"
        for _ in range(5):
            with zipfile.ZipFile(
                temp, "w", compression=zipfile.ZIP_DEFLATED
            ) as archive:
                for name, data in files.items():
                    archive.writestr(name, data)
                archive.writestr(
                    "manifest.json",
                    json.dumps(manifest, indent=2),
                    compress_type=zipfile.ZIP_STORED,
                )
            size = temp.stat().st_size
            if manifest["zip_bytes"] == size:
                break
            manifest["zip_bytes"] = size
        result = verify(temp)
        if overwrite:
            os.replace(temp, path)
        else:
            os.link(temp, path)
        return result
