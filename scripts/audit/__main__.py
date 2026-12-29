"""Assemble or check an aggregate study snapshot. All outputs stay private."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
from tables import HERE, REQUIRED, SOURCES, recalculate, sha

SCHEMA = "mi-evidence/1"
PROJECT = HERE.parents[1]


def git(*args):
    if not (PROJECT / ".git").exists():
        return "unavailable"
    run = subprocess.run(
        ["git", "-C", str(PROJECT), *args], text=True, capture_output=True, check=False
    )
    return run.stdout.strip() if run.returncode == 0 else "unavailable"


def provenance():
    return {
        "python": platform.python_version(),
        "packages": {
            p: version(p)
            for p in (
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "statsmodels",
                "matplotlib",
                "openpyxl",
                "xlsxwriter",
            )
        },
        "audit_commit": git("rev-parse", "HEAD"),
        "audit_dirty": bool(git("status", "--porcelain", "--", "scripts/audit")),
        "analysis_tree_dirty": bool(git("status", "--porcelain", "--", "src")),
        "audit_files": {
            p.name: sha(p)
            for p in sorted(HERE.iterdir())
            if p.suffix in {".py", ".md", ".csv"}
        },
        "uv_lock": sha(PROJECT / "uv.lock"),
    }


def compare_legacy(tables, folder):
    """Compare the numerical sheets of two predecessor workbooks, preserving row order."""
    rows = []
    for name, header in [("Review", 0), ("Synthesis", 3)]:
        book = pd.read_excel(
            folder / f"BCI-{name}.xlsx", sheet_name=None, header=header
        )
        numerical = book.keys() - {"Decisions"}
        if len(numerical) != (24 if name == "Review" else 18):
            raise ValueError(f"Incomplete or unexpected legacy workbook: {name}")
        for tab, old in book.items():
            if tab == "Decisions":
                continue
            k = tab.removeprefix("Prior ") if name == "Review" else tab
            if k == "Calibration" and (name == "Synthesis" or tab.startswith("Prior ")):
                k = "Bar calibration"
            old.columns = old.columns.str.replace(" ", "_")
            pd.testing.assert_frame_equal(
                old, tables[k][old.columns], check_dtype=False, rtol=0, atol=1e-8
            )
            rows.append(
                {
                    "book": name,
                    "sheet": tab,
                    "table": k,
                    "rows": len(old),
                    "values": int(old.count().sum()),
                }
            )
    return rows


def payload(tables, records, legacy):
    doc = {
        "schema": SCHEMA,
        "inputs": records,
        "run": provenance(),
        "legacy_checks": legacy,
        "tables": {},
    }
    for name, (level, source, note) in SOURCES.items():
        df = tables[name]
        if {
            "person",
            "participant",
            "subject",
            "record",
            "name",
            "email",
            "patient",
            "code",
            "path",
            "day",
            "participant_id",
            "subject_id",
            "filename",
            "person_id",
        } & {str(c).casefold() for c in df.columns}:
            raise ValueError(f"Non-aggregate columns in {name}")
        doc["tables"][name] = {
            "evidence": level,
            "source": source,
            "definition": note,
            "rows": json.loads(
                df.to_json(orient="records", double_precision=15, force_ascii=False)
            ),
        }
    return doc


def encode(doc):
    return (
        json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    ).encode()


def read_snapshot(file):
    with ZipFile(file) as z:
        names = z.namelist()
        if len(set(names)) != len(names):
            raise ValueError("Ambiguous archive with duplicate entries")
        manifest = json.loads(z.read("manifest.json"))
        if (
            manifest.get("schema") != SCHEMA
            or "evidence.json" not in names
            or set(names) != set(manifest["files"]) | {"manifest.json"}
        ):
            raise ValueError("Incompatible or incomplete snapshot")
        for name, expected in manifest["files"].items():
            with z.open(name) as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError(f"Snapshot checksum mismatch in {name}")
        doc = json.loads(z.read("evidence.json"))
    if (
        doc.get("schema") != SCHEMA
        or set(doc["tables"]) != set(SOURCES)
        or not set(REQUIRED).issubset(doc["inputs"])
    ):
        raise ValueError("Incompatible snapshot")
    return doc


def frames(doc):
    return {k: pd.DataFrame(obj["rows"]) for k, obj in doc["tables"].items()}


def compare(snapshot, current):
    for name in REQUIRED:
        if current["inputs"][name]["sha256"] != snapshot["inputs"][name]["sha256"]:
            raise ValueError(f"Source changed: {name}")
    a, b = frames(snapshot), frames(current)
    for k in SOURCES:
        pd.testing.assert_frame_equal(a[k], b[k], check_dtype=False, atol=1e-8, rtol=0)


def excel(doc, tables, path):
    opts = {"options": {"strings_to_formulas": False, "strings_to_urls": False}}
    with pd.ExcelWriter(path, engine="xlsxwriter", engine_kwargs=opts) as x:
        book = x.book
        header = book.add_format(
            {
                "bold": True,
                "font_color": "white",
                "bg_color": "#12354B",
                "valign": "vcenter",
            }
        )
        body = book.add_format(
            {"text_wrap": True, "valign": "vcenter", "font_color": "#18384A"}
        )
        val = book.add_format({"num_format": "0.0000"})
        prob = book.add_format({"num_format": "[<0.0001]0.00E+00;0.0000"})
        index = book.add_worksheet("Index")
        index.hide_gridlines(2)
        index.freeze_panes(1, 1)
        index.set_tab_color("#00816F")
        index.write_row(
            0, 0, ["Table", "Evidence", "Rows", "Inputs", "Interpretation"], header
        )
        for j, width in enumerate([30, 17, 9, 46, 70]):
            index.set_column(j, j, width)
        extra = {
            "Inputs": pd.DataFrame.from_dict(doc["inputs"], orient="index")
            .rename_axis("file")
            .reset_index()
        }
        if doc["legacy_checks"]:
            extra["Previous reports"] = pd.DataFrame(doc["legacy_checks"])
        for i, (k, df) in enumerate({**tables, **extra}.items(), 1):
            note = doc["tables"].get(k)
            index.set_row(i, 42)
            index.write_url(i, 0, f"internal:'{k}'!A1", string=k)
            index.write(i, 1, note["evidence"] if note else "audit", body)
            index.write(i, 2, len(df))
            if note:
                index.write(i, 3, note["source"], body)
                index.write(i, 4, note["definition"], body)
            df.to_excel(x, sheet_name=k, index=False)
            sh = x.sheets[k]
            sh.hide_gridlines(2)
            sh.freeze_panes(1, 2)
            sh.set_row(0, 25)
            sh.autofilter(0, 0, len(df), len(df.columns) - 1)
            sh.set_tab_color(
                "#167969"
                if note and note["evidence"] in ("scores", "predictions")
                else "#336A93"
            )
            for j, c in enumerate(df):
                width = max(
                    14,
                    len(c) + 4,
                    min(70, max((len(str(v)) for v in df[c]), default=0) + 2),
                )
                fmt = (
                    prob
                    if c in ("p", "p_holm", "p_wide")
                    else val
                    if pd.api.types.is_float_dtype(df[c])
                    else None
                )
                sh.set_column(j, j, width, fmt)
                sh.write(0, j, c, header)
            sh.write_url(0, len(df.columns) + 1, "internal:Index!A1", string="Index")
        index.autofilter(0, 0, len(tables) + len(extra), 4)


def publish(doc, out, mode):
    from figures import render

    tables = frames(doc)
    out.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out) as temp:
        stage = Path(temp)
        (stage / "evidence.json").write_bytes(encode(doc))
        excel(doc, tables, stage / "Evidence.xlsx")
        for path in (HERE / "README.md", HERE / "studies.csv"):
            (stage / path.name).write_bytes(path.read_bytes())
        render(tables, doc, stage)
        manifest = {
            "schema": SCHEMA,
            "mode": mode,
            "renderer": provenance(),
            "files": {
                p.relative_to(stage).as_posix(): sha(p)
                for p in sorted(stage.rglob("*"))
                if p.is_file()
            },
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        with ZipFile(stage / "MI-evidence.zip", "w", compression=ZIP_DEFLATED) as z:
            for name in [*manifest["files"], "manifest.json"]:
                z.write(stage / name, name)
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
        dest = out / stamp
        dest.mkdir()
        for f in stage.iterdir():
            f.rename(dest / f.name)
    print(dest / "MI-evidence.zip")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", type=Path, help="Folder containing the archived results"
    )
    parser.add_argument(
        "--snapshot",
        type=Path,
        help="Render a private MI-evidence.zip, or verify it with --inputs",
    )
    parser.add_argument(
        "--legacy",
        type=Path,
        help="Optional folder with BCI-Review.xlsx and BCI-Synthesis.xlsx",
    )
    parser.add_argument("--output", type=Path, default=PROJECT / "results/evidence")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to enable the historical source checks.")
    saved = read_snapshot(args.snapshot) if args.snapshot else None
    if saved and not args.inputs:
        if args.legacy:
            parser.error("--legacy requires source reconstruction")
        doc = saved
        mode = "render only"
    else:
        root = (args.inputs or PROJECT / "results").resolve()
        t, sources = recalculate(root, saved["inputs"] if saved else None)
        legacy = compare_legacy(t, args.legacy) if args.legacy else []
        doc = payload(t, sources, legacy)
        mode = "recomputed from exports"
        if saved:
            compare(saved, doc)
            mode = "recomputed and compared with snapshot"
    print(mode, len(doc["tables"]), "tables", flush=True)
    publish(doc, args.output, mode)


if __name__ == "__main__":
    main()
