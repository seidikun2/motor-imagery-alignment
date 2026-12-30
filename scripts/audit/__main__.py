"""Assemble or check a private study snapshot. All outputs stay private."""

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
import window_evidence as windows
from measurements import DETAIL, DIAGNOSTIC
from openpyxl import load_workbook
from questions import REVIEW, analysis_id, review
from tables import HERE, REQUIRED, SOURCES, recalculate, sha

SCHEMA = "mi-evidence/1"
CURRENT = "mi-evidence/2"


def registry(names):
    if "Visits detail" not in names:
        return SOURCES
    optional = DIAGNOSTIC if "Diagnostic PCA" in names else {}
    if "W Comparisons" in names:
        optional = {**optional, **windows.WINDOWS}
    return {**REVIEW, **DETAIL, **optional, **SOURCES}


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
        "window_plan": sha(PROJECT / "src/mi_alignment/comparison/window_plan.py"),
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


def serialize(name, frame, register):
    level, source, note = register[name]
    return {
        "evidence": level,
        "source": source,
        "definition": note,
        "rows": json.loads(
            frame.to_json(orient="records", double_precision=15, force_ascii=False)
        ),
    }


def attach_windows(doc, path):
    if doc["schema"] != CURRENT or windows.FILE in doc["inputs"]:
        raise ValueError("Use a version 2 snapshot without window results")
    additions, digest = windows.read_windows(path)
    doc["parent_analysis_id"] = doc["analysis_id"]
    doc["inputs"][windows.FILE] = digest
    doc["windows_audit"] = provenance()
    additions.update(review({**frames(doc), **additions}))
    for name, df in additions.items():
        doc["tables"][name] = serialize(name, df, {**windows.WINDOWS, **REVIEW})
    doc["analysis_id"] = analysis_id(doc)


def payload(tables, records, legacy):
    register = registry(tables)
    expanded = register is not SOURCES
    if expanded:
        tables = {**tables, **review(tables)}
    if set(tables) != set(register):
        raise ValueError("Unregistered table or missing evidence")
    doc = {
        "schema": CURRENT if expanded else SCHEMA,
        "inputs": records,
        "run": provenance(),
        "legacy_checks": legacy,
        "tables": {},
    }
    for name in register:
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
            raise ValueError(f"Identifying columns in {name}")
        doc["tables"][name] = serialize(name, df, register)
    if expanded:
        doc["analysis_id"] = analysis_id(doc)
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
            manifest.get("schema") not in {SCHEMA, CURRENT}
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
        doc.get("schema") != manifest["schema"]
        or set(doc["tables"]) != set(registry(doc["tables"]))
        or (doc["schema"] == CURRENT) != ("Visits detail" in doc["tables"])
        or not set(REQUIRED).issubset(doc["inputs"])
    ):
        raise ValueError("Incompatible snapshot")
    if doc["schema"] == CURRENT:
        required = {"evidence.json", "README.md", "Evidence.xlsx", "studies.csv"}
        if not required.issubset(names):
            raise ValueError("Missing study evidence or documentation")
        if ("Diagnostic PCA" in doc["tables"]) != ("variance.csv" in doc["inputs"]):
            raise ValueError("Inconsistent diagnostic input")
        if manifest.get("analysis_id") != doc.get("analysis_id") or doc.get(
            "analysis_id"
        ) != analysis_id(doc):
            raise ValueError("Changed analysis data or review rules")
        data = frames(doc)
        if ("W Comparisons" in data) != (windows.FILE in doc["inputs"]):
            raise ValueError("Inconsistent window input")
        if "W Comparisons" in data:
            for name in windows.NOTES:
                windows.check_schema(
                    name, data["W " + name].drop(columns="p_workbook", errors="ignore")
                )
            windows.check_values(data)
        for name, expected in review(data).items():
            pd.testing.assert_frame_equal(
                expected, data[name], check_dtype=False, atol=1e-12, rtol=0
            )
    return doc


def frames(doc):
    return {k: pd.DataFrame(obj["rows"]) for k, obj in doc["tables"].items()}


def compare(snapshot, current):
    expected = REQUIRED + (
        ("variance.csv",) if "Diagnostic PCA" in snapshot["tables"] else ()
    )
    if windows.FILE in snapshot["inputs"]:
        expected += (windows.FILE,)
    for name in expected:
        if current["inputs"][name]["sha256"] != snapshot["inputs"][name]["sha256"]:
            raise ValueError(f"Source changed: {name}")
    a, b = frames(snapshot), frames(current)
    for k in snapshot["tables"]:
        pd.testing.assert_frame_equal(a[k], b[k], check_dtype=False, atol=1e-8, rtol=0)


def workbook_sources(doc):
    sources = {
        "Inputs": pd.DataFrame.from_dict(doc["inputs"], orient="index")
        .rename_axis("file")
        .reset_index()
    }
    if doc["legacy_checks"]:
        sources["Previous reports"] = pd.DataFrame(doc["legacy_checks"])
    return sources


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
        precise = book.add_format({"num_format": "0.000000E+00"})
        index = book.add_worksheet("Index")
        index.hide_gridlines(2)
        index.freeze_panes(1, 1)
        index.set_tab_color("#00816F")
        if "analysis_id" in doc:
            index.write("G1", "Analysis SHA-256", header)
            index.set_column("G:G", 72)
            index.write("G2", doc["analysis_id"])
            index.write(
                "G4",
                "Private. Series codes apply only within their source table.",
                body,
            )
            index.write(
                "G5", "Evidence links → source column jumps to the tested row.", body
            )
        index.write_row(
            0, 0, ["Table", "Evidence", "Rows", "Inputs", "Interpretation"], header
        )
        for j, width in enumerate([30, 17, 9, 46, 70]):
            index.set_column(j, j, width)
        extra = workbook_sources(doc)
        for row, (label, value) in enumerate(doc.get("versions", {}).items()):
            index.write(6 + row * 3, 6, label, header)
            index.write(7 + row * 3, 6, value)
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
                    if c in ("p", "p_holm", "p_wide", "p_workbook")
                    else precise
                    if k == "Waveforms" and c in ("median", "q25", "q75")
                    else val
                    if pd.api.types.is_float_dtype(df[c])
                    else None
                )
                sh.set_column(j, j, width, fmt)
                sh.write(0, j, c, header)
            sh.write_url(0, len(df.columns) + 1, "internal:Index!A1", string="Index")
            if k == "Evidence links":
                for pos, r in enumerate(df.itertuples(), 1):
                    sh.write_url(
                        pos,
                        df.columns.get_loc("source"),
                        f"internal:'{r.source}'!A{r.excel_row}",
                        string=r.source,
                    )
            if k == "Questions":
                sh.set_column(1, 5, 48, body)
                for pos in range(1, len(df) + 1):
                    sh.set_row(pos, 110)
        index.autofilter(0, 0, len(tables) + len(extra), 4)


def publish(doc, out, mode, *, pdf=True):

    tables = frames(doc)
    out.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out) as temp:
        stage = Path(temp)
        (stage / "evidence.json").write_bytes(encode(doc))
        excel(doc, tables, stage / "Evidence.xlsx")
        for path in (HERE / "README.md", HERE / "studies.csv"):
            (stage / path.name).write_bytes(path.read_bytes())
        if pdf:
            if doc["schema"] == CURRENT:
                from report import render
            else:
                from figures import render
            render(tables, doc, stage)
        manifest = {
            "schema": doc["schema"],
            "mode": mode,
            "analysis_id": doc.get("analysis_id"),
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


def reviewed_sheets(book, doc):
    """Check navigation and source provenance in the combined workbook."""
    tabs = dict(doc["tables"])
    for name, df in workbook_sources(doc).items():
        tabs[name] = {
            "rows": df.astype(object).where(df.notna(), None).to_dict("records")
        }
    index = book["Index"]
    if book.sheetnames != ["Index", *tabs] or index.max_row != len(tabs) + 1:
        raise ValueError("Unexpected review worksheets")
    for i, pair in enumerate(doc["versions"].items()):
        if (index.cell(7 + 3 * i, 7).value, index.cell(8 + 3 * i, 7).value) != pair:
            raise ValueError("Source version differs")

    def link(cell, location):
        if (
            not cell.hyperlink
            or cell.hyperlink.location != location
            or cell.hyperlink.target
        ):
            raise ValueError(
                f"Unexpected link at {cell.parent.title} {cell.coordinate}"
            )

    for row, (name, meta) in enumerate(tabs.items(), 2):
        records = meta["rows"]
        values = [
            name,
            meta.get("evidence", "audit"),
            len(records),
            meta.get("source"),
            meta.get("definition"),
        ]
        if [index.cell(row, j).value for j in range(1, 6)] != values:
            raise ValueError(f"Index differs for {name}")
        link(index.cell(row, 1), f"'{name}'!A1")
        sh = book[name]
        if sh.max_column != len(records[0]) + 2:
            raise ValueError(f"Unexpected column in {name}")
        link(sh.cell(1, sh.max_column), "Index!A1")
        if name == "Evidence links":
            col = list(records[0]).index("source") + 1
            for i, record in enumerate(records, 2):
                link(sh.cell(i, col), f"'{record['source']}'!A{record['excel_row']}")
    return tabs


def check_workbook(archive, doc):
    """Verify the published cell values using a reader separate from the writer."""
    if archive.suffix == ".xlsx":
        book = load_workbook(archive)
    else:
        with ZipFile(archive) as bundle:
            book = load_workbook(BytesIO(bundle.read("Evidence.xlsx")), read_only=True)
    try:
        if book["Index"]["G2"].value != doc["analysis_id"]:
            raise ValueError("Workbook version differs")
        sheets = reviewed_sheets(book, doc) if "versions" in doc else doc["tables"]
        for name, meta in sheets.items():
            sheet = book[name]
            expected = meta["rows"]
            if not expected:
                raise ValueError(f"No observations in {name}")
            fields = list(expected[0])
            rows = sheet.iter_rows(max_col=len(fields), values_only=True)
            if tuple(fields) != next(rows):
                raise ValueError(f"Workbook columns differ in {name}")
            for i, (record, row) in enumerate(zip(expected, rows, strict=True), 2):
                for key, actual in zip(fields, row, strict=True):
                    value = record[key]
                    if isinstance(value, float) and isinstance(actual, (float, int)):
                        same = math.isclose(
                            value,
                            actual,
                            rel_tol=1e-14,
                            abs_tol=1e-14 if name == "Waveforms" else 1e-8,
                        )
                    else:
                        same = value == actual or (value == "" and actual is None)
                    if not same:
                        raise ValueError(
                            f"Workbook mismatch at {name}, row {i}, field {key}"
                        )
    finally:
        book.close()


def blind_input(doc):
    """Give another analyst the measurement plan and data before showing our answers."""
    plan = [
        {k: r[k] for k in ("question", "objective", "focus")}
        for r in doc["tables"]["Questions"]["rows"]
    ]
    links = [
        {
            k: r[k]
            for k in (
                "question",
                "measure",
                "dataset",
                "unit",
                "source",
                "field",
                "filters",
            )
        }
        for r in doc["tables"]["Evidence links"]["rows"]
    ]
    return {
        "analysis_id": doc["analysis_id"],
        "questions": plan,
        "comparisons": links,
        "tables": {k: v for k, v in doc["tables"].items() if k not in REVIEW},
    }


def study_review(root, *, check=False):
    """Build a private numerical index while preserving the original study archives."""
    import consolidate

    history = read_snapshot(root / "history.zip")
    if history["schema"] != CURRENT or "W Comparisons" not in history["tables"]:
        raise ValueError(
            "The MI9-2 history including the window experiment is required"
        )
    check_workbook(root / "history.zip", history)
    v, w = consolidate.read_validation(root)
    packet = consolidate.blind_record(root, blind_input(history), v, w)
    data = encode(packet)
    identifier = hashlib.sha256(data).hexdigest()
    merged = {
        "analysis_id": identifier,
        "tables": consolidate.study_tables(history, packet),
        "versions": {
            "MI9-2 history": history["analysis_id"],
            "Validation-v1": w["source_analysis"],
            "Waveform diagnostic script": w["diagnostic_sha256"],
        },
        "legacy_checks": history["legacy_checks"],
        "inputs": {
            **{
                k: {"sha256": digest, "use": "review"}
                for k, digest in packet["inputs"].items()
            },
            **history["inputs"],
        },
    }
    measurements = root / "measurements.json"
    workbook = root / "Review.xlsx"
    if workbook.exists() and not measurements.exists():
        raise ValueError(
            "Existing workbook without its review packet. Use a fresh folder."
        )
    if measurements.exists() and measurements.read_bytes() != data:
        raise ValueError("Different measurement packet. Use a separate review folder.")
    if check:
        if not measurements.exists():
            raise ValueError("Missing review packet")
        check_workbook(workbook, merged)
    else:
        with TemporaryDirectory(dir=root) as temp:
            stage = Path(temp)
            (stage / measurements.name).write_bytes(data)
            path = stage / workbook.name
            excel(merged, frames(merged), path)
            check_workbook(path, merged)
            path.replace(workbook)
            (stage / measurements.name).replace(measurements)
    print("Review", identifier, len(merged["tables"]), "tables verified")


def local_spectrum(inputs, path, *, serialized=False):
    from variance import validate_diagnostic

    frame = validate_diagnostic(path)
    inputs["variance.csv"] = {"sha256": sha(path), "use": "calculation"}
    if not serialized:
        return {"Diagnostic PCA": frame}
    level, source, note = DIAGNOSTIC["Diagnostic PCA"]
    return {
        "Diagnostic PCA": {
            "evidence": level,
            "source": source,
            "definition": note,
            "rows": json.loads(frame.to_json(orient="records", double_precision=15)),
        }
    }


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
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify a saved package and its review rows without rendering",
    )
    parser.add_argument(
        "--blind",
        type=Path,
        help="Write a private reviewer JSON without the narrative or reviewed decisions",
    )
    parser.add_argument(
        "--no-pdf",
        action="store_true",
        help="Export the evidence and index independently of the report",
    )
    parser.add_argument(
        "--spectrum",
        type=Path,
        help="Optional training spectrum exported by variance.py",
    )
    parser.add_argument(
        "--windows",
        type=Path,
        help="Attach a complete six-task windows workbook to the study",
    )
    parser.add_argument(
        "--review",
        type=Path,
        help="Combine MI9-2, validation-v1 and waveform review in DIR",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to enable the historical source checks.")
    if args.review:
        if any(
            [
                args.inputs,
                args.snapshot,
                args.windows,
                args.blind,
                args.spectrum,
                args.legacy,
                args.no_pdf,
                args.output != PROJECT / "results/evidence",
            ]
        ):
            parser.error("--review DIR can only be combined with --check")
        return study_review(args.review, check=args.check)
    saved = read_snapshot(args.snapshot) if args.snapshot else None
    if args.check or args.blind:
        if not saved or args.inputs or args.spectrum or args.legacy or args.windows:
            parser.error(
                "--check and --blind require --snapshot without analysis inputs"
            )
        if saved["schema"] == CURRENT:
            check_workbook(args.snapshot, saved)
        if args.blind:
            if saved["schema"] != CURRENT:
                parser.error("Blind review requires a version 2 snapshot")
            args.blind.parent.mkdir(parents=True, exist_ok=True)
            with args.blind.open("xb") as out:
                out.write(encode(blind_input(saved)))
        print(saved.get("analysis_id", SCHEMA), len(saved["tables"]), "tables verified")
        return
    if saved and not args.inputs:
        if args.legacy:
            parser.error("--legacy requires source reconstruction")
        doc = saved
        mode = "render only"
    else:
        root = (args.inputs or PROJECT / "results").resolve()
        t, sources = recalculate(root, saved["inputs"] if saved else None)
        legacy = compare_legacy(t, args.legacy) if args.legacy else []
        if saved and "Diagnostic PCA" in saved["tables"]:
            if not args.spectrum:
                parser.error("Include the original --spectrum CSV for comparison")
            t.update(local_spectrum(sources, args.spectrum))
        doc = payload(t, sources, legacy)
        mode = "recomputed from exports"
        if saved:
            if windows.FILE in saved["inputs"]:
                if not args.windows:
                    parser.error(
                        "Include the original --windows workbook for comparison"
                    )
                attach_windows(doc, args.windows)
            compare(saved, doc)
            mode = "recomputed and compared with snapshot"
    if args.spectrum and "Diagnostic PCA" not in doc["tables"]:
        if doc["schema"] != CURRENT:
            parser.error("Local spectra require a version 2 snapshot or --inputs")
        doc["parent_analysis_id"] = doc["analysis_id"]
        doc["tables"].update(
            local_spectrum(doc["inputs"], args.spectrum, serialized=True)
        )
        doc["analysis_id"] = analysis_id(doc)
        mode += " with local spectrum"
    elif args.spectrum and saved and not args.inputs:
        parser.error(
            "Use the original snapshot without local diagnostics to add a new spectrum"
        )
    if args.windows and not (saved and args.inputs and windows.FILE in saved["inputs"]):
        attach_windows(doc, args.windows)
        mode += " with audited aggregate windows"
    print(mode, len(doc["tables"]), "tables", doc.get("analysis_id", ""), flush=True)
    publish(doc, args.output, mode, pdf=not args.no_pdf)


if __name__ == "__main__":
    main()
