"""One private, indexed workbook. Stream the large parameter sweeps one row at a time."""

import csv
import hashlib
from io import TextIOWrapper
from zipfile import ZipFile

import xlsxwriter

SECTIONS = {
    "report": ("R", "Replication and transfer"),
    "transfer": ("T", "Stieger · native transfer"),
    "mechanisms": ("M", "Stieger · ablations and calibration"),
    "s3-s5": ("S", "Stieger · replay and physiology"),
    "overnight": ("L", "Stieger · longitudinal study"),
    "profiles": ("P", "Stieger · early profiles"),
    "full": ("F", "Stieger · initial screening"),
}
GUIDE = {
    "Q1 · Generalization": "E estimates, R transfer_statistics and R transfer. The template uses seven common sensors. The diagonal is leave-one-person-out.",
    "Q2 · Physiology": "R statistics. beta_removed is the full bank minus the reduced bank. beta_performance relates training C3/C4 to test broadband accuracy.",
    "Spatial control": "E estimates. Correlate day 1 beta lateralization with external day 2 BACC. delta_rho is central minus posterior, paired by participant.",
    "Q3 · Cursor": "E stages uses separate S1–3 and S3–5 changes if the retrospective Stieger sessions are available. S1 precedes a study break.",
    "Timing control": "R native statistics and E estimates. Native Stieger uses all available S1–4 training days of other people and S5 testing.",
    "Personalization": "E estimates. The hybrid is an equal average of personal and external scores. Compare both baselines on the same trials.",
    "Stieger": "S1–5 development only. Results from overlapping samples and earlier pipelines are dependent. S6–11 and MI-12 are excluded.",
    "Dataset codes": "bnci2a and bnci2b are BCI Competition IV 2a and 2b. The two 2b conditions reuse people. Match IDs only within a dataset.",
    "BACC and AUC": "Balanced accuracy averages hand recalls. AUC measures ranking. Both use a 0–100 scale in replication. Chance is 50%.",
    "Effects": "pp = percentage points. rho = Spearman correlation. r = Pearson correlation. dB = 10 log10(active power / baseline power).",
    "Intervals": "lo and hi are pointwise 95% limits. Joint intervals resample donors and recipients. Fixed intervals condition on fitted directions.",
    "Tests": "p_holm adjusts within the named family. Blank cells indicate unavailable or untested quantities. No pooling across sites.",
    "Privacy": "Contains pseudonymous records. Keep private. Source hashes refer to the input archives. Use original CSVs for exact text and precision.",
}
WIDE = {
    "contrast",
    "dataset",
    "family",
    "method",
    "model",
    "representation",
    "status",
    "reason",
    "predictor",
    "metric",
}
DECIMAL = {"lo", "hi", "estimate", "rho", "bacc", "auc", "se", "right", "left"}
NAVY = "#132E40"
TEAL = "#006C66"


def write(path, study, *, guide=GUIDE, shortcuts=None):
    options = {
        "constant_memory": True,
        "strings_to_numbers": True,
        "strings_to_formulas": False,
        "strings_to_urls": False,
    }
    with xlsxwriter.Workbook(path, options) as book:
        book.set_properties({"title": "Motor imagery EEG | Study results"})
        index = book.add_worksheet("Index")
        info = book.add_worksheet("Guide")
        header = book.add_format(
            {"bold": True, "font_color": "white", "bg_color": NAVY, "valign": "vcenter"}
        )
        label = book.add_format({"bold": True, "font_color": TEAL, "valign": "vcenter"})
        body = book.add_format({"text_wrap": True, "valign": "vcenter"})
        number = book.add_format({"num_format": "0.0000"})
        small = book.add_format({"num_format": "0.00000E+00"})
        info.set_column(0, 0, 26)
        info.set_column(1, 1, 99)
        info.write_url("A1", "internal:Index!A1", string="Back to index")
        info.write("B1", "Reading the estimates", header)
        for i, (k, v) in enumerate(guide.items(), 1):
            info.set_row(i, 45)
            info.write(i, 0, k, label)
            info.write(i, 1, v, body)
        catalog = []

        def table(name, section, source, fields, rows):
            ws = book.add_worksheet(name)
            ws.set_tab_color(TEAL if name[0] in "ERA" else "#658292")
            ws.write_url("A1", "internal:Index!A1", string="Back to index")
            ws.write_string("B1", section, label)
            ws.write_row(1, 0, fields, header)
            ws.set_row(1, 23)
            ws.freeze_panes(2, 1)
            for j, key in enumerate(fields):
                width = max(34 if key in WIDE else 17, len(key) + 4)
                fmt = None
                if key in ("sha256", "commit", "channels"):
                    width = 68
                if key in ("p", "p_holm", "p_raw"):
                    fmt = small
                elif key in DECIMAL or key.endswith(
                    ("_bacc", "_auc", "_db", "_pct", "_pp")
                ):
                    fmt = number
                ws.set_column(j, j, width, fmt)
            n = 0
            for n, row in enumerate(rows, 1):
                ws.write_row(n + 1, 0, row)
            if n:
                ws.autofilter(1, 0, n + 1, len(fields) - 1)
            level = (
                "Individual"
                if "participant" in fields or "person" in fields
                else "Summary"
            )
            catalog.append((name, section, level, n, source))

        derived = (
            list(study.practice.items())
            if study.practice
            else [
                ("E estimates", study.tables["estimates"]),
                ("E stages", study.tables.get("stages", [])),
                ("E sources", study.sources),
                *[("A " + k, v) for k, v in (study.audit or {}).items()],
            ]
        )
        for key, rows in derived:
            if not rows:
                continue
            fields = list(dict.fromkeys(k for row in rows for k in row))
            table(
                key,
                "Cue audit" if key.startswith("A ") and not study.practice else "Study",
                "Derived" if key != "E sources" else "Archive inventory",
                fields,
                ([row.get(k) for k in fields] for row in rows),
            )
        # Multiple studies embed identical tables. Keep every source link, but
        # put identical CSVs on a single sheet so edits cannot diverge.
        seen = {}
        for archive, (code, section) in SECTIONS.items():
            if archive not in study.archives:
                continue
            with ZipFile(study.archives[archive]) as z:
                for source in sorted(z.namelist()):
                    if not source.endswith(".csv"):
                        continue
                    origin = f"{archive}.zip / {source}"
                    with z.open(source) as stream:
                        checksum = hashlib.file_digest(stream, "sha256").digest()
                    if checksum in seen:
                        tab, _, level, count, _ = seen[checksum]
                        catalog.append((tab, section, level, count, origin))
                        continue
                    key = (
                        source[:-4]
                        .replace("stieger/transfer_", "native ")
                        .replace("stieger/", "S ")
                    )
                    with z.open(source) as stream:
                        reader = csv.reader(TextIOWrapper(stream, encoding="utf-8-sig"))
                        fields = next(reader)
                        table(
                            code + " " + key,
                            section,
                            origin,
                            fields,
                            reader,
                        )
                    seen[checksum] = catalog[-1]
        index.set_column(0, 0, 32)
        index.set_column(1, 1, 40)
        index.set_column(2, 3, 16)
        index.set_column(4, 4, 52)
        index.set_row(0, 28)
        index.write_url("A1", "internal:Guide!A1", string="Reading guide and units")
        index.write("B1", "Motor imagery EEG   /   Private study tables", label)
        shortcuts = shortcuts or [
            (
                "Q1   Cross-dataset decoding",
                "R transfer_statistics",
                "Seven shared electrodes",
            ),
            ("Q2   Motor physiology", "R statistics", "Individual models"),
            ("Q3   Cursor changes", "E stages", "Stieger paired changes")
            if study.tables.get("stages")
            else ("Q3   Cue control", "R native statistics", "Stieger full montage"),
            ("Additional comparisons", "E estimates", "Spatial and paired effects"),
            ("Cue audit", "A statistics", "Order and timing controls"),
        ]
        for row, (question, tab, topic) in enumerate(shortcuts, 1):
            if book.get_worksheet_by_name(tab):
                index.write_url(row, 0, f"internal:'{tab}'!A1", string=question)
                index.write(row, 1, topic)
        start = len(shortcuts) + 1
        index.write_row(
            start, 0, ["Open table", "Analysis", "Level", "Rows", "Source"], header
        )
        index.freeze_panes(start + 1, 1)
        index.set_row(start, 22)
        for i, (name, *rest) in enumerate(
            sorted(catalog, key=lambda entry: entry[2] == "Individual"), start + 1
        ):
            index.write_url(i, 0, f"internal:'{name}'!A1", string=name)
            index.write_row(i, 1, rest)
        index.autofilter(start, 0, len(catalog) + start, 4)
