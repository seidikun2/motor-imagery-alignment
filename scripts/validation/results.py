"""One aggregate bundle and a separate local ledger of held-out predictions."""

import gzip
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from statistics_eeg import summaries

from mi_alignment.comparison import cache

HERE = Path(__file__).parent
PLAN = {
    "decoding": "Q4 Q8",
    "preprocessing": "Q4",
    "controls": "Q4 Q8",
    "power": "Q3",
    "timing": "Q8",
    "transfer": "Q5",
    "donors": "Q1 Q2 Q6 Q7",
    "pretraining": "Q1 Q2 Q9",
    "first_block": "Q3 Q4",
    "within_person": "Q3 Q4",
}


def tables(rows, records, counts, issues):
    coverage, quality, status = [], [], []
    for site, events in counts.items():
        inputs = [r for r in records if r["dataset"] == site]
        selected = [r for r in rows if r["dataset"] == site and r["sample"] == "all"]
        coverage.append(
            {
                "dataset": site,
                "found": len(inputs),
                "checked": sum(r["status"] == "checked" for r in inputs),
                "people": len({r["person"] for r in selected}),
                "visits": len({(r["person"], r["day"]) for r in selected}),
                "side_tests": sum(
                    r["test_n"] for r in selected if r["kind"] != "phase"
                ),
                "phase_pairs": sum(
                    r["test_n"] for r in selected if r["kind"] == "phase"
                ),
                "cue_triples": sum(len(r.get("cue_ids", [])) for r in selected),
                "cb_visits": sum(
                    "cb_random" in r["scores"] and "cb" in r["scores"] for r in selected
                ),
                "features_reused": events["reused"],
                "embeddings_reused": events["cb_reused"],
            }
        )
        for field in (
            "status",
            "native",
            "header",
            "channels",
            "timing",
            "gain",
            "feedback",
            "muscle_report",
        ):
            cnt = Counter(r[field] for r in inputs if field in r)
            status.extend(
                {"dataset": site, "field": field, "value": k, "blocks": v}
                for k, v in sorted(cnt.items())
            )
        for code, n in events.items():
            if code not in ("reused", "cb_reused"):
                status.append(
                    {"dataset": site, "field": "model", "value": code, "blocks": n}
                )
        fields = {
            k for r in inputs for k, v in r.items() if isinstance(v, (int, float))
        } - {"day"}
        for k in sorted(fields):
            x = [r[k] for r in inputs if r.get(k) is not None]
            q25, median, q75 = np.percentile(x, [25, 50, 75])
            total = (
                sum(x)
                if k.endswith(
                    (
                        "_retained",
                        "_above_200",
                        "_invalid",
                        "_duplicates",
                        "_screened_out",
                        "_trials",
                        "_extrema",
                    )
                )
                or k
                in (
                    "raw_cues",
                    "trials",
                    "repaired",
                    "samples_at_limits",
                    "samples_outside_limits",
                )
                else None
            )
            quality.append(
                {
                    "dataset": site,
                    "measure": k,
                    "blocks": len(x),
                    "total": total,
                    "median": median,
                    "q25": q25,
                    "q75": q75,
                }
            )
    stats = summaries(rows)
    for name in ("effects", "associations"):
        for r in stats[name]:
            r["questions"] = PLAN[r["family"]]
    return {
        k: pd.DataFrame(v)
        for k, v in dict(
            coverage=coverage, status=status, quality=quality, **stats, issues=issues
        ).items()
        if v
    }


def workbook(file, data):
    with pd.ExcelWriter(
        file,
        engine="xlsxwriter",
        engine_kwargs={
            "options": {"strings_to_urls": False, "strings_to_formulas": False}
        },
    ) as writer:
        header = writer.book.add_format(
            {"bold": 1, "font_color": "white", "bg_color": "#13344B"}
        )
        number = writer.book.add_format({"num_format": "0.0000"})
        probability = writer.book.add_format({"num_format": "[<0.0001]0.00E+00;0.0000"})
        for name, frame in data.items():
            frame.to_excel(writer, sheet_name=name, index=False)
            sh = writer.sheets[name]
            sh.freeze_panes(1, 2)
            sh.autofilter(0, 0, len(frame), len(frame.columns) - 1)
            sh.set_row(0, 22)
            sh.hide_gridlines(2)
            for i, (k, v) in enumerate(frame.items()):
                fmt = (
                    probability
                    if k in ("p", "p_holm")
                    else number
                    if v.dtype.kind == "f"
                    else None
                )
                sh.set_column(
                    i,
                    i,
                    min(
                        70,
                        max(
                            14,
                            len(k) + 4,
                            int(v.astype(str).str.len().fillna(0).max()) + 2,
                        ),
                    ),
                    fmt,
                )
                sh.write(0, i, k, header)


def encode(obj):
    return json.dumps(
        obj,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        default=lambda v: v.item(),
        separators=(",", ":"),
    ).encode()


def publish(root, rows, records, counts, issues, identity, questions):
    from visuals import render

    print("Checking predictions and computing participant-level contrasts", flush=True)
    data = tables(rows, records, counts, issues)
    data["questions"] = questions
    coverage = data["coverage"]
    print(coverage.to_string(index=False), flush=True)
    archive(root, data, identity, rows, records, render)
    missing = []
    for site in identity["tasks"]:
        if site.startswith("mi12_"):
            for kind in ("side", "phase"):
                if not any(
                    r["dataset"] == site and r["sample"] == "all" and r["kind"] == kind
                    for r in rows
                ):
                    missing.append(site + " " + kind)
    if any(not s.startswith("mi12_") for s in identity["tasks"]) and not any(
        r["kind"] == "public" for r in rows
    ):
        missing.append("public data")
    if missing:
        print(
            "Incomplete analysis. Check coverage, status and issues for "
            + ", ".join(missing),
            flush=True,
        )
        return 2
    if (
        "cbramod" in identity["models"]
        and not coverage.cb_visits.sum()
        and any(r["kind"] == "public" for r in rows)
    ):
        print(
            "CBraMod unavailable. See issues. Conventional comparisons are retained.",
            flush=True,
        )
    return 0


def archive(
    root,
    data,
    identity,
    rows,
    records,
    render,
    *,
    stem="validation",
    pipeline="validation-v2",
    scope="Q1–Q9",
    methods="README.md",
):
    """Save reproducible outputs and keep trial-level records outside the ZIP."""
    # Runtime measurements and cache hits do not change the scientific identifier.
    payload = encode(
        {
            "run": identity,
            "blocks": rows,
            "inputs": [
                {k: v for k, v in r.items() if k != "ms_per_trial"} for r in records
            ],
        }
    )
    from hashlib import sha256

    identifier = sha256(payload).hexdigest()
    directory = root / f"{stem}.parts"
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
    with TemporaryDirectory(dir=directory) as tmp:
        folder = Path(tmp)
        local = folder / "ledger.json.gz"
        with gzip.open(local, "wb") as file:
            file.write(payload)
        local.replace(directory / f"private-{identifier[:12]}.json.gz")
        data["run"] = pd.DataFrame(
            [
                {
                    "analysis_id": identifier,
                    "question_scope": scope,
                    "pipeline": pipeline,
                }
            ]
        )
        workbook(folder / "Results.xlsx", data)
        numerical = {
            k: json.loads(v.to_json(orient="records", double_precision=15))
            for k, v in data.items()
        }
        (folder / "tables.json").write_bytes(encode(numerical))
        (folder / "Methods.md").write_bytes((HERE / methods).read_bytes())
        render(folder, data, identifier)
        manifest = dict(
            analysis_id=identifier,
            **identity,
            files={p.name: cache.sha(p) for p in sorted(folder.iterdir())},
        )
        (folder / "manifest.json").write_bytes(encode(manifest))
        dest = root / f"{stem}-{stamp}.zip"
        file = folder / "archive.zip"
        with ZipFile(file, "x", compression=ZIP_DEFLATED) as z:
            for name in [*manifest["files"], "manifest.json"]:
                z.write(folder / name, name)
        with ZipFile(file) as z:
            if z.testzip() is not None:
                raise ValueError("Invalid archive")
        file.replace(dest)
    print(f"Study results: {dest}", flush=True)
    print(f"Private ledger stays in {directory}.", flush=True)
    return dest
