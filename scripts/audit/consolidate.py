"""Reconcile the MI9 history, validation-v1 and its separate waveform audit."""

import hashlib
import json
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
from questions import decision, validation_questions
from tables import sha
from window_evidence import adjusted

SOURCES = ("followup.zip", "history.zip", "validation.zip")
ORIGINAL = {
    "original_r": "waveform_r",
    "original_early_r": "early_waveform_r",
    "original_rms_ratio": "native_cache_rms_ratio",
}
DETAIL = {
    "coverage": "People, eligible visits and held-out trials. Keep overlapping tasks separate.",
    "status": "Input checks and exclusions. Read with coverage.",
    "quality": "Original waveform comparisons used zero padding. Use Waveforms for the correction.",
    "performance": "BACC and both recalls in %. Check matching before comparing models.",
    "effects": "First method minus reference on common observations. Shared donors are descriptive.",
    "associations": "First eligible visit across people or rank correlations within people.",
    "physiology": "Task minus fixation in dB at the 14 electrodes.",
    "profiles": "Recipient strata and source counts at later visits.",
    "issues": "Missing inputs and failed analyses.",
}


def archive(path, index):
    """Read only the requested documents. Never extract or run archived code."""
    with ZipFile(path) as z:
        names = z.namelist()
        obj = json.loads(z.read(index))
        hashes = obj["files"] if index == "manifest.json" else obj
        if sorted(names) != sorted([index, *hashes]):
            raise ValueError(f"Missing, extra or duplicate files in {path.name}")
        for name, expected in hashes.items():
            with z.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Checksum mismatch in {path.name} / {name}")
        keep = ("tables.json", "Results.xlsx", "manifest.json", "Methods.md")
        if index == "checksums.json":
            keep += ("waveforms.json", "mi12_waveforms.py")
        return {name: z.read(name) for name in keep}


def check_slots(tables):
    """Independently check the registered family sizes for validation-v1."""
    keys = ["dataset", "kind", "sample", "period"]
    perf = pd.DataFrame(tables["performance"])
    effects = pd.DataFrame(tables["effects"])
    assoc = pd.DataFrame(tables["associations"])
    for frame, suffix in (
        (perf, ["model"]),
        (effects, ["family", "contrast", "reference"]),
        (assoc, ["family", "contrast", "outcome"]),
    ):
        if frame.empty or frame.duplicated(keys + suffix).any():
            raise ValueError("Empty table or duplicate validation key")
        counts = frame[["n", "blocks"]]
        if (
            counts.isna().any().any()
            or (counts % 1 != 0).any().any()
            or (frame.n < 0).any()
            or (frame.n > frame.blocks).any()
        ):
            raise ValueError("Invalid participant or block count")
    rates = perf[["bacc", "recall0", "recall1"]].to_numpy()
    if (perf.n == 0).any() or not ((rates >= 0) & (rates <= 100)).all():
        raise ValueError("Invalid performance or recall")

    expected, associations = {}, {}
    for group in perf[keys].drop_duplicates().itertuples(index=False, name=None):
        _, kind, sample, period = group
        if kind == "public":
            slots = {"donors": 4} if period == "later" else {}
            if sample == "all":
                slots["pretraining"] = 4
        elif sample == "processed":
            slots = {"preprocessing": 1}
        else:
            slots = {"decoding": 1}
            if sample == "all":
                slots["controls"] = 6 if kind == "side" else 4
            if kind == "phase":
                slots.update(transfer=2, power=2)
                if sample != "strict":
                    slots["timing"] = 3
        expected.update({(*group, name): n for name, n in slots.items()})
        if sample == "all" and period != "later":
            n = {"public": 4, "phase": 2, "side": 3}[kind]
            associations[(*group, "first_block")] = n
            if kind != "public":
                associations[(*group, "within_person")] = n
    for frame, plan in ((effects, expected), (assoc, associations)):
        if frame.groupby(keys + ["family"], dropna=False).size().to_dict() != plan:
            raise ValueError("Missing or unexpected validation family")


def verify_statistics(tables):
    """Check aggregate identities and multiplicity without inferring individual outcomes."""
    perf = pd.DataFrame(tables["performance"])
    np.testing.assert_allclose(
        perf.bacc, (perf.recall0 + perf.recall1) / 2, atol=1e-10, rtol=0
    )
    effects = pd.DataFrame(tables["effects"])
    delta = effects["estimate"].fillna(effects.get("descriptive_mean", np.nan))
    np.testing.assert_allclose(
        delta, effects["mean"] - effects.reference_mean, atol=1e-10, rtol=0
    )
    family = ["dataset", "kind", "sample", "period", "family"]
    for table in (effects, pd.DataFrame(tables["associations"])):
        for _, group in table.groupby(family, dropna=False):
            if not group.family_size.eq(len(group)).all():
                raise ValueError("Incomplete multiplicity family")
            np.testing.assert_allclose(
                adjusted(group.p), group.p_holm, atol=1e-12, rtol=0
            )


def check_waves(waves, quality):
    sites = waves["conditions"]
    if set(sites) != {"mi12_Trn1", "mi12_BarTrn1"}:
        raise ValueError("Both MI-12 conditions are required")
    for site, w in sites.items():
        q = {r["measure"]: r for r in quality if r["dataset"] == site}
        expected = q["relationship_trials"]
        if (
            w["missing"]
            or w["blocks_without_anchor_metadata"]
            or not w["expected"] == w["blocks"] == expected["blocks"]
            or not w["trials"]
            == expected["total"]
            == q["trials"]["total"] - q["repaired"]["total"]
        ):
            raise ValueError(f"Waveform coverage differs for {site}")
        for key, field in ORIGINAL.items():
            for k in ("blocks", "median", "q25", "q75"):
                if not np.isclose(w[key][k], q[field][k], rtol=1e-12, atol=1e-12):
                    raise ValueError(f"Original {site} {field} differs")
        if not 0 <= w["replayed_within_tolerance"] <= w["blocks"]:
            raise ValueError("Invalid replay count")
        for key in (
            "different_trial_r",
            "replay_r",
            "replay_max_abs_nominal_uv",
            "replay_relative_error",
            *(
                m + s
                for m in ("original", "centered", "edge")
                for s in ("_r", "_early_r", "_rms_ratio")
            ),
        ):
            r = w.get(key, {})
            if not {"blocks", "median", "q25", "q75"} <= r.keys():
                raise ValueError(f"Missing waveform measure {key}")
            low, high = (-1, 1) if key.endswith("_r") else (0, np.inf)
            if (
                not 0 < r["blocks"] <= w["blocks"]
                or not low <= r["q25"] <= r["median"] <= r["q75"] <= high
                or not np.isfinite(r["q75"])
            ):
                raise ValueError(f"Invalid waveform measure {key}")
        for method in ("original", "centered", "edge"):
            early = w[f"{method}_early_r"]
            if (
                early["blocks"] != w["original_early_r"]["blocks"]
                or not 0 <= early["at_least_0.80"] <= early["blocks"] <= w["blocks"]
                or w[f"{method}_r"]["blocks"] != w["blocks"]
            ):
                raise ValueError(f"Waveform denominator differs for {site}")


def read_validation(root):
    source = archive(root / "validation.zip", "manifest.json")
    replay = archive(root / "followup.zip", "checksums.json")
    if any(replay[k] != v for k, v in source.items()):
        raise ValueError("Follow-up uses a different validation export")
    v = json.loads(source["tables.json"])
    manifest = json.loads(source["manifest.json"])
    w = json.loads(replay["waveforms.json"])
    if (
        v["run"][0]["pipeline"] != "validation-v1"
        or not v["run"][0]["analysis_id"]
        == manifest["analysis_id"]
        == w["source_analysis"]
        or w["software"] != manifest["software"]
        or w["diagnostic_sha256"]
        != hashlib.sha256(replay["mi12_waveforms.py"]).hexdigest()
    ):
        raise ValueError("Incompatible validation or diagnostic version")
    book = pd.read_excel(
        BytesIO(source["Results.xlsx"]), sheet_name=None, keep_default_na=False
    )
    required = {*DETAIL, "questions", "run"} - {"issues"}
    if book.keys() != v.keys() or not required <= set(v) <= required | {"issues"}:
        raise ValueError("Unexpected validation table set")
    for name, rows in v.items():
        expected = pd.DataFrame(rows, columns=book[name].columns)
        if any(row.keys() != set(expected) for row in rows):
            raise ValueError(f"Columns differ in {name}")
        pd.testing.assert_frame_equal(
            book[name], expected.fillna(""), check_dtype=False, atol=1e-12, rtol=1e-12
        )
    pd.testing.assert_frame_equal(
        pd.DataFrame(v["questions"]), validation_questions(), check_like=True
    )
    check_slots(v)
    verify_statistics(v)
    for site, group in pd.DataFrame(v["physiology"]).groupby("dataset"):
        central = group.set_index("channel").loc[["FCz", "Cz", "CPz"]]
        for band in ("mu", "beta"):
            (power,) = [
                r
                for r in v["effects"]
                if r["dataset"] == site
                and r["sample"] == "all"
                and r["contrast"] == band + "_change_db"
            ]
            np.testing.assert_allclose(
                central[band + "_db"].mean(), power["estimate"], atol=1e-12, rtol=0
            )
    check_waves(w, v["quality"])
    return v, w


def blind_record(root, history, v, waves):
    # Keep original estimates and method labels but omit all editorial conclusions.
    plan = [{k: val for k, val in r.items() if k != "limit"} for r in v["questions"]]
    return {
        "inputs": {k: sha(root / k) for k in SOURCES},
        "history": history,
        "validation": {**v, "questions": plan},
        "waveforms": waves,
    }


def rows_for_review(v):
    for table in ("effects", "associations"):
        for i, r in enumerate(v[table], 2):
            if r["sample"] == "concordant":
                continue  # The zero-padded diagnostic selected this subset.
            label = r.get("reference", r.get("outcome"))
            locator = {
                k: r[k]
                for k in (
                    "dataset",
                    "kind",
                    "period",
                    "sample",
                    "family",
                    "contrast",
                    "reference",
                    "outcome",
                )
                if k in r
            }
            field = (
                "descriptive_mean"
                if r.get("descriptive_mean") is not None and r["estimate"] is None
                else "estimate"
            )
            yield {
                "question": r["questions"],
                "measure": f"{r['kind']} / {r['sample']} / {r['period']} / {r['contrast']} / {label}",
                "dataset": r["dataset"],
                "unit": r["unit"],
                "estimate": r.get(field),
                "lo": r["lo"],
                "hi": r["hi"],
                "p_holm": r["p_holm"],
                "direction": decision(r["estimate"], r["p_holm"]),
                "n": r["n"],
                "visits": r["blocks"],
                "source": "V " + table,
                "excel_row": i,
                "field": field,
                "filters": json.dumps(locator, sort_keys=True),
            }


def study_tables(history, packet):
    """Retain source row order so links are valid in both original and merged workbooks."""
    v = packet["validation"]
    tables = {**history["tables"]}
    q = pd.DataFrame(tables["Questions"]["rows"])
    plan = validation_questions().set_index("id").loc[q.question]
    if list(plan.question) != list(q.objective):
        raise ValueError("History and validation questions differ")
    questions = q[["question", "objective", "focus"]].rename(
        columns={"focus": "history"}
    )
    questions["validation"] = plan.measurement.to_list()
    questions["limit"] = plan.limit.to_list()
    questions["next_test"] = q.next_test
    links = [*tables["Evidence links"]["rows"], *rows_for_review(v)]
    tables["Questions"] = {
        "evidence": "plan",
        "source": "MI9 and validation-v1",
        "definition": "Original questions and limits. Filter Evidence links by question, including combined codes.",
        "rows": questions.to_dict("records"),
    }
    tables["Evidence links"] = {
        "evidence": "index",
        "source": "Click source to open the original row",
        "definition": "MI9 then validation. Direction uses original family Holm tests. Excludes superseded concordance analyses.",
        "rows": links,
    }
    extra = {}
    for name, note in DETAIL.items():
        if name not in v:
            continue
        data = []
        for r in v[name]:
            retired = (
                r.get("sample") == "concordant" or r.get("measure") in ORIGINAL.values()
            )
            data.append({"use": "superseded" if retired else "original", **r})
        extra["V " + name] = {
            "evidence": "validation",
            "source": "validation.zip / " + name,
            "definition": note,
            "rows": data,
        }
    wave = []
    for site, w in packet["waveforms"]["conditions"].items():
        for key, stats in w.items():
            if isinstance(stats, dict) and not stats:
                continue
            row = stats if isinstance(stats, dict) else {"count": stats}
            wave.append(
                {
                    "dataset": site,
                    "measure": key,
                    "use": "superseded" if key in ORIGINAL else "diagnostic",
                    **row,
                }
            )
    extra["Waveforms"] = {
        "evidence": "diagnostic",
        "source": "followup.zip / waveforms.json",
        "definition": "MI-12 task only. Read counts first. Medians and quartiles are across blocks. See the follow-up method.",
        "rows": json.loads(
            pd.DataFrame(wave).to_json(orient="records", double_precision=15)
        ),
    }
    first = {k: tables.pop(k) for k in ("Questions", "Evidence links")}
    return {**first, **extra, **tables}
