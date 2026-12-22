"""Read verified participant tables. Never run old sweeps or open raw EEG here."""

import csv
import hashlib
import io
import json
import math
import zipfile

from .. import longitudinal, replay_report, transfer_report
from ..report import csv_bytes, read_csv

REPORTS = ("mechanisms", "s3-s5", "overnight", "transfer")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _same_table(records, source):
    # The historic trajectory slopes use LAPACK. Its last bits can vary by CPU.
    expected = csv_bytes(records)
    if expected == source:
        return True

    def parse(data):
        return list(csv.reader(io.StringIO(data.decode())))

    left, right = parse(expected), parse(source)
    if (
        len(left) != len(right)
        or left[0] != right[0]
        or "slope_per_session" not in left[0]
    ):
        return False
    col = left[0].index("slope_per_session")
    for a, b in zip(left[1:], right[1:], strict=True):
        if len(a) != len(b) or a[:col] != b[:col] or a[col + 1 :] != b[col + 1 :]:
            return False
        if a[col] != b[col] and not math.isclose(
            float(a[col]), float(b[col]), rel_tol=1e-12, abs_tol=1e-12
        ):
            return False
    return True


def _overnight(z, m):
    if (
        m["dataset"] != "Stieger2021 LR"
        or m["sessions"] != list(longitudinal.DAYS)
        or m["reserved"] != list(range(6, 12))
        or any(r["session"] not in longitudinal.DAYS for r in m["session_audit"])
    ):
        raise ValueError("unexpected overnight study")
    for name, value in m["overnight"]["checksums"].items():
        if hashlib.sha256(z.read(name)).hexdigest() != value:
            raise ValueError("corrupt overnight table")
    rows = read_csv(z, "sessions.csv")
    expected = {
        (f"P{i:03}", d) for i in range(1, m["planned"] + 1) for d in longitudinal.DAYS
    }
    if (
        len(rows) != len(expected)
        or {(r["participant"], int(r["session"])) for r in rows} != expected
    ):
        raise ValueError("invalid overnight participant coverage")
    tables, primary = longitudinal.tables(rows)
    if m["primary"] != primary or m["changes"] != tables["changes.csv"]:
        raise ValueError("inconsistent overnight estimates")
    for name, records in tables.items():
        if not _same_table(records, z.read(name)):
            raise ValueError(f"inconsistent {name}")
    if longitudinal.run_table(m["session_audit"]) != z.read("runs.csv"):
        raise ValueError("inconsistent run summary")
    return [r for r in rows if r["cursor_pct"] or r["bacc_pca16_pct"]]


def _mechanisms(z):
    scores = {}
    for name in ("alignment", "ablations"):
        for r in read_csv(z, name + ".csv"):
            if r["first_trial"] != "17" or r.get("budget", "16") != "16":
                continue
            if name == "alignment":
                if r["model"] != "logistic16" or r["method"] == "coral":
                    continue
                key = "broad"
            else:
                key = r["representation"]
                if r["method"] != "translation" or key not in {
                    "bank",
                    "bank_no_beta",
                    "mu",
                    "beta",
                }:
                    continue
            idx = (r["participant"], key, r["method"])
            if idx in scores:
                raise ValueError("duplicate mechanism score")
            scores[idx] = {
                "dataset": "stieger",
                "participant": idx[0],
                "model": key,
                "method": r["method"],
                "source": 3,
                "target": 5,
                "dimension": r.get("dimension", "16"),
                **{
                    k: r[k]
                    for k in (
                        "n_test",
                        "bacc",
                        "auc",
                        "right",
                        "left",
                        "classes",
                        "gap",
                    )
                },
            }
    paired = []
    for r in read_csv(z, "paired.csv"):
        p = r["participant"]
        row = {
            "dataset": "stieger",
            "participant": p,
            "condition": "main",
            "source": 3,
            "target": 5,
            "n_test": scores[p, "broad", "translation"]["n_test"],
        }
        for k in (
            "central_mu_db",
            "central_beta_db",
            "posterior_mu_db",
            "posterior_beta_db",
            "raw_pct",
            "target_pct",
            "beta_removed",
            "translation_gain",
        ):
            row[k] = float(r[k])
        for k in ("bank", "bank_no_beta", "beta", "mu"):
            row[k] = float(scores[p, k, "translation"]["bacc"])
        row["threshold_pct"] = float(scores[p, "broad", "threshold"]["bacc"])
        if not all(
            math.isclose(x, y, abs_tol=1e-9)
            for x, y in (
                (row["beta_removed"], row["bank"] - row["bank_no_beta"]),
                (row["translation_gain"], row["target_pct"] - row["raw_pct"]),
                (row["target_pct"], float(scores[p, "broad", "translation"]["bacc"])),
                (row["raw_pct"], float(scores[p, "broad", "raw"]["bacc"])),
            )
        ):
            raise ValueError("inconsistent mechanism contrast")
        paired.append(row)
    return paired, list(scores.values())


def reuse(folder):
    tables = {}
    audit = {}
    for mode in REPORTS:
        path = folder / (mode + ".zip")
        if not path.is_file():
            continue
        print(f"Stieger · {path.name} · verificando", flush=True)
        with zipfile.ZipFile(path) as z:
            m = json.loads(z.read("manifest.json"))
            if (
                m["mode"] != mode
                or m.get("simulated", mode != "overnight") is not False
                or m.get("failures")
                or m["validation_sessions"] != list(range(7, 12))
                or m["zip_bytes"] != path.stat().st_size
                or len(set(z.namelist())) != len(z.namelist())
                or z.testzip()
            ):
                raise ValueError(
                    f"{path.name} must be a complete, real development report"
                )
            if mode == "overnight":
                days = _overnight(z, m)
                tables["stieger/visits"] = days
                people = {r["participant"] for r in days}
                commit = m["commit"]
            else:
                if set(z.namelist()) != set(m["checksums"]) | {"manifest.json"}:
                    raise ValueError("incorrect report inventory")
                if mode == "transfer":
                    transfer_report.verify(path)
                    for key in ("paired", "statistics", "cohort", "visits"):
                        tables["stieger/transfer_" + key] = read_csv(z, key + ".csv")
                else:
                    replay_report.verify(path, mode=mode)
                    if mode == "mechanisms":
                        tables["paired"], tables["scores"] = _mechanisms(z)
                    else:
                        tables["stieger/indicators"] = read_csv(z, "indicators.csv")
                        tables["stieger/replay_statistics"] = read_csv(
                            z, "statistics.csv"
                        )
                people = set(m["participants"])
                commit = m["provenance"]["commit"]
            audit[mode] = {"sha256": digest(path), "n": len(people), "commit": commit}
    # These are repeated analyses of the same observations, never independent samples.
    reference = {r["participant"]: r for r in tables.get("paired", [])}
    for r in tables.get("stieger/indicators", []):
        rec = reference.get(r["participant"])
        if rec is not None:
            if not all(
                math.isclose(float(r[k]), rec[key], abs_tol=1e-8)
                for k, key in (("unchanged", "raw_pct"), ("shifted", "target_pct"))
            ):
                raise ValueError("S3/S5 reports disagree on the reference decoder")
            rec["cosine"] = r["cos_right_left"]
    return tables, audit
