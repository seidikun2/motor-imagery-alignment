"""Verify a local calibration-v1 ledger before reusing its paired predictions."""

import gzip
import json
import re
from hashlib import file_digest, sha256
from zipfile import ZipFile

import calibration as cal
import numpy as np
import prospective


def _manifest(path, pipeline="calibration-v1"):
    with ZipFile(path) as archive:
        run = json.loads(archive.read("manifest.json"))
        files = run.pop("files")
        identifier = run.pop("analysis_id")
        if sorted(archive.namelist()) != sorted(["manifest.json", *files]):
            raise ValueError("Missing, duplicate or unlisted archive member")
        for name, expected in files.items():
            with archive.open(name) as stream:
                if file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError("Archive checksum mismatch")
        tables = json.loads(archive.read("tables.json"))
    (record,) = tables["run"]
    if (
        not re.fullmatch(r"[a-f0-9]{64}", identifier)
        or record["pipeline"] != pipeline
        or record["analysis_id"] != identifier
    ):
        raise ValueError("Invalid analysis identifier or version")
    return identifier, run, tables.get("coverage")


def _source_site(site):
    return prospective.TRAIN if site == prospective.BAR else site


def _verify(row):
    stream = row["from_start"]
    for data, ids, labels in (
        (row, "source_ids", "source_y"),
        (row, "prefix", "prefix_y"),
        (row, "ids", "truth"),
        (stream, "ids", "truth"),
    ):
        if (
            not isinstance(data[ids], list)
            or not isinstance(data[labels], list)
            or any(type(i) is not int or i < 0 for i in data[ids])
            or any(type(y) is not int or y not in (0, 1) for y in data[labels])
        ):
            raise ValueError("Invalid trial list")
    if not row["scores"] or not cal.enough(np.asarray(row["truth"])):
        raise ValueError("Missing paired comparison")
    prospective.verify(row)


def _index(ledger, coverage):
    if not all(isinstance(ledger[k], list) for k in ("inputs", "blocks")):
        raise ValueError("Invalid ledger structure")
    inputs = {}
    visits = set()
    for item in ledger["inputs"]:
        if item["status"] != "checked":
            continue
        token = item["token"]
        visit = (item["dataset"], item["person"], item["day"])
        if (
            not isinstance(token, str)
            or not token
            or token in inputs
            or type(item["day"]) is not int
            or visit in visits
        ):
            raise ValueError("Invalid recording identity")
        visits.add(visit)
        inputs[token] = item
    lookup = {}
    targets = set()
    for row in ledger["blocks"]:
        if row["scores"] == {}:
            continue
        _verify(row)
        token, prior = row["token"], row["source_token"]
        target, source = inputs[token], inputs[prior]
        if (
            token in targets
            or target["dataset"] != row["dataset"]
            or source["dataset"] != _source_site(row["dataset"])
            or source["person"] != row["person"]
            or target["person"] != row["person"]
            or source["day"] != row["source_day"]
            or target["day"] != row["day"]
            or source.get("sfreq_hz") != target.get("sfreq_hz")
            or target.get("eligibility", "paired") != "paired"
        ):
            raise ValueError("Inconsistent recording references")
        targets.add(token)
        lookup[token, prior] = row
    if not lookup or any(
        item.get("eligibility") == "paired" and token not in targets
        for token, item in inputs.items()
    ):
        raise ValueError("Incomplete paired ledger")
    if coverage is not None:
        expected = {
            entry["dataset"]: (entry["paired_blocks"], entry["test_trials"])
            for entry in coverage
        }
        if len(expected) != len(coverage):
            raise ValueError("Duplicate coverage entry")
        for site in expected.keys() | {r["dataset"] for r in lookup.values()}:
            sizes = [len(r["ids"]) for r in lookup.values() if r["dataset"] == site]
            if expected[site] != (len(sizes), sum(sizes)):
                raise ValueError("Paired coverage mismatch")
    return lookup


def load(results, issues):
    """Return the newest verified analysis ID and pairs keyed by target and source."""
    reason = "missing_archive"
    for archive in sorted(results.glob("calibration-*.zip"), reverse=True):
        try:
            reason = "invalid_archive"
            identifier, run, coverage = _manifest(archive)
            path = results / "calibration.parts" / f"private-{identifier[:12]}.json.gz"
            if not path.is_file():
                issues.append({"dataset": "calibration", "reason": "missing_ledger"})
                continue
            reason = "invalid_ledger"
            with gzip.open(path, "rb") as stream:
                payload = stream.read()
            if sha256(payload).hexdigest() != identifier:
                raise ValueError("Ledger checksum mismatch")
            ledger = json.loads(payload)
            if ledger["run"] != run:
                raise ValueError("Ledger run mismatch")
            return identifier, _index(ledger, coverage)
        except prospective.ERRORS:
            issues.append({"dataset": "calibration", "reason": reason})
    if reason == "missing_archive":
        issues.append({"dataset": "calibration", "reason": reason})
    return None, {}


def _same_scores(a, b):
    return np.allclose(a, b, rtol=0, atol=1e-8) and np.array_equal(
        np.asarray(a) > 0, np.asarray(b) > 0
    )


def check(row, source, target, stamp):
    """Rebuild the common trial split and conventional scores without neural models."""
    try:
        _verify(row)
        rebuilt = prospective.replay(source, target, stamp, lambda *_: ({}, {}))
        _verify(rebuilt)
        identity = ("dataset", "person", "day", "token", "source_day", "source_token")
        trials = ("source_ids", "source_y", "prefix", "prefix_y", "ids", "truth")
        a, b = row["from_start"], rebuilt["from_start"]
        if (
            source[1]["dataset"] != _source_site(stamp["dataset"])
            or any(row[k] != rebuilt[k] for k in (*identity, *trials))
            or row["strict"] != rebuilt["strict"]
            or row["strict_training"] != rebuilt["strict_training"]
            or a["ids"] != b["ids"]
            or a["truth"] != b["truth"]
            or not _same_scores(a["score"], b["score"])
            or any(
                not _same_scores(row["scores"][k], z)
                for k, z in rebuilt["scores"].items()
            )
        ):
            raise ValueError("Mismatched paired replay")
    except prospective.ERRORS:
        raise ValueError("Calibration replay mismatch") from None


def confirm(archive):
    """Check the newly exported archive and recover the primary predictions locally."""
    from collections import defaultdict

    import pairing
    from quality import DATASET

    identifier, run, coverage = _manifest(archive, "trajectory-v1")
    path = archive.parent / "trajectory.parts" / f"private-{identifier[:12]}.json.gz"
    with gzip.open(path, "rb") as stream:
        raw = stream.read()
    if sha256(raw).hexdigest() != identifier:
        raise ValueError("Private trajectory checksum mismatch")
    ledger = json.loads(raw)
    if ledger["run"] != run:
        raise ValueError("Unmatched run and ledger")
    by_date = defaultdict(list)
    for r in ledger["inputs"]:
        if r["dataset"] == DATASET:
            by_date[r["person"], r["day"]].append(
                dict(
                    r,
                    subject=r["person"],
                    date=r["day"],
                    start=r.get("onset_s"),
                    end=r.get("end_s"),
                )
            )
    expected = {}
    for visits in by_date.values():
        for bar, train, reason in pairing.select(visits):
            if bar["pair"] != "tested":
                continue
            if (
                reason != "ok"
                or train["token"] != bar["source"]
                or train["left"] != 20
                or train["right"] != 20
                or train["status"] != "checked"
                or bar["status"] != "checked"
                or bar["token"] in expected
            ):
                raise ValueError("Inconsistent calibration selection")
            expected[bar["token"]] = train, bar
    tests = 0
    for row in ledger["blocks"]:
        if row["dataset"] != DATASET:
            continue
        train, bar = expected.pop(row["token"])
        log = row["trial_log"]
        if (
            log["source"] != train["token"]
            or row["tests"] != len(log["test"])
            or not set(log["train"]) <= set(train["wap_positions"])
            or not set(log["test"]) <= set(bar["wap_positions"])
            or row["person"] != bar["person"]
            or row["day"] != bar["day"]
        ):
            raise ValueError("Inconsistent train or test trials")
        truth = np.asarray(log["truth"])
        correct = (np.asarray(log["scores"]["refit"]) > 0) == truth
        if not np.isclose(
            50 * sum(correct[truth == k].mean() for k in (0, 1)), row["refit"]
        ):
            raise ValueError("Inconsistent BarTrn BACC")
        tests += len(truth)
    if expected or tests != sum(
        r["tests"] for r in coverage if r["dataset"] == DATASET
    ):
        raise ValueError("Inconsistent primary denominator")
