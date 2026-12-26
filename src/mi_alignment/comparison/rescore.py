"""Recheck local Round 4 test predictions before subsetting the common trials.

Each random initialization is a separate fit. No ensemble predictions or
group estimates are reconstructed from the aggregate reports.
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

_TASK = {"LOSO": "Trn1", "Previous_to_Trn": "Trn1", "Trn_to_Bar": "BarTrn1"}
_MODEL = re.compile(
    r"PSD-LR|OAS-TS-LR|(?:xtiny|tiny|small|base)-(?:pretrained|random-[0-9]{1,10})"
)
_INVALID = (OSError, KeyError, TypeError, IndexError, ValueError, OverflowError)


def validate(prediction_tuple, y) -> np.ndarray:
    """Verify full-trial BACC against the selected labels in their original order."""
    prediction, score = prediction_tuple
    labels, prediction = np.asarray(y), np.asarray(prediction)
    if (
        labels.ndim != 1
        or prediction.shape != labels.shape
        or not np.array_equal(np.unique(labels), [0, 1])
        or not np.isin(prediction, [0, 1]).all()
    ):
        raise ValueError("Invalid Round 4 trial count or binary labels")
    bacc = balanced_accuracy_score(labels, prediction)
    if not 0 <= score <= 1 or not np.isclose(bacc, score, rtol=0, atol=1e-8):
        raise ValueError("Round 4 BACC differs from the original score")
    return prediction.astype(int, copy=False)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _block(run, relative, model, expected, folds, lengths):
    """Read one complete model block, discarding it on any conflicting record."""
    path = (run.parent / relative).resolve()
    if (
        path.parent not in (run.resolve(), (run.parent / "cache").resolve())
        or path.suffix != ".json"
        or not _MODEL.fullmatch(model)
    ):
        raise ValueError("Unexpected results path or model")
    raw = _read(path)
    records, errors = raw["records"], raw["errors"]
    if len(records) != expected["results"] or len(errors) != expected["errors"]:
        raise ValueError("Inconsistent Round 4 summary counts")
    for error in errors:
        if (
            error["stage"] not in ("fit", "predict")
            or error["fold"] < 0
            or folds[error["fold"]][0] not in _TASK
        ):
            raise ValueError("Invalid Round 4 error record")
    found = {}
    for row in records:
        design = row["experiment"]
        key = row["person"], row["day"], _TASK[design]
        fold, _, tests = folds[row["fold"]]
        name = f"{design}/{model}"
        prediction = np.asarray(row["prediction"])
        if (
            fold != design
            or row["fold"] < 0
            or (tests and list(key) not in tests)
            or (key, name) in found
            or prediction.shape != (lengths[key],)
            or not 0 <= row["score"] <= 1
        ):
            raise ValueError("Invalid or duplicate Round 4 test record")
        found[key, name] = prediction, float(row["score"])
    return found, len(errors)


def load(run: Path) -> tuple[dict, list[dict]]:
    """Index start250 by (participant, day, task). Never export private error text."""
    issues = []
    predictions = defaultdict(dict)

    def issue(reason):
        issues.append({"dataset": "MI-12", "reason": reason})

    try:
        summary = _read(run / "summary.json")
        expected = summary["blocks"]
        design = _read(run / "folds.json")
        folds = design["folds"]
        lengths = {tuple(key): len(idx) for key, idx in design["selection"]["start250"]}
        if summary["config"]["dataset"] != "MI-12" or not isinstance(expected, dict):
            raise ValueError("Unexpected Round 4 run")
        lines = (run / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    except _INVALID:
        issue("Round 4 prediction index unavailable")
        return {}, issues

    for block in summary.get("failures", {}):
        if block.startswith("start250/"):
            issue("Original Round 4 model block failed")
    files = defaultdict(list)
    for line in lines:
        try:
            entry = json.loads(line)
            block = entry["block"]
            if block not in expected:
                raise ValueError("Unlisted block")
            files[block].append(entry["path"])
        except _INVALID:
            issue("Invalid Round 4 manifest entry")

    for block, metadata in expected.items():
        window, _, model = block.partition("/")
        if window != "start250":
            continue
        try:
            (relative,) = files[block]
            rows, errors = _block(run, relative, model, metadata, folds, lengths)
        except _INVALID:
            issue("Missing or inconsistent Round 4 prediction block")
            continue
        for _ in range(errors):
            issue("Original Round 4 fit or prediction failed")
        for (key, name), values in rows.items():
            predictions[key][name] = values
    if not predictions:
        issue("No usable Round 4 start250 predictions")
    return dict(predictions), issues
