"""Private longitudinal scores from staged exports. Never publish these rows."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

HANDS = {
    "stieger": "Stieger",
    "openbmi": "OpenBMI",
    "bnci2a": "BCI IV 2a",
    "zhou": "Zhou",
}
LEGS = {"Trn1": "MI-12 training", "BarTrn1": "MI-12 bar"}
KEY = ["dataset", "series", "visit"]


def _read(root, archive, sheet, keys, measures):
    with ZipFile(root / f"{archive}.zip") as z:
        data = BytesIO(z.read("Results.xlsx"))
    frame = pd.read_excel(data, sheet_name=sheet, header=1, usecols=keys + measures)
    if frame.empty or frame[keys].isna().any().any():
        raise ValueError(f"Missing observations or keys in {sheet}")
    if frame.duplicated(keys).any():
        raise ValueError(f"Duplicate observation in {sheet}")
    return frame


def _series(values):
    """Stable for the same cohort regardless of row order. Codes remain sensitive."""
    codes, levels = pd.factorize(values, sort=True)
    labels = np.random.default_rng(42).permutation(len(levels)) + 1
    return labels[codes]


def _hands(root):
    channels = [
        f"{band}_{side}_db" for band in ("mu", "beta") for side in ("ipsi", "contra")
    ]
    h = _read(
        root,
        "extensive",
        "Visits",
        ["dataset", "participant", "session"],
        ["split_bacc", "cursor_pct", *channels],
    )
    if not h.dataset.isin(HANDS).all():
        raise ValueError("Unknown hand cohort")
    out = pd.DataFrame(
        {
            "dataset": h.dataset.map(HANDS),
            "series": h.groupby("dataset").participant.transform(_series),
            "visit": h.session,
            "bacc_pct": h.split_bacc,
            "cursor_pct": h.cursor_pct,
        }
    )
    for band in ("mu", "beta"):
        ipsi, contra = h[f"{band}_ipsi_db"], h[f"{band}_contra_db"]
        out[f"{band}_db"] = (ipsi + contra) / 2
        out[f"{band}_lat_db"] = ipsi - contra
    return out.join(h[channels])


def _legs(root):
    b = _read(
        root,
        "mi12-within",
        "Blocks",
        ["task", "person", "day"],
        [
            "status",
            "task_pct",
            "late_left",
            "late_right",
            "late_mu_db",
            "late_beta_db",
            "early_mu_db",
            "early_beta_db",
        ],
    )
    b = b.loc[b.status.eq("OK")].sort_values("day")
    if b.empty or not b.task.isin(LEGS).all():
        raise ValueError("Missing eligible blocks or unknown MI-12 task")
    if not b[["late_left", "late_right"]].ge(3).all().all():
        raise ValueError("Insufficient late trials in eligible MI-12 block")
    return pd.DataFrame(
        {
            "dataset": b.task.map(LEGS),
            "series": _series(b.person),
            "visit": b.groupby(["person", "task"]).cumcount() + 1,
            "bacc_pct": b.task_pct,
            "mu_db": b.late_mu_db,
            "beta_db": b.late_beta_db,
            "early_mu_db": b.early_mu_db,
            "early_beta_db": b.early_beta_db,
            "n_test": b.late_left + b.late_right,
        }
    )


def observations(root: Path) -> dict[str, pd.DataFrame]:
    """Return private visit scores. Series codes are local to a hand cohort or MI-12.

    Hand visits use session numbers. MI-12 visits count eligible blocks separately
    per task and person, with shared series codes across the two tasks. Equal block
    positions need not correspond to the same day. Each BACC (%) scores the late
    half after calibration in the same visit. Only MI-12 exports late test counts.
    Stieger cursor_pct averages valid-trial hit rates over six horizontal runs.

    Power is 10 log10(task / baseline) in dB, weighting both sides equally.
    Hands use first-half C3/C4, +2 to +3 s vs −1.5 to −0.5 s relative to cue.
    The lateral contrast is ipsilateral minus contralateral change. Legs use
    FCz/Cz/CPz, +0.25 to +1.25 s from event 781 vs −1.1 to −0.1 s before cue.
    Leg power uses late trials unless prefixed early_ (six calibration trials).
    Unavailable measurements remain missing. Negative change means suppression.
    """
    visits = pd.concat([_hands(root), _legs(root)], ignore_index=True)
    if not visits.bacc_pct.between(0, 100).all():
        raise ValueError("Missing or invalid balanced accuracy")
    return {"visits": visits.sort_values(KEY, ignore_index=True)}
