"""Observations used by the figures. Series numbers are local to one export."""

import numpy as np
import pandas as pd
from observations import HANDS, observations
from tables import read

DETAIL = {
    "Visits detail": (
        "visits",
        "extensive / Visits + mi12-within / Blocks",
        "Private series. One hand session or eligible leg block. Each MI-12 task has its own block order. Accuracy in %, power in dB.",
    ),
    "Transfer visits": (
        "visits",
        "templates-farabbi / Visits",
        "Hand transfer BACC in %. Mean alignment vs fixed and rotation. Series are specific to this table.",
    ),
    "EEG time course": (
        "windows",
        "study-audit / S timecourse",
        "Stieger. Early or late trials by hand, electrode and overlapping window. dB relative to pre-cue. Series local to table.",
    ),
    "Intervals": (
        "protocol",
        "replay.py + extensive + comparison + mi12",
        "Half-open windows in seconds. Keep each reference event separate. A task marker is not a measured display onset.",
    ),
    "PCA variance": (
        "spectra",
        "extensive / B Geometry + templates-farabbi / Visits + report + overnight",
        "Cumulative variance in training features. Different scopes do not form one curve. PCA90 uses a different k per person.",
    ),
}
DIAGNOSTIC = {
    "Diagnostic PCA": (
        "local",
        "variance.csv / diagnostic_early",
        "Separate early-block PCA in the 8–30 Hz covariance representation. Never a continuation of a historical spectrum.",
    )
}


def intervals():
    """Seconds relative to the stated anchor, not all relative to a shared cue."""
    return pd.DataFrame(
        [
            ("Stieger replay", "cue", "reference", -1.5, -0.5),
            ("Stieger replay", "cue", "power", 0.75, 1.75),
            ("Stieger replay", "cue", "decoding", 0.5, 2.0),
            ("Hand visits", "cue", "reference", -1.5, -0.5),
            ("Hand visits", "cue", "power and decoding", 2.0, 3.0),
            ("MI-12", "cue", "reference", -1.1, -0.1),
            ("MI-12", "781", "power and decoding", 0.25, 1.25),
        ],
        columns=["analysis", "anchor", "measure", "start_s", "end_s"],
    )


def local_series(values, seed=701):
    # Do not rely on identifier values or row order to align separate protocols.
    if values.isna().any():
        raise ValueError("Missing series key")
    codes, values = pd.factorize(values, sort=True)
    return np.random.default_rng(seed).permutation(len(values))[codes] + 1


def time_course(frame):
    keys = ["session", "block", "hand", "start_ms", "end_ms"]
    signals = [f"{c}_{b}_db" for b in ("mu", "beta") for c in ("C3", "C4", "O1", "O2")]
    g = frame.copy()
    g["series"] = local_series(g.participant, seed=809)
    cols = ["series", *keys, "n", *signals]
    if (
        g.duplicated(["series", *keys]).any()
        or g[cols].isna().any().any()
        or not (g.end_ms - g.start_ms).eq(1000).all()
        or not g.n.gt(0).all()
        or not set(g.hand) == {"left", "right"}
        or set(g.block) != {"early", "late"}
        or set(g.start_ms) != set(range(0, 1001, 200))
        or set(g.session) != {3, 5}
        or not g.groupby("series").size().eq(48).all()
    ):
        raise ValueError("Unmatched hand, block or window in the S3/S5 time course")
    return g[cols].sort_values(cols[:6], ignore_index=True)


def transfers(g):
    fields = [
        "dataset",
        "source",
        "target",
        "raw",
        "centred",
        "full_16_16_expert_full",
        "n_trials",
    ]
    if (
        g.duplicated(["dataset", "participant", "target"]).any()
        or (g.target <= g.source).any()
        or not g[["raw", "centred"]].apply(lambda x: x.between(0, 100)).all().all()
    ):
        raise ValueError("Invalid hand transfer rows")
    d = g[fields].copy()
    d.insert(1, "series", g.groupby("dataset").participant.transform(local_series))
    d["dataset"] = d.dataset.map({**HANDS, "farabbi": "Farabbi"})
    if d.dataset.isna().any():
        raise ValueError("Unmapped transfer dataset")
    return d.sort_values(["dataset", "series", "target"], ignore_index=True)


def collect_details(root):
    import variance

    return {
        "Visits detail": observations(root)["visits"],
        "Transfer visits": transfers(read(root, "templates-farabbi", "Visits")),
        "EEG time course": time_course(read(root, "study-audit", "S timecourse")),
        "Intervals": intervals(),
        "PCA variance": variance.archived(root),
    }
