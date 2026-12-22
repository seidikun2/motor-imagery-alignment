"""Question-led plots for temporal validation and exploratory controls."""

import numpy as np

from ..replication import controls
from .evidence import NAMES
from .figures import BLUE, GREEN, GRID, INK, MUTED, RUST, Panel, interval, num, pvalue


def _label(p, x, y, value, *, bold=False, color=INK):
    p.text(x, y, value, 17, color, bold, "middle")


def _p(r):
    return pvalue(r).removeprefix("= ") if r.get("p_holm") is not None else "—"


def identity(tables):
    p = Panel(
        "Identity",
        "Does the hand contrast persist across visits?",
        "Squares show other people’s earlier contrasts. Circles show the participant’s own earlier contrast.",
        note="Cosine of right minus left in beta log-covariance coordinates. Paired 95% CI. Identity permutations.",
    )
    rows = [r for r in tables["Tests"] if r["test"] == "identity_permutation"]
    p.text(0, 14, "Dataset and visits", 17, INK, True)
    for x, name in [
        (400, "Peer → own cosine"),
        (602, "Peer / own"),
        (792, "Difference [95% CI]"),
        (954, "Holm p"),
    ]:
        _label(p, x, 14, name, bold=True)
    lo = min(
        [0]
        + [r["peer"] for r in rows if "peer" in r]
        + [r["own"] for r in rows if "own" in r]
    )
    hi = max(
        [0.6]
        + [r["own"] for r in rows if "own" in r]
        + [r["peer"] for r in rows if "peer" in r]
    )
    lo, hi = np.floor(10 * lo) / 10, np.ceil(10 * hi) / 10

    def pos(v):
        return 270 + 260 * (v - lo) / (hi - lo)

    for v in np.linspace(lo, hi, 4):
        p.line(pos(v), 48, pos(v), 213)
        p.text(pos(v), 36, num(v), 14, MUTED, False, "middle")
    for j, r in enumerate(rows):
        y = 67 + 44 * j
        name = NAMES[r["dataset"]] + "   " + r["period"].replace("follow-up", "S7–11")
        p.text(0, y, name, 17, INK, True)
        if r["estimate"] is None:
            _label(p, 602, y, "Unavailable")
            continue
        a, b = r["peer"], r["own"]
        p.line(pos(a), y, pos(b), y, BLUE, 3)
        p.box(pos(a) - 5, y - 5, 10, 10, MUTED)
        p.box(pos(b) - 7, y - 7, 14, 14, GREEN, True)
        _label(p, 602, y, f"{num(a)} / {num(b)}")
        _label(p, 792, y, interval(r), color=GREEN, bold=True)
        _label(p, 954, y, _p(r))
        p.description += f"{name}, n = {r['n']}. Peer {num(a)}, own {num(b)}, difference {interval(r)}, Holm p {_p(r)}. "
    return p


def effects(name, title, caption, note, rows, heading, *, signed=True, tests=True):
    """One scale per panel, including zero and all finite intervals."""
    p = Panel(name, title, caption, note=note)
    bound = max(
        [0.1]
        + [abs(r[k]) for _, r in rows for k in ("lo", "hi") if r.get(k) is not None]
    )
    step = 10 ** np.floor(np.log10(bound))
    end = np.ceil(bound / step * 2) * step / 2
    start = -end if signed else 0

    def pos(v):
        return 303 + 338 * (v - start) / (end - start)

    p.text(0, 14, heading, 17, INK, True)
    _label(p, 776, 14, "Estimate [95% CI]", bold=True)
    _label(p, 953, 14, "Holm p" if tests else "n", bold=True)
    for tick in np.linspace(start, end, 5):
        x = pos(tick)
        p.line(x, 32, x, 190, MUTED if tick == 0 else GRID)
        p.text(x, 208, num(tick, 2).rstrip("0").rstrip("."), 14, MUTED, False, "middle")
    for j, (label, r) in enumerate(rows):
        y = 31 + 160 * (j + 0.5) / len(rows)
        p.text(0, y, label, 17, INK, True)
        if r.get("lo") is None:
            _label(p, 776, y, "Unavailable")
            continue
        a, b, c = (pos(r[k]) for k in ("lo", "hi", "estimate"))
        color = GREEN if r["estimate"] >= 0 else RUST
        p.line(a, y, b, y, color, 3)
        p.box(c - 6, y - 6, 12, 12, color, True)
        _label(p, 776, y, interval(r), color=color, bold=True)
        _label(p, 953, y, _p(r) if tests else str(int(r["n"])))
        p.description += f"{label}, n = {r['n']}, {interval(r)}. "
        if tests:
            p.description += f"Holm p {_p(r)}. "
    return p


def transfer(tables):
    rows = [
        r for r in tables["Tests"] if r["family"] == "frozen_S5" and r["unit"] == "pp"
    ]
    labels = {
        "target_candidate_gain_pp": "Selected vs. all donors",
        "target_candidate_vs_personal_pp": "Selected vs. personal",
    }
    pairs = [(labels[r["contrast"]], r) for r in reversed(rows)]
    pooled = next(
        r
        for r in tables["Controls"]
        if r["contrast"] == "pooling_gain_pp" and r["period"] != "S1"
    )
    pairs.insert(1, ("All donors vs. personal", pooled))
    return effects(
        "Transfer",
        "Does donor selection improve the frozen S5 decoder?",
        "Mixtures use 75% personal and 25% external weight. Each visit uses 16 unlabeled trials to set the offset.",
        "Stieger S7–S11. Matched BACC differences. The all-donor vs. personal comparison belongs to a new exploratory family.",
        pairs,
        "BACC difference (pp)",
    )


def supplementary(tables):
    result = []
    if tables["Prediction"]:
        items = tables["Prediction"]
        result.append(
            effects(
                "Prediction",
                "Can the first three runs predict the final three?",
                "Fit changes from S3 to S5 in other people. Predict each follow-up using S5 and current early runs.",
                "Exploratory. Mean absolute error in percentage points. Lower is better. Participant bootstrap with refitting.",
                [(r["model"], r) for r in items[:4]],
                "Absolute error (pp)",
                signed=False,
                tests=False,
            )
        )
    for k, name, title in zip(
        controls.COLUMNS,
        ["Covariance", "Pooling", "Selection"],
        [
            "Does full covariance improve on channel variances?",
            "Does pooling all donors improve on personal decoding?",
            "Does selection beat random groups of the same size?",
        ],
        strict=True,
    ):
        rows = [
            (NAMES[r["dataset"]] + "   " + r["period"].replace("follow-up", "S7–11"), r)
            for r in tables["Controls"]
            if r["contrast"] == k
        ]
        result.append(
            effects(
                name,
                title,
                "Same late window, calibration and test trials for both models. Each participant contributes one difference.",
                "Exploratory. Participant intervals condition on the donor pool. Two-sided sign flips with Holm adjustment across four contrasts.",
                rows,
                "BACC difference (pp)",
            )
        )
    return result
