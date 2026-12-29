"""Post-hoc group audit, based on existing anonymized score archives."""

import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

PLANS = {
    "stieger": (
        [7, 9, 11],
        ["cursor_pct", "hits_all_pct", "coverage_pct", "split_bacc", "beta_db"],
    ),
    "openbmi": ([2], ["split_bacc", "beta_db", "aux_bacc"]),
}


def read(root, name, table="Visits"):
    (filename,) = root.rglob(name + ".zip")
    with ZipFile(filename) as z:
        return pd.read_excel(
            BytesIO(z.read("Results.xlsx")), sheet_name=table, header=1
        )


def difference(y, selected, rng):
    x, z = y[selected], y[~selected]
    delta = x.mean() - z.mean()
    draws = rng.choice(x, (10000, len(x))).mean(1) - rng.choice(
        z, (10000, len(z))
    ).mean(1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    shuffled = rng.permuted(np.broadcast_to(y, (49999, len(y))), axis=1)
    null = shuffled[:, selected].mean(1) - shuffled[:, ~selected].mean(1)
    p = (1 + np.count_nonzero(abs(null) >= abs(delta) - 1e-10)) / 50000
    return {
        "selected": x.mean(),
        "others": z.mean(),
        "difference": delta,
        "lo": lo,
        "hi": hi,
        "p": p,
    }


def run(root):
    selection = read(root, "practice-robustness").query("phase=='late' and session==1")
    all_rows = read(root, "extensive")
    summary = []
    results = []
    rng = np.random.default_rng(20260704)
    for site, (dates, metrics) in PLANS.items():
        initial = (
            selection[selection.dataset == site].set_index("participant").sort_index()
        )
        data = all_rows[all_rows.dataset == site]
        source = data[data.session == 1].set_index("participant").loc[initial.index]
        if not initial.index.is_unique or not source.index.is_unique:
            raise ValueError("Duplicate source visit")
        # Cross-archive verification. Ranking itself uses beta over the full source visit.
        for left, right in [
            ("personal_bacc", "split_bacc"),
            ("early_runs_central_beta_db", "beta_db"),
            ("block_cosine", "agreement"),
        ]:
            np.testing.assert_allclose(initial[left], source[right], rtol=0, atol=1e-7)
        b = initial.personal_bacc.round(10).to_numpy()
        beta = initial.all_central_beta_db.to_numpy()
        score = rankdata(b) + rankdata(beta)
        mask = (score >= np.quantile(score, 0.75)) & (b > 50) & (beta > 0)
        np.testing.assert_array_equal(mask, initial.selected_donor)
        k = mask.sum()
        simple = rankdata(-b, method="min") <= k
        if simple.sum() != k:
            raise ValueError("Tied BACC-only selection cutoff")
        follow = data[data.session.isin(dates)]
        if follow.duplicated(["participant", "session"]).any() or len(follow) != len(
            initial
        ) * len(dates):
            raise ValueError("Incomplete follow-up")
        columns = [*metrics, "agreement", "self_cos"]
        by_person = follow.groupby("participant")[columns].mean().loc[initial.index]
        if follow[columns].isna().any().any():
            raise ValueError("Missing metric")
        for metric in metrics:
            y = by_person[metric].to_numpy()
            results.append(
                dict(
                    dataset=site,
                    metric=metric,
                    **difference(y, mask, rng),
                    bacc_only=y[simple].mean(),
                )
            )
        for name, label in [
            ("selected", mask),
            ("others", ~mask),
            ("BACC alone", simple),
        ]:
            row = by_person[label]
            summary.append(
                {
                    "dataset": site,
                    "group": name,
                    "n": len(row),
                    "overlap": (mask & label).sum(),
                    "future_agreement": row.agreement.mean(),
                    "future_source_direction_cos": row.self_cos.mean(),
                    "all_visits_above_70": (
                        follow.groupby("participant")
                        .cursor_pct.min()
                        .loc[row.index]
                        .gt(70)
                        .sum()
                        if site == "stieger"
                        else np.nan
                    ),
                }
            )
    table = pd.DataFrame(results)
    table["p_holm"] = multipletests(table.p, method="holm")[1]
    table.to_csv("reference_effects.csv", index=False)
    pd.DataFrame(summary).to_csv("reference_groups.csv", index=False)
    review = read(root, "mi12-relative", "Review")
    review.groupby(["status", "flagged"]).size().rename("people").to_csv(
        "reference_review.csv"
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
