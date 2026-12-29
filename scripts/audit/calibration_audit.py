"""Private MI-12 calibration review. Reproduce from the two calibration files and mi12-relative.zip.

Invoked by scripts/audit in private temporary storage.
"""

import sys
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

KEY = ["person", "task", "day"]
OUT = Path.cwd()
rng = np.random.default_rng(20260704)


def read(folder):
    def locate(name):
        (x,) = folder.rglob(name)
        return x

    book = pd.read_excel(locate("mi12-calibration.xlsx"), sheet_name=None)
    guide = book["Guide"].set_index("Item").Description
    report = locate("mi12-relative.zip")
    if sha256(report.read_bytes()).hexdigest() != guide["Input SHA256"]:
        raise ValueError("Source archive differs from the one recorded at calibration.")
    with ZipFile(locate("mi12-calibration.private.zip")) as f:
        scores, visits, people = [
            pd.read_csv(f.open(k + ".csv")) for k in ("Scores", "Visits", "People")
        ]
    with ZipFile(report) as f:
        old = pd.read_excel(
            BytesIO(f.read("Results.xlsx")),
            sheet_name=["Audit", "Review", "Transfer", "Baseline"],
            header=1,
        )
    # Reproduce the original local aliases. Verify every link before adding order or physiology.
    ids = old["Baseline"].person
    assert ids.is_unique and set(ids) == set(old["Transfer"].person)

    def aligned(t):
        names = {p: f"P{i:02}" for i, p in enumerate(ids, 1)}
        return t.assign(person=t.person.map(names))

    ledger = aligned(old["Audit"].query("status=='OK'"))
    a = (
        aligned(old["Transfer"])
        .merge(ledger, on=KEY, validate="1:1")
        .merge(
            aligned(old["Review"])[["person", "flagged"]], on="person", validate="m:1"
        )
    )
    assert (
        len(a) == len(old["Transfer"])
        and not scores.duplicated(KEY + ["position"]).any()
    )
    assert not visits.duplicated(KEY + ["model"]).any()
    assert (scores.source_day < scores.day).all()
    counts = scores.groupby(KEY).agg(
        n=("true_leg", "size"),
        n1=("true_leg", "sum"),
        first=("position", "min"),
        last=("position", "max"),
    )
    expected = a.merge(counts.reset_index(), on=KEY, validate="1:1")
    assert len(expected) == len(counts) == len(a)
    assert (
        (expected.n1 == expected.right_test)
        & (expected.n - expected.n1 == expected.left_test)
        & (expected.first == 9)
        & (expected.last == expected.n + 8)
    ).all()
    for model, col in zip("AB", ("recent_pct", "aligned_pct"), strict=True):
        r = a.merge(visits[visits.model == model], on=KEY + ["flagged"], validate="1:1")
        assert len(r) == len(a) and (r.recent_day == r.source_day).all()
        np.testing.assert_allclose(r[col], r.bacc, atol=1e-8)
    # All starts, recognized left and right cues, timed trials, ends and retained features must agree.
    a["complete"] = (
        a.left_cues.eq(a.left_kept)
        & a.right_cues.eq(a.right_kept)
        & a.timed.eq(a.relative_kept)
        & a.signal_reject.eq(0)
        & a.starts.eq(a.timed)
        & a.ends.eq(a.timed)
        & a.timed.eq(a.left_cues + a.right_cues)
    )
    j = scores.merge(
        a[KEY + ["complete", "flagged", "recent_day"]], on=KEY, validate="m:1"
    )
    assert len(j) == len(scores) and (j.source_day == j.recent_day).all()
    j["odd"] = j.position % 2
    return book, j, visits, people, a


def measure(s, model, groups):
    """ROC area via within-group ranks. No cross-day trial pairs."""
    g = s.dropna(subset=[model + "_score"]).copy()
    y = g.true_leg
    score = g[model + "_score"]
    pred = g[model + "_pred"]
    assert np.array_equal(score > 0, pred)
    by = g.groupby(groups, sort=False)
    g["positive_rank"] = by[model + "_score"].rank(method="average") * y
    g["right"] = (y == 1) & (pred == 1)
    g["left"] = (y == 0) & (pred == 0)
    n = by.size()
    pos = by.true_leg.sum()
    neg = n - pos
    right = 100 * by.right.sum() / pos
    left = 100 * by.left.sum() / neg
    auc = (by.positive_rank.sum() - pos * (pos + 1) / 2) / (pos * neg)
    return pd.DataFrame(
        {
            "auc": auc,
            "bacc": (right + left) / 2,
            "left_recall": left,
            "right_recall": right,
            "constant_pct": 100 * by[model + "_pred"].nunique().eq(1),
            "tests": n,
        }
    )


def verify(book, s, v, p):
    cols = ["bacc", "left_recall", "right_recall", "auc", "constant_pct"]
    for name in "ABCD":
        rec = measure(s, name, KEY).sort_index()
        ref = v[v.model == name].set_index(KEY).sort_index()
        assert rec.index.equals(ref.index)
        np.testing.assert_allclose(rec, ref[rec.columns], rtol=0, atol=1e-10)
    for name in "BC":
        gap = (s[name + "_score"] - s.A_score).groupby([s[c] for c in KEY])
        assert (gap.max() - gap.min()).max() < 1e-8
    groups = ["task", "person", "model"]
    rec = v.groupby(groups)[cols].mean()
    np.testing.assert_allclose(
        rec, p.set_index(groups).sort_index()[cols], rtol=0, atol=1e-10
    )
    for name, g in book["Models"].groupby("sample"):
        sample = (
            v
            if name == "Eligible blocks"
            else v.merge(v.loc[v.model == "D", KEY], on=KEY, validate="m:1")
        )
        r = sample.groupby(groups)[cols].mean().groupby(["task", "model"]).mean()
        np.testing.assert_allclose(
            r, g.set_index(["task", "model"]).sort_index()[cols], rtol=0, atol=1e-10
        )
    signs_by_group = []
    for row in book["Effects"].itertuples():
        d = v[v.task == row.task]
        if row.sample != "All":
            d = d[~d.flagged]
        x, _, y = row.contrast.split()
        z = d.pivot(index=KEY, columns="model", values=row.metric)
        if y == "chance":
            z[y] = 0.5
        diff = (z[x] - z[y]).dropna()
        person = diff.groupby("person").mean().values
        signs_by_group.append(
            [int((person > 1e-10).sum()), int((person < -1e-10).sum())]
        )
        assert len(diff) == row.visits and len(person) == row.n
        boot = np.random.default_rng(row.seed).choice(person, (10000, row.n)).mean(1)
        np.testing.assert_allclose(
            np.quantile(boot, [0.025, 0.975]), [row.lo, row.hi], rtol=0, atol=1e-10
        )
        signs = np.array(list(product([-1, 1], repeat=row.n)))
        prob = (np.abs(signs @ person) >= abs(person.sum()) - 1e-10).mean()
        np.testing.assert_allclose(
            [person.mean(), prob], [row.estimate, row.p], atol=1e-10
        )
    book["Effects"][["positive", "negative"]] = signs_by_group
    book["Effects"].to_csv(OUT / "calibration.csv", index=False)
    for _, g in book["Effects"].groupby("family"):
        np.testing.assert_allclose(multipletests(g.p, method="holm")[1], g.p_holm)


def effect(d, site, contrast, family, baseline=0):
    """Average visits within participants. Report paired sign-flip p and pointwise CI."""
    d = d.dropna()
    diff = d.groupby(level="person").mean().to_numpy()
    n = len(diff)
    if n < 3:
        raise ValueError("Insufficient independent participants")
    signs = np.array(list(product([-1, 1], repeat=n)))
    prob = (np.abs(signs @ diff) >= abs(diff.sum()) - 1e-10).mean()
    lo, hi = np.quantile(rng.choice(diff, (10000, n)).mean(1), [0.025, 0.975])
    return {
        "family": family,
        "task": site,
        "contrast": contrast,
        "people": n,
        "blocks": len(d),
        "estimate": diff.mean() + baseline,
        "lo": lo + baseline,
        "hi": hi + baseline,
        "positive": (diff > 1e-10).sum(),
        "negative": (diff < -1e-10).sum(),
        "p": prob,
    }


def parity(s, a):
    # For each observed position, record whether a fixed odd-right orientation would be correct.
    pooled = (s.true_leg == s.odd).groupby(
        [s[c] for c in KEY + ["true_leg"]]
    ).mean().groupby(level=KEY).mean() * 100
    r = a.set_index(KEY).sort_index()
    r["odd_right"] = pooled
    d = s[s.complete].groupby(["task", "person", "odd"]).true_leg.mean().mul(100)
    prevalence = d.groupby(["task", "odd"]).mean().rename("pct_right").reset_index()
    prevalence.to_csv(OUT / "position.csv", index=False)
    # Average ROC area and BACC within odd and even positions. Each stratum needs both legs.
    for model in ["A", "C", "D"]:
        x = measure(s[s.complete], model, KEY + ["odd"])[["auc", "bacc"]].dropna()
        complete = x.groupby(level=KEY).filter(lambda b: len(b) == 2)
        r = r.join(complete.groupby(level=KEY).mean().add_prefix(model + "_matched_"))
    vals = (
        s.groupby(KEY + ["odd", "true_leg"])
        .size()
        .unstack(["odd", "true_leg"], fill_value=0)
    )
    r["minimum_cell"] = vals.min(axis=1)
    return r


def order_control(g):
    # The orientation for test j is determined before consulting that visit's labels.
    ref = g.groupby(level=["person", "task"]).odd_right.transform(
        lambda y: y.shift().expanding().mean()
    )
    d = g[ref.notna()].copy()
    d["rule"] = 50 + np.sign((ref - 50).round(10)) * (g.odd_right - 50)
    return d


def average(d, columns):
    return d[columns].groupby(level="person").mean().mean().to_dict()


def characterize(r, v, s):
    tests, order_table, match_table = [], [], []
    for task in ("BarTrn1", "Trn1"):
        all_days = r[r.index.get_level_values("task") == task]
        g = all_days[all_days.complete]
        raw = v[v.task == task].pivot(index=KEY, columns="model", values="auc")
        daily = v[v.task == task].pivot(index=KEY, columns="model", values="bacc")
        for title, days in [("All retained", all_days), ("Intact", g)]:
            d = order_control(days)
            d["D"] = daily.D
            d = d.dropna(subset=["D"])
            order_table.append(
                dict(
                    task=task,
                    selection=title,
                    blocks=len(d),
                    people=d.index.get_level_values("person").nunique(),
                    trials=int((d.left_test + d.right_test).sum()),
                    **average(d, ["rule", "D"]),
                )
            )
            tests.append(
                effect(d.rule - 50, task, title + " rule vs 50", "Position", 50)
            )
            tests.append(
                effect(d.rule - d.D, task, title + " rule minus D", "Position")
            )
        for title, select in [
            ("All", g),
            ("No report", g[~g.flagged]),
            ("Min 2", g[g.minimum_cell >= 2]),
        ]:
            u = select.dropna(subset=["C_matched_auc", "D_matched_auc"]).copy()
            u["D_auc"] = raw.D
            u["A_auc"] = raw.A
            u["D"] = daily.D
            u["C"] = daily.C
            match_table.append(
                dict(
                    task=task,
                    selection=title,
                    blocks=len(u),
                    people=u.index.get_level_values("person").nunique(),
                    trials=int((u.left_test + u.right_test).sum()),
                    **average(
                        u,
                        [
                            "C",
                            "D",
                            "C_matched_bacc",
                            "D_matched_bacc",
                            "A_auc",
                            "D_auc",
                            "A_matched_auc",
                            "D_matched_auc",
                        ],
                    ),
                )
            )
            for key, measure, baseline in [
                ("D AUC vs chance", u.D_matched_auc - 0.5, 0.5),
                ("D minus A AUC", u.D_matched_auc - u.A_matched_auc, 0),
                ("D BACC vs chance", u.D_matched_bacc - 50, 50),
                ("D minus C BACC", u.D_matched_bacc - u.C_matched_bacc, 0),
            ]:
                tests.append(effect(measure, task, key, "Parity " + title, baseline))
            if task == "BarTrn1" and title == "No report":
                for feature in ["prefix_mu_db", "prefix_beta_db", "prefix_separation"]:
                    for outcome in ["D_matched_auc", "D_matched_bacc"]:
                        a = []
                        for person, group in u.groupby(level="person"):
                            z = group[[feature, outcome]].dropna()
                            if len(z) >= 5 and z.nunique().min() >= 2:
                                x = z[feature] * (
                                    1 if feature.endswith("separation") else -1
                                )
                                a.append(
                                    (person, spearmanr(x, z[outcome]).statistic, len(z))
                                )
                        values = pd.DataFrame(
                            a, columns=["person", "rho", "blocks"]
                        ).set_index("person")
                        row = effect(
                            values.rho,
                            task,
                            feature + " vs " + outcome,
                            "Exploratory physiology",
                        )
                        row["blocks"] = values.blocks.sum()
                        tests.append(row)
    result = pd.DataFrame(tests)
    result["p_holm"] = result.groupby("family").p.transform(
        lambda p: multipletests(p, method="holm")[1]
    )
    result.to_csv(OUT / "additional.csv", index=False)
    pd.DataFrame(order_table).to_csv(OUT / "order.csv", index=False)
    pd.DataFrame(match_table).to_csv(OUT / "matched.csv", index=False)


def main(folder):
    if not __debug__:
        raise ValueError("Enable validation assertions.")
    b, s, v, p, a = read(folder)
    verify(b, s, v, p)
    print(
        "Verified",
        len(s),
        "trials,",
        len(v),
        "model-block results,",
        len(p),
        "participant-model means and",
        len(b["Effects"]),
        "contrasts.",
    )
    r = parity(s, a)
    characterize(r, v, s)
    print(
        "Blocks with complete marker counts", r.groupby("task").complete.sum().to_dict()
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
