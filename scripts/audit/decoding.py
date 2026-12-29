"""Reproduce the review from aggregate study exports and pseudonymised trial scores."""

import io
import zipfile

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests


def estimate(x, *, test=False):
    """Fixed-model percentile intervals and conditional, paired sign flips."""
    x = np.asarray(x, dtype=float)
    assert np.isfinite(x).all()
    n = len(x)
    mean = x.mean()
    rng = np.random.default_rng(42)
    boot = np.concatenate([rng.choice(x, (2000, n)).mean(1) for _ in range(50)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    out = {"n": n, "estimate": mean, "lo": lo, "hi": hi, "median": np.median(x)}
    if test:
        exact = n <= 18
        runs = 2**n if exact else 99999
        count = 0
        for start in range(0, runs, 4096):
            idx = np.arange(start, min(start + 4096, runs))
            bits = (
                ((idx[:, None] >> np.arange(n)) & 1)
                if exact
                else rng.integers(0, 2, (len(idx), n))
            )
            count += (np.abs(((bits * 2 - 1) * x).mean(1)) >= abs(mean) - 1e-12).sum()
        out.update(
            improved=int((x > 0).sum()),
            p=(count + int(not exact)) / (runs + int(not exact)),
        )
    return out


def adjusted(rows):
    df = pd.DataFrame(rows)
    df["p_holm"] = multipletests(df.p, method="holm")[1]
    return df


def get_tables(root):
    def read(name, member):
        files = list(root.rglob(name + ".zip"))
        if len(files) != 1:
            raise ValueError(f"Expected exactly one {name}.zip")
        with zipfile.ZipFile(files[0]) as z:
            return io.BytesIO(z.read(member))

    def tab(name, page, header=1):
        return pd.read_excel(read(name, "Results.xlsx"), sheet_name=page, header=header)

    def csv(name, member):
        return pd.read_csv(read(name, member + ".csv"), low_memory=False)

    tables = {}
    scores = csv("report", "scores")
    assert np.allclose(scores.bacc, (scores.left + scores.right) / 2)
    rows = []
    for group, g in scores.groupby(["dataset", "source", "target", "model", "method"]):
        g = g.sort_values("participant")
        assert not g.participant.duplicated().any()
        rows.append(
            dict(
                zip(["dataset", "source", "target", "model", "method"], group),
                **estimate(g.bacc),
                tests=g.n_test.sum(),
                auc=g.auc.mean() / 100,
                at_least_80=(g.bacc >= 80).sum(),
            )
        )
    tables["Transfer"] = pd.DataFrame(rows)
    b = scores.query("dataset=='bnci2a' and model=='bank'").sort_values("bacc")
    tables["BCI IV 2a"] = b[["bacc", "left", "right", "auc", "n_test"]].assign(
        rank=range(1, len(b) + 1), auc=b.auc / 100
    )
    s = scores.query("dataset=='bnci2a'")
    bank = s.query("model=='bank'").set_index("participant").bacc
    rows = []
    for (model, method), g in s.query("model!='bank'").groupby(["model", "method"]):
        assert g.n_test.sum() == b.n_test.sum()
        rows.append(
            dict(
                model=model,
                method=method,
                **estimate(bank - g.set_index("participant").bacc, test=True),
            )
        )
    tables["Bank minus alternative"] = adjusted(rows)
    d = tab("study", "effects", 0)
    a = tab("study", "accuracy", 0)
    tables["Calibration"] = d.query("contrast=='more_oas' and reference=='oas'").merge(
        a.query("model=='more_oas'")[["dataset", "train_n"]],
        on="dataset",
        validate="one_to_one",
    )
    tables["Study contrasts"] = d
    u = csv("overnight", "transfer").query(
        "task=='UD' and profile=='5-35' and k=='16' and decoder=='lr' and selection=='fixed' and budget==16"
    )
    rows = []
    deltas = []
    for (first, last), z in u.groupby(["source", "target"]):
        g = z.query("method=='translation'").set_index("participant").sort_index()
        assert np.allclose(g.ba_pct, (g.both + g.rest) / 2)
        ref = z.query("method=='identity'").set_index("participant").sort_index()
        assert g.n_test.equals(ref.n_test)
        key = {"source": first, "target": last, "tests": g.n_test.sum()}
        rows.append(
            dict(
                **key,
                **estimate(g.ba_pct),
                both=g.both.mean(),
                rest=g.rest.mean(),
                both_above_50=((g.both > 50) & (g.rest > 50)).sum(),
                reference=ref.ba_pct.mean(),
            )
        )
        deltas.append(dict(**key, **estimate(g.ba_pct - ref.ba_pct, test=True)))
    tables["Rest"] = pd.DataFrame(rows)
    tables["Rest gains"] = adjusted(deltas)
    cols = ["task", "participant"]
    t = (
        tab("study-audit", "T temporal")
        .query("train_ms==test_ms")
        .pivot(index=cols, columns="train_ms", values="bacc")
    )
    s = (
        tab("study-audit", "T scores")
        .query("method=='beta'")
        .set_index(cols)
        .sort_index()
    )
    assert s.index.equals(t.index)
    v = t.rename(columns=lambda x: f"{x} to {x + 1000}").join(
        s.bacc.rename("500 to 2000")
    )
    rows = []
    deltas = []
    for task, g in v.groupby(level=0):
        for window, x in g.items():
            rows.append(
                dict(
                    task=task,
                    window_ms=window,
                    tests=int(s.loc[task].n_test.sum()),
                    **estimate(x),
                )
            )
        for ref, alt in [
            ("500 to 1500", "500 to 2000"),
            ("1000 to 2000", "500 to 2000"),
            ("500 to 1500", "1000 to 2000"),
        ]:
            deltas.append(
                dict(
                    task=task,
                    reference_ms=ref,
                    alternative_ms=alt,
                    **estimate(g[alt] - g[ref], test=True),
                )
            )
    tables["Windows"] = pd.DataFrame(rows)
    tables["Window changes"] = adjusted(deltas)
    tables["Sequence control"] = tab("study-audit", "A statistics")
    d = tab("extensive", "B Geometry")
    d = d[
        ((d.dataset == "stieger") & (d.task == "2D control"))
        | ((d.dataset == "zhou") & (d.task == "Four classes"))
    ].copy()
    d["distance"] = (d.d2_1_4 + d.d2_2_4) / 2 - d.d2_1_2 / 4
    rows = []
    deltas = []
    for dataset, g in d.groupby("dataset"):
        phases = g.pivot(
            index=["participant", "session"], columns="phase", values="distance"
        )
        assert phases.notna().all().all()
        w = phases.groupby(level=0).mean()
        for phase, x in w.items():
            rows.append(
                dict(dataset=dataset, phase=phase, visits=len(phases), **estimate(x))
            )
        for ref, alt in [("Pre-cue", "Task"), ("Pre-cue", "Cue"), ("Cue", "Task")]:
            deltas.append(
                dict(
                    dataset=dataset,
                    reference=ref,
                    phase=alt,
                    **estimate(w[alt] - w[ref], test=True),
                )
            )
    tables["Rest geometry"] = pd.DataFrame(rows)
    tables["Geometry changes"] = adjusted(deltas)
    # Earlier archive. The expanded fit used every balanced example available.
    blocks = tab("mi12-within", "Blocks").query("status=='OK'")
    trials = tab("mi12-within", "Trials").query("phase=='late'")
    keys = ["task", "person", "day"]
    pred = ["task_pred", "expanded_pred"]
    rows = []
    for task, z in blocks.groupby("task"):
        g = z.query("expanded_per_leg==4")
        late = trials.merge(g[keys], on=keys, validate="many_to_one")
        ok = late[pred].eq(late.leg, axis=0) * 100
        assert late[pred].notna().all().all()
        rec = late[keys + ["leg"]].join(ok).groupby(keys + ["leg"])[pred].mean()
        assert len(rec) == 2 * len(g)
        acc = rec.groupby(keys).mean()
        assert np.allclose(
            acc, g.set_index(keys).sort_index()[["task_pct", "expanded_pct"]]
        )
        m = acc.groupby(level="person").mean()
        rows.append(
            dict(
                task=task,
                blocks=len(g),
                eligible=(z.expanded_per_leg >= 4).sum(),
                tests=len(late),
                six=m.task_pred.mean(),
                eight=m.expanded_pred.mean(),
                **estimate(m.expanded_pred - m.task_pred, test=True),
            )
        )
    tables["Six vs eight"] = adjusted(rows)
    return tables
