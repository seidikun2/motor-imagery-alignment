"""Continuous practice trajectories, within-person associations and held-out BACC.

All models are cohort-specific. Missing observations are excluded per estimand.
Each prediction targets the person's mean BACC after the source visit.
Dimension uses the participation ratio of source hand-trial variance, noise
included. It does not estimate the number of motor representations.

Visit effects and participant intercepts absorb common time changes and
stable participant differences in the within-person estimates. Between-person
estimates use participant means and adjust for mean visit time. Each association
includes the corresponding band's SNR when measured. Known groups enter as
an arm-by-session interaction and, where identifiable, an arm main effect.
At least ten people are required for inference, and for reporting continuous
random slopes at least ten people need three observed visits each.

Clean first-half sensitivities share one Holm family across bands, outcomes
and cohorts. Distance, scatter and participation-ratio slopes form a separate
geometry family for each fixed term. Forecast increments share one family.
"""

import warnings

import numpy as np
import pandas as pd
from scipy.stats import t
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from ..replay_stats import holm

PVC = "late_cursor_pct"
EARLY = "early_cursor_pct"
MARKERS = ("beta_db", "mu_db")
CLEAN = ("beta_clean_db", "mu_clean_db")
DIMENSION = "participation_ratio"
GEOMETRY = ("distance", "right_scatter", "left_scatter", DIMENSION)
CURVES = (
    PVC,
    "split_bacc",
    "late_bacc",
    "separation",
    "agreement",
    *MARKERS,
    *GEOMETRY,
)
BASE = ("split_bacc", "mu_snr_db", "beta_snr_db")
ADDITIONS = {
    "Base": (),
    "Agreement": ("agreement",),
    "Mu": ("mu_db",),
    "Beta": ("beta_db",),
    "Dimension": (DIMENSION,),
    "All": ("agreement", *MARKERS, DIMENSION),
}
MIN_PEOPLE = 10
INTERVAL = dict.fromkeys(("estimate", "se", "lo", "hi", "p", "p_holm"))


def _interval(row, estimate, se):
    """Pointwise t interval. Small cohorts retain estimates without inference."""
    row["estimate"] = float(estimate)
    if row["n"] < MIN_PEOPLE or not np.isfinite(se) or se < 1e-12:
        row["status"] = "Descriptive"
        return
    df = row["n"] - 1
    width = t.ppf(0.975, df) * se
    row.update(
        se=se,
        lo=estimate - width,
        hi=estimate + width,
        p=2 * t.sf(abs(estimate / se), df),
    )


def _groups(d):
    """Return a centered group indicator only when both known arms are available."""
    if d.group.isna().any() or set(d.group) != {"MBSR", "Waitlist"}:
        return None
    mbsr = d.group.eq("MBSR").astype(float)
    return mbsr - mbsr.groupby(d.participant).first().mean()


def _curve(d, outcome, tables):
    """REML random intercept and slope. BLUPs are descriptive, never predictors."""
    d = d.dropna(subset=[outcome])
    n = d.participant.nunique()
    if not n:
        return
    people = d.groupby("participant").indices
    group = _groups(d)
    row = dict(
        outcome=outcome,
        term="Session",
        n=n,
        visits=len(d),
        group_adjusted=group is not None,
        status="OK",
        slope_sd=None,
        **INTERVAL,
    )
    tables["C Curves"].append(row)
    if n < MIN_PEOPLE or sum(len(i) >= 3 for i in people.values()) < MIN_PEOPLE:
        row["status"] = "Too few people with three visits"
        return
    y = d[outcome].to_numpy(float)
    days = d.session.to_numpy(float)
    scale = y.std()
    if scale < 1e-10:
        row["status"] = "Constant outcome"
        return
    z = np.column_stack((np.ones(len(y)), (days - days.mean()) / days.std()))
    x = z if group is None else np.column_stack((z, z * group.to_numpy()[:, None]))
    model = MixedLM((y - y.mean()) / scale, x, d.participant.to_numpy(), exog_re=z)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.filterwarnings(
                "ignore", message="Random effects covariance is singular"
            )
            fit = model.fit(reml=True, method=["lbfgs", "powell"], disp=False)
        if not fit.converged or not np.isfinite(fit.params).all() or not fit.scale > 0:
            row["status"] = "REML did not converge"
            return
        # GLS scores by person also work when random variance is on the boundary.
        bread = np.zeros((x.shape[1], x.shape[1]))
        scores, curves = [], []
        factor = scale / days.std()
        for pid, i in people.items():
            v = z[i] @ fit.cov_re @ z[i].T + fit.scale * np.eye(len(i))
            residual = model.endog[i] - x[i] @ fit.fe_params
            solved = np.linalg.solve(v, residual)
            bread += x[i].T @ np.linalg.solve(v, x[i])
            scores.append(x[i].T @ solved)
            if len(i) >= 3:
                random = fit.cov_re @ z[i].T @ solved
                fitted = y.mean() + scale * (x[i] @ fit.fe_params + z[i] @ random)
                curves.append(
                    {
                        "participant": pid,
                        "outcome": outcome,
                        "visits": len(i),
                        "first": int(days[i[0]]),
                        "last": int(days[i[-1]]),
                        "observed_first": y[i[0]],
                        "observed_last": y[i[-1]],
                        "fitted_first": fitted[0],
                        "fitted_last": fitted[-1],
                        "slope": (fitted[-1] - fitted[0]) / (days[i[-1]] - days[i[0]]),
                    }
                )
        influence = np.linalg.solve(bread, np.array(scores).T)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        row["status"] = "Singular mixed model"
        return
    tables["C Trajectories"].extend(curves)
    correction = n / (n - 1) * (len(y) - 1) / (len(y) - x.shape[1])
    row["slope_sd"] = factor * np.sqrt(max(0, fit.cov_re[1, 1]))
    for j in range(1, x.shape[1], 2):
        if j == 3:
            row = dict(row, term="MBSR x session", status="OK", **INTERVAL)
            tables["C Curves"].append(row)
        _interval(
            row,
            fit.fe_params[j] * factor,
            np.linalg.norm(influence[j]) * factor * np.sqrt(correction),
        )


def _association(d, marker, outcome, level, analysis):
    """Partial out nuisance terms, then use CR1 with one score per participant."""
    snr = marker.split("_", 1)[0] + "_snr_db"
    controls = [snr] if d[snr].notna().any() else []
    if "early pvc" in analysis.lower():
        controls.append(EARLY)
    if analysis.startswith("No S5"):
        d = d[d.session != 5]
    d = d.dropna(subset=[marker, outcome, *controls])
    within = level == "Within"
    if within:
        d = d[d.groupby("participant").session.transform("size") >= 2]
    group = _groups(d)
    n = d.participant.nunique()
    row = dict(
        level=level,
        analysis=analysis,
        outcome=outcome,
        marker=marker,
        n=n,
        visits=len(d),
        snr_adjusted=snr in controls,
        group_adjusted=group is not None,
        status="OK",
        **INTERVAL,
        per_sd=None,
    )
    if n < 3:
        row["status"] = "Too few participants"
        return row
    if group is not None:
        d = d.assign(arm=group, interaction=group * d.session)
        controls.extend(["interaction"] if within else ["arm", "interaction"])
    if within:
        nuisance = [
            pd.get_dummies(d.participant, dtype=float),
            pd.get_dummies(d.session, dtype=float, drop_first=True),
        ]
    else:
        # Give each person a single vote, regardless of visit count.
        d = d.groupby("participant", as_index=False).mean(numeric_only=True)
        nuisance = [np.ones(len(d)), d.session]
    design = np.column_stack([*nuisance, d[controls]])
    xy = d[[marker, outcome]].to_numpy(float)
    coef, _, rank, _ = np.linalg.lstsq(design, xy, rcond=None)
    x, y = (xy - design @ coef).T
    df = len(d) - rank - 1
    if df <= 0 or x @ x < 1e-12:
        row["status"] = "No independent variation"
        return row
    b = (x @ y) / (x @ x)
    score = x * (y - x * b) / (x @ x)
    influence = np.bincount(pd.factorize(d.participant)[0], weights=score)
    se = np.linalg.norm(influence) * np.sqrt(n / (n - 1) * (len(d) - 1) / df)
    row["per_sd"] = b * np.sqrt(x @ x / (df + 1))
    _interval(row, b, se)
    return row


def _lopo(x, y):
    """Ridge with unit penalty on standardized slopes and a free intercept."""
    predictions = np.empty(len(y))
    for i in range(len(y)):
        train = np.arange(len(y)) != i
        center, sd = x[train].mean(0), x[train].std(0)
        z = (x - center) / np.where(sd > 1e-10, sd, 1)
        a, target = z[train], y[train]
        weights = np.linalg.solve(
            a.T @ a + np.eye(a.shape[1]), a.T @ (target - target.mean())
        )
        predictions[i] = target.mean() + z[i] @ weights
    return predictions


def _prediction(d, tables):
    """Jackknife deletes one person and refits all remaining held-out predictions."""
    source = d[d.session == d.source].set_index("participant")
    future = d[d.session > d.source].groupby("participant").bacc.agg(["mean", "count"])
    available = source[[*BASE, *ADDITIONS["All"]]].join(future)
    matched = available.dropna()
    missing_dimension = int(source[DIMENSION].isna().sum())
    status = "Too few complete participants"
    if source.empty:
        status = "Source visit unavailable"
    elif not available["mean"].notna().any():
        status = "No follow-up BACC"
    elif missing_dimension == len(source):
        status = "Source participation ratio unavailable"
    elif not source[list(BASE[1:])].notna().all(axis=1).any():
        status = "SNR unavailable"
    n = len(matched)
    y = matched["mean"].to_numpy(float)
    held = matched[["count", "mean"]].rename(
        columns={"count": "visits", "mean": "observed"}
    )
    for model, extra in ADDITIONS.items():
        row = dict(
            model=model,
            n=n,
            available=len(source),
            missing_dimension=missing_dimension,
            status="OK",
            mae=None,
            gain_pp=None,
            **INTERVAL,
        )
        tables["C Prediction"].append(row)
        if n < 4:
            row["status"] = status
            continue
        x = matched[[*BASE, *extra]].to_numpy(float)
        pred = _lopo(x, y)
        held[model.lower()] = pred
        row["mae"] = np.abs(pred - y).mean()
        delete = np.zeros(n)
        if n >= MIN_PEOPLE:
            for i in range(n):
                keep = np.arange(n) != i
                delete[i] = np.abs(_lopo(x[keep], y[keep]) - y[keep]).mean()
        if model == "Base":
            reference, ref_delete = row["mae"], delete
        else:
            row["gain_pp"] = reference - row["mae"]
            se = np.sqrt(n - 1) * (ref_delete - delete).std()
            _interval(row, row["gain_pp"], se)
    if n >= 4:
        tables["C Held out"].extend(held.reset_index().to_dict("records"))


def analyse(visits):
    """Return linked cohort estimates and private individual summaries for XLSX."""
    out = {
        key: []
        for key in (
            "C Curves",
            "C Trajectories",
            "C Associations",
            "C Prediction",
            "C Held out",
        )
    }
    if not visits:
        return out
    frame = pd.DataFrame(visits).sort_values(["dataset", "participant", "session"])
    if frame.duplicated(["dataset", "participant", "session"]).any():
        raise ValueError("Duplicate participant session")
    if "group" not in frame:
        frame["group"] = None
    for key in (*CURVES, *CLEAN, "mu_snr_db", "beta_snr_db", EARLY, "bacc"):
        frame[key] = (
            frame[key].astype(float).replace([np.inf, -np.inf], np.nan)
            if key in frame
            else np.nan
        )
    frame.loc[frame.session <= frame.source, ["bacc", "late_bacc"]] = np.nan
    for site, d in frame.groupby("dataset"):
        if (
            d.source.isna().any()
            or d.source.nunique() != 1
            or (d.groupby("participant").group.nunique() > 1).any()
        ):
            raise ValueError(f"Inconsistent source or group in {site}")
        tables = {key: [] for key in out}
        for outcome in CURVES:
            _curve(d, outcome, tables)
        for outcome in (PVC, "separation", "late_bacc"):
            if not d[outcome].notna().any():
                continue
            variants = ["All visits"]
            if outcome == PVC:
                variants += ["No S5", "Early PVC", "No S5 + early PVC"]
            for analysis in variants:
                for level in ("Within", "Between"):
                    for marker in MARKERS:
                        tables["C Associations"].append(
                            _association(d, marker, outcome, level, analysis)
                        )
            for marker in CLEAN:
                if d[marker].notna().any():
                    tables["C Associations"].append(
                        _association(d, marker, outcome, "Within", "Clean first half")
                    )
        _prediction(d, tables)
        for key, rows in tables.items():
            out[key].extend(dict(dataset=site, **r) for r in rows)
    families = {}
    for r in out["C Curves"]:
        if r["estimate"] is not None:
            kind = "Geometry" if r["outcome"] in GEOMETRY else "Curves"
            families.setdefault(kind + " / " + r["term"], []).append(r)
    for r in out["C Associations"]:
        if r["n"] >= MIN_PEOPLE:
            scope = {
                "All visits": r["outcome"],
                "Clean first half": "Clean first half",
            }.get(r["analysis"], "PVC sensitivity")
            families.setdefault(r["level"] + " / " + scope, []).append(r)
    families["Forecast"] = [
        r for r in out["C Prediction"] if r["model"] != "Base" and r["n"] >= MIN_PEOPLE
    ]
    for name, rows in families.items():
        holm(rows, "C " + name)
    return out
