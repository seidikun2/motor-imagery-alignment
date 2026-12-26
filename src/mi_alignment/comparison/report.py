"""Vector figures with editable labels. Only aggregate outputs enter the archive."""

from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

INK = "#142e43"
ACCENT = "#007568"
MUTED = "#4d6879"
NAMES = {
    "mi12_Trn1": "MI-12 training",
    "mi12_BarTrn1": "MI-12 feedback",
    "stieger": "Stieger",
    "bnci2a": "BNCI 2a",
    "openbmi": "OpenBMI",
    "zhou": "Zhou",
    "farabbi": "Farabbi",
    "imu": "IMU-MI_A",
    "zuo": "Zuo (A/B)",
}


def page(title, method, footer):
    fig = Figure(figsize=(8.27, 10.1))
    fig.text(0.055, 0.949, title, size=19, weight="bold", color=INK)
    fig.text(0.055, 0.922, method, size=9, color=MUTED, va="top", linespacing=1.5)
    fig.text(0.055, 0.045, footer, size=8.5, linespacing=1.4, color=MUTED)
    return fig


def overview(tables):
    fig = page(
        "Cohort and trial counts",
        "Chronological replay within each dataset and task. The first half supplies calibration data.\nThe second half supplies test trials. All counts refer to the current run.",
        "MI-12 conditions can include the same people. Counts cannot be added across conditions.\nMissing inputs and recording failures are listed in the workbook. All analyses are exploratory.",
    )
    cols = (0.055, 0.33, 0.46, 0.59, 0.72, 0.84)

    def row(y, values, weight="normal"):
        for x, value in zip(cols, values):
            fig.text(x, y, value, size=9, weight=weight, color=INK)

    row(0.825, ["Dataset", "People", "Visits", "Trials", "Test", "Status"], "bold")

    def count(value):
        return f"{value:,.0f}" if pd.notna(value) else "–"

    for i, r in enumerate(tables["coverage"].itertuples()):
        row(
            0.783 - 0.037 * i,
            [
                NAMES[r.dataset],
                count(r.people),
                count(r.visits),
                count(getattr(r, "trials", None)),
                count(getattr(r, "test_trials", None)),
                r.status,
            ],
        )
    fig.text(0.055, 0.407, "Balanced accuracy", color=INK, weight="bold", size=13)
    fig.text(
        0.055,
        0.38,
        "Log mu and beta power with logistic regression. Three early trials per class.",
        size=9,
        color=MUTED,
    )
    if "accuracy" in tables:
        df = tables["accuracy"].query("model == 'power' and people >= 3")
        if len(df):
            ax = fig.add_axes((0.28, 0.134, 0.61, 0.215))
            ax.axvline(50, color=MUTED, ls="--", lw=1)
            ax.hlines(np.arange(len(df)), 50, df.bacc, color=ACCENT, lw=2)
            ax.scatter(df.bacc, np.arange(len(df)), s=23, color=ACCENT)
            ax.set_yticks(np.arange(len(df)), df.dataset.map(NAMES), fontsize=8)
            ax.set_xlim(
                max(0, min(40, df.bacc.min() - 8)), min(105, max(70, df.bacc.max() + 8))
            )
            for j, b in enumerate(df.bacc):
                ax.text(
                    b + 0.7 if b >= 50 else b - 0.7,
                    j,
                    f"{b:.1f}",
                    ha="left" if b >= 50 else "right",
                    va="center",
                    size=8,
                )
            ax.set_ylim(len(df) - 0.5, -0.5)
            ax.set_xlabel("Mean participant BACC (%)", size=9)
    return fig


def forest(title, method, rows, *, correlation=False, archived=False):
    """Columns are label, N, estimate, lower, upper and Holm p."""
    unit = "Spearman ρ" if correlation else "Δ BACC (pp)"
    footer = (
        "Original paired contrasts and 95% intervals. The MI-12 archive lacks adjusted p-values.\n"
        "Shared training samples limit inference across held-out participants."
        if archived
        else "95% participant bootstrap intervals. Holm correction within dataset, task and test family.\n"
        "A dash indicates unavailable inference. Workbook tables include all eligible contrasts."
    )
    fig = page(title, method, footer)
    n = len(rows)
    extent = (
        1
        if correlation
        else max(
            3, np.ceil(np.nanmax(np.abs([[r[2], r[3], r[4]] for r in rows])) * 1.1)
        )
    )
    ax = fig.add_axes([0.39, 0.14, 0.245, 0.663])
    ax.axvline(0, ls="--", color=MUTED, lw=0.8)
    ax.set_xlim(-extent, extent)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_yticks([])
    ax.tick_params(labelsize=8)
    ax.set_xlabel(unit, fontsize=9)
    for x, label in (
        (0.055, "Comparison"),
        (0.342, "N"),
        (0.66, "Estimate [95% CI]"),
        (0.899, "Holm p"),
    ):
        fig.text(x, 0.826, label, color=INK, weight="bold", size=8)
    for i, (label, n_people, est, lo, hi, p) in enumerate(rows):
        color = ACCENT if p < 0.05 else INK
        y = 0.803 - (i + 0.5) * 0.663 / n
        interval = "–"
        if np.isfinite(lo) and np.isfinite(hi):
            ax.hlines(i, lo, hi, color=color, lw=1.5)
            interval = f"[{lo:.2f}, {hi:.2f}]"
        ax.scatter(est, i, s=20, color=color, zorder=3)
        p_label = "–" if pd.isna(p) else "<.001" if p < 0.001 else f"{p:.3f}"
        for x, value in (
            (0.055, label),
            (0.342, str(int(n_people))),
            (0.66, f"{est:+.2f}  {interval}"),
            (0.899, p_label),
        ):
            fig.text(x, y, value, va="center", color=color, size=8)
    return fig


def historical(tables):
    if "encoder_effects" not in tables:
        return
    e = tables["encoder_effects"].query("comparison == 'paired'")
    for mi in (False, True):
        items = []
        for r in e.itertuples():
            if mi:
                if (
                    r.dataset != "MI-12"
                    or r.window != "start250"
                    or not isinstance(r.size, str)
                    or r.reference not in ("OAS-TS-LR", r.size + "-random-mean")
                ):
                    continue
                design = {
                    "Previous_to_Trn": "Prior",
                    "Trn_to_Bar": "Bar",
                    "LOSO": "LOSO",
                }[r.design]
                ref = "OAS" if r.reference == "OAS-TS-LR" else "random"
                label = f"{design}  ·  {r.size} − {ref}"
            else:
                if (
                    r.dataset == "MI-12"
                    or r.model != "Frozen"
                    or r.reference not in ("Random", "Beta")
                ):
                    continue
                label = f"{NAMES[r.dataset]}  ·  {r.size} − {r.reference}"
            items.append((label, r.people, r.estimate_pp, r.lo_pp, r.hi_pp, r.p_holm))
        if items:
            method = (
                "MI-12. Layer 3 of frozen UBM, 250–1,250 ms after marker 781. LOSO holds out one person.\nPrior uses the preceding paired visit. Bar transfers training to feedback on the same date.\nRandom averages three initializations. OAS uses covariance tangent features."
                if mi
                else "Hand imagery. Frozen UBM versus random weights or beta covariance, 2–3 s after the cue.\nStieger uses session 5 for transfer to session 7 onward. The other datasets use session 1.\nEach row uses matched participants from the archived evaluation."
            )
            yield forest(
                "Pretraining in MI-12" if mi else "Pretraining in hand imagery",
                method,
                items,
                archived=True,
            )


def figures(tables):
    yield overview(tables)
    if "effects" in tables:
        for title, method, names in (
            (
                "Classifier validation",
                "BACC relative to logistic regression on 8–12 and 13–30 Hz channel power.\nSVM uses an RBF kernel. OAS uses 8–30 Hz covariance tangent features.\nSix labeled calibration trials per visit. All comparisons use identical late trials.",
                {"svm": "SVM", "oas": "OAS", "lda": "LDA"},
            ),
            (
                "Neural classifiers",
                "EEGNeX and EEGConformer use the same calibration trials as pooled power features.\nCBraMod uses six calibration trials, compared with identical random-weight encoders.\nThree seeds for supervised fits and random encoders. The test half is held out.",
                {"eegnex": "EEGNeX", "conformer": "EEGConformer", "cbramod": "CBraMod"},
            ),
            (
                "Alignment and transfer",
                "EA and translation use six unlabeled target trials and a previous-visit OAS classifier.\nSelection uses mean BACC on earlier visits only, compared with fixed power features.\nAll three effects refer to late test trials of the current visit.",
                {"ea": "EA", "shift": "Translation", "selected": "Selection"},
            ),
        ):
            rows = [
                (
                    NAMES[r.dataset] + "  ·  " + names[r.contrast],
                    r.n,
                    r.estimate,
                    getattr(r, "lo", np.nan),
                    getattr(r, "hi", np.nan),
                    getattr(r, "p_holm", np.nan),
                )
                for r in tables["effects"].itertuples()
                if r.n >= 3
                and r.contrast in names
                and (
                    r.reference in ("pool_power", "cbramod_random")
                    if r.family == "neural"
                    else r.reference in ("power", "previous")
                )
            ]
            if rows:
                yield forest(title, method, rows)
    if "followup" in tables:
        rows = [
            (
                NAMES[r.dataset]
                + "  ·  "
                + {
                    "beta_central_db": "Central beta",
                    "beta_laplacian_db": "Laplacian beta",
                    "beta_lateral_db": "Lateral beta",
                    "split_cosine": "Cosine",
                }[r.contrast],
                r.n,
                r.estimate,
                r.lo,
                r.hi,
                r.p_holm,
            )
            for r in tables["followup"].itertuples()
            if r.n >= 3
            and r.contrast
            in (
                "beta_lateral_db",
                "beta_laplacian_db",
                "beta_central_db",
                "split_cosine",
            )
        ]
        if rows:
            yield forest(
                "Longitudinal analysis",
                "Current beta change or split-half cosine versus next-visit BACC.\nPartial Spearman correlations control for current BACC and visit index within person.\nEach person contributes one coefficient from at least six visit pairs.",
                rows,
                correlation=True,
            )
    if "associations" in tables:
        names = {"beta_lateral_db": "Lateral", "beta_central_db": "Central"}
        rows = [
            (
                NAMES[r.dataset] + "  ·  " + names[r.contrast] + " / " + r.analysis,
                r.n,
                r.estimate,
                r.lo,
                r.hi,
                r.p_holm,
            )
            for r in tables["associations"].itertuples()
            if r.target == "power" and r.contrast in names and pd.notna(r.estimate)
        ]
        if rows:
            yield forest(
                "Electrophysiological analysis",
                "Early beta change relative to pre-cue power versus later power-based BACC.\nLateral denotes ipsilateral minus contralateral change. Central denotes mean midline change.\nBetween uses participant means. Within averages individual correlations across visits.",
                rows,
                correlation=True,
            )
    yield from historical(tables)


def write(path, tables, version):
    workbook = BytesIO()
    with pd.ExcelWriter(
        workbook,
        engine="xlsxwriter",
        engine_kwargs={
            "options": {"strings_to_urls": False, "strings_to_formulas": False}
        },
    ) as writer:
        number = writer.book.add_format({"num_format": "0.0000"})
        for key in sorted(
            tables,
            key=lambda k: (
                {"coverage": 0, "focus": 1, "effects": 2, "associations": 3}.get(k, 4),
                k,
            ),
        ):
            frame = tables[key]
            frame.to_excel(writer, sheet_name=key, index=False)
            sheet = writer.sheets[key]
            sheet.freeze_panes(1, 1)
            sheet.autofilter(0, 0, len(frame), len(frame.columns) - 1)
            for i, (col, v) in enumerate(frame.items()):
                width = min(55, max(len(col), v.astype(str).str.len().max(), 9) + 3)
                sheet.set_column(i, i, width, number if v.dtype.kind == "f" else None)
    with (
        ZipFile(path, "w", compression=ZIP_DEFLATED) as z,
        mpl.rc_context(
            {
                "svg.fonttype": "none",
                "pdf.fonttype": 42,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.spines.left": False,
            }
        ),
    ):
        z.writestr("Results.xlsx", workbook.getvalue())
        z.write(Path(__file__).with_name("Methods.md"), "Methods.md")
        z.writestr(
            "Software.txt",
            "\n".join(
                f"{name} {value}"
                for name, value in zip(
                    (
                        "SHA256",
                        "Python",
                        "mi-alignment",
                        "numpy",
                        "scipy",
                        "mne",
                        "sklearn",
                        "pyriemann",
                        "matplotlib",
                    ),
                    version,
                    strict=True,
                )
            ),
        )
        pdf = BytesIO()
        with PdfPages(pdf) as paper:
            for i, fig in enumerate(figures(tables), 1):
                paper.savefig(fig)
                svg = BytesIO()
                fig.savefig(svg, format="svg")
                z.writestr(f"Figures/{i:02}.svg", svg.getvalue())
        z.writestr("Study.pdf", pdf.getvalue())
