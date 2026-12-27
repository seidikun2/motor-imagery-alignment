"""Cohort figures and tables. No individual rows enter the archive."""

from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib as mpl
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from ..report import ACCENT, INK, MUTED, NAMES, page

MI = ("mi12_Trn1", "mi12_BarTrn1")
NOTE = (
    "Points show participant means with pointwise 95% bootstrap intervals. Holm correction within task and family.\n"
    "N counts participants. Coverage, sensitivity analyses and all eligible comparisons are in Results.xlsx."
)


def _line(fig, y, xs, texts, *, header=False, color=INK):
    for x, text in zip(xs, texts, strict=True):
        fig.text(
            x,
            y,
            text,
            size=8.6,
            color=color,
            va="center",
            weight="bold" if header else "normal",
        )


def _overview(tables):
    fig = page(
        "Signal validation",
        "Training and visual feedback are separate MI-12 conditions. Screening uses the early half of each block.\n"
        "Trial counts precede screening. The last column counts retained test trials in eligible blocks.",
        "A match between file scaling and the reader cannot verify amplifier gain. Marker 781 locates the task window.\n"
        "The first visible feedback frame and the cortical origin of the signal remain unverified.",
    )
    xs = (0.055, 0.29, 0.47, 0.59, 0.72, 0.85)
    _line(
        fig,
        0.84,
        xs,
        ("Cohort", "Coverage", "People", "Blocks", "Trials", "Test"),
        header=True,
    )
    for i, r in enumerate(tables["coverage"].itertuples()):
        counts = [
            r.people,
            r.visits,
            getattr(r, "trials", None),
            getattr(r, "test_trials", None),
        ]
        _line(
            fig,
            0.797 - 0.035 * i,
            xs,
            [
                NAMES[r.dataset],
                r.status,
                *(f"{x:,.0f}" if pd.notna(x) else "–" for x in counts),
            ],
        )
    fig.text(0.055, 0.445, "MI-12 amplitude", color=INK, size=13, weight="bold")
    fig.text(
        0.055,
        0.414,
        "Fraction above 200 nominal µV peak-to-peak on the same trials at each stage.",
        size=9,
        color=MUTED,
    )
    data = tables.get("validation", pd.DataFrame())
    found = False
    for j, site in enumerate(MI):
        x = 0.055 + j * 0.46
        fig.text(x, 0.362, NAMES[site], size=10, weight="bold", color=INK)
        if len(data):
            values = data[data.dataset == site].set_index("metric").total
            n = values.get("paired_trials", 0)
            if n:
                found = True
                fig.text(x + 0.23, 0.362, f"{n:,.0f} trials", size=9, color=MUTED)
                ax = fig.add_axes([x + 0.115, 0.163, 0.235, 0.16])
                for i, key in enumerate(("native", "processed", "band")):
                    rate = 100 * values["above_200_" + key] / n
                    ax.barh(i, 100, color="#e4eaed", height=0.42)
                    ax.barh(i, rate, color=ACCENT, height=0.42)
                    ax.text(104, i, f"{rate:.1f}%", fontsize=8, va="center", color=INK)
                ax.set_yticks(range(3), ["Native", "Processed", "8–30 Hz"], fontsize=8)
                ax.set(xlim=(0, 100), ylim=(2.5, -0.5), xticks=[0, 50, 100])
                ax.tick_params(length=0, labelsize=8)
                continue
        fig.text(x, 0.305, "No paired native windows.", color=MUTED, size=9)
    if found:
        fig.text(
            0.055,
            0.107,
            "See checks for timing and header agreement. Exceeding a threshold alone cannot establish clipping.",
            size=8.5,
            color=MUTED,
        )
    return fig


def _plot(title, caption, unit, rows, note=NOTE):
    fig = page(title, caption, note)
    xs = (0.055, 0.337, 0.66, 0.897)
    _line(fig, 0.823, xs, ("Contrast", "N", "Estimate [95% CI]", "Holm p"), header=True)
    n = len(rows)
    step = min(0.063, 0.65 / n)
    bottom = 0.795 - n * step
    ax = fig.add_axes([0.39, bottom, 0.24, n * step])
    ax.axvline(0, color=MUTED, ls="--", lw=0.8)
    extent = max(max(abs(r.lo), abs(r.hi), abs(r.estimate)) for _, r in rows)
    extent = max(3 if unit.endswith("(pp)") else 0.01, extent * 1.08)
    ax.set(xlim=(-extent, extent), ylim=(n - 0.5, -0.5), yticks=[])
    ax.locator_params(axis="x", nbins=4)
    ax.tick_params(labelsize=8)
    ax.set_xlabel(unit, size=9)
    for i, (label, r) in enumerate(rows):
        color = ACCENT if r.p_holm < 0.05 else INK
        ax.hlines(i, r.lo, r.hi, lw=1.6, color=color)
        ax.scatter(r.estimate, i, s=20, color=color, zorder=3)
        value = f"{r.estimate:+.2f}  [{r.lo:.2f}, {r.hi:.2f}]"
        p = "<.001" if r.p_holm < 0.001 else f"{r.p_holm:.3f}"
        _line(
            fig, 0.795 - (i + 0.5) * step, xs, (label, str(r.n), value, p), color=color
        )
    # Keep type and row spacing fixed when only a few cohorts support a test.
    height = 1 - bottom + 0.15
    fig.set_figheight(fig.get_figheight() * height)
    for text in fig.texts:
        x, y = text.get_position()
        text.set_position((x, y / height if y < 0.1 else 1 - (1 - y) / height))
    ax.set_position([0.39, 0.15 / height, 0.24, n * step / height])
    return fig


def figures(tables):
    yield _overview(tables)
    plans = [
        (
            "controls",
            "MI-12 decoding controls",
            (
                "Logistic regression with six labels. Each model uses the same late trials with all four leg × parity cells.\n"
                "Even and odd cues receive equal weight within each leg. Effects are relative to 50% balanced accuracy."
            ),
            "BACC above chance (pp)",
            "sample == 'order_balanced'",
            "contrast",
            {
                "order": "Position",
                "cue": "Cue power",
                "high": "35–44 Hz",
                "power": "Mu + beta",
                "oas": "Covariance",
            },
        ),
        (
            "retention",
            "Persistence across visits",
            (
                "Early left–right power contrasts in fixed sensor coordinates. The first two visits provide separate references.\n"
                "Positive values indicate recurring changes on later, adjacent visits. Amplitude alone can produce this result.\n"
                "The fixed_axis table simulates varying amplitudes with the same spatial direction."
            ),
            "Four-visit product (dB²/channel)",
            "sample == 'all' and contrast == 'h4'",
            "band",
            {"beta": "Beta", "mu": "Mu"},
        ),
        (
            "label_budget",
            "Calibration across visits",
            (
                "Twelve labels for each model. Six current and six previous trials versus twelve current trials.\n"
                "Logistic regression on mu and beta power or full OAS covariance. Identical late test trials within each pair."
            ),
            "Δ BACC (pp)",
            "sample == 'all' and budget == 12 and contrast == 'mixed' and reference == 'current'",
            "feature",
            {"power": "Power", "oas": "OAS"},
        ),
        (
            "decoder_selection",
            "Individual decoder selection",
            (
                "Added value of mu and beta profiles beyond earlier accuracy and signal quality when selecting a decoder.\n"
                "Six labels support power, diagonal and covariance models. Pooled fits add earlier trials. Optional panels\n"
                "add frozen CBraMod or pooled EEGNeX and EEGConformer. Each comparison includes fallback visits."
            ),
            "Δ BACC (pp)",
            "sample == 'all' and contrast == 'physiology' and reference == 'quality'",
            "panel",
            {
                "six": "Six labels",
                "six_net": "6 + CBraMod",
                "pool": "Pooled",
                "pool_net": "Pool + nets",
            },
        ),
    ]
    for key, title, caption, unit, query, field, labels in plans:
        if key not in tables:
            continue
        frame = (
            tables[key].query(query).dropna(subset=["estimate", "lo", "hi", "p_holm"])
        )
        rows = [
            (NAMES[r.dataset] + " · " + labels[getattr(r, field)], r)
            for r in frame.itertuples()
            if getattr(r, field) in labels
        ]
        if rows:
            yield _plot(title, caption, unit, rows)


def write(path, tables, base, version):
    book = BytesIO()
    with pd.ExcelWriter(
        book,
        engine="xlsxwriter",
        engine_kwargs={
            "options": {"strings_to_urls": False, "strings_to_formulas": False}
        },
    ) as writer:
        fmt = writer.book.add_format({"num_format": "0.0000"})
        for name, frame in tables.items():
            if name.startswith("private") or "person" in frame:
                raise ValueError("Expected aggregate results")
            frame.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes(1, 1)
            sheet.autofilter(0, 0, len(frame), len(frame.columns) - 1)
            for i, (col, series) in enumerate(frame.items()):
                width = min(
                    68, max(9, len(col), series.astype(str).str.len().max()) + 3
                )
                sheet.set_column(i, i, width, fmt if series.dtype.kind == "f" else None)
    with (
        ZipFile(path, "w", compression=ZIP_DEFLATED) as archive,
        mpl.rc_context(
            {
                "svg.fonttype": "none",
                "pdf.fonttype": 42,
                "axes.spines.left": False,
                "axes.spines.right": False,
                "axes.spines.top": False,
            }
        ),
    ):
        archive.writestr("Results.xlsx", book.getvalue())
        archive.write(Path(__file__).with_name("Methods.md"), "Methods.md")
        keys = (
            "study_sha256",
            "python",
            "mi-alignment",
            "numpy",
            "scipy",
            "mne",
            "sklearn",
            "pyriemann",
            "matplotlib",
        )
        info = dict(
            zip(keys, base, strict=True), learning_sha256=version, pandas=pd.__version__
        )
        archive.writestr("Software.txt", "\n".join(f"{k} {v}" for k, v in info.items()))
        pdf = BytesIO()
        with PdfPages(pdf) as paper:
            for i, fig in enumerate(figures(tables), 1):
                paper.savefig(fig)
                svg = BytesIO()
                fig.savefig(svg, format="svg")
                archive.writestr(f"Figures/{i:02}.svg", svg.getvalue())
        archive.writestr("Study.pdf", pdf.getvalue())
