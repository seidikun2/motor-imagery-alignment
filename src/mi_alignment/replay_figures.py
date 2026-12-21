"""Small-multiple publication figures. Captions and methods live outside the axes."""

from io import BytesIO

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .replay import BANDS, DAYS
from .replay_stats import REGIONS

INK = "#152C3C"
BLUE = "#2869A5"
ORANGE = "#B44E22"
GREEN = "#00796C"
GREY = "#95A5B0"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.unicode_minus": True,
    "axes.formatter.useoffset": False,
}


def export(fig, stem, simulated):
    if simulated:
        fig.text(
            0.995,
            0.99,
            "SIMULATION",
            color=ORANGE,
            fontsize=6,
            weight="bold",
            ha="right",
            va="top",
        )
    files = {}
    for ext in ("png", "pdf", "svg"):
        buf = BytesIO()
        fig.savefig(
            buf,
            format=ext,
            dpi=600,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.05,
        )
        files[f"{stem}.{ext}"] = buf.getvalue()
    return files


def _axis(ax, letter):
    ax.text(
        -0.25,
        1.22,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="top",
        weight="bold",
        fontsize=11,
    )
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))


def _num(value):
    return f"{value:.2f}".replace("-", "−")


def annotate(ax, letter, test, symbol):
    _axis(ax, letter)
    n = test["n"]
    if test["p_holm"] is None:
        label = f"n = {n}    —"
    else:
        p = test["p_holm"]
        prob = "< 0.001" if p < 0.001 else f"= {p:.3f}"
        label = (
            f"{symbol} = {_num(test['estimate'])} [{_num(test['lo'])}, {_num(test['hi'])}]"
            f"\nn = {n}    $p_{{H}}$ {prob}"
        )
    ax.text(
        0.5,
        1.055,
        label,
        ha="center",
        va="bottom",
        fontsize=6.6 if ax.get_subplotspec().get_gridspec().ncols == 4 else 7.2,
        transform=ax.transAxes,
        linespacing=1.35,
    )


def _zero(ax):
    ax.axhline(0, color=GREY, ls=(0, (3, 3)), lw=0.65, zorder=0)


def scatter(ax, x, y, xlabel):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.any():
        _zero(ax)
        ax.axvline(0, color=GREY, ls=(0, (3, 3)), lw=0.65, zorder=0)
        ax.scatter(
            x[ok],
            y[ok],
            s=15,
            color=GREEN,
            linewidths=0.35,
            edgecolors="white",
            alpha=0.85,
        )
        ax.margins(0.09)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    else:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.5, 0.5, "—", fontsize=12, ha="center", transform=ax.transAxes)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Δ cursor (pp)")


def distribution(ax, values, test, ylabel):
    """Signed individual effects and their mean with a percentile interval."""
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    _zero(ax)
    if len(x):
        offsets = np.random.default_rng(42).uniform(-0.165, 0.165, len(x))
        ax.scatter(
            offsets,
            x,
            s=13,
            alpha=0.8,
            color=np.where(x >= 0, BLUE, ORANGE),
            edgecolors="white",
            linewidths=0.3,
        )
        if test["lo"] is not None:
            ax.vlines(0.67, test["lo"], test["hi"], lw=1.4, color=INK)
            ax.hlines([test["lo"], test["hi"]], 0.615, 0.725, lw=1, color=INK)
        ax.scatter(0.67, np.mean(x), color=INK, marker="D", s=18, zorder=4)
    ax.set(xlim=(-0.36, 1.02), ylabel=ylabel)
    ax.set_xticks([0, 0.67], ["Individual", "Média"])


def paired(ax, first, last, labels, ylabel):
    a, b = np.asarray(first, float), np.asarray(last, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a):
        ax.plot(
            [0, 1], np.vstack([a, b]), lw=0.55, color="#8399A9", alpha=0.52, zorder=1
        )
        for i, z, c in [(0, a, BLUE), (1, b, ORANGE)]:
            ax.scatter(
                np.full(len(z), i),
                z,
                color=c,
                alpha=0.8,
                s=10,
                edgecolors="white",
                linewidths=0.3,
                zorder=2,
            )
            ax.hlines(z.mean(), i - 0.12, i + 0.12, lw=1.65, color=INK, zorder=4)
    ax.set_xlim(-0.3, 1.3)
    ax.set_xticks([0, 1], labels)
    ax.set_ylabel(ylabel)


def layout(panels=3):
    fig = Figure(figsize=(7.1, 2.95))
    axes = fig.subplots(1, panels)
    fig.subplots_adjust(
        left=0.085,
        right=0.983,
        top=0.75,
        bottom=0.18,
        wspace=0.55 if panels == 3 else 0.65,
    )
    return fig, axes


def group_figures(rows, tests, simulated):
    by_name = {r["contrast"]: r for r in tests}

    def values(k):
        return [r.get(k) for r in rows]

    with rc_context(STYLE):
        fig, (a, b, c) = layout()
        annotate(a, "A", by_name["mu_cursor"], "ρ")
        scatter(a, values("delta_L_central_mu"), values("delta_cursor_pp"), "ΔLμ (dB)")
        annotate(b, "B", by_name["mu_readout"], "M")
        distribution(
            b,
            values("central_reduction_pct"),
            by_name["mu_readout"],
            "Redução do EQM (%)",
        )
        annotate(c, "C", by_name["translation"], "Δ")
        paired(
            c,
            values("unchanged"),
            values("shifted"),
            ["Original", "Translação"],
            "BACC (%)",
        )
        files = export(fig, "figures/primary", simulated)

        fig, axes = layout(4)
        for i, (region, band) in enumerate((r, b) for r in REGIONS for b in BANDS):
            key = f"L_{region}_{band}"
            label = "C3/C4" if region == "central" else "O1/O2"
            rhythm = "μ" if band == "mu" else "β"
            ax = axes[i]
            annotate(ax, "ABCD"[i], by_name["delta_" + key], "Δ")
            _zero(ax)
            paired(
                ax,
                values(key + "_3"),
                values(key + "_5"),
                ["S3", "S5"],
                f"L{rhythm} (dB) · {label}",
            )
        limit = max(max(map(abs, ax.get_ylim())) for ax in axes)
        for ax in axes:
            ax.set_ylim(-limit, limit)
        files.update(export(fig, "figures/lateralization", simulated))
    return files


def trajectory(tables, pid, simulated):
    """Descriptive S3 axes, identical limits, no tests on overlapping windows."""
    with rc_context(STYLE):
        fig, axes = layout()
        fig.subplots_adjust(top=0.84, wspace=0.57)
        points = tables["projection"]
        for ax, day, tag in zip(axes, DAYS, "AB"):
            ax.set_title(f"{tag}    S{day}", loc="left", fontsize=9, weight="bold")
            ax.set_aspect("equal", adjustable="box")
            for hand, color, name in [("right", BLUE, "D"), ("left", ORANGE, "E")]:
                z = np.array(
                    [
                        (r["pc1"], r["pc2"])
                        for r in points
                        if r["session"] == day and r["hand"] == hand
                    ]
                )
                ax.scatter(
                    *z[0],
                    s=18,
                    marker="D",
                    facecolors="none",
                    edgecolors=color,
                    linewidths=1,
                )
                ax.plot(*z[1:].T, color=color, linewidth=0.9)
                ax.scatter(
                    *z[1:].T,
                    s=np.linspace(6, 28, len(z) - 1),
                    color=color,
                    edgecolors="white",
                    linewidths=0.35,
                    zorder=3,
                    label=name,
                )
            ax.set_xlabel(f"PC1 ({points[0]['variance1']:.1%})")
            ax.set_ylabel(f"PC2 ({points[0]['variance2']:.1%})")
        half_range = max(
            1e-6, *(0.61 * np.ptp([r[k] for r in points]) for k in ("pc1", "pc2"))
        )
        for key in ("pc1", "pc2"):
            values = [p[key] for p in points]
            lo, hi = min(values), max(values)
            center = (hi + lo) / 2
            for ax in axes[:2]:
                setter = ax.set_xlim if key == "pc1" else ax.set_ylim
                setter(center - half_range, center + half_range)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        axes[0].legend(
            loc="lower right",
            bbox_to_anchor=(1.03, 1),
            borderaxespad=0,
            fontsize=6.5,
            ncols=2,
            frameon=False,
            columnspacing=0.5,
            handletextpad=0.1,
        )
        ax = axes[-1]
        ax.set_box_aspect(1)
        ax.set_title("C    C3/C4", loc="left", fontsize=8, weight="bold")
        _zero(ax)
        for side, offset, name, color in [
            ("contra_db", -0.09, "Contra", GREEN),
            ("ipsi_db", 0.09, "Ipsi", ORANGE),
        ]:
            means = [
                np.mean(
                    [
                        r[side]
                        for r in tables["physiology"]
                        if r["roi"] == "central"
                        and r["block"] == "late"
                        and r["baseline"] == "primary"
                        and r["session"] == day
                        and r["band"] == band
                    ]
                )
                for day in DAYS
                for band in BANDS
            ]
            xx = np.arange(4) + offset
            ax.vlines(xx, 0, means, color=color, linewidth=1)
            ax.scatter(xx, means, color=color, s=15, label=name)
        ax.set_ylabel("ERD/ERS (dB)")
        ax.set_xticks(range(4), ["S3 μ", "S3 β", "S5 μ", "S5 β"])
        ax.margins(x=0.12, y=0.12)
        ax.legend(
            loc="lower right",
            bbox_to_anchor=(1.05, 1),
            borderaxespad=0,
            ncols=2,
            frameon=False,
            fontsize=6.5,
            columnspacing=0.5,
            handletextpad=0.1,
        )
        fig.text(
            0.012,
            0.98,
            ("SIMULATION · " if simulated else "") + pid,
            va="top",
            fontsize=7,
        )
        buf = BytesIO()
        fig.savefig(buf, format="pdf", bbox_inches="tight", pad_inches=0.06)
        return buf.getvalue()
