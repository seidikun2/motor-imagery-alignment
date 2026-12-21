"""Small-multiple publication figures. Captions and methods live outside the axes."""

from io import BytesIO

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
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


def _num(value, decimals=2):
    if abs(value) < 0.5 * 10 ** (-decimals):
        value = 0.0
    return f"{value:.{decimals}f}".replace("-", "−").replace(".", ",")


def _p(value):
    if value is None:
        return "—"
    return "< 0,001" if value < 0.001 else "= " + _num(value, 3)


def _zero(ax):
    ax.axhline(0, color=GREY, ls=(0, (3, 3)), lw=0.65, zorder=0)


def _head(fig, x, y, letter, title, subtitle):
    fig.text(x, y, letter, fontsize=11, color=GREEN, weight="bold")
    fig.text(x + 0.026, y, title, fontsize=9.6, weight="bold")
    fig.text(x, y - 0.067, subtitle, fontsize=8, color="#415D6C")


def _effect(fig, x, test, label, unit=""):
    """Reserve two lines for the target estimate and the inferential context."""
    if test["estimate"] is None:
        fig.text(x, 0.099, f"{label}   ·   n = {test['n']}", weight="bold")
        fig.text(x, 0.035, "Estimativa indisponível", color="#526A78")
        return
    value = f"{label}   {_num(test['estimate'])}{unit}"
    fig.text(x, 0.103, value, fontsize=9.6, weight="bold", color=GREEN)
    fig.text(
        x + 0.297, 0.103, f"$p_{{H}}$ {_p(test['p_holm'])}", ha="right", fontsize=8.5
    )
    ci = (
        f"IC 95%   {_num(test['lo'])} a {_num(test['hi'])}"
        if test["lo"] is not None
        else "IC 95%   —"
    )
    fig.text(x, 0.034, ci, fontsize=8, color="#415D6C")
    fig.text(
        x + 0.297, 0.034, f"n = {test['n']}", fontsize=8, ha="right", color="#415D6C"
    )


def _axis_style(ax):
    ax.spines[["left", "bottom"]].set_color(GREY)
    ax.tick_params(color=GREY, pad=3)

    def tick(value, _):
        return _num(value, 2).rstrip("0").rstrip(",")

    ax.xaxis.set_major_formatter(tick)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    ax.yaxis.set_major_formatter(tick)


def _forest(ax, labels, records, axis_label, correlation=False):
    """Labels follow the observations, with the tested row in bold."""
    _axis_style(ax)
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color=GREY, ls=(0, (3, 3)), lw=0.7, zorder=0)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    if correlation:
        ax.set_xlim(-1.04, 1.04)
        ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.margins(x=0.1)
    for i, rec in enumerate(records):
        main = rec["primary"]
        color = GREEN if main else "#657D90"
        if main:
            ax.get_yticklabels()[i].set_weight("bold")
            ax.get_yticklabels()[i].set_color(GREEN)
        if rec["estimate"] is None:
            ax.text(
                0.86,
                i,
                "n/d",
                ha="center",
                va="center",
                color="#526A78",
                transform=ax.get_yaxis_transform(),
            )
            continue
        if rec["lo"] is not None:
            ax.hlines(i, rec["lo"], rec["hi"], lw=1.6 if main else 1.1, color=color)
        ax.plot(
            rec["estimate"],
            i,
            marker="D" if main else "o",
            ms=5 if main else 4,
            color=color,
            mec="white",
            mew=0.45,
        )
    ax.set_xlabel(axis_label, labelpad=5)


def cosine_histogram(ax, values, summary):
    """Fixed width bins with a boundary at zero, common scale for all studies."""
    _axis_style(ax)
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    bins = np.linspace(-1, 1, 11)
    counts, edges = np.histogram(x, bins=bins)
    ax.bar(
        edges[:-1] + 0.1,
        counts,
        width=0.18,
        color=np.where(edges[:-1] < 0, ORANGE, BLUE),
    )
    ax.axvline(0, color=GREY, lw=0.75)
    if len(x):
        ax.axvline(summary["median"], color=INK, ls=(0, (3, 2)), lw=1.05)
    ax.set_xlim(-1, 1)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_ylim(0, max(1, counts.max() * 1.14))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.set_xlabel("Cosseno entre contrastes", labelpad=5)
    ax.set_ylabel("Participantes", labelpad=2)


def _bars(ax, gains):
    _axis_style(ax)
    x = np.arange(len(gains))
    tied = np.abs(gains) <= 1e-10
    ax.bar(x, gains, width=0.85, color=np.where(gains < 0, ORANGE, GREEN))
    ax.axhline(0, color=GREY, lw=0.7)
    if len(gains):
        ax.axhline(np.mean(gains), color=INK, ls=(0, (3, 2)), lw=0.95)
    if tied.any():
        ax.plot(x[tied], np.zeros(tied.sum()), "_", ms=3, color=INK)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_xlim(-0.75, max(len(gains) - 0.25, 0.75))
    ax.set_ylabel("Δ BACC (pp)", labelpad=2)
    ax.margins(y=0.10)


def summary_canvas():
    """Common three-panel layout with separate estimates and confidence limits."""
    fig = Figure(figsize=(8.85, 3.55))
    starts = (0.018, 0.352, 0.686)
    for x in (0.334, 0.668):
        fig.add_artist(
            Line2D(
                [x, x], [0.03, 0.96], transform=fig.transFigure, lw=0.6, color="#D3E0E4"
            )
        )
    for x in starts:
        fig.add_artist(
            Line2D(
                [x, x + 0.297],
                [0.193, 0.193],
                transform=fig.transFigure,
                lw=0.6,
                color="#D3E0E4",
            )
        )
    return fig, starts


def translation_panel(fig, right, unchanged, shifted, test):
    """Report the same complete pairs in the bars, counts and both means."""
    before, after = np.asarray(unchanged, float), np.asarray(shifted, float)
    keep = np.isfinite(before) & np.isfinite(after)
    gains = np.sort(after[keep] - before[keep])
    better = int((gains > 1e-10).sum())
    worse = int((gains < -1e-10).sum())
    counts = (
        (better, "melhora"),
        (worse, "piora"),
        (len(gains) - better - worse, "empate"),
    )
    subtitle = "   ·   ".join(
        f"{n} {noun}" + ("s" if n != 1 else "") for n, noun in counts
    )
    _head(
        fig,
        right,
        0.911,
        "C",
        "Alinhamento por translação",
        subtitle,
    )
    ax = fig.add_axes([0.75, 0.353, 0.228, 0.435])
    _bars(ax, gains)
    if len(gains):
        ax.set_xlabel(
            f"BACC média   {_num(before[keep].mean())}% → {_num(after[keep].mean())}%",
            labelpad=16,
        )
    _effect(fig, right, test, "Média", " pp")


def _primary(rows, tests, context):
    fig, (left, middle, right) = summary_canvas()
    labels = ("μ   C3/C4", "β   C3/C4", "μ   O1/O2", "β   O1/O2")
    _head(
        fig,
        left,
        0.911,
        "A",
        "EEG e controle do cursor",
        "Δ lateralização e Δ acerto   ·   S5 − S3",
    )
    associations = [r for r in context if r["measure"] == "cursor"]
    if any(r["n"] for r in associations):
        _forest(
            fig.add_axes([0.117, 0.353, 0.190, 0.435]),
            labels,
            associations,
            "ρ de Spearman  ·  IC 95%",
            True,
        )
    else:
        fig.text(
            left + 0.148,
            0.53,
            "Sem dados pareados do cursor",
            ha="center",
            color="#526A78",
        )
    _effect(fig, left, tests["mu_cursor"], "μ · C3/C4")

    _head(
        fig,
        middle,
        0.911,
        "B",
        "Assimetria prevista em S5",
        "PCs de S3 sem C3/C4 e O1/O2",
    )
    _forest(
        fig.add_axes([0.434, 0.353, 0.207, 0.435]),
        labels,
        [r for r in context if r["measure"] == "readout"],
        "Redução do EQM (%)  ·  IC 95%",
    )
    _effect(fig, middle, tests["mu_readout"], "μ · C3/C4", "%")

    translation_panel(
        fig,
        right,
        [r["unchanged"] for r in rows],
        [r["shifted"] for r in rows],
        tests["translation"],
    )
    return fig


def _lateralization(stats):
    """Paired differences, not two overlapping distributions of absolute levels."""
    fig = Figure(figsize=(7.1, 2.38))
    fig.text(0.017, 0.90, "Lateralização   ·   S5 − S3", weight="bold", fontsize=10)
    ax = fig.add_axes([0.167, 0.23, 0.39, 0.56])
    records = [
        stats[f"delta_L_{region}_{band}"] for region in REGIONS for band in BANDS
    ]
    _forest(
        ax,
        ["μ   C3/C4", "β   C3/C4", "μ   O1/O2", "β   O1/O2"],
        [dict(r, primary=False) for r in records],
        "Δ lateralização (dB)",
    )
    for x, label in [(1.13, "n"), (1.48, "Média [IC 95%]"), (1.94, "$p_H$")]:
        ax.text(
            x,
            1.07,
            label,
            transform=ax.transAxes,
            ha="center",
            weight="bold",
            fontsize=8,
        )
    for i, r in enumerate(records):
        ci = (
            "—"
            if r["estimate"] is None
            else f"{_num(r['estimate'])} [{_num(r['lo'])} a {_num(r['hi'])}]"
        )
        for x, t in [
            (1.13, str(r["n"])),
            (1.48, ci),
            (1.94, _p(r["p_holm"]).removeprefix("= ")),
        ]:
            ax.text(
                x,
                i,
                t,
                transform=ax.get_yaxis_transform(),
                ha="center",
                va="center",
                fontsize=8,
            )
    return fig


def _geometry(rows, summary):
    """Keep the same person in each column. The ordering uses post-hoc labels."""
    fig = Figure(figsize=(7.6, 3))
    data = np.array([(r["cos_right_left"], r["gain_pp"]) for r in rows], float)
    valid_cosines = data[np.isfinite(data[:, 0]), 0]
    data = data[np.isfinite(data).all(axis=1)]
    data = data[np.argsort(data[:, 0], kind="stable")]
    n = summary["n"]
    _head(
        fig,
        0.02,
        0.91,
        "A",
        "Contraste entre mãos",
        f"S3 e S5   ·   {summary['positive']} de {n} cossenos positivos"
        if n
        else "S3 e S5   ·   sem contrastes válidos",
    )
    cosine_histogram(fig.add_axes([0.09, 0.255, 0.305, 0.505]), valid_cosines, summary)
    text = "Mediana   —" if not n else f"Mediana   {_num(summary['median'])}"
    if summary["lo"] is not None:
        text += f"    ·    IC 95%  {_num(summary['lo'])} a {_num(summary['hi'])}"
    fig.text(0.02, 0.027, text, fontsize=8)
    _head(fig, 0.48, 0.91, "B", "Similaridade e ganho", "Uma coluna por participante")
    ax = fig.add_axes([0.575, 0.51, 0.41, 0.25])
    _axis_style(ax)
    ax.axhline(0, color=GREY, lw=0.65)
    ax.bar(
        range(len(data)),
        data[:, 0],
        width=0.85,
        color=np.where(data[:, 0] < 0, ORANGE, BLUE),
    )
    ax.set(
        xlim=(-0.75, max(len(data) - 0.25, 0.75)),
        ylim=(-1.04, 1.04),
        xticks=[],
        yticks=[-1, 0, 1],
        ylabel="Cosseno",
    )
    ax.spines["bottom"].set_visible(False)
    ax = fig.add_axes([0.575, 0.13, 0.41, 0.29])
    _bars(ax, data[:, 1])
    ax.set_xlabel("Participantes por cosseno crescente", labelpad=4)
    return fig


def group_figures(rows, tests, context, cosine, simulated):
    by_name = {r["contrast"]: r for r in tests}
    with rc_context(STYLE):
        fig = _primary(rows, by_name, context)
        files = export(fig, "figures/primary", simulated)
        files.update(
            export(_lateralization(by_name), "figures/lateralization", simulated)
        )
        files.update(export(_geometry(rows, cosine), "figures/geometry", simulated))
    return files


def layout():
    fig = Figure(figsize=(7.1, 2.95))
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.085, right=0.983, top=0.84, bottom=0.18, wspace=0.57)
    return fig, axes


def trajectory(tables, pid, simulated):
    """Descriptive S3 axes, identical limits, no tests on overlapping windows."""
    with rc_context(STYLE):
        fig, axes = layout()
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
