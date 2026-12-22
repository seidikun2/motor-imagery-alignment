"""Publication figures for the transfer study. Captions are in the report."""

import numpy as np
from matplotlib import rc_context
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from . import replay_figures as fig
from . import transfer


def primary(rows, tests):
    canvas, starts = fig.summary_canvas()
    order = sorted(rows, key=lambda r: r["beta_lr"])
    a = np.array([r["beta_lr"] for r in order])
    b = np.array([r["beta_2d"] for r in order], float)
    lo = min(40, np.nanmin(np.r_[a, b]) - 5)
    hi = max(60, np.nanmax(np.r_[a, b]) + 5)
    for letter, x, key, values, title, caption in (
        (
            "A",
            starts[0],
            "shared_lr",
            a,
            "Pessoa fora do treino",
            "Tarefa horizontal  ·  β coletivo",
        ),
        (
            "B",
            starts[1],
            "shared_2d",
            b,
            "Mudança de tarefa",
            "Alvos horizontais em 2D  ·  β coletivo",
        ),
    ):
        fig._head(canvas, x, 0.911, letter, title, caption)
        ax = canvas.add_axes([x + 0.061, 0.353, 0.23, 0.43])
        fig._axis_style(ax)
        ax.bar(
            np.arange(len(a)),
            values - 50,
            bottom=50,
            width=0.85,
            color=np.where(values < 50, fig.ORANGE, fig.BLUE),
        )
        ax.axhline(50, color=fig.INK, lw=0.75)
        ax.set_ylim(max(0, lo), min(100, hi))
        ax.set_xlim(-0.75, len(a) - 0.25)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_ylabel("BACC (%)")
        if np.isfinite(values).any():
            avg = np.nanmean(values)
            ax.axhline(avg, color=fig.INK, lw=0.85, ls=(0, (3, 2)))
            ax.set_xlabel(f"Média   {fig._num(avg)}%    ·    acaso   50%", labelpad=16)
        else:
            ax.text(0.5, 0.66, "Sem observações", transform=ax.transAxes, ha="center")
        fig._effect(canvas, x, tests[key], "Δ", " pp")
    r = starts[2]
    x = np.array([row["personal"] for row in rows], float)
    y = np.array([row["hybrid"] for row in rows], float)
    keep = np.isfinite(x + y)
    fig._head(
        canvas, r, 0.911, "C", "Ganho sobre o individual", "Combinação − pessoal  ·  LR"
    )
    ax = canvas.add_axes([r + 0.061, 0.353, 0.23, 0.43])
    fig._bars(ax, np.sort((y - x)[keep]))
    if keep.any():
        ax.set_xlabel(
            f"BACC média   {fig._num(x[keep].mean())}% → {fig._num(y[keep].mean())}%",
            labelpad=16,
        )
    fig._effect(canvas, r, tests["hybrid_gain"], "Δ", " pp")
    return canvas


def time_map(rows):
    canvas = Figure(figsize=(8.85, 3.98))
    starts = transfer.STARTS
    labels = [fig._num(v / 1000).rstrip("0").rstrip(",") for v in starts]
    cmap = LinearSegmentedColormap.from_list("bacc", [fig.ORANGE, "#FAF8F3", fig.BLUE])
    lefts = (0.088, 0.54)
    matrices = []
    for task in ("LR", "2D"):
        here = [row for row in rows if row["task"] == task]
        values = np.array([r["bacc"] for r in here])
        n = len(values) // (len(starts) ** 2)
        mat = values.reshape(n, len(starts), len(starts)).mean(0) if n else None
        matrices.append((n, mat))
    scale = max(10, *(np.max(abs(m - 50)) for _, m in matrices if m is not None))
    for j, (n, m) in enumerate(matrices):
        title = "Tarefa horizontal" if j == 0 else "Alvos horizontais em 2D"
        canvas.text(
            lefts[j],
            0.94,
            "AB"[j] + "    " + title + f"   ·   n = {n}",
            fontsize=10,
            weight="bold",
        )
        ax = canvas.add_axes([lefts[j], 0.16, 0.3, 0.72])
        if m is None:
            ax.set_axis_off()
            continue
        image = ax.imshow(m, cmap=cmap, vmin=50 - scale, vmax=50 + scale, aspect="auto")
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Início da janela em S5 (s)")
        ax.set_ylabel("Início da janela no treino (s)")
        for i, k in np.ndindex(m.shape):
            ax.text(
                k,
                i,
                fig._num(m[i, k], 1),
                ha="center",
                va="center",
                fontsize=7.6,
                color="white" if abs(m[i, k] - 50) > 0.68 * scale else fig.INK,
            )
        ax.axvline(1.5, color=fig.INK, lw=0.65)
        ax.axhline(1.5, color=fig.INK, lw=0.65)
    cb = canvas.colorbar(image, cax=canvas.add_axes([0.89, 0.16, 0.014, 0.72]))
    cb.set_label("BACC (%)")
    return canvas


def controls(tests):
    canvas = Figure(figsize=(8.85, 3.22))
    for x, letter, title, keys, unit, width in (
        (
            0.016,
            "A",
            "Controles de decodificação",
            ["pre_cue", "beta_mu", "whitening"],
            "pp",
            0.425,
        ),
        (0.57, "B", "ERD/ERS em beta", ["coupling"], "r", 0.38),
    ):
        canvas.text(x, 0.88, letter + "    " + title, fontsize=10, weight="bold")
        ax = canvas.add_axes([x + 0.06, 0.22, width, 0.42])
        labels = (
            ["Pré-pista\n− 50%", "Beta\n− mu", "Efeito do\nbranqueamento"]
            if unit == "pp"
            else ["Central − posterior\nsem os quatro eletrodos"]
        )
        fig._axis_style(ax)
        fig._zero(ax)
        ax.set_xticks(range(len(keys)), labels)
        ax.set_xlim(-0.5, len(keys) - 0.5)
        ax.set_ylabel("Δ BACC (pp)" if unit == "pp" else "Δ r intrapessoal")
        for i, key in enumerate(keys):
            r = tests[key]
            if r["estimate"] is not None:
                if r["lo"] is not None:
                    ax.vlines(i, r["lo"], r["hi"], lw=1.6, color=fig.BLUE)
                ax.plot(i, r["estimate"], "o", color=fig.BLUE, mec="white", mew=0.5)
            ax.text(
                i,
                1.14,
                f"$p_H$ {fig._p(r['p_holm'])}",
                ha="center",
                transform=ax.get_xaxis_transform(),
            )
            ax.text(
                i,
                1.02,
                f"n = {r['n']}",
                ha="center",
                transform=ax.get_xaxis_transform(),
                fontsize=7,
            )
        ax.margins(y=0.12)
    return canvas


def figures(tables, simulated):
    tests = {r["contrast"]: r for r in tables["statistics"]}
    with rc_context(fig.STYLE):
        return {
            **fig.export(
                primary(tables["paired"], tests), "figures/primary", simulated
            ),
            **fig.export(time_map(tables["temporal"]), "figures/time", simulated),
            **fig.export(controls(tests), "figures/controls", simulated),
        }
