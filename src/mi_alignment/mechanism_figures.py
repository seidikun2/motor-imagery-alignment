"""Paired effect sizes and compact figure tables for the mechanisms report."""

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure

from . import replay_figures as fig


def _summary(rows, tests):
    canvas, (left, middle, right) = fig.summary_canvas()
    fig._head(
        canvas,
        left,
        0.911,
        "A",
        "Previsão a partir de S3",
        "Indicador em S3 × BACC alinhada em S5",
    )
    fig._forest(
        canvas.add_axes([0.113, 0.353, 0.196, 0.435]),
        ["BACC", "Cosseno", "L de mu", "L de beta"],
        [
            dict(tests[k], primary=k == "forecast")
            for k in ("forecast", "cosine", "mu_s3", "beta_s3")
        ],
        "ρ de Spearman  ·  IC 95%",
        True,
    )
    fig._effect(canvas, left, tests["forecast"], "ρ")
    fig._head(
        canvas,
        middle,
        0.911,
        "B",
        "ERD/ERS e localização",
        "BACC de C3/C4 menos a de O1/O2",
    )
    fig._forest(
        canvas.add_axes([0.448, 0.353, 0.19, 0.435]),
        ["μ + β", "μ", "β", "μ + β  B2"],
        [
            dict(tests[k], primary=k == "central_vs_posterior")
            for k in (
                "central_vs_posterior",
                "central_mu",
                "central_beta",
                "alternate_baseline",
            )
        ],
        "Δ BACC (pp)  ·  IC 95%",
    )
    fig._effect(canvas, middle, tests["central_vs_posterior"], "Média", " pp")
    fig._head(
        canvas,
        right,
        0.911,
        "C",
        "Ajuste de covariância",
        "CORAL menos translação   ·   PCA16",
    )
    values = np.sort(
        [r["coral_increment"] for r in rows if r["coral_increment"] is not None]
    )
    ax = canvas.add_axes([0.75, 0.353, 0.226, 0.435])
    if len(values):
        fig._bars(ax, values)
        ax.set_xlabel("Participantes por ganho", labelpad=16)
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "Sem pares válidos", ha="center", va="center")
    fig._effect(canvas, right, tests["coral_increment"], "Média", " pp")
    return canvas


def _intervals(title, labels, tests, *, correlation=False):
    f = Figure(figsize=(9, 1.4 + 0.29 * len(labels)))
    f.text(0.018, 0.905, title, weight="bold", fontsize=10)
    ax = f.add_axes([0.32, 0.19, 0.294, 0.56])
    records = [tests[k] for k in labels]
    fig._forest(
        ax,
        list(labels.values()),
        [dict(r, primary=r["family"] == "primary") for r in records],
        "ρ de Spearman" if correlation else "Diferença média (pp)",
        correlation,
    )
    for x, label in [(1.09, "n"), (1.49, "Estimativa [IC 95%]"), (1.99, "$p_H$")]:
        ax.text(x, 1.07, label, ha="center", transform=ax.transAxes, weight="bold")
    for i, r in enumerate(records):
        estimate = "—" if r["estimate"] is None else fig._num(r["estimate"])
        if r["lo"] is not None:
            estimate += f"  [{fig._num(r['lo'])} a {fig._num(r['hi'])}]"
        p = fig._p(r["p_holm"]).removeprefix("= ")
        for x, s in [(1.09, r["n"]), (1.49, estimate), (1.99, p)]:
            ax.text(
                x,
                i,
                s,
                ha="center",
                va="center",
                transform=ax.get_yaxis_transform(),
                fontsize=8,
            )
    return f


def figures(rows, stats, simulated):
    tests = {r["contrast"]: r for r in stats}
    with rc_context(fig.STYLE):
        files = fig.export(_summary(rows, tests), "figures/primary", simulated)
        panels = [
            (
                "source",
                "Medidas de S3 e desempenho em S5",
                {
                    "forecast": "BACC em S3 × BACC alinhada",
                    "cosine": "Cosseno em S3 × BACC alinhada",
                    "unadapted": "BACC bruta em S3 × BACC alinhada",
                    "forecast_vs_gain": "BACC em S3 × ganho",
                    "cosine_vs_gain": "Cosseno em S3 × ganho",
                    "mu_s3_vs_gain": "L de mu em S3 × ganho",
                    "beta_s3_vs_gain": "L de beta em S3 × ganho",
                },
            ),
            (
                "features",
                "Informação discriminativa   ·   mesma calibração em S5",
                {
                    "central_vs_posterior": "ERD/ERS central − posterior",
                    "drop_central": "Todos − sem C3/C4",
                    "drop_posterior": "Todos − sem O1/O2",
                    "central_omission": "Sem O1/O2 − sem C3/C4",
                    "mu_removed": "Banco completo − sem mu",
                    "beta_removed": "Banco completo − sem beta",
                    "motor_bands_vs_flanks": "Mu e beta − faixas externas",
                    "add_correlations": "Potências e correlações − potências",
                },
            ),
            (
                "alignment",
                "Alinhamento em S5   ·   logística PCA16 e SVM-RBF",
                {
                    "threshold_gain": "Limiar − original",
                    "translation_gain": "Translação − original",
                    "coral_increment": "CORAL − translação",
                    "coral_auc": "CORAL − translação (AUC)",
                    "rbf_threshold_gain": "RBF   ·   limiar − original",
                    "rbf_beyond_threshold": "RBF   ·   translação − limiar",
                    "coral_increment_32": "CORAL − translação (32)",
                    "translation_32_vs_16": "Translação   ·   32 − 16",
                    "coral_32_vs_16": "CORAL   ·   32 − 16",
                },
            ),
        ]
        for name, title, labels in panels:
            f = _intervals(title, labels, tests, correlation=name == "source")
            files.update(fig.export(f, "figures/" + name, simulated))
    return files
