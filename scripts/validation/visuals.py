"""Bilingual vector figures from aggregate tables, including incomplete runs."""

import matplotlib as mpl
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from mi_alignment.comparison.report import ACCENT, INK, MUTED, NAMES, page

MI = ("mi12_Trn1", "mi12_BarTrn1")


def number(x):
    return "—" if pd.isna(x) else f"{x:.2f}"


def forest(fig, top, title, items, tr, step=0.037):
    """Report unrounded significance separately from pointwise interval estimates."""
    fig.text(0.055, top, title, color=INK, size=12, weight="bold")
    for x, s in [
        (0.055, tr("Comparison", "Comparação")),
        (0.45, "n"),
        (0.80, "Δ pp"),
        (0.94, "p Holm"),
    ]:
        fig.text(
            x, top - 0.036, s, size=8, color=MUTED, ha="left" if x < 0.3 else "right"
        )
    ax = fig.add_axes([0.49, top - 0.06 - len(items) * step, 0.22, step * len(items)])
    ax.spines[:].set_visible(False)
    ax.set(yticks=[], ylim=(len(items) - 0.5, -0.5))
    ax.tick_params(length=0, labelsize=7, colors=MUTED)
    ax.axvline(0, color=MUTED, ls=":", lw=0.8)
    ax.set_xlim(-2, 2)
    for i, (name, r) in enumerate(items):
        y = top - 0.06 - (i + 0.5) * step
        fig.text(0.055, y, name, size=8.6, color=INK, va="center")
        if r is None or pd.isna(r.estimate):
            fig.text(
                0.94,
                y,
                tr("Unavailable", "Indisponível"),
                ha="right",
                size=8,
                va="center",
                color=MUTED,
            )
            continue
        if pd.notna(r.lo):
            ax.plot([r.lo, r.hi], [i, i], color=ACCENT, lw=1.6)
        ax.plot(r.estimate, i, "o", ms=5, color=ACCENT)
        prob = (
            "—"
            if pd.isna(r.p_holm)
            else "<0.001"
            if r.p_holm < 0.001
            else f"{r.p_holm:.4f}"
        )
        for x, s in [(0.45, int(r.n)), (0.80, f"{r.estimate:+.2f}"), (0.94, prob)]:
            fig.text(x, y, s, ha="right", va="center", color=INK, size=8.6)
    if len(ax.lines) > 1:
        ax.autoscale(axis="x")
    else:
        ax.set_xticks([])


def pages(tables, tr):
    coverage = tables["coverage"]
    quality = tables.get("quality")
    effects = tables.get("effects")

    def lookup(source, **where):
        if source is not None:
            data = source
            for k, v in where.items():
                data = data[data[k].eq(v)]
            if len(data) == 1:
                return data.iloc[0]
        return None

    def effect(site, kind, method, ref, sample="all", period="all"):
        return lookup(
            effects,
            dataset=site,
            kind=kind,
            sample=sample,
            period=period,
            contrast=method,
            reference=ref,
        )

    fig = page(
        tr("Signal validation", "Validação dos sinais"),
        tr(
            "Numbers refer to eligible people and blocks within each task. Phase tests count matched pairs.\nThe same people can contribute to multiple tasks.",
            "Os números indicam pessoas e blocos elegíveis por tarefa. A fase usa pares da mesma tentativa.\nUma pessoa pode contribuir para várias tarefas.",
        ),
        tr(
            "Physical gain and cap placement require independent verification. See status and quality for exclusions.",
            "Ganho físico e posição dos eletrodos exigem verificação externa. Ver exclusões em status e quality.",
        ),
    )
    titles = [
        tr("Task", "Tarefa"),
        tr("Found", "Listados"),
        tr("Blocks", "Blocos"),
        "n",
        tr("Side tests", "Teste de lado"),
        tr("Pairs", "Pares"),
        "CBraMod¹",
    ]

    def line(y, values, header=False):
        for x, s in zip(
            [0.055, 0.33, 0.45, 0.53, 0.69, 0.8, 0.945], values, strict=True
        ):
            fig.text(
                x,
                y,
                s,
                ha="left" if x < 0.2 else "right",
                size=8.5,
                weight="bold" if header else "normal",
                color=INK,
            )

    line(0.84, titles, True)
    for i, r in enumerate(coverage.itertuples()):
        line(
            0.802 - i * 0.033,
            [
                {
                    MI[0]: tr("MI-12 training", "MI-12 treino"),
                    MI[1]: tr("MI-12 feedback", "MI-12 barra"),
                }.get(r.dataset, NAMES[r.dataset]),
                r.found,
                r.visits,
                r.people,
                r.side_tests,
                r.phase_pairs,
                r.cb_visits,
            ],
        )
    fig.text(
        0.055,
        0.495,
        tr(
            "¹ Visits with both pretrained and random probes.",
            "¹ Visitas com modelos pré-treinados e controles aleatórios.",
        ),
        size=8.5,
        color=MUTED,
    )
    fig.text(
        0.055,
        0.435,
        tr("MI-12   ·   waveform checks", "MI-12   ·   conferência das formas de onda"),
        size=12,
        color=INK,
        weight="bold",
    )
    for j, d in enumerate(MI):
        fig.text(
            0.71 + j * 0.2,
            0.383,
            tr("Training", "Treino") if j == 0 else tr("Feedback", "Barra"),
            size=9,
            ha="right",
            color=ACCENT,
            weight="bold",
        )
        metrics = [
            (
                "native_cues",
                tr("Original cues per block", "Pistas originais por bloco"),
            ),
            ("delay_s", tr("Cue to marker 781 (s)", "Pista até o marcador 781 (s)")),
            (
                "task_ptp_uv",
                tr("Native peak-to-peak (µV)", "Pico a pico original (µV)"),
            ),
            (
                "cache_ptp_uv",
                tr("Processed peak-to-peak (µV)", "Pico a pico processado (µV)"),
            ),
            (
                "task_motor_ptp_uv",
                tr(
                    "Native 8–30 Hz peak-to-peak after QC (µV)",
                    "Pico a pico após triagem em 8–30 Hz (µV)",
                ),
            ),
            (
                "waveform_r",
                tr(
                    "Native / cache correlation, 8–30 Hz",
                    "Correlação entre original e cache em 8–30 Hz",
                ),
            ),
            (
                "native_cache_rms_ratio",
                tr(
                    "Native / cache RMS ratio, 8–30 Hz",
                    "Razão RMS entre original e cache em 8–30 Hz",
                ),
            ),
        ]
        for i, (key, name) in enumerate(metrics):
            r = lookup(quality, dataset=d, measure=key)
            y = 0.347 - i * 0.034
            if j == 0:
                fig.text(0.055, y, name, size=9, color=INK)
            fig.text(
                0.71 + j * 0.2,
                y,
                number(r["median"]) if r is not None else "—",
                ha="right",
                size=9,
                color=INK,
            )
    fig.text(
        0.055,
        0.09,
        tr(
            "Block medians. Amplitudes use nominal units. Missing estimates are marked by a dash.",
            "Medianas dos blocos. Amplitudes em unidades nominais. Traços indicam estimativas ausentes.",
        ),
        size=8.5,
        color=MUTED,
    )
    yield fig

    if any(coverage.dataset.isin(MI)):
        fig = page(
            tr("MI-12   ·   cued activation", "MI-12   ·   ativação com pista"),
            tr(
                "OAS covariance, 8–30 Hz, tangent space, logistic regression. Calibration in the first half.\nPhase compares fixation and imagery. Cue responses use the same decoder on complete triples.",
                "Covariância OAS, 8–30 Hz, espaço tangente, regressão logística. Calibração na primeira metade.\nFase compara fixação e imagética. A resposta à pista usa o mesmo modelo nas três janelas.",
            ),
            tr(
                "Pointwise 95% participant intervals. Holm within family. This protocol cannot measure voluntary activation.",
                "IC 95% por reamostragem de pessoas. Holm por família. O protocolo não mede acionamento voluntário.",
            ),
        )
        for j, d in enumerate(MI):
            entries = [
                (tr("Leg side − chance", "Lado − acaso"), "side", "motor", "chance"),
                (tr("Phase − chance", "Fase − acaso"), "phase", "motor", "chance"),
                (tr("Phase − 35–45 Hz", "Fase − 35–45 Hz"), "phase", "motor", "high"),
                (tr("Phase − 1–4 Hz", "Fase − 1–4 Hz"), "phase", "motor", "slow"),
                (
                    tr("Prior decoder − chance", "Modelo anterior − acaso"),
                    "phase",
                    "previous",
                    "chance",
                ),
                (
                    tr("Calls · task − fixation", "Ativações · tarefa − fixação"),
                    "phase",
                    "task_positive_pct",
                    "fixation_positive_pct",
                ),
                (
                    tr("Calls · task − cue", "Ativações · tarefa − pista"),
                    "phase",
                    "task_positive_pct",
                    "cue_positive_pct",
                ),
                (
                    tr("Calls · cue − fixation", "Ativações · pista − fixação"),
                    "phase",
                    "cue_positive_pct",
                    "fixation_positive_pct",
                ),
            ]
            forest(
                fig,
                0.85 - 0.405 * j,
                tr("Training", "Treino")
                if j == 0
                else tr("Bar feedback", "Feedback com barra"),
                [(name, effect(d, kind, m, ref)) for name, kind, m, ref in entries],
                tr,
            )
        yield fig
        if "physiology" in tables:
            fig = page(
                tr(
                    "MI-12   ·   signal quality and power",
                    "MI-12   ·   qualidade e potência",
                ),
                tr(
                    "Leg discrimination with 8–30 Hz features. The first contrast uses the same trials for both inputs.\nOther rows compare balanced accuracy with 50% in each subset.",
                    "Discriminação entre pernas em 8–30 Hz. A primeira linha usa as mesmas tentativas nas duas versões.\nAs demais comparam a acurácia balanceada com 50% em cada subconjunto.",
                ),
                tr(
                    "Power in the later test trials. The power family in effects tests the FCz, Cz and CPz mean.\nNominal amplitude and muscle-use reports cannot exclude movement artifacts.",
                    "Potência nas tentativas de teste. A família power em effects testa a média de FCz, Cz e CPz.\nAmplitude nominal e relatos de uso muscular não excluem artefatos de movimento.",
                ),
            )
            for j, d in enumerate(MI):
                contrasts = [
                    (
                        tr("Native − processed", "Original − processado"),
                        "cache",
                        "processed",
                    ),
                    (tr("Strict screen", "Triagem rigorosa"), "chance", "strict"),
                    (
                        tr("Early correlation ≥ 0.80", "Correlação inicial ≥ 0,80"),
                        "chance",
                        "concordant",
                    ),
                    (
                        tr("No muscle use reported", "Sem uso muscular relatado"),
                        "chance",
                        "no_report",
                    ),
                ]
                forest(
                    fig,
                    0.85 - 0.25 * j,
                    tr("Training", "Treino")
                    if j == 0
                    else tr("Bar feedback", "Feedback com barra"),
                    [
                        (label, effect(d, "side", "motor", ref, sample))
                        for label, ref, sample in contrasts
                    ],
                    tr,
                )
            fig.text(
                0.055,
                0.338,
                tr("Imagery − fixation (dB)", "Imagética − fixação (dB)"),
                color=INK,
                size=12,
                weight="bold",
            )
            power = tables["physiology"]
            limit = max(0.1, abs(power[["mu_db", "beta_db"]].to_numpy()).max() * 1.15)
            for j, d in enumerate(MI):
                sub = power[power.dataset.eq(d)]
                if sub.empty:
                    continue
                ax = fig.add_axes([0.105 + j * 0.46, 0.152, 0.37, 0.13])
                ax.axhline(0, color=MUTED, lw=0.8)
                for k, color, label in [
                    ("mu_db", ACCENT, "μ 8–13 Hz"),
                    ("beta_db", "#954700", "β 13–30 Hz"),
                ]:
                    ax.plot(
                        sub.channel,
                        sub[k],
                        marker="o" if k == "mu_db" else "s",
                        color=color,
                        lw=1,
                        ms=3,
                        label=label,
                    )
                ax.set_ylim(-limit, limit)
                title = (
                    tr("Training", "Treino")
                    if j == 0
                    else tr("Bar feedback", "Feedback com barra")
                )
                ax.set_title(
                    f"{title}  ·  n = {int(sub.n.iloc[0])}",
                    loc="left",
                    color=INK,
                    fontsize=9,
                )
                ax.tick_params(labelsize=7, length=0, colors=MUTED)
                ax.tick_params(axis="x", rotation=65)
                ax.spines[:].set_visible(False)
                ax.legend(
                    frameon=False,
                    ncols=2,
                    fontsize=7.5,
                    loc="lower center",
                    bbox_to_anchor=(0.5, -0.65),
                )
            yield fig
    public = coverage[~coverage.dataset.isin(MI)]
    if not public.empty:
        fig = page(
            tr("Transfer across people", "Transferência entre pessoas"),
            tr(
                "Six calibration trials per recipient and visit. Donor selection used accuracy,\nrepeatability and beta physiology. The recipient was excluded from donor selection.",
                "Seis tentativas de calibração por visita e pessoa. Seleção de doadores por acurácia,\nrepetibilidade e lateralização em beta. Excluímos o participante avaliado da seleção de doadores.",
            ),
            tr(
                "Donors are shared, so the first contrasts are descriptive. CBraMod uses three random initializations.",
                "Os doadores são compartilhados. O primeiro painel é descritivo. CBraMod usa três inicializações aleatórias.",
            ),
        )
        for j, (m, ref, period, title) in enumerate(
            [
                (
                    "high",
                    "unselected",
                    "later",
                    tr(
                        "Later visits   ·   selected donors − random draws",
                        "Visitas posteriores   ·   doadores selecionados − sorteados",
                    ),
                ),
                (
                    "cb",
                    "cb_random",
                    "first",
                    tr(
                        "First visit   ·   CBraMod pretrained − random weights",
                        "Primeira visita   ·   CBraMod pré-treinado − pesos aleatórios",
                    ),
                ),
                (
                    "cb",
                    "cb_random",
                    "later",
                    tr(
                        "Later visits   ·   CBraMod pretrained − random weights",
                        "Visitas posteriores   ·   CBraMod pré-treinado − pesos aleatórios",
                    ),
                ),
            ]
        ):
            forest(
                fig,
                0.85 - 0.264 * j,
                title,
                [
                    (NAMES[d], effect(d, "public", m, ref, period=period))
                    for d in public.dataset
                ],
                tr,
                step=0.023,
            )
        yield fig


def render(folder, tables, identifier, *, build=pages):
    with mpl.rc_context(
        {"pdf.fonttype": 42, "svg.fonttype": "none", "font.family": "DejaVu Sans"}
    ):
        for lang in ("EN", "PT"):
            with PdfPages(folder / f"Report-{lang}.pdf") as pdf:
                for i, fig in enumerate(
                    build(tables, lambda en, pt, lang=lang: pt if lang == "PT" else en),
                    1,
                ):
                    fig.text(
                        0.945,
                        0.013,
                        f"{identifier[:12]}   /   {i}",
                        ha="right",
                        color=MUTED,
                        size=7,
                    )
                    fig.savefig(folder / f"{i:02}-{lang}.svg")
                    pdf.savefig(fig)
                    fig.clear()
