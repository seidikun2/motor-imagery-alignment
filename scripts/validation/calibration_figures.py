"""Editable bilingual figures for a single calibration analysis ID."""

import matplotlib as mpl
import native
import numpy as np
import pandas as pd
import visuals
from prospective import BAR, TRAIN

from mi_alignment.comparison.report import ACCENT, INK, MUTED, NAMES, page


def format_value(x, tr, digits=2, sign=False):
    if pd.isna(x):
        return "—"
    if abs(x) < 0.5 * 10 ** (-digits):
        x = 0.0
        sign = False
    text = format(x, ("+" if sign else "") + f".{digits}f").replace("-", "−")
    return tr(text, text.replace(".", ","))


def name(site, tr):
    return {
        TRAIN: tr("MI-12 training", "MI-12 treino"),
        BAR: tr("MI-12 feedback", "MI-12 com barra"),
    }.get(site, NAMES[site])


def text(fig, y, label, bold=False, size=9, x=0.055, right=False):
    fig.text(
        x,
        y,
        label,
        ha="right" if right else "left",
        va="top",
        color=INK if bold else MUTED,
        size=size,
        weight="bold" if bold else "normal",
        linespacing=1.4,
    )


def table(fig, top, items, tr, step=0.041):
    """Show comparable units in each group and the matched pointwise intervals."""
    columns = [0.055, 0.49, 0.59, 0.78, 0.944]

    def row(y, values, bold=False):
        for i, (x, value) in enumerate(zip(columns, values, strict=True)):
            text(fig, y, value, bold, 8.7, x, i > 0)

    row(
        top,
        [
            tr("Comparison", "Comparação"),
            tr("n / blocks", "n / blocos"),
            "Δ",
            tr("95% CI", "IC 95%"),
            tr("adj. p", "p ajust."),
        ],
        True,
    )
    for i, (title, r) in enumerate(items, 1):
        if r is None:
            row(top - step * i, [title, "—", "—", "—", "—"])
            continue
        d = 2 if r.unit == "pp" else 3
        effect = r["mean"] - r.reference_mean
        interval = (
            "—"
            if pd.isna(r.lo)
            else f"[{format_value(r.lo, tr, d)}, {format_value(r.hi, tr, d)}]"
        )
        p = (
            tr("<0.001", "<0,001")
            if pd.notna(r.p_holm) and r.p_holm < 0.001
            else format_value(r.p_holm, tr, 3)
        )
        row(
            top - step * i,
            [
                title,
                f"{r.n} / {r.blocks}",
                format_value(effect, tr, d, True),
                interval,
                p,
            ],
        )


def pages(data, tr):
    coverage = data["coverage"]
    effects = data.get("effects", pd.DataFrame())

    def find(site, model, ref):
        if effects.empty:
            return None
        match = effects[
            (effects.dataset == site)
            & (effects.contrast == model)
            & (effects.reference == ref)
        ]
        return match.iloc[0] if not match.empty else None

    r = find(BAR, "align", "center")
    footer = tr(
        "n counts people. Pointwise bootstrap intervals. Holm adjustment within each dataset and test family.\nRepeated recordings contribute to one mean per person. This is retrospective replay.",
        "n indica sujeitos. IC pontuais por bootstrap. Ajuste de Holm por conjunto de dados e família de testes.\nCada sujeito contribuiu com uma média. A avaliação foi retrospectiva.",
    )
    if r is None:
        headline = tr(
            "No eligible MI-12 feedback comparison. Inspect coverage, status and issues.",
            "Sem comparação elegível no MI-12 com barra. Consulte coverage, status e issues.",
        )
    else:
        delta = format_value(r["mean"] - r.reference_mean, tr, 2, True)
        a, b = (format_value(v, tr) for v in (r["mean"], r.reference_mean))
        headline = tr(
            f"MI-12 feedback. Balanced accuracy was {a}% with alignment and {b}% with centering.",
            f"MI-12 com barra. Acurácia equilibrada de {a}% com alinhamento e {b}% com centragem.",
        )
    fig = page(
        tr("Calibration across sessions", "Calibração entre sessões"), "", footer
    )
    text(fig, 0.923, headline, True, 9.3)
    if r is not None:
        if pd.isna(r.p_holm):
            caveat = tr(
                "Too few independent participants for inference.",
                "Amostra insuficiente para inferência estatística.",
            )
        elif r.p_holm >= 0.05:
            caveat = tr(
                "The result leaves the benefit uncertain. It does not establish equivalence.",
                "O benefício permanece incerto. A comparação também não demonstra equivalência.",
            )
        elif r["mean"] > r.reference_mean:
            caveat = tr(
                "The estimate favors alignment. Online control remains untested.",
                "A estimativa favorece o alinhamento. O controle online ainda precisa ser avaliado.",
            )
        else:
            caveat = tr(
                "The estimate favors centering. Online control remains untested.",
                "A estimativa favorece a centragem. O controle online ainda precisa ser avaliado.",
            )
        limits = (
            ""
            if pd.isna(r.lo)
            else tr("   ·   95% CI ", "   ·   IC 95% ")
            + f"[{format_value(r.lo, tr)}, {format_value(r.hi, tr)}]"
        )
        text(fig, 0.898, f"Δ {delta} pp{limits}   ·   n = {r.n}", True, 9.3)
        text(fig, 0.873, caveat, size=8.7)
    text(
        fig,
        0.832,
        tr(
            "A   Feedback. Alignment minus centering by participant (pp)",
            "A   Barra. Alinhamento menos centragem por sujeito (pp)",
        ),
        True,
        11,
    )
    if r is not None:
        diff = (
            data["individual"].query("dataset==@BAR").align_minus_center_pp.to_numpy()
        )
        ax = fig.add_axes([0.1, 0.585, 0.824, 0.19])
        ax.bar(
            np.arange(1, len(diff) + 1),
            diff,
            color=np.where(diff >= 0, ACCENT, "#A34D19"),
            width=0.62,
        )
        ax.axhline(0, color=INK, lw=0.8)
        ax.spines[:].set_visible(False)
        ax.set_xticks(np.arange(1, len(diff) + 1))
        ax.tick_params(length=0, colors=MUTED, labelsize=8)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
        text(
            fig,
            0.545,
            tr(
                f"Higher in {r.positive}, lower in {r.negative}, unchanged in {r.n - r.positive - r.negative}. Changes of ≥10 pp included {int(r.gain10)} gains and {int(r.loss10)} losses.",
                f"Aumentou em {r.positive}, diminuiu em {r.negative} e não mudou em {r.n - r.positive - r.negative}. Houve {int(r.gain10)} ganhos e {int(r.loss10)} perdas de 10 pp ou mais.",
            ),
        )
    else:
        text(
            fig,
            0.743,
            tr(
                "No bar data. Missing results are shown as dashes.",
                "Não há dados da barra. Traços indicam estimativas ausentes.",
            ),
        )
    text(
        fig,
        0.485,
        tr(
            "B   Alignment minus centering by dataset (pp)",
            "B   Alinhamento menos centragem por conjunto de dados (pp)",
        ),
        True,
        11,
    )
    table(
        fig,
        0.435,
        [(name(s, tr), find(s, "align", "center")) for s in coverage.dataset],
        tr,
        0.031,
    )
    text(
        fig,
        0.105,
        tr(
            "Both use eight unlabelled trials. Only MI-12 feedback is primary. A dash indicates missing evidence.",
            "Ambos usam oito tentativas sem rótulos. Barra é a comparação principal. Traços indicam dados ausentes.",
        ),
        size=8.5,
    )
    yield fig
    if r is None:
        return
    fig = page(
        tr("Validation of decoders", "Validação dos classificadores"),
        tr(
            "MI-12 feedback. We compared balanced accuracy on the same later trials within each pair.\nThe training day supplied ten examples per side. pp denotes percentage points.",
            "MI-12 com barra. Comparamos a acurácia equilibrada nas mesmas tentativas em cada par.\nO treino anterior forneceu dez exemplos de cada lado. pp indica pontos percentuais.",
        ),
        footer,
    )
    text(
        fig,
        0.831,
        tr("A   Calibration and controls (pp)", "A   Calibração e controles (pp)"),
        True,
        11,
    )

    def item(title, model, reference):
        return title, find(BAR, model, reference)

    table(
        fig,
        0.785,
        [
            item(
                tr("Alignment − fixed", "Alinhamento − modelo fixo"), "align", "fixed"
            ),
            item(
                tr("Refit − intercept only", "Reajuste − ajuste de limiar"),
                "refit",
                "intercept",
            ),
            item(tr("Refit − alignment", "Reajuste − alinhamento"), "refit", "align"),
            item(
                tr("Refit − trial order", "Reajuste − ordem das tentativas"),
                "refit",
                "order",
            ),
            item(
                tr("Fixed − chance (50%)", "Modelo fixo − acaso (50%)"),
                "fixed",
                "chance",
            ),
        ],
        tr,
    )
    text(
        fig,
        0.524,
        tr("B   Model comparisons (pp)", "B   Comparação de modelos (pp)"),
        True,
        11,
    )
    label = tr("refit", "reajuste")
    table(
        fig,
        0.477,
        [
            item("FBCSP − " + label, "fbcsp", "refit"),
            item("EEGNet − " + label, "eegnet", "refit"),
            item("CBraMod − " + label, "cb", "refit"),
            item(
                tr("CBraMod − random encoder", "CBraMod − pesos aleatórios"),
                "cb",
                "cb_random",
            ),
        ],
        tr,
    )
    text(
        fig,
        0.24,
        tr(
            "Alignment and the fixed decoder use no current labels. The other models use 20 earlier and eight current\nlabels. The refit updates feature scaling and logistic weights. The intercept control updates only the cutoff.\nCBraMod weights remain frozen. The random comparator uses the first initialization. We did not test fine-tuning.",
            "O alinhamento e o modelo fixo dispensam rótulos atuais. Os demais usam 20 anteriores e oito atuais.\nO reajuste atualiza a escala das características e a regressão logística. O controle muda só o limiar.\nO CBraMod usa pesos fixos. A referência aleatória usa a primeira inicialização. Não testamos ajuste fino.",
        ),
        size=8.55,
    )
    start = data["performance"].query("dataset==@BAR and model=='from_start'").iloc[0]
    value = format_value(start.bacc, tr)
    text(
        fig,
        0.138,
        tr(
            f"Separate test from the first available trial. Frozen decoder accuracy (balanced) was {value}% in {start.blocks} blocks.",
            f"Teste separado desde a primeira tentativa disponível. Acurácia equilibrada do modelo fixo de {value}% em {start.blocks} blocos.",
        ),
        size=8.3,
    )
    yield fig
    fig = page(
        tr("Electrophysiology and representation", "Eletrofisiologia e representação"),
        tr(
            "MI-12 feedback. We estimated task power relative to the second of fixation before the cue.\nThe two legs are shown separately. Negative values indicate lower power during the task.",
            "MI-12 com barra. Comparamos a potência durante a tarefa com um segundo de fixação antes da pista.\nValores negativos indicam menor potência na tarefa. As duas pernas aparecem separadamente.",
        ),
        footer,
    )
    text(
        fig,
        0.831,
        tr(
            "A   Power change by channel and side (dB)",
            "A   Variação da potência por canal e lado (dB)",
        ),
        True,
        11,
    )
    if "physiology" in data and BAR in set(data["physiology"].dataset):
        g = data["physiology"].query("dataset==@BAR")
        ax = fig.add_axes([0.155, 0.61, 0.785, 0.145])
        order = ["left_mu", "right_mu", "left_beta", "right_beta"]
        heat = (
            g.assign(key=g.side + "_" + g.band)
            .pivot(index="key", columns="channel", values="change_db")
            .reindex(index=order, columns=native.CHANNELS)
        )
        lim = max(0.01, np.nanmax(np.abs(heat.to_numpy())))
        cmap = mpl.colormaps["RdBu_r"].with_extremes(bad="#AAB4BF")
        count = str(g.n.min()) if g.n.min() == g.n.max() else f"{g.n.min()}–{g.n.max()}"
        im = ax.imshow(heat, aspect="auto", cmap=cmap, vmin=-lim, vmax=lim)
        ax.set_xticks(range(len(native.CHANNELS)), native.CHANNELS, rotation=35)
        ax.set_yticks(
            range(4),
            tr(
                ["Left μ", "Right μ", "Left β", "Right β"],
                ["Esquerda μ", "Direita μ", "Esquerda β", "Direita β"],
            ),
        )
        ax.tick_params(labelsize=8, length=0)
        fig.colorbar(
            im, cax=fig.add_axes([0.34, 0.529, 0.36, 0.013]), orientation="horizontal"
        ).ax.tick_params(labelsize=7)
        text(
            fig,
            0.793,
            tr(
                f"Participant means, n = {count} per cell. Gray cells lack an eligible baseline.",
                f"Médias por sujeito, n = {count} por célula. Células em cinza indicam falta de baseline válido.",
            ),
            size=8.5,
        )
    else:
        text(
            fig,
            0.67,
            tr("No eligible fixation pairs.", "Sem pares válidos de fixação e tarefa."),
        )
    text(
        fig,
        0.445,
        tr("B   Stability and prediction", "B   Estabilidade e predição"),
        True,
        11,
    )
    table(
        fig,
        0.398,
        [
            item(
                tr("Across-day cosine − zero", "Cosseno entre dias − zero"),
                "cosine",
                "zero",
            ),
            item(
                tr("Aligned − original cosine", "Cosseno alinhado − original"),
                "aligned_cosine",
                "cosine",
            ),
            item(
                tr("Forecast error reduction (pp)", "Redução do erro de previsão (pp)"),
                "history_error",
                "extended_error",
            ),
        ],
        tr,
    )
    text(
        fig,
        0.205,
        tr(
            "The cosine compares right and left contrasts after prediction. Forecasts use earlier blocks only.\nA positive change indicates lower mean absolute error when EEG markers complement prior accuracy.\nAttention, visual feedback and muscle activity may contribute to EEG differences.",
            "O cosseno compara os contrastes direita menos esquerda após a predição. Usamos blocos anteriores\npara prever a acurácia. Uma redução positiva indica menor erro absoluto médio ao incluir marcadores\nde EEG. Atenção, feedback visual e atividade muscular podem contribuir para as diferenças no EEG.",
        ),
        size=8.9,
    )
    text(
        fig,
        0.106,
        "μ 8–13 Hz   ·   β 13–30 Hz   ·   Pfurtscheller & Lopes da Silva (1999)   ·   pubmed.ncbi.nlm.nih.gov/10576479/",
        size=8.2,
    )
    yield fig


def render(folder, data, identifier):
    visuals.render(folder, data, identifier, build=pages)
