"""Editable reports from a single set of private trajectory measurements."""

import matplotlib as mpl
import numpy as np
import pandas as pd
import visuals
from calibration_figures import format_value, name, text
from matplotlib.patches import Rectangle

from mi_alignment.comparison.report import ACCENT, INK, MUTED, NAMES, page

SESSION = "mi12_session"
WARM = "#A54F1F"


def _session(tables, key):
    frame = tables.get(key, pd.DataFrame())
    return frame[frame.dataset.eq(SESSION)] if "dataset" in frame else pd.DataFrame()


def _index(frame, *keys):
    if frame.empty or not set(keys) <= set(frame):
        return {}
    return frame.set_index(list(keys)).to_dict("index")


def _count(x):
    return "—" if pd.isna(x) else str(int(x))


def _interval(r, tr, digits=2):
    if pd.isna(r.get("lo")) or pd.isna(r.get("hi")):
        return "—"
    a, b = (format_value(r[key], tr, digits) for key in ("lo", "hi"))
    return f"[{a} – {b}]"


def _prob(r, tr):
    p = r.get("p_holm")
    if pd.notna(p) and p < 0.001:
        return tr("<0.001", "<0,001")
    return format_value(p, tr, 3)


def _section(fig, y, letter, label):
    fig.text(0.055, y, letter, va="top", size=11, color=ACCENT, weight="bold")
    text(fig, y, label, True, 11, 0.091)


def _table(fig, y, xs, labels, rows, step=0.034, size=8.5):
    for i, values in enumerate([labels, *rows]):
        if i % 2:
            fig.add_artist(
                Rectangle(
                    (0.049, y - (i + 0.72) * step),
                    0.902,
                    step,
                    facecolor="#F1F6F7",
                    edgecolor="none",
                    zorder=-1,
                )
            )
        for j, (x, value) in enumerate(zip(xs, values, strict=True)):
            text(fig, y - i * step, value, i == 0, size, x, j > 0)


def _forest(fig, y, items, tr, *, center=0, step=0.036, tests=None):
    """Keep denominators and pointwise intervals beside the estimates they describe."""
    paired = tests is None
    columns = (
        [0.055, 0.374, 0.656, 0.838, 0.945]
        if paired
        else [0.055, 0.371, 0.475, 0.748, 0.945]
    )
    headers = [
        tr("Comparison", "Comparação") if paired else tr("Measure", "Medida"),
        tr("n / blocks", "n / blocos"),
    ]
    if not paired:
        headers.append(tests)
    headers.extend(["Δ (pp)" if paired else "%", tr("95% CI", "IC 95%")])
    if paired:
        headers.append("p Holm")
    rows = []
    estimates = []
    for i, (label, r) in enumerate(items):
        v = r.get("estimate" if paired else "mean")
        counts = " / ".join(_count(r.get(k)) for k in ("n", "blocks")) if r else "—"
        row = [label, counts]
        if not paired:
            row.append(_count(r.get("tests")))
        row.extend([format_value(v, tr, sign=paired), _interval(r, tr)])
        if paired:
            row.append(_prob(r, tr))
        rows.append(row)
        if pd.notna(v):
            estimates.append((i, v, r.get("lo"), r.get("hi")))
    _table(fig, y, columns, headers, rows, step)
    if not estimates:
        return
    left = 0.399 if paired else 0.5
    ax = fig.add_axes(
        [left, y - (len(rows) + 0.66) * step, 0.155, len(rows) * step], facecolor="none"
    )
    ax.spines[:].set_visible(False)
    ax.set(yticks=[], ylim=(len(rows) - 0.5, -0.5))
    ax.tick_params(length=0, labelsize=7.5, colors=MUTED)
    if center is None:
        ticks = [0, 50, 100]
    else:
        extent = max(abs(v - center) for _, *vs in estimates for v in vs if pd.notna(v))
        limit = int(max(1, np.ceil(extent)))
        ticks = [center - limit, center, center + limit]
        ax.axvline(center, color=MUTED, lw=0.9, ls=":")
    ax.set_xticks(ticks)
    ax.set_xlim(ticks[0], ticks[-1])
    for i, value, lo, hi in estimates:
        if pd.notna(lo) and pd.notna(hi):
            ax.hlines(i, lo, hi, color=ACCENT, lw=1.6)
        ax.plot(value, i, "o", ms=4.5, color=ACCENT, clip_on=False)


def _footer(tr, source):
    return (
        tr(
            "n counts participants. Pointwise 95% bootstrap intervals by participant. Holm correction within dataset and family.\n",
            "n indica participantes. IC 95% pontuais por bootstrap de pessoas. Ajuste de Holm por conjunto e família.\n",
        )
        + tr(
            "Dashes indicate missing estimates.   ·   ",
            "Traços indicam estimativas ausentes.   ·   ",
        )
        + source
    )


def _models(perf, effects, tr):
    fig = page(
        tr(
            "MI-12   ·   Leg imagery decoding",
            "MI-12   ·   Imagética motora das pernas",
        ),
        "",
        _footer(tr, "mi12_session   /   performance   /   effects"),
    )
    ref = perf.get("refit", {})
    if pd.notna(ref.get("mean")):
        score = format_value(ref["mean"], tr)
        ci = _interval(ref, tr)
        lead = tr(
            f"Logistic regression reached {score}% BACC (95% CI {ci}) versus 50% chance.",
            f"Obtivemos {score}% de BACC com a logística (IC 95% {ci}), ante 50% ao acaso.",
        )
    else:
        lead = tr(
            "No eligible logistic regression estimate.",
            "Sem estimativa elegível para a regressão logística.",
        )
    text(fig, 0.923, lead, True, 9.1)
    text(
        fig,
        0.897,
        tr(
            "We trained on the last complete Trn before BarTrn on the same date (40 original trials, 20 per leg).\nBarTrn was reserved for retrospective testing. The WAP screen required ≥75% retention and no channel\ninterpolation or removal. We estimated additional signal limits on Trn only.",
            "Treinamos no último Trn completo antes do BarTrn na mesma data (40 tentativas originais, 20 por perna).\nReservamos o BarTrn para teste retrospectivo. A triagem WAP exigiu retenção ≥75% e nenhum canal\ninterpolado ou excluído. Estimamos os limites adicionais de qualidade do sinal apenas no Trn.",
        ),
        size=8.6,
    )
    _section(
        fig,
        0.825,
        "A",
        tr("Left versus right leg on BarTrn", "Perna esquerda ou direita no BarTrn"),
    )
    lr = tr("Logistic regression", "Regressão logística")
    methods = [
        (lr, "refit"),
        ("SVM · RBF", "svm"),
        ("FBCSP", "fbcsp"),
        (tr("EEGNet · 12 updates", "EEGNet · 12 atualizações"), "eegnet12"),
        (tr("EEGNet · 60 updates", "EEGNet · 60 atualizações"), "eegnet60"),
    ]
    _forest(
        fig,
        0.783,
        [(label, perf.get(k, {})) for label, k in methods],
        tr,
        center=50,
        tests=tr("Trials", "Tentativas"),
    )
    text(
        fig,
        0.525,
        tr(
            "Balanced accuracy (BACC) averages recall for the two legs. We gave equal weight to dates within each\nparticipant and to participants in the group. The dotted line marks chance.",
            "A acurácia balanceada (BACC) é a média das taxas de acerto de cada perna. Cada data tem o mesmo peso\npara a pessoa e cada pessoa tem o mesmo peso no grupo. A linha pontilhada indica o acaso.",
        ),
        size=8.6,
    )
    _section(
        fig, 0.46, "B", tr("Paired BACC differences", "Diferenças pareadas de BACC")
    )
    short = tr("logistic", "logística")
    pairs = [
        (tr("Logistic − 50%", "Logística − 50%"), "refit", "chance"),
        ("SVM − " + short, "svm", "refit"),
        ("FBCSP − " + short, "fbcsp", "refit"),
        ("EEGNet 60 − " + short, "eegnet60", "refit"),
        ("EEGNet 60 − EEGNet 12", "eegnet60", "eegnet12"),
    ]
    _forest(fig, 0.418, [(label, effects.get((a, b), {})) for label, a, b in pairs], tr)
    text(
        fig,
        0.158,
        tr(
            "Each difference uses matching trials (pp, percentage points). EEG spans 0.25–1.25 s after marker 781.\nLogistic regression (L2) and SVM use 105 tangent features from 14-channel OAS covariance at 8–30 Hz.\nFBCSP uses spatial filters in three bands. EEGNet averages scores across three initializations.",
            "Cada diferença usa as mesmas tentativas (pp, pontos percentuais). EEG de 0,25 a 1,25 s após o marcador 781.\nLogística L2 e SVM usam 105 características tangentes da covariância OAS de 14 canais em 8–30 Hz.\nO FBCSP usa filtros espaciais em três bandas. O EEGNet usa a média dos escores de três inicializações.",
        ),
        size=8.6,
    )
    return fig


def _trajectories(frame, tr):
    """Keep the same session clock and series order even when baseline pairs are absent."""
    fig = page(
        tr(
            "MI-12   ·   Individual trajectories", "MI-12   ·   Trajetórias individuais"
        ),
        tr(
            "Each row follows one participant. Columns show the mean over eligible blocks on each date. Lines mark sessions\n8 and 16. Gray means missing. White follows the last session. Counts on the right refer to each row.",
            "Cada linha acompanha um participante. Cada coluna mostra a média dos BarTrn elegíveis da data.\nLinhas após as sessões 8 e 16. Cinza indica dado ausente. À direita, o total de medidas de cada pessoa.",
        ),
        tr(
            "Power is relative to fixation from −1.10 to −0.10 s before the cue. Negative values mean lower task power.\nMuscle activity and attention can affect the signals.   ·   mi12_session   /   trajectories",
            "Potência relativa à fixação de −1,10 a −0,10 s antes da pista. Valores negativos indicam menor potência na tarefa.\nAtividade muscular e atenção podem influenciar os sinais.   ·   mi12_session   /   trajectories",
        ),
    )
    labels = [
        (
            "refit",
            tr("BarTrn   ·   Logistic BACC (%)", "BarTrn   ·   BACC da logística (%)"),
        ),
        ("mu_db", "Trn   ·   μ  8–13 Hz   ·   FCz, Cz, CPz (dB)"),
        ("beta_db", "Trn   ·   β  13–30 Hz   ·   FCz, Cz, CPz (dB)"),
    ]
    n = int(frame.block.max())
    blocks = np.arange(1, n + 1)
    series = np.sort(frame.series.unique())
    powers = frame.reindex(columns=["mu_db", "beta_db"]).abs().max().max()
    bound = int(max(1, np.ceil(powers)))
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "power",
        [WARM, "#F7F1DC", ACCENT],
        N=48,
    )
    tick_step = max(2, int(np.ceil(n / 8)))
    ticks = np.r_[1, np.arange(tick_step, n + 1, tick_step)]
    for i, (key, label) in enumerate(labels):
        y = 0.851 - i * 0.253
        _section(fig, y, "ABC"[i], label)
        grid = (
            frame.reindex(columns=["block", "series", key])
            .pivot(
                index="series",
                columns="block",
                values=key,
            )
            .reindex(index=series, columns=blocks)
        )
        data = grid.to_numpy(dtype=float)
        ax = fig.add_axes([0.097, y - 0.206, 0.79, 0.159])
        ax.spines[:].set_visible(False)
        ax.set(
            yticks=np.arange(len(series)),
            yticklabels=[f"{int(s):02d}" for s in series],
            xticks=ticks - 1,
            xticklabels=ticks,
            ylim=(len(series) - 0.5, -0.5),
        )
        ax.tick_params(length=0, labelsize=7.6, colors=MUTED)
        for j, s in enumerate(series):
            last = int(frame.loc[frame.series.eq(s), "block"].max())
            ax.add_patch(
                Rectangle(
                    (-0.5, j - 0.5),
                    last,
                    1,
                    facecolor="#B6C5CB",
                    edgecolor="none",
                    zorder=-1,
                )
            )
            ax.text(
                n - 0.5 + n * 0.04,
                j,
                str(grid.loc[s].count()),
                ha="right",
                va="center",
                color=MUTED,
                size=7.6,
            )
        vmin, vmax = (0, 100) if i == 0 else (-bound, bound)
        im = ax.pcolormesh(
            np.arange(n + 1) - 0.5,
            np.arange(len(series) + 1) - 0.5,
            data,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_xlim(-0.5, n - 0.5)
        for cut in (8, 16):
            if cut < n:
                ax.axvline(cut - 0.5, lw=0.85, color=INK)
        ax.hlines(
            np.arange(len(series) - 1) + 0.5, -0.5, n - 0.5, lw=0.5, color="white"
        )
        bar = fig.colorbar(
            im,
            cax=fig.add_axes([0.69, y - 0.011, 0.241, 0.009]),
            orientation="horizontal",
            ticks=[vmin, (vmin + vmax) / 2, vmax],
        )
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0, labelsize=7.5, colors=MUTED)
    return fig


def _changes(profiles, effects, tr):
    fig = page(
        tr("MI-12   ·   Change across sessions", "MI-12   ·   Mudança entre sessões"),
        tr(
            "We compared sessions 1–8 with session 9 onward. Theil–Sen slopes use percentage points per session.\nΔ is mean BACC in sessions 13–16 minus 9–12. Change over time cannot isolate the effect of practice.",
            "Comparamos as oito primeiras sessões elegíveis com as demais. Inclinações de Theil–Sen em pp por sessão.\nΔ é a BACC média das sessões 13–16 menos a de 9–12. A mudança temporal não isola o efeito da prática.",
        ),
        _footer(tr, "mi12_session   /   profiles   /   profile_effects"),
    )
    _section(
        fig,
        0.85,
        "A",
        tr(
            "BarTrn   ·   Logistic BACC by participant",
            "BarTrn   ·   BACC da logística por participante",
        ),
    )
    rows = []
    for s, r in sorted(profiles.items()):
        ci = _interval({"lo": r.get("early_lo"), "hi": r.get("early_hi")}, tr, 1)
        rows.append(
            [
                f"{int(s):02d}",
                _count(r.get("blocks")),
                format_value(r.get("early_bacc"), tr, 1),
                format_value(r.get("later_bacc"), tr, 1),
                format_value(r.get("early_slope"), tr, 1, True) + "   " + ci,
                format_value(r.get("later_slope"), tr, 1, True),
                format_value(r.get("later_change_pp"), tr, 1, True),
            ]
        )
    _table(
        fig,
        0.808,
        [0.055, 0.173, 0.292, 0.408, 0.68, 0.831, 0.945],
        [
            "ID",
            tr("Sessions", "Sessões"),
            "1–8 (%)",
            "≥9 (%)",
            tr("Slope 1–8 [95% CI]", "Inclinação 1–8 [IC 95%]"),
            tr("Slope ≥9", "Inclinação ≥9"),
            "Δ (pp)",
        ],
        rows,
        step=0.024,
        size=8.3,
    )
    text(
        fig,
        0.481,
        tr(
            "Nominal slope intervals may be sensitive to serial dependence. We require eight sessions per slope.",
            "A dependência temporal pode afetar os IC nominais das inclinações. Cada inclinação exige oito sessões.",
        ),
        size=8.5,
    )
    _section(
        fig,
        0.437,
        "B",
        tr("Change, associations and prediction", "Mudança, associações e previsão"),
    )
    comparisons = [
        ("later_change_pp", tr("Δ BACC · logistic", "Δ BACC · logística"), "pp"),
        (
            "frozen_side_change_pp",
            tr("Δ BACC · fixed model", "Δ BACC · modelo fixo"),
            "pp",
        ),
        (
            "level_persistence",
            tr("Early vs. later mean", "Média inicial e posterior"),
            "ρ",
        ),
        (
            "slope_persistence",
            tr("Early vs. later slope", "Inclinação inicial e posterior"),
            "ρ",
        ),
        (
            "within_mu_refit",
            tr("μ vs. BACC · within person", "μ e BACC · intra-sujeito"),
            "ρ",
        ),
        (
            "within_beta_refit",
            tr("β vs. BACC · within person", "β e BACC · intra-sujeito"),
            "ρ",
        ),
        (
            "history_minus_extended",
            tr("Reduction in absolute error", "Redução do erro absoluto"),
            "pp",
        ),
    ]
    rows = []
    for key, label, unit in comparisons:
        r = effects.get(key, {})
        values = [
            label,
            _count(r.get("n")),
            _count(r.get("blocks")),
            unit,
            format_value(r.get("estimate"), tr, 2, True),
            _interval(r, tr),
            _prob(r, tr),
        ]
        rows.append(values)
    _table(
        fig,
        0.396,
        [0.055, 0.367, 0.477, 0.565, 0.656, 0.838, 0.945],
        [
            tr("Measure", "Medida"),
            "n",
            tr("Dates/pairs", "Datas/pares"),
            tr("Unit", "Unid."),
            tr("Effect", "Efeito"),
            tr("95% CI", "IC 95%"),
            "p Holm",
        ],
        rows,
        step=0.028,
    )
    text(
        fig,
        0.155,
        tr(
            "Spearman ρ compares participants across periods. From session 9 onward, we correlated power with BACC\nin the next session after detrending ranks within person. The last row compares mean absolute errors in\npredicting change over eight future sessions. Positive estimates favor adding EEG to BACC history.",
            "O ρ de Spearman compara participantes entre períodos. Desde a sessão 9, correlacionamos a potência com a\nBACC da sessão seguinte após remover a tendência temporal dos postos por pessoa. Na previsão da mudança\nem oito sessões futuras, a redução do erro absoluto médio favorece incluir EEG no histórico de BACC.",
        ),
        size=8.5,
    )
    return fig


def _control(perf, effects, tr):
    fig = page(
        tr("MI-12   ·   Phase and command", "MI-12   ·   Fase e comando"),
        tr(
            "We fitted two logistic models on Trn. The detector used fixation and task pairs. The leg classifier used all\neligible task windows. We tested on BarTrn pairs. These isolated windows cannot measure voluntary control.",
            "Ajustamos dois modelos logísticos no Trn. O detector usou pares de fixação e tarefa. O classificador de perna\nusou todas as tarefas válidas. As janelas isoladas de teste no BarTrn não medem controle voluntário.",
        ),
        _footer(tr, "mi12_session   /   performance   /   effects"),
    )
    _section(
        fig,
        0.843,
        "A",
        tr(
            "Fixation versus task and leg commands",
            "Fixação versus tarefa e comandos de perna",
        ),
    )
    rates = [
        ("phase", tr("Phase BACC", "BACC de fase")),
        ("paired_side", tr("Leg BACC on pairs", "BACC de lado nos pares")),
        ("command", tr("Correct command", "Comando correto")),
        ("wrong", tr("Wrong leg", "Perna incorreta")),
        ("miss", tr("Omission", "Omissão")),
    ]
    _forest(
        fig,
        0.799,
        [(label, perf.get(key, {})) for key, label in rates],
        tr,
        tests=tr("Pairs", "Pares"),
        center=None,
    )
    text(
        fig,
        0.535,
        tr(
            "Each pair contains fixation (−1.10 to −0.10 s relative to the cue) and task (0.25–1.25 s after marker 781).\nA correct command requires task detection and the instructed leg. We counted undetected tasks as omissions\nand retained both errors and omissions in the denominator. The three rates give each leg equal weight.",
            "Cada par contém fixação (−1,10 a −0,10 s em relação à pista) e tarefa (0,25 a 1,25 s após o marcador 781).\nO comando requer detectar a tarefa e acertar a perna. Contamos como omissão cada tarefa não detectada.\nMantivemos erros e omissões no denominador. As três taxas dão o mesmo peso às duas pernas.",
        ),
        size=8.6,
    )
    _section(fig, 0.441, "B", tr("Paired comparisons", "Comparações pareadas"))
    _forest(
        fig,
        0.399,
        [
            (tr("Phase − 50%", "Fase − 50%"), effects.get(("phase", "chance"), {})),
            (
                tr("Leg · current − fixed", "Lado · atual − fixo"),
                effects.get(("refit", "frozen_side"), {}),
            ),
        ],
        tr,
    )
    text(
        fig,
        0.244,
        tr(
            "We compared leg BACC on the same later task trials using the current Trn or the first eligible Trn.\nBoth use current Trn signal limits. Visual and muscle activity can help distinguish phases.",
            "Comparamos a BACC de lado nas mesmas tarefas de sessões posteriores com o Trn atual ou o primeiro\nTrn elegível. Ambos usam a triagem atual. Estímulos visuais e contrações podem distinguir as fases.",
        ),
        size=8.6,
    )
    _section(
        fig, 0.178, "C", tr("Recorded BarTrn score", "Escore registrado do BarTrn")
    )
    r = perf.get("recorded_pct", {})
    note = tr(
        "No recorded score matched a date.",
        "Sem escore registrado para as datas elegíveis.",
    )
    if pd.notna(r.get("mean")):
        score = format_value(r["mean"], tr)
        summary = (
            f"{score}%   ·   n = {_count(r.get('n'))}   ·   {_count(r.get('blocks'))}"
        )
        note = tr(
            f"{summary} dates. The source worksheet gives a percentage with no verified definition as BACC.",
            f"{summary} datas. A planilha registra um percentual diário sem definição confirmada de BACC.",
        )
    text(fig, 0.135, note, size=8.6)
    return fig


def _name(site, tr):
    if site == SESSION:
        return tr("MI-12 session", "MI-12 sessão")
    return name(site, tr) if site in NAMES else site


def _calibration(tables, effects, tr):
    fig = page(
        tr("Calibration size and transfer", "Tamanho da calibração e transferência"),
        tr(
            "Panel A uses only same-day Trn training and identical BarTrn tests within pairs. Positive changes favor using\nall retained Trn trials. Panel B uses a separate protocol that includes labeled trials from the test block.",
            "O painel A usa apenas o Trn do dia para ajuste e o mesmo teste de BarTrn em cada par. Valores positivos\nfavorecem usar todo o Trn após triagem. O painel B inclui tentativas rotuladas do bloco de teste no ajuste.",
        ),
        _footer(tr, "effects   /   mi12_session   /   h40_refit"),
    )
    _section(
        fig,
        0.846,
        "A",
        tr(
            "MI-12   ·   Full Trn minus the first trials",
            "MI-12   ·   Trn completo menos as primeiras tentativas",
        ),
    )
    _forest(
        fig,
        0.805,
        [
            (
                tr(f"Full − first {n}", f"Completo − primeiras {n}"),
                effects.get(("refit", f"prefix{n}"), {}),
            )
            for n in (8, 12, 16, 32)
        ],
        tr,
    )
    text(
        fig,
        0.585,
        tr(
            "Each row uses the first retained trials in chronological order across both legs. We compared logistic BACC\nin percentage points (pp). No BarTrn label entered these fits.",
            "Cada linha usa as primeiras tentativas válidas em ordem cronológica, somando as duas pernas. Comparamos\na BACC da logística em pontos percentuais (pp). Nenhum rótulo do BarTrn entrou nesses ajustes.",
        ),
        size=8.6,
    )
    _section(
        fig,
        0.521,
        "B",
        tr(
            "Earlier trials per class   ·   40 minus 10",
            "Tentativas prévias por classe   ·   40 menos 10",
        ),
    )
    text(
        fig,
        0.482,
        tr(
            "Both fits add eight labeled trials from the current block and use the same later trials. MI-12 uses earlier Trn\ndata. The open datasets use earlier visits within each dataset. Cohorts may differ in task and timing.",
            "Ambos os ajustes incluem oito tentativas rotuladas do bloco atual e usam o mesmo teste posterior. No MI-12,\nusamos Trn de datas anteriores. Nas bases abertas, usamos visitas anteriores da mesma base.",
        ),
        size=8.6,
    )
    other = tables.get("effects", pd.DataFrame())
    items = []
    if {"dataset", "contrast", "reference"} <= set(other):
        matched = other[
            other.contrast.eq("h40_refit")
            & other.reference.eq("refit")
            & other.dataset.ne(SESSION)
        ]
        for site, r in _index(matched, "dataset").items():
            items.append((_name(site, tr), r))
    if items:
        _forest(fig, 0.422, items, tr, step=0.028)
    else:
        text(
            fig,
            0.328,
            tr(
                "No matched earlier-visit comparison.",
                "Sem comparação pareada com visitas anteriores.",
            ),
        )
    text(
        fig,
        0.109,
        tr(
            "Positive changes favor longer histories. MI-12, IMU-MI_A and Zuo (A/B) use legs. The other datasets use hands.",
            "Valores positivos favorecem o histórico maior. MI-12, IMU-MI_A e Zuo (A/B) usam pernas. As demais usam mãos.",
        ),
        size=8.5,
    )
    return fig


def _quality(tables, perf, tr):
    """Show every participant, including those with no testable sessions."""
    q = tables["qc_over_time"]
    fig = page(
        tr("MI-12   ·   Signal quality", "MI-12   ·   Qualidade do sinal"),
        tr(
            "Each cell counts tested BarTrn blocks over all recorded BarTrn blocks. We divided dates into thirds before\nchecking signal quality. Dates without a valid Trn or a reliable time also reduce coverage.",
            "Cada célula mostra quantos BarTrn entraram no teste entre os registrados. Dividimos as datas em terços\nantes da triagem. Um Trn ausente ou um horário incerto também reduz a cobertura.",
        ),
        tr(
            "WAP checks use the entire recording. Absolute limits assume the nominal GDF scale.\nA retained recording can still contain muscle activity.   ·   mi12_qc   /   qc_over_time",
            "O WAP avalia a gravação completa. Os limites absolutos dependem da escala nominal do GDF.\nUma gravação aceita pode conter atividade muscular.   ·   mi12_qc   /   qc_over_time",
        ),
    )
    _section(
        fig, 0.844, "A", tr("Coverage by participant", "Cobertura por participante")
    )
    rows = []
    for series, g in q.groupby("series"):
        parts = []
        for third in (1, 2, 3):
            block = g[g.third == third]
            total = block.bar_blocks.sum()
            parts.append(f"{int(block.tested.sum())} / {int(total)}" if total else "—")
        cues = g.tested_raw.sum()
        kept = g.tested_kept.sum()
        rows.append(
            [
                f"{int(series):02d}",
                *parts,
                f"{int(kept)} / {int(cues)}" if cues else "—",
            ]
        )
    _table(
        fig,
        0.802,
        [0.055, 0.345, 0.506, 0.661, 0.945],
        tr(
            ["Series", "First", "Middle", "Last", "Trials kept / cued¹"],
            ["Série", "Inicial", "Médio", "Final", "Mantidas / pistas¹"],
        ),
        rows,
        step=min(0.026, 0.34 / (len(rows) + 1)),
    )
    unknown = q.loc[q.third == 0, "files"].sum()
    text(
        fig,
        0.447,
        tr(
            f"¹ Only tested blocks. Files without a date ({int(unknown)}) do not enter the thirds.",
            f"¹ Apenas blocos testados. Arquivos sem data ({int(unknown)}) ficam fora dos terços.",
        ),
        size=8.5,
    )
    _section(
        fig,
        0.398,
        "B",
        tr(
            "Logistic BACC by screening rule (%)",
            "BACC da logística por critério de triagem (%)",
        ),
    )
    sensitivity = [
        (tr("Main analysis", "Análise principal"), perf.get("refit", {})),
        (
            tr("No WAP amplitude flags", "Sem alerta de amplitude"),
            perf.get("no_review_refit", {}),
        ),
        (
            tr("All WAP pairs ≤200 µV", "Pares WAP ≤200 µV"),
            perf.get("absolute_refit", {}),
        ),
        (
            tr("Strict native checks", "Triagem nativa estrita"),
            perf.get("strict_refit", {}),
        ),
        (
            tr("No reported muscle use", "Sem relato muscular"),
            perf.get("negative_refit", {}),
        ),
        (
            tr("≥6 tests per leg", "≥6 testes por perna"),
            next(
                iter(tables.get("retention_check", pd.DataFrame()).to_dict("records")),
                {},
            ),
        ),
    ]
    _forest(
        fig,
        0.357,
        sensitivity,
        tr,
        tests=tr("Trials", "Tentativas"),
        step=0.032,
        center=50,
    )
    text(
        fig,
        0.115,
        tr(
            "Each criterion changes the sample. Differences between rows do not estimate treatment effects.",
            "Cada critério altera a amostra. As diferenças entre linhas não estimam efeitos de tratamento.",
        ),
        size=8.2,
    )
    return fig


def _diagnostic(tables, tr):
    fig = page(
        tr("MI-12   ·   Session coverage", "MI-12   ·   Cobertura das sessões"),
        tr(
            "No same-day Trn to BarTrn result is available. The counts below describe the current run.\nCheck the recording inventory, chronology and exclusions before interpreting the other datasets.",
            "Sem resultado para o par Trn e BarTrn na mesma data. Os totais abaixo descrevem a execução atual.\nConfira o inventário de registros, a ordem temporal e as exclusões antes de interpretar as outras bases.",
        ),
        tr(
            "Dashes indicate missing counts.   ·   coverage",
            "Traços indicam contagens ausentes.   ·   coverage",
        ),
    )
    counts = ["found", "checked", "people", "blocks", "tests"]
    rows = [
        [_name(site, tr), *[_count(r.get(k)) for k in counts]]
        for site, r in _index(tables.get("coverage", pd.DataFrame()), "dataset").items()
    ]
    if rows:
        _table(
            fig,
            0.82,
            [0.055, 0.362, 0.513, 0.648, 0.798, 0.945],
            tr(
                ["Dataset", "Found", "Checked", "People", "Blocks", "Tests"],
                ["Base", "Listados", "Verificados", "Pessoas", "Blocos", "Testes"],
            ),
            rows,
            step=0.048,
        )
    else:
        text(
            fig,
            0.82,
            tr(
                "No coverage counts available.", "Contagens de cobertura indisponíveis."
            ),
        )
    return fig


def pages(tables, tr):
    perf = _index(_session(tables, "performance"), "model")
    effects = _index(_session(tables, "effects"), "contrast", "reference")
    if "refit" in perf or ("refit", "chance") in effects:
        yield _models(perf, effects, tr)
    else:
        yield _diagnostic(tables, tr)
    if "qc_over_time" in tables:
        yield _quality(tables, perf, tr)
    frame = _session(tables, "trajectories")
    if {"series", "block"} <= set(frame):
        frame = frame.dropna(subset=["series", "block"])
        if not frame.empty:
            yield _trajectories(frame, tr)
    profiles = _index(_session(tables, "profiles"), "series")
    comparisons = _index(_session(tables, "profile_effects"), "contrast")
    if profiles or comparisons:
        yield _changes(profiles, comparisons, tr)
    if set(perf).intersection(
        {"phase", "paired_side", "command", "miss", "wrong", "recorded_pct"}
    ):
        yield _control(perf, effects, tr)
    if effects or "contrast" in tables.get("effects", ()):
        yield _calibration(tables, effects, tr)


def render(folder, tables, identifier):
    visuals.render(folder, tables, identifier, build=pages)
