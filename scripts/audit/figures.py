"""Generate the bilingual scientific review and editable vector figures."""

from collections import Counter

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

W, H = 680, 932
L, R = 38, W - 38
ink = "#163347"
sub = "#415B6D"
blue = "#205CA2"
teal = "#007266"
rust = "#A54417"
faint = "#E6EFF2"
line = "#C9D8DE"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.unicode_minus": True,
        "svg.hashsalt": "mi-audit-1",
    }
)


def lang(a, b):
    return b if PT else a


def num(x, k=2, signed=False):
    if abs(x) < 0.5 * 10 ** (-k):
        x, signed = 0, False
    s = (f"{x:+.{k}f}" if signed else f"{x:.{k}f}").replace("-", "−")
    return s.replace(".", ",") if PT else s


def pval(x):
    return ("<" + num(0.001, 3)) if x < 0.001 else num(x, 4 if x < 0.01 else 3)


def draw(x, y, s, size=10, color=ink, bold=False, ha="left", url=None):
    obj = ax.text(
        x,
        y,
        str(s),
        va="center",
        ha=ha,
        weight="bold" if bold else "normal",
        fontsize=size,
        color=color,
        url=url,
    )
    labels.append(obj)
    return obj


def width(s, size, bold=False):
    return canvas.get_renderer().get_text_width_height_descent(
        s,
        FontProperties(
            family="DejaVu Sans", size=size, weight="bold" if bold else "normal"
        ),
        ismath=False,
    )[0]


def para(y, s, size=10.1, color=sub, x=L, span=R - L, step=14.8, nmax=3):
    lines = [""]
    for word in s.split():
        candidate = (lines[-1] + " " + word).strip()
        if width(candidate, size) > span:
            lines.append(word)
        else:
            lines[-1] = candidate
    if len(lines) > nmax:
        print("WRAP", page, y, len(lines), lines[-1])
    for i, v in enumerate(lines):
        draw(x, y + i * step, v, size, color)
    return y + len(lines) * step


def rect(x, y, w, h, co):
    ax.add_patch(Rectangle((x, y), w, h, fc=co, ec="none", zorder=-3))


def rule(y, x0=L, x1=R, co=line, lw=0.6):
    ax.plot([x0, x1], [y, y], color=co, lw=lw, zorder=-1, solid_capstyle="butt")


def title(n, name, topic):
    global fig, ax, canvas, labels, page
    page = n
    fig = Figure(figsize=(W / 72, H / 72), dpi=72, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(H, 0))
    ax.axis("off")
    labels = []
    draw(
        L,
        29,
        lang("MOTOR IMAGERY    /    EEG", "IMAGÉTICA MOTORA    /    EEG"),
        9.5,
        teal,
        True,
    )
    draw(R, 29, topic + "      " + str(n).zfill(2), 9.4, sub, True, "right")
    rule(45, L, R, ink, 1.1)
    draw(L, 76, name, 22, ink, True)


def section(y, code, label):
    draw(L, y, code, 13.7, teal, True)
    draw(L + 25, y, label, 13.7, ink, True)


def note(y, h, s):
    rect(L - 4, y, R - L + 8, h, faint)
    rect(L - 4, y, 3, h, teal)
    para(y + 15, s, 9.9, ink, L + 8, R - L - 15, 14.2, nmax=int(h // 14))


def header(y, cols):
    for x, name, align in cols:
        draw(x, y, name, 8.8, sub, True, align)
    rule(y + 11)


def finish(pdf, stem, foot):
    rule(879, co=sub)
    para(894, foot, 8.3, sub, step=12, nmax=2)
    canvas.draw()
    renderer = canvas.get_renderer()
    boxes = [(a, a.get_window_extent(renderer)) for a in labels]
    for i, (obj, box) in enumerate(boxes):
        if box.x0 < 20 or box.x1 > W - 20:
            print("MARGIN", stem, obj.get_text())
        for o, bx in boxes[:i]:
            if box.overlaps(bx) and min(box.y1, bx.y1) - max(box.y0, bx.y0) > 1.1:
                print("OVERLAP", stem, obj.get_text()[:50], o.get_text()[:50])
    (out / "figures").mkdir(exist_ok=True)
    fig.savefig(out / "figures" / (stem + ".svg"))
    pdf.savefig(fig)
    fig.clear()


t = lang


def line_values(y, cols, values, strong=(), size=10):
    for i, (x, name) in enumerate(zip(cols, values, strict=True)):
        draw(
            x,
            y,
            name,
            size,
            teal if i in strong else ink,
            i in strong,
            "right" if i else "left",
        )


def heads(y, cols, values):
    header(
        y,
        [
            (x, s, "right" if i else "left")
            for i, (x, s) in enumerate(zip(cols, values, strict=True))
        ],
    )


def change(v, k=2):
    return num(v, k, True)


def interval(r, k=2):
    return f"[{num(r.lo, k)}  {num(r.hi, k)}]"


def axis(x0, x1, y0, y1, limits, ticks, ref=0):
    def xp(x):
        return x0 + (x - limits[0]) / (limits[1] - limits[0]) * (x1 - x0)

    for k in ticks:
        ax.plot(
            [xp(k)] * 2,
            [y0, y1],
            color=sub if k == ref else line,
            lw=0.85 if k == ref else 0.48,
            ls="--" if k == ref else "-",
            zorder=-1,
        )
        draw(
            xp(k),
            y1 + 12,
            num(k, 0 if isinstance(k, int) else 1),
            8.8,
            sub,
            ha="center",
        )
    return xp


def dot(x, y, c=teal, marker="o", size=5.8):
    ax.plot(x, y, marker=marker, ms=size, color=c, mec="white", mew=0.45, zorder=3)


def forest(x, y, r, c=teal):
    rule(y, x(r.lo), x(r.hi), c, 1.8)
    dot(x(r.estimate), y, c)


def lab(site):
    return {
        "stieger": "Stieger",
        "openbmi": "OpenBMI",
        "bnci2a": "BCI IV 2a",
        "bnci2b": "BCI IV 2b",
        "zhou": "Zhou",
        "farabbi": "Farabbi",
        "mi12_Trn1": t("MI-12 training", "MI-12 treino"),
        "mi12_BarTrn1": t("MI-12 bar", "MI-12 barra"),
    }[site]


HANDS = ["Stieger", "OpenBMI", "BCI IV 2a", "Zhou"]
LEGS = ["MI-12 training", "MI-12 bar"]
ORDER = HANDS + ["Farabbi"] + LEGS


def label(s):
    return {
        LEGS[0]: t("MI-12 training", "MI-12 treino"),
        LEGS[1]: t("MI-12 bar", "MI-12 barra"),
    }.get(s, s)


def count(n):
    return f"{int(n):,}".replace(",", "." if PT else ",")


def row(key, **criteria):
    df = T[key]
    for k, v in criteria.items():
        df = df[df[k] == v]
    if len(df) != 1:
        raise ValueError(f"Expected one {key} result for {criteria}, found {len(df)}")
    return df.iloc[0]


def section_end(sources, comment=""):
    finish(
        pdf,
        f"{page:02d}-{code}",
        t("Tables   ", "Tabelas   ") + sources + "     " + comment,
    )


def intro(a, b):
    para(111, t(a, b), 10.9, ink, step=15.3, nmax=4)


def band(y, h, heading, text):
    rect(L, y, R - L, h, faint)
    draw(L + 12, y + 17, heading, 10.3, teal, True)
    para(y + 38, text, 10, ink, L + 12, R - L - 24, 14.3, nmax=4)


def forest_rows(rows, y, step, limits, ticks, left=302):
    xx = [L, 453, 568, R]
    heads(
        y, xx, [t("Comparison", "Comparação"), "Δ pp", t("95% CI", "IC 95%"), "p Holm"]
    )
    xp = axis(left, 407, y + 18, y + 31 + (len(rows) - 1) * step + 12, limits, ticks)
    for j, (title_, r) in enumerate(rows):
        yi = y + 31 + j * step
        line_values(
            yi, xx, [title_, change(r.estimate), interval(r), pval(r.p_holm)], size=9.65
        )
        forest(xp, yi, r, blue)


def opening():
    title(
        1,
        t("Motor imagery and BCI control", "Imagética motora e controle de BCI"),
        t("STUDY SUMMARY", "SÍNTESE"),
    )
    intro(
        "We studied how well EEG distinguishes two imagined movements and whether a reproducible motor pattern can guide training. Public hand datasets provide a reference. MI-12 asks a harder-to-verify question about the left and right leg.",
        "Investigamos se o EEG distingue dois movimentos imaginados e se um padrão motor repetível pode orientar o treino de uma interface cérebro-computador (BCI). Usamos dados públicos de mãos como referência. No MI-12, a tarefa é distinguir a perna esquerda da direita.",
    )
    c = T["Coverage"]
    opts = [
        (
            count(c[c.dataset.isin(HANDS + ["Farabbi"])].people.sum()),
            t("hand cohort entries", "participações · mãos"),
        ),
        (
            count(row("Coverage", dataset=LEGS[0]).people),
            t("people · legs", "pessoas · pernas"),
        ),
        (count(c.visits.sum()), t("sessions or blocks", "sessões ou blocos")),
        (count(c.test_trials.sum()), t("test trials", "tentativas de teste")),
    ]
    rect(L, 177, R - L, 77, faint)
    for i, (value, caption) in enumerate(opts):
        x = L + (i + 0.5) * (R - L) / 4
        draw(x, 204, value, 19, teal, True, "center")
        draw(x, 232, caption, 9.15, sub, False, "center")
    section(289, "A", t("Main findings", "Principais resultados"))
    a, b = [
        row("Associations", dataset=s, predictor="beta", outcome="future_bacc")
        for s in HANDS[:2]
    ]
    u = row("Calibration", dataset="stieger")
    v = row("Calibration", dataset="mi12_BarTrn1")
    z = row("Alignment", cohort="Stieger", contrast="Selected vs all", endpoint="mean")
    items = [
        (
            "ρ " + num(a.estimate),
            t(
                "Initial EEG and subsequent performance",
                "EEG inicial e desempenho posterior",
            ),
            t(
                f"In Stieger and OpenBMI, initial beta lateralization correlated with later decoding accuracy (ρ = {num(a.estimate)} and {num(b.estimate)}). In MI-12, we separately tested whether central μ and β suppression and repeatability could improve forecasts for the next block.",
                f"No Stieger e no OpenBMI, a lateralização inicial de beta se associou à acurácia posterior (ρ = {num(a.estimate)} e {num(b.estimate)}). No MI-12, testamos separadamente se a supressão central de μ e β e a repetibilidade ajudavam a prever o próximo bloco.",
            ),
        ),
        (
            change(u.estimate) + " pp",
            t("Adding calibration examples", "Mais tentativas de calibração"),
            t(
                f"Keeping the test trials fixed, a larger calibration improved Stieger accuracy by {change(u.estimate)} pp. In MI-12 with bar feedback the difference was {change(v.estimate)} pp. The additional training budgets differed substantially.",
                f"Usar mais exemplos para calibrar o modelo melhorou a acurácia no Stieger em {change(u.estimate)} pp, nos mesmos testes. Na tarefa com barra do MI-12 a diferença foi de {change(v.estimate)} pp. A quantidade adicional de treino foi bem menor no MI-12.",
            ),
        ),
        (
            change(z.estimate) + " pp",
            t("Choosing a reference group", "Escolha de um grupo de referência"),
            t(
                f"Selecting donors by initial performance and physiology added {change(z.estimate)} pp in Stieger compared with using all donors. A repeatable contrast alone gives insufficient evidence to prescribe alignment to an expert.",
                f"Selecionar doadores por desempenho e fisiologia iniciais acrescentou {change(z.estimate)} pp no Stieger em relação a usar todos. A repetição do contraste entre as classes ainda é insuficiente para recomendar o alinhamento a um especialista.",
            ),
        ),
    ]
    for j, (value, h, msg) in enumerate(items):
        y = 321 + 101 * j
        rule(y)
        draw(L, y + 38, value, 16, blue, True)
        draw(170, y + 20, h, 11.1, ink, True)
        para(y + 42, msg, 10, sub, 170, R - 170, 14.3, 4)
    section(656, "B", t("How to read the study", "Como interpretar o estudo"))
    para(
        685,
        t(
            "Balanced accuracy (BACC) averages the two class recall rates. Chance is 50%. A percentage point (pp) is an absolute change in accuracy. We report effect sizes and uncertainty. Ten pp is a practical reference proposed for this project, without clinical validation.",
            "A acurácia balanceada (BACC) é a média das taxas de acerto das duas classes. O acaso corresponde a 50%. Um ponto percentual (pp) mede a diferença absoluta entre taxas. Usamos 10 pp como referência prática sugerida para o estudo. Esse valor ainda não tem validação clínica.",
        ),
        10.4,
        ink,
        nmax=4,
    )
    band(
        765,
        94,
        t("Scope of the evidence", "Alcance das evidências"),
        t(
            "This study reuses observational recordings. Decoding a requested side, hitting an onscreen target and predicting future performance measure different outcomes. No raw recordings were reprocessed for this audit.",
            "Esta síntese usa registros observacionais. Classificar o lado solicitado, acertar um alvo na tela e prever o desempenho futuro são desfechos diferentes. A auditoria partiu das exportações guardadas. Não repetimos o processamento dos sinais brutos.",
        ),
    )
    section_end(
        "Coverage · Associations · Calibration · Alignment",
        t(
            "Counts use learning.zip only. Other analyses reuse observations.",
            "Contagens de learning.zip. Outras análises reutilizam observações.",
        ),
    )


def cohorts():
    title(
        2,
        t("Data and calibration", "Dados e calibração"),
        t("CLASSIFICATION", "CLASSIFICAÇÃO"),
    )
    intro(
        "The main comparison fits a separate decoder in each block. Three known examples per class are taken from its first half. The second half is reserved for testing. Trials excluded during screening never replace earlier trials.",
        "O teste principal ajusta um decodificador por bloco. Na primeira metade, usamos três tentativas com o lado conhecido para cada classe. A segunda metade serve para o teste. As coortes de mãos e pernas têm protocolos diferentes e são analisadas separadamente.",
    )
    section(
        183, "A", t("Eligible sessions and trials", "Sessões e tentativas elegíveis")
    )
    xx = [L, 174, 243, 321, 406, 485, 564, R]
    heads(
        215,
        xx,
        [
            t("Dataset", "Conjunto"),
            "n",
            t("Blocks", "Blocos"),
            t("Read", "Lidas"),
            t("Retained", "Retidas"),
            t("Test", "Teste"),
            t("Power %", "Potência %"),
            "OAS %",
        ],
    )
    for i, s in enumerate(ORDER):
        r = row("Coverage", dataset=s)
        if i == 5:
            rule(375)
        line_values(
            244 + i * 29,
            xx,
            [
                label(s),
                r.people,
                r.visits,
                count(r.trials),
                count(r.retained),
                count(r.test_trials),
                num(r.bacc_power),
                num(r.bacc_oas),
            ],
        )
    para(
        451,
        t(
            "Here n counts people. MI-12 reuses the same people in training and bar feedback. We compared log power in mu and beta with regularized covariance (OAS, 8–30 Hz). Both used standardized features and L2 logistic regression. OAS estimates channel variances and covariances.",
            "A coluna n conta pessoas. As mesmas pessoas fizeram treino e feedback com barra no MI-12. Comparamos o logaritmo da potência em mu e beta com covariância regularizada (OAS, 8–30 Hz). Ambos usam características padronizadas e regressão logística L2. OAS estima as variâncias e covariâncias dos canais.",
        ),
        nmax=4,
    )
    section(
        525,
        "B",
        t(
            "More examples on the same tests",
            "Mais exemplos nas mesmas tentativas de teste",
        ),
    )
    xx = [L, 190, 262, 321, 391, 551, R]
    heads(
        556,
        xx,
        [
            t("Dataset", "Conjunto"),
            t("Blocks", "Blocos"),
            t("Used", "Usadas"),
            t("6 trials", "6 tent."),
            t("More", "Mais"),
            "Δ pp",
            "p Holm",
        ],
    )
    xp = axis(406, 497, 574, 749, (-8, 12), [-8, 0, 10])
    df = T["Calibration"].copy()
    df["key"] = df.dataset.map(lab)
    for i, s in enumerate(ORDER):
        r = df[df.key == label(s)].iloc[0]
        y = 587 + 25 * i
        line_values(
            y,
            xx,
            [
                label(s),
                r.visits,
                int(r.train_n),
                num(r.reference_bacc),
                num(r.bacc),
                change(r.estimate),
                pval(r.p_holm),
            ],
            size=9.75,
        )
        forest(xp, y, r, teal if i >= 5 else blue)
    note(
        792,
        68,
        t(
            "“Used” counts the median number of trials in the larger calibration balanced across classes. Both columns give BACC in %. Each row uses the same late trials. The earlier study and later quality audit have different eligibility rules.",
            "“Usadas” é a mediana de tentativas na calibração ampliada, em quantidades iguais por classe. As taxas são BACC em %. Cada linha compara modelos nos mesmos testes finais. A análise inicial e a revisão de qualidade tiveram critérios de inclusão diferentes.",
        ),
    )
    section_end(
        "Coverage · Study coverage · Calibration",
        t(
            "A uses learning.zip. B uses study.zip. Dots and lines show mean differences and pointwise 95% confidence intervals (CI).",
            "A usa learning.zip. B usa study.zip. Pontos e linhas mostram médias e intervalos de confiança de 95% (IC) pontuais.",
        ),
    )


def signals():
    title(
        3,
        t("Electrophysiology and representation", "Eletrofisiologia e representação"),
        t("EEG", "EEG"),
    )
    intro(
        "We expressed power during the task relative to pre-cue attention, in decibels. Negative values indicate suppression. We averaged the two sides equally. This measures overall modulation during the task. Separating the two imagined movements is a different test.",
        "Medimos a potência na tarefa em relação à atenção antes da pista, em decibéis. Valores negativos indicam supressão. Cada lado recebeu o mesmo peso. A média mede a modulação durante a tarefa. Para saber se o EEG distingue qual lado a pessoa imaginou, comparamos as duas classes.",
    )
    section(
        184,
        "A",
        t(
            "Power change from the reference period",
            "Variação da potência em relação à referência",
        ),
    )
    for j, key in enumerate(["mu", "beta"]):
        x = 156 + j * 250
        draw(x, 217, ["μ   8–13 Hz", "β   13–30 Hz"][j], 10.5, ink, True)
        draw(x + 167, 217, "dB", 9, sub, True, "right")
        draw(x + 230, 217, "p Holm", 9, sub, True, "right")
        xp = axis(x, x + 114, 237, 409, (-2, 1.5), [-2, -1, 0, 1])
        for i, s in enumerate(HANDS + LEGS):
            y = 251 + i * 29
            r = row("Power and time", cohort=s, family="Power", endpoint=key)
            if not j:
                draw(L, y, label(s), 10)
            forest(xp, y, r, teal if j else blue)
            draw(x + 167, y, change(r.estimate), 9.6, ink, False, "right")
            draw(x + 230, y, pval(r.p_holm), 9.4, sub, False, "right")
    para(
        450,
        t(
            "Hands used C3/C4 at 2–3 s after the cue, referenced to −1.5 to −0.5 s. Legs used FCz/Cz/CPz at 0.25–1.25 s from marker 781 relative to −1.1 to −0.1 s before the cue. See page 8 for signal quality checks.",
            "Para mãos, usamos C3/C4 de 2 a 3 s após a pista, com referência de −1,5 a −0,5 s. Para pernas, FCz/Cz/CPz de 0,25 a 1,25 s após o evento 781, com referência de −1,1 a −0,1 s antes da pista. Veja a qualidade dos registros na p. 8.",
        ),
        nmax=4,
    )
    section(
        524, "B", t("Between-session contrast similarity", "Semelhança entre sessões")
    )
    para(
        551,
        t(
            "A vector joins the mean features of the two hands. Its cosine with a later vector measures directional agreement. The group reference excludes the tested person. Each comparison uses 16 trials per hand.",
            "Um vetor liga as médias das características de EEG das duas mãos. O cosseno com o vetor de outra sessão mede se apontam na mesma direção. A referência de grupo exclui a pessoa avaliada. Usamos 16 tentativas por mão.",
        ),
    )
    xx = [L, 183, 305, 388, 540, R]
    heads(
        603,
        xx,
        [
            t("Dataset", "Conjunto"),
            "n",
            t("Same person", "Pessoal"),
            "p Holm",
            t("Group", "Grupo"),
            "p Holm",
        ],
    )
    for i, s in enumerate(HANDS):
        a, b = [
            row("Geometry", dataset=s, design="Balanced", outcome=k)
            for k in ["self_cos", "shared_cos"]
        ]
        line_values(
            633 + 30 * i,
            xx,
            [
                s,
                a.n,
                num(a.estimate, 3),
                pval(a.p_holm),
                num(b.estimate, 3),
                pval(b.p_holm),
            ],
        )
    band(
        760,
        100,
        t("Dimensionality", "Dimensionalidade"),
        t(
            "Two means define at most one contrast. With four classes, three reproducible axes appeared in Stieger and Zhou. The classes include different tasks. These findings do not identify the intrinsic dimension of a shared motor representation. A three-dimensional plot cannot establish it either.",
            "Duas médias definem no máximo um contraste. Com quatro classes, apareceram três eixos reproduzíveis no Stieger e no Zhou. As classes incluem tarefas distintas. Isso ainda não determina a dimensão intrínseca de uma representação motora comum. Uma projeção em três dimensões também não resolve essa questão.",
        ),
    )
    section_end(
        "Power and time · Geometry · Axes",
        t(
            "B tests each cosine against zero. Group averaging can reduce noise. A direct group advantage is a separate test.",
            "B testa cada cosseno contra zero. A média do grupo pode reduzir o ruído. A vantagem do grupo exige comparação direta.",
        ),
    )


def prediction():
    title(
        4,
        t("EEG markers and future performance", "EEG inicial e desempenho posterior"),
        t("PREDICTION", "PREVISÃO"),
    )
    intro(
        "Beta lateralization measures the power change on the same side as the instructed hand minus the opposite side at C3 and C4. The cosine of class contrasts in two halves of a session measures repeatability. Both were measured in session one.",
        "A lateralização de beta é a mudança de potência do lado da mão solicitada menos a do lado oposto em C3 e C4. Para medir repetibilidade, calculamos o cosseno entre os contrastes das mãos nas duas metades da sessão inicial.",
    )
    section(
        177,
        "A",
        t(
            "Between-person associations with later BACC",
            "Associação entre pessoas com a BACC posterior",
        ),
    )
    for j, key in enumerate(["beta", "cosine"]):
        x = 158 + j * 247
        draw(
            x,
            209,
            [
                t("Lateralization", "Lateralização"),
                t("Repeatability", "Repetibilidade"),
            ][j],
            10,
            ink,
            True,
        )
        draw(x + 152, 209, "ρ", 10, sub, True, "right")
        draw(x + 225, 209, "p Holm", 9, sub, True, "right")
        xp = axis(x, x + 102, 228, 354, (-1, 1), [-1, 0, 1])
        for i, s in enumerate(HANDS):
            y = 244 + i * 32
            r = row("Associations", dataset=s, predictor=key, outcome="future_bacc")
            if not j:
                draw(L, y, s, 10)
                draw(133, y, f"n={r.people}", 8.7, sub, ha="right")
            forest(xp, y, r, teal if j else blue)
            draw(x + 152, y, num(r.estimate), 9.8, ink, False, "right")
            draw(x + 225, y, pval(r.p_holm), 9.5, sub, False, "right")
    a = [
        row(
            "Signal quality",
            dataset="Stieger",
            outcome="self_cos",
            design="Balanced",
            model=m,
        )
        for m in ("Unadjusted", "Quality", "Quality + agreement")
    ]
    para(
        395,
        t(
            f"We also asked whether beta lateralization tracks cross-session similarity. In Stieger (n = {a[0].n}), ρ was {num(a[0].estimate)} before adjusting for quality and {num(a[1].estimate)} after adjustment. Including initial repeatability reduced it to {num(a[2].estimate)} (adjusted p = {pval(a[2].p_holm)}). The markers may capture overlapping information.",
            f"Também avaliamos se a lateralização de beta acompanha a semelhança entre sessões. No Stieger (n = {a[0].n}), ρ passou de {num(a[0].estimate)} para {num(a[1].estimate)} após ajuste por qualidade e para {num(a[2].estimate)} ao incluir a repetibilidade inicial (p ajustado = {pval(a[2].p_holm)}). Os indicadores podem captar parte da mesma informação.",
        ),
        nmax=4,
    )
    section(
        482,
        "B",
        t(
            "Added value over performance history",
            "Quanto o EEG acrescenta ao histórico de desempenho",
        ),
    )
    para(
        510,
        t(
            "We fitted ridge regression with penalty 10. Each public cohort was predicted from the other three. For MI-12 we predicted the next block using only the same person’s past. A positive difference means lower absolute error after adding mu, beta and cosine.",
            "Ajustamos regressão ridge com penalização 10. Previmos cada conjunto de mãos a partir dos outros três. No MI-12, previmos o próximo bloco pelo histórico da pessoa. Diferença positiva indica menor erro absoluto ao incluir mu, beta e cosseno.",
        ),
        nmax=3,
    )
    xx = [L, 214, 304, 391, 465, 567, R]
    heads(
        572,
        xx,
        [
            t("Dataset", "Conjunto"),
            t("Forecasts", "Previsões"),
            t("History", "Histórico"),
            t("+ EEG", "+ EEG"),
            "Δ pp",
            t("95% CI", "IC 95%"),
            "p Holm",
        ],
    )
    for i, s in enumerate(HANDS + LEGS):
        r = row(
            "Forecast",
            dataset=s,
            sample="Main",
            reference="Performance",
            model="Combined",
        )
        e = row("Errors", dataset=s, sample="Main")
        line_values(
            602 + i * 26,
            xx,
            [
                label(s),
                r.forecasts,
                num(e.Performance),
                num(e.Combined),
                change(r.estimate),
                interval(r),
                pval(r.p_holm),
            ],
            size=9.8,
        )
    note(
        782,
        77,
        t(
            "The two error columns are in pp. The new model did not consistently reduce prediction error. A marker may distinguish stronger and weaker performers across participants while adding little information about changes within an individual.",
            "As duas colunas de erro estão em pp. O modelo ampliado não reduziu o erro de forma consistente. Um indicador pode distinguir pessoas com desempenhos diferentes e ainda acrescentar pouca informação sobre a mudança em uma pessoa.",
        ),
    )
    section_end(
        "Associations · Signal quality · Errors · Forecast",
        t(
            "A Spearman rho, Holm over 28 associations. B Holm over 24 main contrasts.",
            "A correlação de Spearman, Holm em 28 associações. B Holm em 24 comparações principais.",
        ),
    )


def longitudinal():
    title(
        5,
        t("Practice and participant profiles", "Prática e perfis individuais"),
        t("FOLLOW-UP", "SEGUIMENTO"),
    )
    intro(
        "The first analysis follows the same people over time. The second compares people selected in their first session. A group difference is not a training effect. For Stieger, cursor success counts hits among trials resolved as hits or misses.",
        "Primeiro acompanhamos cada pessoa ao longo das sessões. Depois comparamos grupos definidos na sessão inicial. Uma diferença entre grupos não estima o efeito do treino. No Stieger, o acerto do cursor considera tentativas que terminaram em acerto ou erro.",
    )
    section(
        185, "A", t("Late minus early performance", "Desempenho final menos inicial")
    )
    for j, (s, key) in enumerate(
        [("Stieger", "Cursor"), (LEGS[0], "Offline BACC"), (LEGS[1], "Offline BACC")]
    ):
        x = L + 207 * j
        z = T["Individual changes"]
        g = z[(z.cohort == s) & (z.measure == key)].sort_values("rank")
        r = row("Power and time", cohort=s, family="Time", contrast=key)
        draw(
            x + 94,
            222,
            label(s) + " · " + ("cursor" if j == 0 else "BACC"),
            10.3,
            ink,
            True,
            "center",
        )
        base = 332
        for v in [-30, 0, 30]:
            rule(base - v * 2.3, x + 15, x + 182, sub if not v else line)
            draw(x + 11, base - v * 2.3, num(v, 0), 8, sub, ha="right")
        step = 162 / len(g)
        for i, v in enumerate(g.change_pp):
            yy = base - 2.3 * v
            rect(
                x + 18 + i * step,
                min(yy, base),
                step * 0.8,
                abs(yy - base),
                teal if v >= 0 else rust,
            )
        draw(
            x + 95,
            434,
            change(r.estimate) + " pp   " + interval(r, 1),
            9.8,
            ink,
            True,
            "center",
        )
        draw(
            x + 95,
            455,
            f"n = {r.people}    p Holm = {pval(r.p_holm)}",
            9,
            sub,
            ha="center",
        )
    a = row("Consistency", rule="Any")
    b = row("Consistency", rule="Every")
    early = row("Power and time", cohort="Stieger", contrast="S1 to S3")
    para(
        488,
        t(
            f"One bar per person, sorted independently. Stieger compares sessions 9 and 11 against 3 and 5. From session 1 to 3 the gain was {change(early.estimate)} pp. Of {a.n} participants, {a.above70} exceeded 70% at least once in sessions 3, 5, 7, 9 and 11, and {b.above70} did so every time. MI-12 compares the final and initial fifths of eligible blocks.",
            f"Cada barra representa uma pessoa. No Stieger, comparamos as sessões 9 e 11 com 3 e 5. Da sessão 1 à 3, o ganho foi {change(early.estimate)} pp. Das {a.n} pessoas, {a.above70} passaram de 70% ao menos uma vez nas sessões 3, 5, 7, 9 e 11. Só {b.above70} o fizeram nas cinco. No MI-12, comparamos o último e o primeiro quinto dos blocos elegíveis.",
        ),
        nmax=4,
    )
    section(
        579,
        "B",
        t(
            "Initial profile and later outcomes",
            "Perfil inicial e resultados posteriores",
        ),
    )
    para(
        606,
        t(
            "The upper quarter by combined initial BACC and beta ranks was eligible when BACC exceeded 50% and lateralization was positive. The comparison group includes all others.",
            "Selecionamos o quarto superior da soma das posições iniciais em BACC e lateralização de beta, com BACC acima de 50% e lateralização positiva. Comparamos esse grupo aos demais.",
        ),
    )
    xx = [L, 279, 353, 431, 558, R]
    heads(
        654,
        xx,
        [
            t("Outcome", "Desfecho"),
            t("Group %", "Grupo %"),
            t("Others %", "Demais %"),
            "Δ pp",
            t("95% CI", "IC 95%"),
            "p Holm",
        ],
    )
    for j, (s, m, name) in enumerate(
        [
            ("stieger", "cursor_pct", "Stieger · cursor"),
            (
                "stieger",
                "hits_all_pct",
                t("Stieger · all attempts", "Stieger · todas as tentativas"),
            ),
            ("stieger", "split_bacc", "Stieger · BACC"),
            ("openbmi", "split_bacc", "OpenBMI · BACC"),
        ]
    ):
        r = row("Profiles", dataset=s, metric=m)
        line_values(
            683 + j * 25,
            xx,
            [
                name,
                num(r.selected, 1),
                num(r.others, 1),
                change(r.difference),
                interval(r, 1),
                pval(r.p_holm),
            ],
            size=9.75,
        )
    a, b = [
        row("Profile counts", dataset=s, group="BACC alone")
        for s in ["stieger", "openbmi"]
    ]
    note(
        792,
        67,
        t(
            f"BACC alone would reselect {a.overlap}/{a.n} in Stieger and {b.overlap}/{b.n} in OpenBMI. The added value of physiology as a screening criterion remains unclear. This screen cannot certify expertise or assign a learning style.",
            f"A BACC sozinha voltaria a selecionar {a.overlap}/{a.n} no Stieger e {b.overlap}/{b.n} no OpenBMI. O valor adicional do critério fisiológico permanece incerto. A seleção não certifica especialistas nem define estilos de aprendizagem.",
        ),
    )
    section_end(
        "Individual changes · Power and time · Consistency · Profiles · Profile counts",
        t(
            "Bar order differs between panels.",
            "A ordem das barras muda entre painéis.",
        ),
    )


def alignment():
    title(
        6,
        t("Alignment and calibration", "Alinhamento e calibração"),
        t("TRANSFER", "TRANSFERÊNCIA"),
    )
    intro(
        "Centering shifts the feature mean to the training reference. In a linear model this changes the decision threshold. Rotation also changes the direction separating classes. We compared the resulting predictions on the same trials.",
        "A centragem desloca a média das características para a referência do treino. No classificador linear, isso muda o limiar de decisão. A rotação também muda a direção que separa as classes. Comparamos as previsões nas mesmas tentativas de teste.",
    )
    section(
        180, "A", t("Change in BACC after adaptation", "Mudança da BACC após adaptação")
    )
    comparisons = [
        ("Stieger", "Center vs fixed", t("Center vs fixed", "Centragem vs. fixo")),
        (
            "Stieger",
            "All donors vs personal",
            t("All donors vs personal", "Doadores vs. pessoal"),
        ),
        ("Stieger", "Selected vs all", t("Selected vs all", "Selecionados vs. todos")),
        (
            "Stieger",
            "full full / Selected vs center",
            t("Rotation vs center", "Rotação vs. centragem"),
        ),
        ("Zhou", "Center vs fixed", t("Center vs fixed", "Centragem vs. fixo")),
        (
            "Zhou",
            "full full / Selected vs center",
            t("Rotation vs center", "Rotação vs. centragem"),
        ),
        (LEGS[1], "Center vs recent", t("Center vs recent", "Centragem vs. recente")),
    ]
    forest_rows(
        [
            (
                label(s) + " · " + name,
                row("Alignment", cohort=s, contrast=k, endpoint="mean"),
            )
            for s, k, name in comparisons
        ],
        214,
        31,
        (-8, 6),
        [-8, 0, 6],
        293,
    )
    para(
        484,
        t(
            "Stieger used session 5 to decode sessions 7, 9 and 11. Centering used 16 unlabelled examples. Donor mixing used 75% of the personal direction and 25% of the mean direction in OpenBMI. Full rotation used 16 known examples and a selected peer reference in the full tangent space.",
            "No Stieger, treinamos na sessão 5 e testamos nas sessões 7, 9 e 11. A centragem usou 16 tentativas sem informar a classe. A combinação usou 75% da direção pessoal e 25% da direção média do OpenBMI. A rotação completa usou 16 exemplos de classe conhecida e uma referência de pares no espaço tangente completo.",
        ),
        nmax=4,
    )
    r = row("Profile interaction", method="selected_all")
    para(
        554,
        t(
            f"The additional effect of donor selection differed by {change(r.difference)} pp between recipient profiles (95% CI {interval(r)}). These exploratory strata used initial BACC, beta and repeatability.",
            f"O ganho adicional da seleção de doadores diferiu {change(r.difference)} pp entre perfis de quem recebeu o modelo (IC 95% {interval(r)}). A divisão exploratória usou BACC, beta e repetibilidade iniciais.",
        ),
        nmax=3,
    )
    section(
        625,
        "B",
        t("MI-12  ·  One-sided predictions", "MI-12  ·  Previsões de um único lado"),
    )
    xx = [L, 305, 392, 480, R]
    heads(
        659,
        xx,
        [
            t("Bar feedback", "Feedback com barra"),
            t("Blocks", "Blocos"),
            "BACC %",
            "AUC",
            t("Constant blocks %", "Blocos constantes %"),
        ],
    )
    for j, (m, h) in enumerate(
        [
            ("A", t("Previous training", "Treino anterior")),
            ("B", t("Centering", "Centragem")),
            ("D", t("Full refit", "Reajuste completo")),
        ]
    ):
        v = row("Bar models", task="BarTrn1", sample="Eligible blocks", model=m)
        line_values(
            690 + j * 28,
            xx,
            [h, int(v.blocks), num(v.bacc), num(v.auc, 3), num(v.constant_pct)],
        )
    v = row(
        "Bar calibration",
        sample="All",
        task="BarTrn1",
        contrast="B minus A",
        metric="constant_pct",
    )
    note(
        787,
        71,
        t(
            f"After eight unlabelled bar trials, centering changed the proportion of blocks with a single predicted side by {change(v.estimate)} pp (adjusted p = {pval(v.p_holm)}). A more balanced output can still predict the wrong leg. The full refit used eight known examples.",
            f"Após oito tentativas com barra sem informar o lado, a proporção de blocos em que o modelo sempre indicou a mesma perna mudou {change(v.estimate)} pp (p ajustado = {pval(v.p_holm)}). Alternar as previsões não garante acertar o lado. O reajuste usou oito exemplos de classe conhecida.",
        ),
    )
    section_end(
        "Alignment · Profile interaction · Bar calibration · Bar models",
        t(
            "Previous training used 20 examples. Percentages average individual rates. AUC measures ranking across thresholds.",
            "Treino anterior com 20 exemplos. Médias das taxas individuais. A AUC mede a ordenação ao variar o limiar.",
        ),
    )


def timecourse():
    title(
        7,
        t("Time windows and instructed rest", "Janelas e repouso instruído"),
        t("STIEGER", "STIEGER"),
    )
    intro(
        "Extending a window changes how much signal is available. It can also delay the decision. We separated the two effects by matching either the start or the end. Time zero is cue onset. Cursor feedback begins at 2 s.",
        "Ampliar a janela aumenta a quantidade de sinal disponível e pode atrasar a decisão. Separamos esses efeitos mantendo o início ou o fim da janela. O tempo zero marca o aparecimento da pista. O feedback do cursor começa aos 2 s.",
    )
    section(
        174,
        "A",
        t("Left and right hands in session 5", "Mão esquerda e direita na sessão 5"),
    )
    heads(
        205,
        [L, 380, 498, R],
        [
            t("Interval", "Intervalo"),
            t("Time (s)", "Tempo (s)"),
            "BACC %",
            t("95% CI", "IC 95%"),
        ],
    )
    xp = axis(151, 377, 226, 346, (0, 2), [0, 0.5, 1, 1.5, 2])
    for i, (a, b) in enumerate([(500, 1500), (1000, 2000), (500, 2000)]):
        r = row("Windows", task="LR", window_ms=f"{a} to {b}")
        y = 247 + i * 39
        rect(
            xp(a / 1000),
            y - 6,
            xp(b / 1000) - xp(a / 1000),
            12,
            teal if i == 2 else blue,
        )
        line_values(
            y,
            [L, 498, R],
            [
                num(a / 1000, 1) + " – " + num(b / 1000, 1) + " s",
                num(r.estimate),
                interval(r),
            ],
        )
    para(
        386,
        t(
            f"The same {count(r.tests)} tests were scored with beta covariance and logistic directions from other people. Each window used the first 16 trials for centering. Covariance quantifies how signals vary together. It does not estimate frequency-specific coherence.",
            f"Comparamos {count(r.tests)} testes com covariância em beta e direções de regressão logística aprendidas em outras pessoas. Cada janela usou as primeiras 16 tentativas para centragem. A covariância mede como os sinais variam em conjunto. A coerência espectral exigiria outro cálculo.",
        ),
    )
    rows = []
    for key, h in [
        (
            "500 to 1500",
            t("Same start, later decision", "Mesmo início, decisão mais tarde"),
        ),
        ("1000 to 2000", t("Same end, earlier start", "Mesmo fim, início mais cedo")),
    ]:
        rows.append(
            (
                h,
                row(
                    "Window changes",
                    task="LR",
                    reference_ms=key,
                    alternative_ms="500 to 2000",
                ),
            )
        )
    rows.append(
        (
            t("Same duration, 0.5 s later", "Mesma duração, 0,5 s mais tarde"),
            row(
                "Window changes",
                task="LR",
                reference_ms="500 to 1500",
                alternative_ms="1000 to 2000",
            ),
        )
    )
    forest_rows(rows, 449, 24, (-1, 6), [0, 3, 6], 266)
    u, v = [
        row(
            "Sequence control",
            dataset="stieger",
            contrast="balanced_" + k + "_minus_chance",
        )
        for k in ["pre", "post"]
    ]
    para(
        576,
        t(
            f"As an order control, we balanced run and previous hand. BACC was {num(u.estimate + 50)}% before and {num(v.estimate + 50)}% after the cue for 1.5 s windows. This control has a different set of eligible trials.",
            f"Como controle da ordem, equilibramos a série e a mão da tentativa anterior. Em janelas de 1,5 s, obtivemos {num(u.estimate + 50)}% antes da pista e {num(v.estimate + 50)}% depois. Esse controle muda o conjunto de tentativas elegíveis.",
        ),
    )
    section(
        641,
        "B",
        t(
            "Both hands versus instructed rest",
            "Imagética das duas mãos ou repouso instruído",
        ),
    )
    xx = [L, 186, 274, 367, 468, 565, R]
    heads(
        672,
        xx,
        [
            t("Sessions", "Sessões"),
            t("Tests", "Testes"),
            t("Imagery %", "Imagética %"),
            t("Rest %", "Repouso %"),
            "BACC %",
            t("95% CI", "IC 95%"),
            t("Both >50%", "Ambas >50%"),
        ],
    )
    for j, z in enumerate(T["Rest"].itertuples()):
        line_values(
            703 + j * 27,
            xx,
            [
                f"{z.source} → {z.target}",
                count(z.tests),
                num(z.both),
                num(z.rest),
                num(z.estimate),
                interval(z, 1),
                f"{z.both_above_50}/{z.n}",
            ],
            size=9.55,
        )
    note(
        792,
        67,
        t(
            "The two classes have different visual cues. Both recalls above 50% is a descriptive count. A voluntary switch would require comparable visual input and continuous no-command periods, with false activations per minute and detection delay.",
            "As classes têm pistas visuais diferentes. Superar 50% nas duas taxas é um critério descritivo. Para testar ativação voluntária, precisamos de estímulos visuais comparáveis e períodos sem comando. Os desfechos incluem ativações falsas por minuto e atraso.",
        ),
    )
    section_end(
        "Windows · Window changes · Sequence control · Rest",
        t(
            "B uses 5–35 Hz, PCA16 and logistic regression. Test after 32 trials. Individual CIs, adjusted p values.",
            "B usa 5–35 Hz, PCA16 e regressão logística. Teste após 32 tentativas. ICs individuais e valores de p ajustados.",
        ),
    )


def legs():
    title(
        8,
        t("MI-12 recording quality", "Qualidade dos registros do MI-12"),
        t("LEG IMAGERY", "IMAGÉTICA DAS PERNAS"),
    )
    q = T["Checks"]

    def total(test, status):
        return count(q[(q.check == test) & (q.status == status)].blocks.sum())

    n = total("timing", "matched")
    m = total("channels", "assumed_wap_template")
    intro(
        f"The archived audit confirmed event timing and header conversion in {n} blocks. The electrode map was assumed in {m}. Physical gain remains unverified. No precise marker identifies the first visible feedback frame.",
        f"A auditoria anterior confirmou a sequência dos eventos e a conversão indicada no cabeçalho em {n} blocos. O mapa dos eletrodos foi presumido em {m}. Faltam confirmar o ganho físico do equipamento e o instante do primeiro quadro de feedback visível.",
    )
    section(
        175,
        "A",
        t(
            "Trial eligibility under two screens",
            "Tentativas aceitas com duas triagens",
        ),
    )
    xx = [L, 224, 323, 410, 537, R]
    heads(
        209,
        xx,
        [
            t("MI-12", "MI-12"),
            t("Read", "Lidas"),
            t("Relative", "Relativa"),
            "%",
            t("Strict", "Estrita"),
            "%",
        ],
    )
    for i, s in enumerate(LEGS):
        r = row("Coverage", dataset=s)
        y = 246 + i * 66
        line_values(
            y,
            xx,
            [
                label(s),
                count(r.trials),
                count(r.retained),
                num(100 * r.retained / r.trials, 1),
                count(r.strict_trials),
                num(100 * r.strict_trials / r.trials, 2),
            ],
        )
        rect(L, y + 16, R - L, 8, line)
        rect(L, y + 16, (R - L) * r.retained / r.trials, 8, blue)
        rect(L, y + 16, (R - L) * r.strict_trials / r.trials, 8, rust)
        dot(L + (R - L) * r.strict_trials / r.trials, y + 20, rust, "D", 6)
    para(
        363,
        t(
            "Blue shows the fraction retained by the relative screen for unusual amplitudes. The orange diamond marks the stricter subset with no repairs and a nominal peak-to-peak range ≤200 µV. This disagreement requires an audit of units, reference, channels and artifact handling before interpreting small physiological effects.",
            "Em azul, fração retida pela triagem relativa de amplitudes atípicas. O losango laranja indica o subconjunto sem reparo e com amplitude pico a pico nominal de até 200 µV. A discrepância exige conferir unidades, referência, canais e artefatos antes de interpretar efeitos fisiológicos pequenos.",
        ),
        nmax=4,
    )
    section(
        449, "B", t("Why the denominators change", "Por que o número de blocos muda")
    )
    xx = [L, 234, 370, 510, R]
    heads(
        483,
        xx,
        [
            t("Archive", "Arquivo"),
            t("Training", "Treino"),
            t("Bar", "Barra"),
            t("Train BACC", "BACC treino"),
            t("Bar BACC", "BACC barra"),
        ],
    )
    for i, (tab, archive) in enumerate(
        [
            ("Six vs eight", "mi12-within"),
            ("Study coverage", "study"),
            ("Coverage", "learning"),
        ]
    ):
        if i == 0:
            counts = [
                int(
                    row(
                        "Power and time",
                        cohort=s,
                        family="Time",
                        contrast="Offline BACC",
                    ).visits
                )
                for s in LEGS
            ]
            scores = ["—", "—"]
        else:
            counts = [row(tab, dataset=s).visits for s in LEGS]
            scores = (
                [num(row(tab, dataset=s).bacc_oas) + "%" for s in LEGS]
                if i == 2
                else [
                    num(
                        row(
                            "Study contrasts",
                            dataset=s,
                            contrast="oas",
                            reference="power",
                        ).bacc
                    )
                    + "%"
                    for s in ["mi12_Trn1", "mi12_BarTrn1"]
                ]
            )
        line_values(516 + i * 30, xx, [archive, *counts, *scores])
    r = row("Controls", dataset=LEGS[1], sample="no_report", contrast="oas")
    nb = int(
        row("Bar models", task="BarTrn1", sample="Eligible blocks", model="A").blocks
    )
    para(
        608,
        t(
            f"Page 6 uses {nb} blocks eligible for transfer from earlier training. Here the first row uses whole-block screening. The last two use early screening, different checks and OAS with six examples. Excluding reported muscle use left {r.n} people and {r.visits} bar blocks ({num(r.bacc)}% BACC). Muscle activity remains possible.",
            f"Na p. 6, {nb} blocos permitiram transferir o modelo de um treino anterior. Aqui, a primeira linha usa triagem do bloco inteiro. As outras usam a parte inicial, com verificações distintas e OAS com seis exemplos. Sem o caso de uso muscular relatado, restaram {r.n} pessoas e {r.visits} blocos com barra ({num(r.bacc)}% de BACC). Ainda pode haver atividade muscular.",
        ),
        nmax=4,
    )
    section(692, "C", t("Beta and practice", "Beta e prática"))
    a = row("Multiplicity", dataset=LEGS[1], band="beta", contrast="separation")
    b = row("Multiplicity", dataset=LEGS[1], band="beta", contrast="separation_slope")
    para(
        721,
        t(
            f"The inner product of early and late leg contrasts in log beta power was {num(a.estimate)} dB²/channel in the bar condition. Holm p was {pval(a.p_holm)} in its original family and {num(a.p_wide, 4)} across {len(T['Multiplicity'])} tests. The estimate for change over visits was {change(b.estimate, 3)} per visit (adjusted p = {pval(b.p_holm)}).",
            f"Na tarefa com barra, o produto entre os contrastes das pernas no início e no fim do bloco foi {num(a.estimate)} dB²/canal em beta. O p ajustado foi {pval(a.p_holm)} na família original e {num(a.p_wide, 4)} ao reunir {len(T['Multiplicity'])} testes. A tendência foi {change(b.estimate, 3)} por visita (p ajustado = {pval(b.p_holm)}).",
        ),
        nmax=4,
    )
    note(
        798,
        61,
        t(
            "A contrast can recur within a block without growing stronger with practice. A residual power pattern might also reflect attention, the cue, feedback or muscle activity.",
            "O contraste pode se repetir dentro de um bloco sem se intensificar com a prática. Atenção, pista, feedback e atividade muscular também podem contribuir para o padrão de potência.",
        ),
    )
    section_end(
        "Coverage · Checks · Signal checks · Study coverage · Power and time · Controls · Retention · Multiplicity"
    )


def models():
    title(
        9,
        t("Decoder comparisons", "Comparação de decodificadores"),
        t("MODELS", "MODELOS"),
    )
    g = row("Transfer", dataset="bnci2a", model="bank")
    base = row("Coverage", dataset="BCI IV 2a")
    intro(
        f"For the two hands in BCI IV 2a, BACC was {num(base.bacc_oas)}% with six examples (p. 2) and {num(g.estimate)}% (95% CI {interval(g)}) with 144 training trials, 22 channels and four bands on {count(g.tests)} session-two tests. Timing, calibration and filters all changed. The original competition scored four classes with kappa.",
        f"Para as duas mãos no BCI IV 2a, a BACC foi {num(base.bacc_oas)}% com seis exemplos (p. 2) e {num(g.estimate)}% (IC 95% {interval(g)}) com 144 tentativas de treino, 22 canais e quatro bandas em {count(g.tests)} testes da segunda sessão. Mudaram a janela, a calibração e os filtros. A competição original avaliou quatro classes pelo coeficiente kappa.",
    )
    section(
        191,
        "A",
        t(
            "MI-12 bar task  ·  Matched tests",
            "MI-12 com barra  ·  Mesmos testes em cada linha",
        ),
    )
    xx = [L, 292, 367, 444, 522, R]
    heads(
        229,
        xx,
        [
            t("Model and comparator", "Modelo e comparação"),
            t("Blocks", "Blocos"),
            "BACC %",
            "Δ pp",
            t("95% CI", "IC 95%"),
            "p Holm",
        ],
    )
    power = t("power", "potência")
    pairs = [
        ("svm", "power", "SVM RBF / " + power),
        ("lda", "power", "LDA / " + power),
        ("oas", "power", "OAS / " + power),
        ("oas", "diagonal", "OAS / diagonal"),
        ("eegnex", "pool_oas", "EEGNeX / OAS¹"),
        ("conformer", "pool_oas", "EEGConformer / OAS¹"),
        ("cbramod", "cbramod_random", t("CBraMod / random", "CBraMod / aleatório")),
    ]
    for size in ("xtiny", "tiny", "small", "base"):
        pairs.append(
            (
                "Trn_to_Bar/" + size + "-pretrained",
                "Trn_to_Bar/" + size + "-random",
                "UBM "
                + ("XTiny" if size == "xtiny" else size.title())
                + t(" / random", " / aleatório"),
            )
        )
    for i, (a, b, h) in enumerate(pairs):
        r = row(
            "Study contrasts" if i < 4 else "Models",
            dataset="mi12_BarTrn1" if i < 4 else LEGS[1],
            contrast=a,
            reference=b,
        )
        y = 260 + 25 * i
        if i in (4, 6, 7):
            rule(y - 13)
        line_values(
            y,
            xx,
            [
                h,
                r.visits,
                num(r.bacc),
                change(r.estimate),
                interval(r, 1),
                pval(r.p_holm),
            ],
            size=9.6,
        )
    para(
        547,
        t(
            "¹ Pooled trials from different visits. EEGNeX and EEGConformer used AdamW, 12 epochs and three seeds. CBraMod used frozen features with a logistic readout. UBM compares pretrained and random weights for the same architecture, from training to bar feedback on the same date. Compare within each row.",
            "¹ Treino com dados reunidos de várias visitas. EEGNeX e EEGConformer usaram AdamW, 12 épocas e três sementes. CBraMod usou características congeladas e regressão logística. UBM compara pesos pré-treinados e aleatórios da mesma arquitetura, do treino para a barra na mesma data. Compare os métodos dentro de cada linha.",
        ),
        nmax=4,
    )
    section(638, "B", t("Calibration date and size", "Data e tamanho da calibração"))
    a = row(
        "Calibration labels",
        dataset=LEGS[1],
        feature="power",
        contrast="previous",
        reference="current",
        sample="all",
        budget=12,
    )
    b = row(
        "Calibration labels",
        dataset=LEGS[1],
        feature="power",
        contrast="previous",
        reference="current",
        sample="all",
        budget=6,
    )
    c = row("Six vs eight", task="BarTrn1")
    ex = row(
        "Calibration labels",
        dataset=LEGS[1],
        feature="power",
        contrast="previous",
        reference="current",
        sample="no_report",
        budget=12,
    )
    para(
        670,
        t(
            f"With six examples per leg, the power classifier gained {change(-a.estimate)} pp with current versus previous calibration ({num(a.reference_bacc)}% vs {num(a.bacc)}%, Holm p = {pval(a.p_holm)}). Only {a.visits} of {b.visits} returns qualified, spanning {a.n} people. Excluding reported muscle use gave {change(-ex.estimate)} pp (Holm p = {pval(ex.p_holm)}). This compares dates at the same training cost.",
            f"Com seis exemplos por perna, o classificador de potência ganhou {change(-a.estimate)} pp ao usar a visita atual em vez da anterior ({num(a.reference_bacc)}% contra {num(a.bacc)}%, p de Holm = {pval(a.p_holm)}). Só {a.visits} de {b.visits} retornos permitiram a comparação, com {a.n} pessoas. Sem o caso de uso muscular relatado, o ganho foi {change(-ex.estimate)} pp (p de Holm = {pval(ex.p_holm)}). O tamanho do treino foi igual nas duas datas.",
        ),
        nmax=5,
    )
    note(
        780,
        79,
        t(
            f"The direct six-to-eight comparison was {change(c.estimate)} pp (95% CI {interval(c)}). Earlier predictions exist for {c.blocks}/{c.eligible} eligible blocks with exactly four examples of the less frequent leg. The new experiment includes larger eligible blocks.",
            f"A comparação direta de seis com oito tentativas no total deu {change(c.estimate)} pp (IC 95% {interval(c)}). A análise anterior permite essa conta em {c.blocks} dos {c.eligible} blocos elegíveis, quando havia exatamente quatro exemplos da classe menos frequente. A próxima análise inclui os demais blocos elegíveis.",
        ),
    )
    section_end(
        "Transfer · Study contrasts · Models · Calibration labels · Six vs eight",
        t(
            "Training budgets vary. No fine-tuning sweep.",
            "Os custos de treino variam. Não houve busca extensa de ajuste fino.",
        ),
    )


def audit(doc):
    title(
        10,
        t("Reproducibility and next steps", "Reprodutibilidade e próximos passos"),
        t("AUDIT", "AUDITORIA"),
    )
    levels = Counter(item["evidence"] for item in doc["tables"].values())
    n = len(doc["tables"])
    intro(
        f"The workbook indexes {n} tables. Each records its source and the type of verification. The archived evidence supports reanalysis of scores and predictions. A full rerun from raw EEG requires the original files, the recorded software and, for some models, external caches and weights.",
        f"A planilha reúne {n} tabelas. O índice identifica a origem e o tipo de conferência de cada uma. Conseguimos repetir análises com previsões e escores salvos. Para repetir tudo desde o EEG, precisamos dos arquivos originais, do ambiente de software e, em alguns casos, de pesos e dados processados em outro projeto.",
    )
    section(195, "A", t("Level of evidence available", "O que foi possível verificar"))
    items = [
        (
            "predictions",
            t("Predictions", "Previsões"),
            t(
                "Recompute scores from individual decisions or decision scores.",
                "Reconstituir métricas a partir das decisões ou dos escores de cada tentativa.",
            ),
        ),
        (
            "scores",
            t("Scores", "Métricas"),
            t(
                "Recalculate summaries from per-person or session data.",
                "Recalcular estimativas a partir das medidas por pessoa ou sessão.",
            ),
        ),
        (
            "export",
            t("Exports", "Exportações"),
            t(
                "Extract published tables from archived runs. Model predictions may be absent.",
                "Extrair resultados das tabelas salvas. As previsões de origem podem faltar.",
            ),
        ),
        (
            "check",
            t("Sensitivity", "Sensibilidade"),
            t(
                "Recalculate a broader correction for multiple tests.",
                "Recalcular um ajuste mais amplo para comparações múltiplas.",
            ),
        ),
    ]
    for i, (k, h, message) in enumerate(items):
        y = 232 + i * 47
        rule(y - 9)
        draw(L, y + 10, str(levels[k]), 15, teal, True)
        draw(78, y + 9, h, 10.6, ink, True)
        para(y + 3, message, 10, sub, 210, 432, 13.9, 2)
    legacy = Counter(r["book"] for r in doc["legacy_checks"])
    partial = sum(rec.get("lineage") == "matched" for rec in doc["inputs"].values())
    total = sum("lineage" in rec for rec in doc["inputs"].values())
    if legacy:
        para(
            443,
            t(
                f"The rebuild matched {legacy['Review']} Review and {legacy['Synthesis']} numerical Synthesis sheets. Overlap is deliberate. Eleven tables in Review were previously copied from Synthesis. The original decision sheet contained editorial text.",
                f"A reconstrução coincidiu com {legacy['Review']} abas da revisão e {legacy['Synthesis']} abas numéricas da síntese. Há sobreposição. Onze abas da revisão repetiam tabelas da síntese. A aba de decisões continha texto editorial.",
            ),
            10.4,
            ink,
        )
    gap = doc["inputs"].get("transfer.zip", {}).get("lineage") == "unavailable"
    para(
        504,
        t(
            f"{partial}/{total} historical source checksums matched. "
            + (
                "The exact original transfer.zip is missing. Window results can still be verified through the exported tables in study-audit.zip."
                if gap
                else "The input register records the files checked."
            ),
            f"As assinaturas de {partial}/{total} fontes históricas coincidiram. "
            + (
                "Falta a versão original de transfer.zip. As tabelas de study-audit.zip permitem conferir as estimativas de janela."
                if gap
                else "O índice registra as fontes conferidas."
            ),
        ),
        10.1,
    )
    section(
        579,
        "B",
        t("Decisions before the next analysis", "Decisões para a próxima análise"),
    )
    for i, (h, txt) in enumerate(
        [
            (
                t("Signal", "Sinal"),
                t(
                    "Verify units, electrodes and feedback timing in MI-12. Repeat with muscle and eye controls. Treat fixation as a trial phase.",
                    "Confirmar unidades, eletrodos e início do feedback no MI-12. Verificar atividade muscular e ocular. A fixação é uma fase do protocolo.",
                ),
            ),
            (
                t("Windows", "Janelas"),
                t(
                    "The local run is pending. Compare overlapping segments in training and testing at matched deadlines. Keep one decision per trial.",
                    "O resultado local ainda não entrou na síntese. Comparar recortes sobrepostos no treino e no teste com o mesmo prazo. Uma decisão por tentativa.",
                ),
            ),
            (
                t("Confirmation", "Confirmação"),
                t(
                    "Select using earlier sessions only. Check both recalls and individual losses. Confirm on new recordings before recommending a training protocol.",
                    "Selecionar usando só sessões anteriores. Conferir os dois lados e as perdas individuais. Confirmar em novos registros antes de recomendar treino.",
                ),
            ),
        ]
    ):
        y = 618 + 53 * i
        draw(L, y, h, 10.6, teal, True)
        para(y, txt, 10, ink, 163, 478, 14.1, 3)
    note(
        792,
        67,
        t(
            "For independent review, start with the Index sheet and studies.csv. The JSON file preserves full numerical tables and input identifiers. Findings are exploratory. Repeated analyses of the same people are not independent replications.",
            "Para revisão independente, comece pela aba Index e pelo arquivo studies.csv. O JSON contém as tabelas e as assinaturas dos arquivos de entrada. Os resultados são exploratórios. Reanálises das mesmas pessoas não constituem replicações independentes.",
        ),
    )
    section_end(
        "Index · Inputs · README.md · evidence.json · manifest.json",
        t(
            "Internal software and AI checks. No external peer review.",
            "Verificação interna por código e agentes de IA. Sem revisão externa por pares.",
        ),
    )


def render(tables, doc, folder):
    global T, PT, code, pdf, out
    T, out = tables, folder
    for PT, code in [(True, "PT"), (False, "EN")]:
        with PdfPages(
            out / f"Study-{code}.pdf",
            metadata={
                "Title": t(
                    "Motor imagery and BCI control",
                    "Imagética motora e controle de BCI",
                )
            },
        ) as pdf:
            opening()
            cohorts()
            signals()
            prediction()
            longitudinal()
            alignment()
            timecourse()
            legs()
            models()
            audit(doc)
