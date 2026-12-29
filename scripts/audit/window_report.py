"""Private supplement drawn from the aggregate window experiment."""

import numpy as np
import pandas as pd
from window_evidence import LEGS, SUBSET, TASKS, TESTS, unexplained_blocks

from mi_alignment.comparison.window_plan import SEGMENTS

L, R = 34, 578
TEAL, BLUE, GREY = "#007566", "#2259A1", "#405B70"
_, BAR, LR, *_ = TASKS


def label(p, d):
    return dict(
        zip(
            TASKS,
            [
                p.tr("MI-12 training", "MI-12 treino"),
                p.tr("MI-12 bar", "MI-12 barra"),
                "Stieger LR",
                "Stieger UD",
                "Stieger 2D",
                "BCI IV 2a",
            ],
            strict=True,
        )
    )[d]


def effect(p, d, method, ref, sample="all"):
    return p.row(
        "W Comparisons", dataset=d, sample=sample, contrast=method, reference=ref
    )


def score(p, d, model="middle", sample="all"):
    return p.row("W Performance", dataset=d, sample=sample, model=model)


def phase(p, d, marker="bacc"):
    return p.row("W Fixation vs imagery", dataset=d, contrast=marker)


def discrimination(p):
    t, f = p.tr, p.f
    p.start(
        "Q3   /   Q8",
        t(
            "MI-12   ·   Leg side and trial phase",
            "MI-12   ·   Discriminação entre pernas e entre fases",
        ),
        t(
            "Native EEG, calibrated in the first half of each block and tested in the second. The side task uses the middle window. Balanced accuracy (BACC) averages the two class recalls. We averaged blocks per person, then people.",
            "Usamos o EEG original, com treino na primeira metade do bloco e teste na segunda. Para o lado, usamos a janela intermediária. A acurácia balanceada (BACC) é a média do acerto nas duas classes. Calculamos a média por pessoa e depois a do grupo.",
        ),
    )
    p.section(
        146,
        t(
            "Decoding   ·   chance level of 50%",
            "Classificação   ·   referência de 50% ao acaso",
        ),
    )
    rows = []
    items = []
    for is_phase in [False, True]:
        for d in LEGS:
            m = score(p, d)
            r = phase(p, d) if is_phase else effect(p, d, "middle", "chance")
            a, b, n, bacc = (
                (r.fixation_pct, r.imagery_pct, r.test_pairs, r["mean"])
                if is_phase
                else (m.recall0, m.recall1, m.test_trials, m.bacc)
            )
            task = t("Phase", "Fase") if is_phase else t("Side", "Lado")
            name = task + "  ·  " + label(p, d).split()[-1]
            rows.append(
                [name, int(r.n), int(r.blocks), int(n), f(a), f(b), f(bacc) + "%"]
            )
            items.append((name, r))
    p.table(
        173,
        [L, 175, 250, 330, 416, 490, R],
        [
            t("Task", "Tarefa"),
            "n",
            t("Blocks", "Blocos"),
            t("Tests", "Testes"),
            t("Class A", "Classe A"),
            t("Class B", "Classe B"),
            "BACC",
        ],
        rows,
        20,
    )
    p.para(
        280,
        t(
            "Side uses single trials (A left, B right). Phase uses two periods per trial (A fixation, −1.1 to −0.1 s before the cue, B imagery, 0.25 to 1.25 s after marker 781). Test counts refer to trials or pairs. Eligible blocks differ.",
            "Lado usa uma tentativa por teste (A esquerda, B direita). Fase usa um par por tentativa (A fixação, de −1,1 a −0,1 s em relação à pista, B imagética, de 0,25 a 1,25 s após o evento 781). Os blocos elegíveis diferem.",
        ),
        size=9.2,
    )
    p.forest(338, items, (-2, 18), 20)
    reduced = [score(p, d, "middle", SUBSET) for d in LEGS]
    a, b = [f(r.bacc) + "%" for r in reduced]
    h1, h2 = [f(score(p, d, "high").bacc) + "%" for d in LEGS]
    p.para(
        454,
        t(
            f"With no reported muscle use on record (n = {reduced[0].people} and {reduced[1].people}), side BACC was {a} and {b}. Phase lacks this check. In the full sample, 35–45 Hz power yielded {h1} and {h2} for side. Neither check rules out muscle activity.",
            f"No grupo sem relato de uso muscular (n = {reduced[0].people} e {reduced[1].people}), a BACC do lado foi {a} e {b}. Falta esse teste para a fase. Na amostra completa, a potência em 35–45 Hz deu {h1} e {h2} para o lado. Esses controles não excluem atividade muscular.",
        ),
        size=9.1,
    )
    p.section(
        516,
        t(
            "Central power   ·   imagery minus fixation",
            "Potência central   ·   imagética menos fixação",
        ),
    )
    bands = [
        (label(p, d) + "   ·   " + band, phase(p, d, marker))
        for d in LEGS
        for band, marker in [("μ", "mu_change_db"), ("β", "beta_change_db")]
    ]
    p.forest(542, bands, (-1, 2), 19, unit="Δ dB")
    p.para(
        655,
        t(
            "FCz, Cz and CPz. Mu 8–13 Hz and beta 13–30 Hz. A positive value means higher power during imagery. Pointwise 95% intervals use 10,000 participant bootstrap samples. Two-sided sign flips, Holm per family, task, source and sample.",
            "FCz, Cz e CPz. Mu de 8 a 13 Hz e beta de 13 a 30 Hz. Valores positivos indicam aumento de potência na imagética. IC 95% pontuais por 10 mil reamostragens de pessoas. Inversão de sinais bilateral e ajuste de Holm por família, tarefa, fonte e amostra.",
        ),
        size=9.1,
    )
    p.finish(
        t(
            "Visual cues, attention and feedback can distinguish phases. A voluntary switch requires continuous periods without commands under comparable stimulation. Measure false activations per minute and response time.",
            "Pista visual, atenção e feedback podem distinguir as fases. Para avaliar o acionamento voluntário, registrar períodos contínuos sem comando e com estímulos semelhantes. Medir ativações falsas por minuto e tempo de resposta.",
        ),
        "W Performance   /   W Comparisons   /   W Fixation vs imagery   /   Evidence links Q3, Q8",
    )


def matrix(p, y, headers, rows, *, step=19, scale=3):
    """Signed estimates with an explicit symbol for within-family Holm correction."""
    width = 62
    for i, word in enumerate(headers):
        p.text(R - width * (len(headers) - i - 0.5), y, word, 8.5, GREY, True, "center")
    for j, (name, values) in enumerate(rows, 1):
        p.text(L, y + j * step, name, 8.7)
        for i, r in enumerate(values):
            x = R - width * (len(headers) - i)
            s = r.estimate
            stamp = "—"
            if pd.notna(s):
                weight = min(1, abs(s) / scale)
                color = np.array([137, 210, 197] if s > 0 else [239, 181, 137])
                rgb = 1 - (1 - color / 255) * (0.14 + 0.86 * weight)
                p.rect(x, y + (j - 0.48) * step, width - 1, step - 1, rgb)
                stamp = (p.f(0) if abs(s) < 0.005 else p.f(s, 2, True)) + (
                    " *" if r.p_holm < 0.05 else ""
                )
            p.text(x + width / 2, y + j * step, stamp, 8.5, ha="center")


def timing(p):
    t, f = p.tr, p.f
    p.start(
        "Q8   /   Q9",
        t("Window duration and classifiers", "Duração das janelas e classificadores"),
        t(
            "Each window was filtered separately (fourth-order Butterworth, forward and backward). The reference uses 8–30 Hz OAS covariance, trace normalization, tangent space at identity, training z scores and L2 logistic regression (C = 1).",
            "Filtro Butterworth de 4ª ordem nos dois sentidos em cada janela. Referência de 8–30 Hz, covariância regularizada por OAS, normalização pelo traço, espaço tangente na identidade, padronização pelo treino e regressão logística L2 (C = 1).",
        ),
    )
    p.section(
        145,
        t(
            "MI-12   ·   feature window and BACC (%)",
            "MI-12   ·   janela usada e BACC (%)",
        ),
    )
    names = t(
        ["Early", "Middle", "Late", "Half", "Short", "Full"],
        ["Inicial", "Intermediária", "Tardia", "Meio segundo", "Curta", "Completa"],
    )
    a = p.ax(151, 192, 236, 108, grid_axis="x")
    a.set(
        xlim=(0, 1500),
        xticks=[0, 250, 500, 750, 1000, 1250, 1500],
        ylim=(5.5, -0.5),
        yticks=[],
    )
    for x, s in [
        (L, t("Window", "Janela")),
        (151, t("Time from 781 (ms)", "Tempo desde 781 (ms)")),
        (485, t("Training", "Treino")),
        (R, t("Bar", "Barra")),
    ]:
        p.text(x, 174, s, 8.6, GREY, True, "left" if x < 400 else "right")
    for j, (key, (start, end)) in enumerate(SEGMENTS.items()):
        y = 201 + 18 * j
        p.text(L, y, names[j], 8.7)
        a.barh(
            j,
            end - start,
            left=start,
            color=TEAL if key in ("late", "full") else BLUE,
            height=0.52,
        )
        for x, d in zip([485, R], LEGS, strict=True):
            p.text(x, y, f(score(p, d, key).bacc), 9, ha="right")
    p.section(
        345,
        t(
            "Same endpoint   ·   1.5 s minus the final 1 s",
            "Mesmo fim   ·   1,5 s menos o último segundo",
        ),
    )
    duration = [(label(p, d), effect(p, d, "full", "late")) for d in TASKS]
    p.forest(370, duration, (-3, 10), 17)
    better = sum(r.p_holm < 0.05 and r.estimate > 0 for _, r in duration)
    p.para(
        510,
        t(
            f"Longer windows improved {better}/{len(duration)} tasks after Holm correction at maximum balanced calibration. Public EEG starts 0.5 s after the cue. LR and IV 2a compare hands. UD and 2D compare instructed rest with bilateral and unilateral imagery, respectively.",
            f"Com a maior calibração equilibrada, houve ganho após Holm em {better}/{len(duration)} tarefas. Nos dados públicos, o EEG começa 0,5 s após a pista. LR e IV 2a comparam mãos. UD e 2D comparam repouso instruído com imagética bilateral e unilateral, respectivamente.",
        ),
        size=8.9,
    )
    p.section(
        563,
        t(
            "Change in BACC (pp)   ·   * Holm p < 0.05",
            "Variação da BACC (pp)   ·   * p de Holm < 0,05",
        ),
    )
    pairs = [
        (
            t("Three views in training", "Três janelas no treino"),
            "crop_train",
            "middle",
        ),
        (t("Three views in both¹", "Três janelas em ambos¹"), "crop_both", "late"),
        (t("Mu + beta filter bank", "Banco mu + beta"), "bank", "middle"),
        ("SVM RBF", "rbf", "middle"),
        (t("Shrinkage LDA", "LDA regularizada"), "lda", "middle"),
    ]
    matrix(
        p,
        587,
        [t("Training", "Treino"), t("Bar", "Barra"), "LR", "UD", "2D", "IV 2a"],
        [(name, [effect(p, d, x, y) for d in TASKS]) for name, x, y in pairs],
        step=17,
    )
    p.para(
        696,
        t(
            "¹ Train and test on the three 1 s windows versus late. Other rows use middle as reference. Each trial contributes once.",
            "¹ Treino e teste nas três janelas de 1 s contra a tardia. Demais linhas contra a intermediária. Cada tentativa conta uma vez.",
        ),
        size=8.7,
        lines=2,
    )
    p.finish(
        t(
            "The common artifact screen uses up to 1.5 s of EEG even for shorter windows. A live implementation must decide which trials to reject using only the signal available by the deadline. Actual latency remains unknown.",
            "A rejeição de artefatos consulta até 1,5 s de EEG mesmo nas janelas curtas. Para uso online, é preciso decidir quais tentativas rejeitar com o sinal disponível até o instante de cada decisão. O atraso real ainda é desconhecido.",
        ),
        "W Performance   /   W Comparisons   /   Evidence links Q8, Q9",
    )


def transfer(p):
    t, f = p.tr, p.f
    p.start(
        "Q5   /   Q8",
        t(
            "Calibration and transfer across blocks",
            "Calibração e transferência entre blocos",
        ),
        t(
            "We compared six training trials (three per class) with the largest balanced set from the first half, using the middle window. Only blocks with more than six training trials enter this difference. Test trials are identical within each comparison.",
            "Comparamos seis tentativas de treino (três por classe) com o máximo equilibrado da primeira metade, usando a janela intermediária. Só entram nessa diferença blocos com mais de seis tentativas de treino. Cada comparação usa os mesmos testes.",
        ),
    )
    p.section(
        146,
        t(
            "Maximum minus six training trials",
            "Máximo disponível menos seis tentativas",
        ),
    )
    rows = []
    for d in TASKS:
        m = score(p, d)
        r = effect(p, d, "middle", "six")
        rows.append(
            [
                label(p, d),
                r.n,
                r.blocks,
                f(m.training, 1),
                f(r.estimate, 2, True),
                p.prob(r.p_holm),
                r.gain10,
                r.loss10,
            ]
        )
    p.table(
        173,
        [L, 159, 230, 301, 371, 446, 512, R],
        [
            t("Task", "Tarefa"),
            "n",
            t("Blocks", "Blocos"),
            t("Trials¹", "Treino¹"),
            "Δ pp",
            "p Holm",
            "≥ +10",
            "≤ −10",
        ],
        rows,
        19,
    )
    b = effect(p, BAR, "twelve", "six")
    p.para(
        318,
        t(
            f"¹ Mean maximum fitted trials over all reference blocks. Last columns count people gaining or losing at least 10 pp. The 12 versus 6 comparison covered {int(b.blocks)} of {score(p, BAR).blocks} bar blocks (n = {b.n}). Duration and calibration size were varied separately.",
            f"¹ Média do máximo de tentativas usadas em todos os blocos de referência. As últimas colunas contam pessoas com ganho ou perda de pelo menos 10 pp. A comparação de 12 contra 6 incluiu {int(b.blocks)} de {score(p, BAR).blocks} blocos com barra (n = {b.n}). Duração e calibração variaram separadamente.",
        ),
        size=9.1,
    )
    p.section(
        377,
        t(
            "Previous eligible model minus current calibration",
            "Último bloco elegível menos calibração atual",
        ),
    )
    items = []
    for d in TASKS:
        r = effect(p, d, "previous", "middle")
        items.append(
            (label(p, d) + "   ·   " + str(int(r.blocks)) + t(" blocks", " blocos"), r)
        )
    p.forest(401, items, (-10, 3), 17)
    p.section(
        552,
        t(
            "MI-12   ·   adjustment of the feature mean",
            "MI-12   ·   ajuste da média das características",
        ),
    )
    rows = []
    for d in LEGS:
        r = effect(p, d, "centered", "previous")
        rows.append(
            [
                label(p, d),
                *[
                    f(score(p, d, m).constant_pct) + "%"
                    for m in ["previous", "centered"]
                ],
                f(r.estimate, 2, True),
                f"[{f(r.lo)}   {f(r.hi)}]",
                p.prob(r.p_holm),
            ]
        )
    p.table(
        580,
        [L, 211, 301, 378, 508, R],
        [
            t("Task", "Tarefa"),
            t("Before", "Antes"),
            t("After", "Depois"),
            "Δ pp",
            t("95% CI", "IC 95%"),
            "p Holm",
        ],
        rows,
        20,
    )
    p.para(
        651,
        t(
            "Before and after show the mean percentage of blocks per person with just one predicted class. Centering uses all retained early target trials to shift the previous model’s decision threshold. The change in BACC is measured in pp.",
            "Antes e depois indicam a porcentagem média, por pessoa, de blocos com previsão de uma única classe. A centragem usa todas as tentativas iniciais válidas do bloco atual para deslocar o limiar do modelo anterior. A coluna Δ mede a mudança de BACC em pp.",
        ),
        size=9.2,
    )
    s = effect(p, BAR, "previous", "middle", SUBSET)
    p.finish(
        t(
            f"With a negative muscle-use flag, previous versus current in the bar task gave {f(s.estimate, 2, True)} pp (p = {p.prob(s.p_holm)}, n = {s.n}). Centering changes the threshold but preserves the ordering of trials within each block.",
            f"No grupo sem relato de uso muscular, o modelo anterior contra o atual na barra resultou em {f(s.estimate, 2, True)} pp (p = {p.prob(s.p_holm)}, n = {s.n}). A centragem muda o limiar e preserva a ordem dos escores dentro de cada bloco.",
        ),
        "W Comparisons   /   W Performance   /   Evidence links Q5, Q8",
    )


def association(p):
    t, f = p.tr, p.f
    p.start(
        "Q3   /   Q4",
        t("Motor rhythms and decoding", "Ritmos motores e classificação"),
        t(
            "Calibration markers were compared with BACC later in the same block. Mu and beta measure lateralization for side decoding, or central imagery minus rest for UD and 2D. Cosine measures the agreement of two nonoverlapping beta class contrasts in calibration.",
            "Comparamos marcadores da calibração com a BACC na segunda metade do mesmo bloco. Mu e beta medem lateralização para o lado e potência central da imagética menos repouso em UD e 2D. O cosseno compara dois contrastes entre classes em beta, em trechos distintos.",
        ),
    )
    p.section(
        147,
        t(
            "Rank correlations with BACC   ·   * Holm p < 0.05",
            "Correlação por postos com a BACC   ·   * p de Holm < 0,05",
        ),
    )
    tables = ["W Associations", "W Longitudinal"]
    rows = []
    for d in TASKS:
        values = [
            p.row(k, dataset=d, contrast=m, endpoint="bacc")
            for k in tables
            for m in ["mu_contrast_db", "beta_contrast_db", "cosine"]
        ]
        rows.append((f"{label(p, d)}     {values[0].n} / {values[3].n}", values))
    for x, s in [
        (299, t("Between people", "Entre pessoas")),
        (485, t("Within person", "Na mesma pessoa")),
    ]:
        p.text(x, 177, s, 9.1, TEAL, True, "center")
    p.text(L, 197, t("Task    n / n", "Tarefa    n / n"), 8.7, GREY, True)
    matrix(p, 197, ["μ", "β", t("Cosine", "Cosseno")] * 2, rows, step=20, scale=0.65)
    p.para(
        346,
        t(
            "Left group of columns, first eligible block per person (Spearman). Right group, mean personal correlation adjusted for block order and calibration size, with at least eight visits. The two counts give the numbers of people. A dash means unavailable.",
            "À esquerda, correlação de Spearman no primeiro bloco de cada pessoa. À direita, média das correlações individuais ajustadas por ordem do bloco e número de tentativas de treino, com ao menos oito visitas. Os dois números indicam pessoas. Traço indica dado indisponível.",
        ),
        size=9.1,
    )
    p.section(
        401,
        t(
            "Stieger   ·   left versus right hand",
            "Stieger   ·   mão esquerda ou direita",
        ),
    )
    items = []
    for k, group in zip(
        tables,
        [t("Across people", "Entre pessoas"), t("Within person", "Na mesma pessoa")],
        strict=True,
    ):
        for m, marker in [
            ("beta_contrast_db", "β"),
            ("cosine", t("cosine", "cosseno")),
        ]:
            items.append(
                (
                    group + "   ·   " + marker,
                    p.row(k, dataset=LR, contrast=m, endpoint="bacc"),
                )
            )
    p.forest(428, items, (-1, 1), 18, unit="ρ")
    r = p.row(
        "W Longitudinal", dataset=BAR, endpoint="increment", contrast="mu_contrast_db"
    )
    within = p.t["W Longitudinal"].query("endpoint == 'bacc'").p_holm.dropna()
    count = int((within < 0.05).sum())
    p.para(
        541,
        t(
            f"Within-person BACC associations below Holm p = 0.05 numbered {count}/{len(within)}. For MI-12 bar, mu and the BACC difference between three views and one late window had mean partial ρ = {f(r.estimate, 3)} (Holm p = {p.prob(r.p_holm)}).",
            f"Na mesma pessoa, {count} de {len(within)} associações com a BACC tiveram p ajustado < 0,05. Na barra, mu e a diferença de BACC entre três janelas e a tardia tiveram ρ parcial médio de {f(r.estimate, 3)} (p de Holm = {p.prob(r.p_holm)}).",
        ),
        size=9.2,
    )
    p.section(599, t("Scope of the checks", "Alcance da verificação"))
    tests = pd.concat([p.t[k] for k in TESTS])
    legs = tests[tests.dataset.isin(LEGS)]
    passed = int(legs.p_workbook.lt(0.05).sum())
    no_test = int(tests.p.isna().sum())
    p.para(
        623,
        t(
            f"BACC agrees with the class recalls. We checked differences and {tests.p.notna().sum()} family-adjusted p values. An additional post hoc Holm correction across {len(tests)} comparisons, including {no_test} unavailable tests, left {passed} MI-12 tests below 0.05.",
            f"Conferimos a BACC a partir dos acertos por classe, as diferenças e {tests.p.notna().sum()} valores de p ajustados por família. Ao aplicar Holm também ao conjunto dos {len(tests)} testes, incluindo {no_test} sem estimativa, o número de resultados do MI-12 com p < 0,05 foi {passed}.",
        ),
        size=9.1,
    )
    train_gap, bar_gap = [unexplained_blocks(p.t["W Audit"], d) for d in LEGS]
    p.para(
        678,
        t(
            f"Unexplained exclusions before native loading in MI-12, {train_gap} training blocks and {bar_gap} bar blocks. Group summaries cannot verify raw EEG, individual results, trial matching or resampling.",
            f"No MI-12, {train_gap} blocos de treino e {bar_gap} com barra ficaram sem motivo explícito de exclusão antes da leitura do EEG. A planilha agregada não permite conferir sinais, resultados individuais, reamostragem ou a correspondência entre tentativas.",
        ),
        size=9,
        lines=3,
    )
    p.finish(
        t(
            "A difference between people cannot establish learning. Before choosing a training target, verify physical units and timing, record muscle and eye activity, and evaluate a fixed pipeline on new sessions.",
            "Diferenças entre pessoas não demonstram aprendizado. Antes de escolher um alvo de treino, conferir escala física e eventos, monitorar músculos e olhos e avaliar um método fixo em novas sessões.",
        ),
        "W Associations   /   W Longitudinal   /   W Audit   /   Evidence links Q3, Q4",
    )


def window_pages(p):
    for page in [discrimination, timing, transfer, association]:
        page(p)
