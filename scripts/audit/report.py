"""Question-led views of the private evidence. All coordinates below are in points."""

import textwrap

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from questions import HAND, KEYS, LEG, TASKS, rule_version

W, H = 612, 842
L, R = 34, 578
ink, sub, grid, pale = "#102F44", "#405B70", "#D1DFE5", "#EDF4F5"
blue, teal, ochre, red = "#2259A1", "#007566", "#AD591F", "#A73F3E"
colors = [teal, blue, ochre, "#785393"]
HEAT = LinearSegmentedColormap.from_list(
    "Accuracy",
    [(0, "#c57446"), (0.285714, "#fbf5e6"), (0.55, "#61b8b0"), (1, "#123d68")],
).with_extremes(bad="#d6dee4")


class Pages:
    def __init__(self, tables, doc, out, lang, pdf):
        self.t = tables
        self.id = doc["analysis_id"][:12]
        self.out, self.lang, self.pdf = out, lang, pdf
        self.page = 0
        self.supplement = None

    def tr(self, en, pt):
        return pt if self.lang == "PT" else en

    def site(self, s):
        return {
            LEG[0]: self.tr("MI-12 training", "MI-12 treino"),
            LEG[1]: self.tr("MI-12 bar", "MI-12 barra"),
        }.get(s, s)

    def f(self, x, n=2, signed=False):
        if pd.isna(x):
            return "—"
        val = f"{x:+.{n}f}" if signed else f"{x:.{n}f}"
        return self.tr(val, val.replace(".", ",")).replace("-", "−")

    def prob(self, x):
        if pd.isna(x):
            return "—"
        return (
            "<" + self.f(0.001, 3)
            if x < 0.001
            else self.f(x, 4 if x < 0.01 or 0.049 < x < 0.051 else 3)
        )

    def row(self, table, **labels):
        g = self.t[table]
        for col, value in labels.items():
            g = g[g[col] == value]
        if len(g) != 1:
            raise ValueError((table, labels, len(g)))
        return g.iloc[0]

    def evidence(self, name, site):
        return self.row("Evidence links", measure=name, dataset=site)

    def text(self, x, y, s, size=9.4, color=ink, bold=False, ha="left"):
        self.fig.text(
            x / W,
            1 - y / H,
            str(s),
            ha=ha,
            va="center",
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
        )

    def para(self, y, s, *, x=L, w=R - L, size=9.5, lines=3):
        parts = textwrap.wrap(
            s,
            width=int(w / (size * 0.545)),
            break_long_words=False,
            break_on_hyphens=False,
        )
        if len(parts) > lines:
            raise ValueError(f"Long text, page {self.page}: {parts}")
        for j, line in enumerate(parts):
            self.text(x, y + j * size * 1.42, line, size, sub)

    def rect(self, x, y, w, h, color):
        self.fig.add_artist(
            Rectangle(
                (x / W, 1 - (y + h) / H),
                w / W,
                h / H,
                transform=self.fig.transFigure,
                color=color,
                ec="none",
                zorder=-1,
            )
        )

    def ax(self, x, y, w, h, *, grid_axis="y"):
        a = self.fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
        a.set_axisbelow(True)
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=3, labelsize=8, colors=sub)
        if grid_axis:
            a.grid(axis=grid_axis, lw=0.55, color=grid)
        return a

    def start(self, tag, title, intro):
        self.page += 1
        self.fig = Figure(figsize=(W / 72, H / 72), dpi=100, facecolor="white")
        self.text(
            L,
            23,
            self.tr("MOTOR IMAGERY    /    EEG", "IMAGÉTICA MOTORA    /    EEG"),
            8,
            teal,
            True,
        )
        self.text(R, 23, f"{tag}      {self.page:02d}", 8, sub, True, "right")
        self.rect(L, 36, R - L, 1.2, ink)
        self.text(L, 61, title, 18, ink, True)
        self.para(90, intro, size=9.7)

    def section(self, y, s):
        self.rect(L, y - 6, 3, 13, teal)
        self.text(L + 10, y, s, 11.7, ink, True)

    def finish(self, s, sources):
        self.rect(L, 731, R - L, 59, pale)
        self.rect(L, 731, 3, 59, teal)
        self.para(745, s, x=L + 11, w=R - L - 22, size=9.5)
        self.rect(L, 801, R - L, 0.7, grid)
        self.text(L, 813, sources, 7.55, sub)
        self.text(
            L,
            827,
            self.tr(
                "Private  ·  Exploratory analysis", "Privado  ·  Análise exploratória"
            ),
            7.6,
            sub,
        )
        self.text(
            R, 827, f"{rule_version(self.t)}   /   {self.id}", 7.6, sub, False, "right"
        )
        self.fig.savefig(self.out / "figures" / f"{self.page:02d}-{self.lang}.svg")
        self.pdf.savefig(self.fig)
        if self.supplement is not None:
            self.supplement.savefig(self.fig)
        self.fig.clear()

    def table(self, y, xs, headers, rows, step=21, size=9.1):
        for j, vals in enumerate([headers, *rows]):
            yy = y + j * step
            if j == 0:
                self.rect(L, yy + step * 0.45, R - L, 0.8, grid)
            elif j % 2 == 0:
                self.rect(
                    L - 2, yy - step * 0.48, xs[-1] - L + 4, step * 0.96, "#F3F7F8"
                )
            for i, (x, v) in enumerate(zip(xs, vals, strict=True)):
                self.text(
                    x,
                    yy,
                    v,
                    size if j else min(size, 8.3),
                    ink if j else sub,
                    not j,
                    "right" if i else "left",
                )

    def forest(self, y, items, lim, step=23, unit="Δ pp"):
        """Pointwise intervals and family-adjusted probabilities in separate columns."""
        t = self.tr
        low, high = zip(*[(r.lo, r.hi) for _, r in items], strict=True)
        lim = (
            min(lim[0], np.floor(np.nanmin(low))),
            max(lim[1], np.ceil(np.nanmax(high))),
        )
        a = self.ax(220, y + step * 0.5, 137, len(items) * step, grid_axis=None)
        a.set(
            xlim=lim,
            ylim=(len(items) - 0.5, -0.5),
            yticks=[],
            xticks=[lim[0], 0, lim[1]],
        )
        a.axvline(0, color=sub, ls=":", lw=0.8)
        cols = [L, 405, 514, R]
        for j, (name, r) in enumerate(items):
            c = teal if r.estimate >= 0 else ochre
            a.plot([r.lo, r.hi], [j, j], color=c, lw=1.5)
            a.plot(r.estimate, j, "o", ms=5, color=c, mec="white", mew=0.5)
        for i, words in enumerate(
            [[t("Comparison", "Comparação"), unit, t("95% CI", "IC 95%"), "p Holm"]]
            + [
                [
                    h,
                    self.f(r.estimate, 2, True),
                    f"[{self.f(r.lo)}   {self.f(r.hi)}]",
                    self.prob(r.p_holm),
                ]
                for h, r in items
            ]
        ):
            for j, (x, v) in enumerate(zip(cols, words, strict=True)):
                self.text(
                    x,
                    y + i * step,
                    v,
                    8.6 if i else 8.1,
                    ink if i else sub,
                    not i,
                    "right" if j else "left",
                )
        self.rect(L, y + step * 0.44, R - L, 0.5, grid)

    def overview(self):
        t = self.tr
        self.start(
            t("PROTOCOL", "PROTOCOLO"),
            t("Motor imagery and BCI control", "Imagética motora e controle de BCI"),
            t(
                "Can reproducible EEG contrasts guide training? We evaluated left versus right imagery across visits. The nine questions distinguish physiological measurement, decoding a side and hitting a cursor target. These are offline analyses.",
                "Um padrão de EEG que se repete pode orientar o treino? Estudamos a imagética à esquerda e à direita ao longo de várias sessões. As nove perguntas distinguem a resposta fisiológica, o acerto do lado e o controle do cursor. As análises são offline.",
            ),
        )
        self.section(
            149,
            t(
                "Data used in the six-example comparison",
                "Dados da comparação com seis exemplos de treino",
            ),
        )
        rows = []
        for s in TASKS:
            r = self.row("Coverage", dataset=s)
            rows.append(
                [
                    self.site(s),
                    int(r.people),
                    int(r.visits),
                    *[
                        f"{int(v):,}".replace(",", t(",", "."))
                        for v in [r.trials, r.retained, r.test_trials]
                    ],
                    self.f(r.bacc_oas) + "%",
                ]
            )
        self.table(
            178,
            [L, 174, 244, 330, 413, 495, R],
            [
                t("Dataset", "Conjunto"),
                "n",
                t("Blocks", "Blocos"),
                t("Read", "Lidas"),
                t("Retained", "Retidas"),
                t("Test", "Teste"),
                "BACC",
            ],
            rows,
        )
        self.para(
            355,
            t(
                "One session or block per visit. The same people completed both leg tasks. We fit logistic regression on regularized covariance (OAS, 8–30 Hz) with three examples per class in the first half and tested on later trials. BACC averages the two class recalls. Chance is 50%.",
                "Cada visita corresponde a uma sessão ou bloco. As mesmas pessoas fizeram as duas tarefas de pernas. Usamos regressão logística e covariância regularizada (OAS, 8–30 Hz), com três exemplos por classe na primeira metade e teste na segunda. A BACC é a média das taxas de acerto das duas classes. O acaso é 50%.",
            ),
            lines=4,
        )
        self.section(
            432,
            t(
                "When each signal enters the analysis",
                "Quando o sinal entra em cada análise",
            ),
        )
        labels = [
            t("Reference", "Referência"),
            t("Power", "Potência"),
            t("Decoding", "Classificação"),
            t("Reference", "Referência"),
            t("Both", "Ambas"),
            t("Reference", "Referência"),
            t("Both", "Ambas"),
        ]
        a = self.ax(222, 464, 343, 176, grid_axis="x")
        a.set(xlim=(-2, 3.12), ylim=(6.5, -0.5), yticks=[], xticks=range(-2, 4))
        a.axvline(0, lw=1, color=sub)
        for j, r in enumerate(self.t["Intervals"].itertuples()):
            co = [sub, teal, blue, sub, teal, sub, ochre][j]
            a.barh(j, r.end_s - r.start_s, left=r.start_s, height=0.68, color=co)
            self.text(
                L,
                464 + (j + 0.5) * 176 / 7,
                [
                    t("Stieger S3–5", "Stieger S3–5"),
                    "",
                    "",
                    t("Hands", "Mãos"),
                    "",
                    "MI-12",
                    "MI-12",
                ][j],
                8.6,
                ink,
                True,
            )
            self.text(118, 464 + (j + 0.5) * 176 / 7, labels[j], 8.6, sub)
            value = f"{self.f(r.start_s, 2).rstrip('0').rstrip('.,')} / {self.f(r.end_s, 2).rstrip('0').rstrip('.,')}"
            a.text(
                (r.start_s + r.end_s) / 2,
                j,
                value,
                ha="center",
                va="center",
                fontsize=7.6,
                color="white",
            )
        self.text(
            222,
            452,
            t(
                "Start and end, seconds from cue or event 781",
                "Início e fim em segundos a partir da pista ou do evento 781",
            ),
            8.5,
            sub,
        )
        self.para(
            672,
            t(
                "The cue defines zero except in orange, where zero is marker 781. Its delay from the cue varies. It does not locate the first visible feedback frame. In Stieger the cursor starts at +2 s. Hand and leg tasks have different timing and channels.",
                "O zero é a pista, exceto na faixa laranja, em que é o marcador 781. O intervalo entre os dois varia. O marcador não informa quando o feedback fica visível. No Stieger, o cursor começa em +2 s. Os canais e os tempos diferem entre mãos e pernas.",
            ),
        )
        self.finish(
            t(
                "Counts come from learning.zip. Other panels may use different visits. Accuracy changes use percentage points (pp). The 95% intervals are pointwise. Holm p values refer to the original test families. Ten pp is a descriptive reference.",
                "A tabela usa learning.zip. Cada painel seguinte indica suas fontes e pode incluir outras visitas. A diferença de acurácia é expressa em pontos percentuais (pp). Os ICs de 95% são individuais e o ajuste de Holm usa as famílias originais. A referência de 10 pp é descritiva.",
            ),
            "Coverage   /   Intervals   /   Questions   /   Evidence links",
        )

    def dimensions(self):
        t = self.tr
        self.start(
            "Q1",
            t(
                "How many dimensions describe the EEG?",
                "Quantas dimensões descrevem o EEG?",
            ),
            t(
                "Principal component analysis (PCA) summarizes variation across trials. To test motor information separately, we estimated a class contrast in one half of each session and checked its direction in the other half.",
                "A análise de componentes principais (PCA) resume a variação entre tentativas. Para testar se há informação motora, estimamos o contraste entre classes em uma metade da sessão e verificamos sua direção na outra.",
            ),
        )
        self.section(
            144,
            t(
                "Cumulative variance  ·  first half of each visit",
                "Variância acumulada  ·  primeira metade de cada visita",
            ),
        )
        v = self.t["PCA variance"]
        g = v.query("scope=='first_half' and task=='Hands' and profile=='Task'")
        for i, s in enumerate(HAND):
            x = 61 + 271 * (i % 2)
            y = 188 + 141 * (i // 2)
            d = g[g.dataset == s].sort_values("k")
            k = int(d[d.mean_pct >= 90].k.min())
            self.text(x, y - 17, s, 9.3, ink, True)
            self.text(x + 222, y - 17, f"90%  ·  {k} PC", 9, colors[i], True, "right")
            a = self.ax(x, y, 222, 96)
            a.set(
                ylim=(0, 103),
                xlim=(1, 28),
                yticks=[0, 50, 90],
                yticklabels=["0", "50", "90%"],
                xticks=[1, 8, 16, 28],
            )
            a.fill_between(d.k, d.q25_pct, d.q75_pct, color=colors[i], alpha=0.17, lw=0)
            a.plot(d.k, d.mean_pct, color=colors[i], lw=1.8)
            a.plot(k, d[d.k == k].mean_pct.iloc[0], "o", color=colors[i], ms=5)
        self.para(
            460,
            t(
                "Seven channels, 28 beta covariance coordinates (13–30 Hz). Curves show mean variance retained versus number of components. Shading spans the middle 50% of participant means. The marker shows where the group mean first reaches 90%.",
                "Sete canais, 28 coordenadas de covariância em beta (13–30 Hz). Eixo horizontal em componentes. Cada pessoa teve o mesmo peso. A faixa cobre os 50% centrais das médias individuais. O ponto marca quando a curva média atinge 90%.",
            ),
        )
        self.section(518, t("Source-session PCA", "PCA na sessão de treino"))
        full = v[(v.session == "S1") & (v.task == "LR") & (v.profile == "5-35")]
        dims = int(full.features.max())
        channels = int((np.sqrt(1 + 8 * dims) - 1) / 2)
        if channels * (channels + 1) // 2 != dims:
            raise ValueError("Invalid covariance dimension")
        self.text(
            348,
            518,
            t(f"Stieger  ·  {channels} channels", f"Stieger  ·  {channels} canais"),
            10,
            ink,
            True,
        )
        rows = []
        for s in TASKS[:5]:
            h = v[(v.dataset == s) & (v.scope == "source_session")]
            x = h.query("profile=='PCA3'").iloc[0]
            z = h.query("profile=='PCA90'").iloc[0]
            rows.append(
                [s, x.session, self.f(x.mean_pct, 1) + "%", self.f(z.median_k, 0)]
            )
        self.table(
            546,
            [L, 164, 232, 300],
            [t("Dataset", "Conjunto"), t("Fit", "Treino"), "3 PC", t("k 90%", "k 90%")],
            rows,
        )
        a = self.ax(364, 551, 204, 94)
        a.set(
            ylim=(0, 100),
            yticks=[0, 50, 100],
            yticklabels=["0", "50", "100%"],
            xticks=[4, 16, 32, 64],
            xlim=(2, 66),
        )
        for key, c in [("first_3_runs", blue), ("source_runs", ochre)]:
            d = v[
                (v.scope == key)
                & (v.session == "S1")
                & (v.task == "LR")
                & (v.profile == "5-35")
            ].sort_values("k")
            a.plot(d.k, d.mean_pct, "o-", color=c, lw=1.3, ms=4)
        self.text(363, 537, t("3 runs", "3 séries"), 8.1, blue, True)
        self.text(441, 537, t("Full session", "Sessão inteira"), 8.1, ochre, True)
        self.para(
            679,
            t(
                f"The table shows mean variance for three PCs and median k at 90%. The plot uses {dims:,} coordinates, 5–35 Hz, S1. Retention depends on montage, scaling and training size. MI-12 requires a separate local calculation.",
                f"A tabela mostra a média com três componentes e a mediana individual de k para 90%. O gráfico à direita usa {dims} coordenadas, 5–35 Hz, S1. A fração depende dos canais, da escala e do treino. O MI-12 exige o cálculo local separado.",
            ),
        )
        hits = sum(self.evidence("Axes", s).direction == "positive" for s in HAND)
        self.finish(
            t(
                f"The hand contrast replicated across halves in {hits}/4 cohorts after Holm adjustment. Four classes permit at most three independent contrasts. Reproducibility supports a task-related pattern but does not identify the intrinsic dimension of brain activity.",
                f"O contraste das mãos se repetiu entre metades em {hits}/4 bases após ajuste de Holm. Quatro classes permitem até três contrastes independentes. A repetição indica um padrão associado à tarefa. A dimensão intrínseca da atividade cerebral permanece desconhecida.",
            ),
            "PCA variance   /   Axes   /   Evidence links Q1",
        )

    def replication(self):
        t = self.tr
        self.start(
            "Q2",
            t(
                "Does a pattern recur across sessions?",
                "O padrão se repete em várias bases?",
            ),
            t(
                "We trained a personal model on one visit and tested later visits. Each pair below shows one person's mean accuracy on the same trials. Training used beta covariance, seven electrodes and balanced logistic regression. The two versions differ only in centering.",
                "Treinamos um modelo pessoal em uma sessão e testamos nas seguintes. Cada par abaixo mostra a acurácia média de uma pessoa nas mesmas tentativas. Usamos covariância beta, sete eletrodos e regressão logística balanceada. Só a centragem mudou.",
            ),
        )
        self.section(
            151,
            t(
                "Transfer to later sessions  ·  BACC (%)",
                "Transferência para sessões posteriores  ·  BACC (%)",
            ),
        )
        self.text(L, 174, t("○  Fixed model", "○  Modelo fixo"), 9, sub, True)
        self.text(
            174,
            174,
            t("●  Centered with 16 trials", "●  Centrado com 16 tentativas"),
            9,
            teal,
            True,
        )
        self.text(
            R,
            174,
            t("Each position = one person", "Cada posição = uma pessoa"),
            8.6,
            sub,
            False,
            "right",
        )
        data = self.t["Transfer visits"]
        for i, s in enumerate(TASKS[:5]):
            x, y, w = [
                (59, 216, 224),
                (333, 216, 234),
                (59, 369, 123),
                (234, 369, 142),
                (424, 369, 140),
            ][i]
            g = data[data.dataset == s]
            d = g.groupby("series")[["raw", "centred"]].mean().sort_values("raw")
            self.text(x, y - 18, f"{s}   ·   n = {len(d)}", 9, ink, True)
            a = self.ax(x, y, w, 106)
            a.set(
                ylim=(20, 102),
                xlim=(0, len(d) + 1),
                yticks=[25, 50, 75, 100],
                xticks=[],
            )
            a.axhline(50, color=sub, lw=0.85, ls=":")
            j = np.arange(1, len(d) + 1)
            a.vlines(j, d.raw, d.centred, color="#819BA8", lw=1.15)
            a.scatter(
                j, d.raw, edgecolors=sub, s=14, facecolors="white", zorder=2, lw=0.8
            )
            a.scatter(j, d.centred, c=teal, s=10, zorder=3, lw=0)
            self.text(
                x,
                y + 118,
                f"S{int(g.source.min())} → S"
                + ", ".join(map(str, sorted(g.target.astype(int).unique()))),
                8.2,
                sub,
            )
        self.para(
            514,
            t(
                "Each panel is ordered by fixed BACC. Some people lack individual visits. This archive includes all available target dates, including even sessions in Stieger. The historical comparison in Q5 uses only sessions 7, 9 and 11.",
                "Cada painel está ordenado pela BACC do modelo fixo. A média usa as visitas disponíveis, inclusive as sessões pares do Stieger. A comparação histórica da Q5 usa apenas as sessões 7, 9 e 11.",
            ),
        )
        self.section(
            568,
            t(
                "Direction of the hand contrast  ·  16 trials per hand",
                "Direção do contraste das mãos  ·  16 tentativas por mão",
            ),
        )
        rows = []
        for s in HAND:
            u, v = [self.evidence(m, s) for m in ("Personal cosine", "Group cosine")]
            rows.append(
                [
                    s,
                    int(u.n),
                    self.f(u.estimate, 3),
                    self.prob(u.p_holm),
                    self.f(v.estimate, 3),
                    self.prob(v.p_holm),
                ]
            )
        self.table(
            594,
            [L, 158, 285, 369, 504, R],
            [
                t("Dataset", "Base"),
                "n",
                t("Self cosine", "Cosseno pessoal"),
                "p Holm",
                t("Group cosine", "Cosseno do grupo"),
                "p Holm",
            ],
            rows,
        )
        self.text(
            L,
            705,
            t(
                "Each test compares a cosine with zero. A direct difference between columns needs another test.",
                "Cada teste compara um cosseno com zero. A diferença entre colunas exige um teste próprio.",
            ),
            8.7,
            sub,
        )
        n = sum(
            self.evidence("Personal cosine", s).direction == "positive" for s in HAND
        )
        self.finish(
            t(
                f"Positive cosines indicate a similar right-minus-left direction. Personal similarity was supported in {n}/4 cohorts. Each group direction excluded the person tested. Neither comparison establishes a universal code or a benefit for the legs.",
                f"Cossenos positivos indicam que a direção direita menos esquerda se repetiu. Houve evidência de semelhança pessoal em {n}/4 bases. A referência de grupo excluiu a pessoa avaliada. Ainda não sabemos se esse padrão se aplica às pernas.",
            ),
            "Transfer visits   /   Geometry   /   Evidence links Q2",
        )

    def physiology(self):
        t = self.tr
        self.start(
            "Q3",
            t(
                "How does the pattern relate to motor rhythms?",
                "Qual é a relação com os ritmos motores?",
            ),
            t(
                "We measured power around the cue in Stieger. Negative dB means a decrease relative to attention before the cue (−1.5 to −0.5 s). For right imagery, C3 is contralateral and C4 ipsilateral. For left imagery, the assignment reverses.",
                "Medimos a potência em relação à atenção antes da pista (−1,5 a −0,5 s) no Stieger. Valores negativos indicam redução da potência. Para a mão direita, C3 fica do lado oposto e C4 do mesmo lado. Para a mão esquerda, a correspondência se inverte.",
            ),
        )
        self.section(
            151,
            t(
                "Central power relative to the pre-cue period  ·  dB",
                "Potência central em relação ao período pré-pista  ·  dB",
            ),
        )
        self.text(L, 174, t("●  Contralateral", "●  Lado oposto"), 9, teal, True)
        self.text(202, 174, t("●  Ipsilateral", "●  Mesmo lado"), 9, blue, True)
        g = self.t["EEG time course"].query("block=='early'")
        self.text(
            R, 174, f"Stieger   ·   n = {g.series.nunique()}", 9, sub, False, "right"
        )
        for i, (band, h) in enumerate(
            [("mu", "μ   8–13 Hz"), ("beta", "β   13–30 Hz")]
        ):
            for j, day in enumerate([3, 5]):
                d = g[g.session == day]
                x, y = 64 + j * 267, 214 + i * 136
                self.text(x, y - 13, f"S{day}    /    {h}", 9.4, ink, True)
                a = self.ax(x, y, 225, 94)
                a.set(
                    xlim=(0.45, 1.55),
                    xticks=[0.5, 0.7, 0.9, 1.1, 1.3, 1.5],
                    xticklabels=[self.f(z, 1) for z in (0.5, 0.7, 0.9, 1.1, 1.3, 1.5)],
                    ylim=(-2.03, 0.3),
                    yticks=[-2, -1, 0],
                )
                a.axhline(0, color=sub, lw=0.75, ls=":")
                for contra, c in [(True, teal), (False, blue)]:
                    a3, a4 = d[f"C3_{band}_db"], d[f"C4_{band}_db"]
                    value = np.where(d.hand.eq("right") == contra, a3, a4)
                    grid_data = d.assign(value=value).pivot_table(
                        index="series", columns="start_ms", values="value"
                    )
                    # Same sampled people across sides, bands, windows and visits.
                    traces = grid_data.to_numpy()
                    rng = np.random.default_rng(412)
                    weights = rng.multinomial(
                        len(traces), [1 / len(traces)] * len(traces), size=10000
                    )
                    low, high = np.percentile(
                        weights @ traces / len(traces), [2.5, 97.5], axis=0
                    )
                    at = grid_data.columns / 1000 + 0.5
                    a.fill_between(at, low, high, alpha=0.15, color=c, lw=0)
                    a.plot(at, traces.mean(0), "o-", ms=3.4, lw=1.5, color=c)
        self.para(
            476,
            t(
                "Horizontal axis shows the midpoint in seconds after cue onset. Six overlapping 1 s windows, spaced by 0.2 s. We average hands, then people, using first-half trials. Shading shows pointwise 95% bootstrap intervals. These are power changes, not raw voltage.",
                "O eixo horizontal marca o centro da janela em segundos após a pista. Seis janelas de 1 s avançam a cada 0,2 s. Na primeira metade da sessão, demos peso igual às mãos e depois às pessoas. Faixas de 95% por reamostragem de pessoas, ponto a ponto.",
            ),
        )
        self.section(
            535,
            t(
                "Beta lateralization and personal similarity  ·  Spearman ρ",
                "Lateralização beta e semelhança pessoal  ·  ρ de Spearman",
            ),
        )
        rows = []
        for s in HAND:
            u, v, w = [
                self.evidence(m, s) for m in ["Beta", "Quality", "Adjusted beta"]
            ]
            rows.append(
                [
                    s,
                    int(u.n),
                    self.f(u.estimate),
                    self.f(v.estimate),
                    self.f(w.estimate),
                    self.prob(w.p_holm),
                ]
            )
        self.table(
            563,
            [L, 155, 235, 326, 486, R],
            [
                t("Dataset", "Base"),
                "n",
                t("Raw", "Bruto"),
                t("Quality", "Qualidade"),
                t("+ Repeatability", "+ Repetibilidade"),
                "p Holm",
            ],
            rows,
        )
        self.para(
            678,
            t(
                "Here the marker is ipsilateral minus contralateral beta at 2–3 s, after subtracting four neighbors at C3/C4. Source was S5 in Stieger and S1 elsewhere. The last column adjusts for signal quality and repeatability.",
                "Na tabela, lateralização é beta do mesmo lado menos o oposto de 2 a 3 s, após subtrair quatro vizinhos de C3/C4. Usamos a S5 no Stieger e S1 nas demais bases. O último teste ajusta pela qualidade e pela repetibilidade.",
            ),
        )
        a = self.evidence("Beta", "Stieger")
        b = self.evidence("Adjusted beta", "Stieger")
        self.finish(
            t(
                f"In Stieger, ρ changed from {self.f(a.estimate)} to {self.f(b.estimate)} after both adjustments. Some of the relationship may reflect how reliably the initial pattern was measured. The independent contribution of beta remains uncertain.",
                f"No Stieger, ρ passou de {self.f(a.estimate)} para {self.f(b.estimate)} após os dois ajustes. Parte da relação pode refletir a precisão com que medimos o padrão inicial. A contribuição independente de beta continua incerta.",
            ),
            "EEG time course   /   Signal quality   /   Intervals   /   Evidence links Q3",
        )

    def performance(self):
        t = self.tr
        self.start(
            "Q4",
            t(
                "Does the EEG predict later performance?",
                "O EEG prevê o desempenho futuro?",
            ),
            t(
                "We fit a separate, balanced logistic model on the initial half of each hand session, using beta covariance. Each cell shows classification accuracy on later trials. Within each panel, columns are people ordered by mean BACC. Rows are sessions.",
                "Ajustamos uma regressão logística balanceada na metade inicial de cada sessão de mãos, usando covariância em beta. Cada célula mostra a BACC nas tentativas seguintes. As colunas são pessoas em ordem de BACC média. As linhas são sessões.",
            ),
        )
        self.section(
            148,
            t(
                "Within-session BACC  ·  one column per person",
                "BACC dentro da sessão  ·  uma coluna por pessoa",
            ),
        )
        for i, s in enumerate(HAND):
            x, y, w, h = [
                (57, 194, 284, 132),
                (57, 367, 284, 35),
                (385, 367, 174, 35),
                (385, 194, 174, 132),
            ][i]
            v = self.t["Visits detail"]
            d = v[v.dataset == s].pivot(
                index="visit", columns="series", values="bacc_pct"
            )
            d = d[d.mean().sort_values().index]
            self.text(
                x,
                y - 14,
                f"{s}   ·   n = {d.shape[1]}   ·   {self.f(d.mean().mean(), 1)}%",
                8.9,
                ink,
                True,
            )
            a = self.ax(x, y, w, h, grid_axis=None)
            a.imshow(
                d, aspect="auto", interpolation="nearest", cmap=HEAT, vmin=30, vmax=100
            )
            a.set(
                xticks=[], yticks=range(len(d)), yticklabels=[f"S{z}" for z in d.index]
            )
            a.tick_params(labelsize=7.55)
        c = self.ax(57, 419, 311, 8, grid_axis=None)
        c.imshow(
            [np.arange(30, 101)],
            aspect="auto",
            extent=[30, 100, 0, 1],
            cmap=HEAT,
            vmin=30,
            vmax=100,
        )
        c.set(yticks=[], xticks=[30, 50, 65, 80, 100])
        self.rect(387, 418, 10, 10, "#d6dee4")
        self.text(404, 423, t("No session available", "Sessão indisponível"), 8.4, sub)
        self.section(
            469,
            t(
                "Session 1 markers and subsequent outcomes",
                "Medidas da sessão 1 e desempenho posterior",
            ),
        )
        rows = []
        for site in HAND + ["cursor"]:
            a = [
                self.evidence(
                    ("Cursor " if site == "cursor" else "") + m,
                    "Stieger" if site == "cursor" else site,
                )
                for m in ("mu", "beta", "cosine")
            ]
            rows.append(
                [
                    site if site != "cursor" else "Stieger · cursor",
                    self.f(a[0].estimate),
                    self.f(a[1].estimate),
                    self.prob(a[1].p_holm),
                    self.f(a[2].estimate),
                    self.prob(a[2].p_holm),
                ]
            )
        self.table(
            498,
            [L, 188, 268, 353, 492, R],
            [
                t("Outcome", "Desfecho"),
                "ρ μ",
                "ρ β",
                "p Holm β",
                t("ρ repeatability", "ρ repetibilidade"),
                "p Holm",
            ],
            rows,
        )
        self.para(
            631,
            t(
                "Spearman correlations across people. We used lateralization averaged across both halves of S1 and their contrast cosine. Follow-up used Stieger S7/9/11, OpenBMI and BCI IV 2a S2, and Zhou S6/7.",
                "Correlações de Spearman entre pessoas. Usamos a lateralização média das duas metades da S1 e o cosseno entre seus contrastes. Seguimento no Stieger em S7/9/11, no OpenBMI e BCI IV 2a em S2 e no Zhou em S6/7.",
            ),
        )
        self.text(
            L,
            693,
            t(
                "Cursor hits are calculated over valid attempts. The remaining rows use offline BACC.",
                "O cursor considera as tentativas válidas. As demais linhas usam BACC offline.",
            ),
            8.8,
            sub,
        )
        z = self.evidence("Cursor cosine", "Stieger")
        self.finish(
            t(
                f"Initial repeatability tracked later cursor control in Stieger (ρ = {self.f(z.estimate)}). This describes differences between people. The next page compares forecasts for the same person over time against their previous scores.",
                f"A repetibilidade inicial acompanhou o acerto posterior do cursor no Stieger (ρ = {self.f(z.estimate)}). Essa relação descreve diferenças entre pessoas. Na página seguinte, comparamos as previsões para cada pessoa com seu próprio histórico.",
            ),
            "Visits detail   /   Associations   /   Evidence links Q4",
        )

    def leg_visits(self):
        t = self.tr
        self.start(
            "Q4   /   MI-12",
            t("How did each person change?", "Como cada pessoa mudou com a prática?"),
            t(
                "Each row is one person. Every point represents one eligible block ordered by date within task. The first two panels show late-trial BACC after training on three examples per leg. The third shows midline power during those same late bar trials.",
                "Cada linha é uma pessoa. Cada ponto é um bloco elegível, em ordem de data dentro de cada tarefa. À esquerda, BACC na segunda metade após treino com três exemplos por perna. À direita, potência central nas mesmas tentativas finais com barra.",
            ),
        )
        d = self.t["Visits detail"]
        g = d[d.dataset.isin(LEG)]
        self.text(L, 150, t("ID", "Série"), 8, sub, True)
        self.text(72, 150, t("Training  ·  %", "Treino  ·  %"), 9.4, ink, True)
        self.text(246, 150, t("Bar  ·  %", "Barra  ·  %"), 9.4, ink, True)
        self.text(415, 150, t("Bar  ·  dB", "Barra  ·  dB"), 9.4, ink, True)
        self.text(502, 150, "μ", 11, blue, True)
        self.text(543, 150, "β", 11, ochre, True)
        groups = list(g.groupby("series"))
        height = 357 / len(groups)
        peak = max(
            5,
            5
            * np.ceil(
                g[g.dataset == LEG[1]][["mu_db", "beta_db"]].abs().max().max() / 5
            ),
        )
        for i, (series, single) in enumerate(groups):
            y = 165 + height * i
            self.text(L, y + height * 0.4, f"{series:02d}", 8.3, sub, True)
            for j, site in enumerate([*LEG, LEG[1]]):
                h = single[single.dataset == site].sort_values("visit")
                x = [71, 246, 415][j]
                a = self.ax(x, y, 137 if j < 2 else 160, height - 4, grid_axis=None)
                a.set_facecolor("#F4F7F9")
                a.set(
                    xticks=[],
                    yticks=[],
                    xlim=(0.5, len(h) + 0.5),
                    ylim=(0, 100) if j < 2 else (-peak, peak),
                )
                a.axhline(50 if j < 2 else 0, lw=0.55, color="#9AADB8")
                if j < 2:
                    a.plot(
                        h.visit, h.bacc_pct, ".-", markersize=1.8, color=teal, lw=0.64
                    )
                    self.text(x + 140, y + height * 0.4, str(len(h)), 7.8, sub)
                else:
                    for field, c in [("mu_db", blue), ("beta_db", ochre)]:
                        a.plot(h.visit, h[field], lw=0.78, color=c, marker=".", ms=1.2)
        self.para(
            540,
            t(
                f"BACC ranges from 0 to 100%, with the line at 50%. Counts give the number of blocks. Power ranges from −{int(peak)} to +{int(peak)} dB around zero. Gaps mark missing power. Length is scaled separately for each series. The two tasks need not occur on the same dates.",
                f"BACC de 0 a 100%, linha em 50%. Os números ao lado indicam blocos. Potência de −{int(peak)} a +{int(peak)} dB, linha em zero. Falhas indicam potência ausente. A duração de cada série foi ajustada ao espaço. As datas podem diferir entre tarefas.",
            ),
            size=9,
        )
        self.section(
            596,
            t(
                "Change in BACC and next-block forecasting",
                "Mudança de BACC e previsão do próximo bloco",
            ),
        )
        rows = []
        for s in LEG:
            a = self.evidence("Later minus earlier", s)
            b = self.evidence("Forecast gain", s)
            pred = self.row(
                "Forecast",
                dataset=s,
                sample="Main",
                model="Combined",
                reference="Performance",
            )
            rows.append(
                [
                    self.site(s),
                    int(a.visits),
                    self.f(a.estimate, 2, True),
                    self.prob(a.p_holm),
                    int(pred.forecasts),
                    self.f(b.estimate, 2, True),
                    self.prob(b.p_holm),
                ]
            )
        self.table(
            620,
            [L, 166, 251, 319, 400, 507, R],
            [
                t("Task", "Tarefa"),
                t("Blocks", "Blocos"),
                t("End − start", "Fim − início"),
                "p Holm",
                t("Forecasts", "Previsões"),
                t("Gain (pp)", "Ganho (pp)"),
                "p Holm",
            ],
            rows,
        )
        self.para(
            689,
            t(
                "Change compares last and first fifths. A positive forecast gain means less absolute error when adding early μ, β and repeatability to history in ridge regression (penalty 10).",
                "Mudança entre o último e o primeiro quinto. Ganho positivo indica menor erro absoluto ao incluir μ, β e repetibilidade no histórico em regressão ridge (penalização 10).",
            ),
            size=9,
        )
        bar = g[g.dataset == LEG[1]]
        power = bar[["mu_db", "beta_db"]].notna().all(axis=1).sum()
        strict = self.row("Coverage", dataset=LEG[1])
        self.finish(
            t(
                f"FCz/Cz/CPz power had a valid reference in {power}/{len(bar)} bar blocks. This replay screened whole blocks. In a separate audit, only {int(strict.strict_trials)}/{int(strict.trials)} trials met the stricter rule (no repair, ≤200 µV). Verify units and muscle activity before interpreting learning.",
                f"Potência de FCz/Cz/CPz válida em {power}/{len(bar)} blocos com barra. Triagem no bloco inteiro. Em auditoria separada, só {int(strict.strict_trials)}/{int(strict.trials)} tentativas atenderam à regra estrita (sem reparo, ≤200 µV). Conferir escala e atividade muscular antes de atribuir mudanças ao treino.",
            ),
            "Visits detail   /   Power and time   /   Forecast   /   Errors   /   Coverage   /   Evidence links Q4",
        )

    def sessions(self):
        t = self.tr
        self.start(
            "Q5",
            t(
                "Does alignment help across sessions?",
                "O alinhamento ajuda entre sessões?",
            ),
            t(
                "We compared a fixed personal model with the same model after matching feature means. Each bar is a participant's mean change on identical later trials. The shift used 16 initial trials without their class labels.",
                "Comparamos um modelo pessoal fixo com o mesmo modelo após igualar as médias das características. Cada barra é a mudança média de uma pessoa nas mesmas tentativas de teste. A centragem usou as primeiras 16 tentativas sem informar a classe.",
            ),
        )
        self.section(
            148,
            t(
                "Centered minus fixed  ·  individual change in BACC (pp)",
                "Centrado menos fixo  ·  mudança individual de BACC (pp)",
            ),
        )
        d = self.t["Transfer visits"]
        for i, s in enumerate(["Stieger", "Zhou"]):
            x = 62 + 267 * i
            h = d[d.dataset == s]
            if not i:
                h = h[h.target.isin([7, 9, 11])]
            delta = (h.centred - h.raw).groupby(h.series).mean().sort_values()
            r = self.evidence("Historical centering", s)
            if not np.isclose(delta.mean(), r.estimate, atol=1e-8):
                raise ValueError("Mismatch in centering effect")
            self.text(
                x,
                176,
                s + "   ·   " + ("S5 → S7, 9, 11" if i == 0 else "S1 → S2–7"),
                9.5,
                ink,
                True,
            )
            a = self.ax(x, 191, 236, 129)
            a.axhline(0, color=sub, lw=0.8)
            a.bar(
                np.arange(len(delta)),
                delta,
                color=np.where(delta < 0, ochre, teal),
                width=0.84,
            )
            a.set(xticks=[], xlim=(-0.6, len(delta) - 0.4), ylim=(-10, 22))
            self.text(
                x,
                342,
                f"{self.f(r.estimate, 2, True)} pp   ·   p Holm {self.prob(r.p_holm)}",
                9.5,
                ink,
                True,
            )
            self.text(
                x,
                360,
                f"{sum(delta > 1e-9)}/{len(delta)} " + t("improved", "melhoraram"),
                8.8,
                sub,
            )
        self.section(
            400,
            t(
                "Adaptation using six trials from the new visit",
                "Adaptação com seis tentativas da nova visita",
            ),
        )
        rows = []
        for s in TASKS:
            u, v = [self.evidence(m, s) for m in ["Shift", "EA"]]
            rows.append(
                [
                    self.site(s),
                    int(v.visits),
                    self.f(u.estimate, 2, True),
                    self.prob(u.p_holm),
                    self.f(v.estimate, 2, True),
                    self.prob(v.p_holm),
                ]
            )
        self.table(
            430,
            [L, 173, 289, 360, 501, R],
            [
                t("Dataset", "Base"),
                t("Visits", "Visitas"),
                t("Center (pp)", "Centrar (pp)"),
                "p Holm",
                t("Whiten (pp)", "Branquear (pp)"),
                "p Holm",
            ],
            rows,
        )
        self.para(
            607,
            t(
                "Reference model fitted on six labelled examples at the preceding visit. Centering translates the tangent features. Euclidean alignment whitens the original sensor covariance relative to each visit’s mean matrix before projection. Both comparisons use the same test trials within each row.",
                "Referência ajustada com seis exemplos de classe conhecida na visita anterior. A centragem desloca as coordenadas tangentes. O alinhamento euclidiano branqueia a covariância dos sensores pela matriz média de cada visita antes da projeção. Os testes de cada linha usam as mesmas tentativas.",
            ),
            lines=4,
        )
        self.text(
            L,
            693,
            t(
                "Changing the training budget and the visit pairs can change the benefit of centering.",
                "Mudar a quantidade de treino e os pares de sessões pode mudar o efeito da centragem.",
            ),
            8.8,
            sub,
        )
        c = self.row(
            "Bar calibration",
            sample="All",
            task="BarTrn1",
            contrast="B minus A",
            metric="constant_pct",
        )
        b = self.row(
            "Bar calibration",
            sample="All",
            task="BarTrn1",
            contrast="B minus A",
            metric="bacc",
        )
        self.finish(
            t(
                f"With eight initial bar trials in MI-12, centering changed the rate of one-sided predictions by {self.f(c.estimate, 2, True)} pp. BACC changed by {self.f(b.estimate, 2, True)} pp (Holm p = {self.prob(b.p_holm)}). More varied predictions can still select the wrong leg.",
                f"Com oito tentativas iniciais de barra no MI-12, a centragem mudou em {self.f(c.estimate, 2, True)} pp a proporção de blocos com previsão de um único lado. A BACC mudou {self.f(b.estimate, 2, True)} pp (p de Holm = {self.prob(b.p_holm)}). Variar a resposta não garante acertar a perna.",
            ),
            "Transfer visits   /   Alignment   /   Study contrasts   /   Bar calibration   /   Evidence links Q5",
        )

    def people(self):
        t = self.tr
        self.start(
            "Q6",
            t(
                "Can we transfer a decoder between people?",
                "Um modelo pode passar de uma pessoa a outra?",
            ),
            t(
                "We tested two ways to reuse another person's data. The first replaces a personal model with the mean contrast from another dataset. The second learns from other participants in the same dataset. The target person is excluded.",
                "Testamos duas formas de aproveitar dados de outras pessoas. A primeira substitui a direção pessoal pela direção média de outra base. A segunda treina com os demais participantes da mesma base. A pessoa avaliada fica de fora do grupo de treino.",
            ),
        )
        self.section(
            149,
            t(
                "External direction minus personal model",
                "Direção externa menos modelo pessoal",
            ),
        )
        self.forest(
            183,
            [
                (
                    ("OpenBMI" if s == "Stieger" else "Stieger") + " → " + s,
                    self.evidence("External", s),
                )
                for s in HAND
            ],
            (-8, 6),
            28,
        )
        self.para(
            343,
            t(
                "The personal model uses balanced logistic regression. The external model averages unit vectors pointing from the left-hand mean to the right-hand mean. Both center on 16 target trials. Training data and estimator both change.",
                "O modelo pessoal usa regressão logística balanceada. O externo usa a média dos vetores unitários que ligam as médias esquerda e direita. Ambos centram com 16 tentativas da nova visita. Mudam o estimador e a origem do treino.",
            ),
        )
        self.section(
            405,
            t(
                "Other people in the same dataset  ·  BACC (%)",
                "Outras pessoas da mesma base  ·  BACC (%)",
            ),
        )
        self.text(
            74,
            435,
            t("●  Previous personal visit", "●  Visita pessoal anterior"),
            8.6,
            sub,
            True,
        )
        self.text(
            275,
            435,
            t("●  First visit of each donor", "●  Primeira visita de cada doador"),
            8.6,
            teal,
            True,
        )
        self.text(R, 435, "Δ pp", 8.5, ink, True, "right")
        a = self.ax(167, 454, 327, 165, grid_axis="x")
        a.set(xlim=(45, 65), ylim=(6.5, -0.5), yticks=[], xticks=[45, 50, 55, 60, 65])
        a.axvline(50, color=sub, ls=":")
        for i, s in enumerate(TASKS):
            r = self.row(
                "Study contrasts",
                dataset=KEYS[s],
                contrast="peers",
                reference="previous",
            )
            y = 454 + (i + 0.5) * 165 / 7
            self.text(L, y, self.site(s), 9)
            self.text(R, y, self.f(r.estimate, 2, True), 9, ink, True, "right")
            a.plot([r.reference_bacc, r.bacc], [i, i], lw=1.3, color="#99AFB8")
            for z, c in [(r.reference_bacc, sub), (r.bacc, teal)]:
                a.plot(z, i, "o", ms=6.5, mec="white", mew=0.5, color=c)
        self.para(
            657,
            t(
                "The personal model used six examples. Each donor contributed six, so the group had more labelled trials. These scores are descriptive. The archive supplies no adjusted test for this comparison.",
                "O treino pessoal usou seis exemplos. Cada doador contribuiu com seis. O grupo teve mais tentativas de classe conhecida. A comparação é descritiva. A exportação não fornece teste ajustado para este painel.",
            ),
        )
        r = self.evidence("All donors", "Stieger")
        self.finish(
            t(
                f"In a separate comparison, mixing logistic weights (75% personal and 25% OpenBMI) changed Stieger accuracy by {self.f(r.estimate, 2, True)} pp (95% CI {self.f(r.lo)} to {self.f(r.hi)}, Holm p = {self.prob(r.p_holm)}). The average effect is small.",
                f"Em outro teste, combinar os pesos da regressão logística (75% pessoais e 25% do OpenBMI) mudou a BACC no Stieger em {self.f(r.estimate, 2, True)} pp (IC 95% de {self.f(r.lo)} a {self.f(r.hi)}, p de Holm = {self.prob(r.p_holm)}). O efeito médio é pequeno.",
            ),
            "Axes   /   Study contrasts   /   Alignment   /   Evidence links Q6",
        )

    def profiles(self):
        t = self.tr
        self.start(
            "Q7",
            t(
                "Does selecting a reference improve control?",
                "Selecionar uma referência melhora o controle?",
            ),
            t(
                "We ranked each participant by BACC and beta lateralization in session 1. The selected group was in the top quarter of the summed ranks, with BACC above 50% and positive lateralization. This exploratory definition cannot verify expert behavior.",
                "Ordenamos as pessoas pela BACC e pela lateralização beta na sessão 1. Selecionamos o quarto superior da soma das posições, exigindo BACC acima de 50% e lateralização positiva. Esse critério exploratório não comprova habilidade motora.",
            ),
        )
        self.section(
            149,
            t(
                "Later performance by initial profile",
                "Desempenho posterior por perfil inicial",
            ),
        )
        rows = []
        for k, s, metric in [
            (
                t("Stieger · valid hits", "Stieger · acertos válidos"),
                "stieger",
                "cursor_pct",
            ),
            (
                t("Stieger · all attempts", "Stieger · total de tentativas"),
                "stieger",
                "hits_all_pct",
            ),
            ("Stieger · BACC", "stieger", "split_bacc"),
            ("OpenBMI · BACC", "openbmi", "split_bacc"),
        ]:
            r = self.row("Profiles", dataset=s, metric=metric)
            rows.append(
                [
                    k,
                    self.f(r.selected, 1),
                    self.f(r.others, 1),
                    self.f(r.difference, 2, True),
                    f"[{self.f(r.lo, 1)}   {self.f(r.hi, 1)}]",
                    self.prob(r.p_holm),
                ]
            )
        self.table(
            179,
            [L, 255, 325, 391, 506, R],
            [
                t("Outcome", "Medida"),
                t("Selected %", "Grupo %"),
                t("Others %", "Demais %"),
                "Δ pp",
                t("95% CI", "IC 95%"),
                "p Holm",
            ],
            rows,
            23,
        )
        a, b = [
            self.row("Profile counts", dataset=s, group="BACC alone")
            for s in ("stieger", "openbmi")
        ]
        self.para(
            303,
            t(
                f"BACC alone selected {a.overlap}/{a.n} of the same people in Stieger and {b.overlap}/{b.n} in OpenBMI. Comparing these groups describes an initial performance profile. The effect of using that group as a donor requires a different comparison.",
                f"Apenas pela BACC, seriam selecionadas {a.overlap}/{a.n} das mesmas pessoas no Stieger e {b.overlap}/{b.n} no OpenBMI. A diferença entre os grupos descreve um perfil inicial. Para avaliar o benefício de usar o grupo como referência, é preciso comparar os modelos.",
            ),
        )
        self.section(
            366,
            t(
                "Stieger  ·  change after using the reference",
                "Stieger  ·  mudança ao usar a referência",
            ),
        )
        items = [
            (
                t("Selected vs all donors", "Selecionados vs. todos"),
                self.evidence("Selection gain", "Stieger"),
            ),
            (
                t("Full rotation vs centering", "Rotação vs. centragem"),
                self.evidence("Full rotation", "Stieger"),
            ),
            (
                t("Selected vs peer rotation", "Rotação vs. outros pares"),
                self.evidence("Selected vs peers", "Stieger"),
            ),
            (
                t("Difference by recipient profile", "Diferença por perfil de destino"),
                self.evidence("Interaction", "Stieger"),
            ),
        ]
        self.forest(397, items, (-7, 2), 27)
        self.para(
            561,
            t(
                "Row 1 changes only the donor pool in the 75/25 mixture. Rows 2–3 use 16 labelled trials to rotate all 28 coordinates toward the top quarter of peers by BACC and first-half beta, versus centering or rotation toward all peers.",
                "A primeira linha troca os doadores da mistura 75/25. As duas seguintes usam 16 tentativas de classe conhecida e rotação das 28 coordenadas rumo ao quarto superior de pares por BACC e beta da primeira metade. Comparamos com centragem e com rotação rumo a todos os pares.",
            ),
            lines=4,
        )
        h = self.row("Profile interaction", method="selected_all")
        self.para(
            638,
            t(
                f"The final row compares the selection gain for {h.n_positive} recipients with BACC above 50%, positive beta lateralization and positive cosine at S5 against {h.n_other} others. This interaction concerns donor selection only.",
                f"A última linha compara o ganho da seleção em {h.n_positive} pessoas com BACC acima de 50%, lateralização beta e cosseno positivos na S5 com o ganho nas outras {h.n_other}. Essa interação se refere à seleção dos doadores.",
            ),
        )
        v = self.evidence("Selection gain", "Stieger")
        self.finish(
            t(
                f"Selecting donors changed the mean by {self.f(v.estimate, 2, True)} pp. The interval is far below a 10 pp gain. A high-scoring group can be identified without demonstrating that its representation improves another person’s control.",
                f"Selecionar os doadores mudou a média em {self.f(v.estimate, 2, True)} pp. O intervalo ficou bem abaixo de um ganho de 10 pp. Identificar um grupo com bom desempenho não demonstrou que sua representação melhora o controle de outra pessoa.",
            ),
            "Profiles   /   Profile counts   /   Profile interaction   /   Alignment   /   Evidence links Q7",
        )

    def protocol(self):
        t = self.tr
        self.start(
            "Q8",
            t(
                "What should we test in a new recording?",
                "O que testar em uma nova coleta?",
            ),
            t(
                "We separated the effect of shifting a one-second window from the effect of increasing its length. In Stieger S5 the cue appears at 0 s and feedback starts at 2 s. Donor directions use beta covariance and a 16-trial centering period.",
                "Separamos o efeito de deslocar uma janela de 1 s do efeito de aumentar sua duração. No Stieger S5, a pista aparece em 0 s e o feedback começa em 2 s. Usamos direções de outros participantes, covariância beta e 16 tentativas para centragem.",
            ),
        )
        self.section(
            147,
            t(
                "Hand decoding relative to the cue  ·  Stieger",
                "Classificação de mãos em relação à pista  ·  Stieger",
            ),
        )
        g = self.t["Windows"].query("task=='LR'")
        a = self.ax(61, 191, 342, 155, grid_axis="x")
        a.set(
            xlim=(-1.6, 2.1),
            ylim=(len(g) - 0.5, -0.5),
            yticks=[],
            xticks=[-1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2],
        )
        a.axvline(0, color=sub, lw=0.9)
        self.text(
            61, 172, t("Seconds from cue", "Segundos desde a pista"), 8.3, sub, True
        )
        self.text(466, 172, "BACC %", 8.3, sub, True, "right")
        self.text(R, 172, t("95% CI", "IC 95%"), 8.3, sub, True, "right")
        for i, r in enumerate(g.itertuples()):
            x, y = [int(z) / 1000 for z in r.window_ms.split(" to ")]
            a.barh(
                i,
                y - x,
                left=x,
                height=0.59,
                color=sub if x < 0 else blue if y - x == 1 else teal,
            )
            b = 191 + (i + 0.5) * 155 / len(g)
            self.text(466, b, self.f(r.estimate), 8.9, ink, False, "right")
            self.text(
                R,
                b,
                f"[{self.f(r.lo, 1)}   {self.f(r.hi, 1)}]",
                8.9,
                ink,
                False,
                "right",
            )
        self.forest(
            389,
            [
                (title, self.evidence(k, "Stieger"))
                for title, k in [
                    (t("1 s, shift 0.5 s later", "1 s, deslocar 0,5 s"), "Timing"),
                    (t("1 → 1.5 s, end fixed", "1 → 1,5 s, mesmo fim"), "Duration"),
                    (
                        t("1 → 1.5 s, start fixed", "1 → 1,5 s, mesmo início"),
                        "Longer and later",
                    ),
                ]
            ],
            (-1, 6),
            23,
        )
        r = [
            self.row(
                "Study contrasts", dataset="mi12_BarTrn1", family="timing", contrast=k
            )
            for k in ("start0", "start500", "cue")
        ]
        pre, post = [
            50
            + self.row(
                "Sequence control",
                dataset="stieger",
                contrast="balanced_" + key + "_minus_chance",
            ).estimate
            for key in ["pre", "post"]
        ]
        self.para(
            501,
            t(
                f"Stieger, balancing block and preceding hand (1.5 s) gave {self.f(pre)}% before the cue and {self.f(post)}% after. MI-12 bar power at 0, 250 and 500 ms from 781 reached {self.f(r[0].bacc)}%, {self.f(r[0].reference_bacc)}% and {self.f(r[1].bacc)}% BACC. All lasted 1 s.",
                f"No Stieger, ao equilibrar série e mão anterior (1,5 s), obtivemos {self.f(pre)}% antes e {self.f(post)}% após a pista. No MI-12 com barra, janelas de 1 s a partir de 0, 250 e 500 ms do evento 781 atingiram {self.f(r[0].bacc)}%, {self.f(r[0].reference_bacc)}% e {self.f(r[1].bacc)}% de BACC pela potência.",
            ),
        )
        self.section(
            571,
            t(
                "Activation and experimental controls",
                "Ativação e controles experimentais",
            ),
        )
        u = self.row("Rest", source=3, target=5)
        self.para(
            599,
            t(
                f"Stieger S3 → S5, both hands versus instructed rest. BACC was {self.f(u.estimate)}%, with {int(u.both_above_50)}/{int(u.n)} people above 50% on both classes. The visual cues differed. In a continuous test, record false activations per minute and detection delay.",
                f"Stieger S3 → S5, imagética das duas mãos contra repouso instruído. BACC de {self.f(u.estimate)}%, com {int(u.both_above_50)}/{int(u.n)} pessoas acima de 50% nas duas classes. As pistas visuais diferiam. Em teste contínuo, medir ativações falsas por minuto e atraso.",
            ),
        )
        v, w = [
            self.row(
                "Order and physiology",
                task="BarTrn1",
                family="Position",
                contrast=k + " rule vs 50",
            )
            for k in ["Intact", "All retained"]
        ]
        self.para(
            663,
            t(
                f"In MI-12, an order-only rule reached {self.f(v.estimate)}% in {int(v.blocks)} bar blocks with intact counts and {self.f(w.estimate)}% across {int(w.blocks)} blocks. This tests the sequence. It does not show that participants learned it.",
                f"No MI-12, a ordem das tentativas, sem EEG, permitiu {self.f(v.estimate)}% em {int(v.blocks)} blocos com barra e contagem íntegra e {self.f(w.estimate)}% em {int(w.blocks)} blocos. Isso identifica uma pista na sequência, sem provar que as pessoas a aprenderam.",
            ),
        )
        self.finish(
            t(
                "For a prospective test, counterbalance order, match visual input, log actual feedback onset and collect muscle and eye channels. Verify gain and channel maps. No session count or online performance target has been validated.",
                "Na próxima coleta, equilibrar a sequência, igualar os estímulos visuais, marcar o início real do feedback e registrar sinais musculares e oculares. Conferir ganho e eletrodos. Ainda não há base para prescrever um número de sessões.",
            ),
            "Windows  /  Window changes  /  Sequence control  /  Study contrasts  /  Rest  /  Order and physiology  /  Evidence links Q8",
        )

    def methods(self):
        t = self.tr
        self.start(
            "Q9",
            t(
                "Which training choices improve decoding?",
                "Quais escolhas de treino ajudam a decodificar?",
            ),
            t(
                "We varied the number of training trials, then compared classifiers and pretrained weights on matched test trials. Differences in pp are the first method minus its comparator. Training costs differ between rows.",
                "Variamos o número de tentativas de treino e comparamos classificadores e pesos pré-treinados. Cada comparação usa as mesmas tentativas de teste para os dois métodos. A diferença em pp é o primeiro método menos o segundo. O custo de treino muda entre linhas.",
            ),
        )
        self.section(
            149,
            t(
                "Additional calibration and pretraining  ·  change in BACC",
                "Calibração e pré-treino  ·  mudança de BACC",
            ),
        )
        rows = []
        for s in TASKS:
            a = self.row("Calibration", dataset=KEYS[s])
            b = self.evidence("CBraMod pretraining", s)
            rows.append(
                [
                    self.site(s),
                    self.f(a.train_n, 0),
                    self.f(a.reference_bacc, 1),
                    self.f(a.estimate, 2, True),
                    self.prob(a.p_holm),
                    self.f(b.estimate, 2, True),
                    self.prob(b.p_holm),
                ]
            )
        self.table(
            177,
            [L, 158, 234, 305, 375, 498, R],
            [
                t("Dataset", "Base"),
                t("Trials", "Treino"),
                t("At 6 (%)", "Com 6 (%)"),
                t("Δ OAS", "Δ OAS"),
                "p Holm",
                "Δ CBraMod",
                "p Holm",
            ],
            rows,
        )
        oas = self.evidence("More calibration", LEG[1])
        cb = self.evidence("CBraMod pretraining", LEG[1])
        self.para(
            351,
            t(
                f"Trials is the median enlarged calibration size. OAS uses balanced extra examples versus six. Frozen CBraMod compares pretrained with random weights and a logistic readout. For the bar task, {int(oas.visits)} vs {int(cb.visits)} blocks qualified.",
                f"Treino é o tamanho mediano da calibração ampliada. OAS compara esse treino com seis exemplos. CBraMod compara pesos pré-treinados e aleatórios com extrator fixo e regressão logística. Na barra, foram {int(oas.visits)} e {int(cb.visits)} blocos, respectivamente.",
            ),
        )
        self.section(
            407,
            t(
                "MI-12 bar  ·  model minus comparator",
                "MI-12 com barra  ·  modelo menos referência",
            ),
        )
        power = t("power", "potência")
        items = [
            ("SVM RBF / " + power, "svm"),
            ("LDA / " + power, "lda"),
            ("OAS / " + power, "oas"),
            ("EEGNeX / OAS¹", "eegnex"),
            ("EEGConformer / OAS¹", "conformer"),
        ]
        for size in ["xtiny", "tiny", "small", "base"]:
            items.append(
                ("UBM " + size.title() + t(" / random", " / aleatório"), "UBM " + size)
            )
        self.forest(
            437,
            [(name, self.evidence(key, LEG[1])) for name, key in items],
            (-10, 6),
            20,
        )
        self.para(
            664,
            t(
                "¹ Pooled training across visits. EEGNeX and EEGConformer used AdamW, 12 epochs, three seeds. UBM compares pretrained with random encoders from training to bar on the same date. Its archived training pool can contain subsequently excluded blocks.",
                "¹ Treino em várias visitas. EEGNeX e EEGConformer usaram AdamW, 12 épocas e três sementes. UBM compara pesos pré-treinados e aleatórios do treino para a barra na mesma data. O treino antigo pode incluir blocos excluídos posteriormente.",
            ),
            size=9,
        )
        a = self.evidence("CBraMod vs power", "Stieger")
        b = self.evidence("CBraMod pretraining", "Stieger")
        self.finish(
            t(
                f"In Stieger CBraMod changed accuracy by {self.f(a.estimate, 2, True)} pp versus power but by {self.f(b.estimate, 2, True)} pp versus the same randomly initialized architecture (Holm p = {self.prob(b.p_holm)}). The comparison with power cannot isolate pretraining.",
                f"No Stieger, o CBraMod mudou a acurácia em {self.f(a.estimate, 2, True)} pp em relação à potência e em {self.f(b.estimate, 2, True)} pp em relação à mesma arquitetura com pesos aleatórios (p de Holm = {self.prob(b.p_holm)}). Comparar com potência não isola o pré-treino.",
            ),
            "Calibration   /   Study contrasts   /   Models   /   Evidence links Q9",
        )

    def diagnostic(self):
        t = self.tr
        self.start(
            "Q1   /   PCA",
            t("Local training spectra", "Espectros locais de treino"),
            t(
                "Additional calculation on early trials. We used trace-normalized 8–30 Hz OAS matrices, mapped them to the tangent space at the identity and centered each feature before PCA. Averaging used equal weights per visit within a person and then per person.",
                "Cálculo adicional nas tentativas iniciais. Normalizamos as matrizes OAS de 8–30 Hz pelo traço, projetamos no espaço tangente na identidade e centramos as características antes da PCA. A média dá peso igual às visitas de cada pessoa e depois às pessoas.",
            ),
        )
        g = self.t["Diagnostic PCA"]
        for i, (s, v) in enumerate(g.groupby("dataset")):
            x = 65 + 270 * (i % 2)
            y = 179 + 105 * (i // 2)
            k = int(v[v.mean_pct >= 90].k.min())
            self.text(
                x,
                y - 13,
                self.site(s) + f"   ·   n = {v.people.iloc[0]}",
                8.7,
                ink,
                True,
            )
            self.text(x + 213, y - 13, f"90%    k = {k}", 8.5, teal, True, "right")
            a = self.ax(x, y, 213, 62)
            a.set(
                ylim=(0, 102),
                xlim=(1, len(v)),
                yticks=[0, 50, 90],
                xticks=[1, len(v) // 2, len(v)],
            )
            a.fill_between(v.k, v.q25_pct, v.q75_pct, color=teal, alpha=0.17)
            a.plot(v.k, v.mean_pct, color=teal, lw=1.5)
        self.para(
            694,
            t(
                "Horizontal axis = components. Vertical axis = cumulative variance (%). Shading shows the central 50% across people.",
                "Eixo horizontal em componentes e vertical em variância acumulada (%). Faixa central de 50% entre pessoas.",
            ),
        )
        self.finish(
            t(
                "An early block with m observations has rank at most m − 1 after centering. Compare trial counts and channels before interpreting a rapid rise as compression of motor information.",
                "Um bloco inicial com m observações tem posto máximo m − 1 após a centragem. Conferir tentativas e canais antes de interpretar uma subida rápida como concentração de informação motora.",
            ),
            "Diagnostic PCA   /   variance.csv",
        )


def render(tables, doc, folder):
    (folder / "figures").mkdir(exist_ok=True)
    settings = {
        "font.family": "DejaVu Sans",
        "svg.fonttype": "none",
        "svg.hashsalt": "MI9",
        "pdf.fonttype": 42,
        "axes.unicode_minus": True,
    }
    with mpl.rc_context(settings):
        for lang in ["PT", "EN"]:
            with PdfPages(
                folder / f"Study-{lang}.pdf",
                metadata={"Title": "Motor imagery · " + doc["analysis_id"][:12]},
            ) as pdf:
                r = Pages(tables, doc, folder, lang, pdf)
                r.overview()
                r.dimensions()
                if "Diagnostic PCA" in tables:
                    r.diagnostic()
                r.replication()
                r.physiology()
                r.performance()
                r.leg_visits()
                r.sessions()
                r.people()
                r.profiles()
                r.protocol()
                r.methods()
                if "W Comparisons" in tables:
                    from window_report import window_pages

                    with PdfPages(folder / f"Windows-{lang}.pdf") as supplement:
                        r.supplement = supplement
                        window_pages(r)
