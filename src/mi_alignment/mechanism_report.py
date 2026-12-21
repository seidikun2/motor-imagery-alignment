"""Compact participant-level reports for three exploratory transfer questions."""

import numpy as np

from . import mechanism_figures, mechanisms
from . import mechanism_stats as stats
from .report import csv_bytes, read_csv


def protocol():
    return {
        "primary_contrasts": stats.PRIMARY,
        "secondary_contrasts": stats.SECONDARY,
        "source_forecast": "S3 runs 1-3 train, 4-6 after 16 unlabeled trials",
        "target_labels_for_calibration": False,
        "bank_hz": mechanisms.BANDS,
        "bank_features": mechanisms.BANK,
        "regions": mechanisms.REGIONS,
        "alignment_budgets": [mechanisms.K, 32],
        "shape": "OAS CORAL in S3 PCA16",
    }


def validate_tables(archive, manifest):
    people = set(manifest["participants"])
    for name in ("forecast", "paired"):
        rows = read_csv(archive, name + ".csv")
        if len(rows) != len(people) or {r["participant"] for r in rows} != people:
            raise ValueError("Incomplete source forecasts or participant contrasts.")
    tests = read_csv(archive, "statistics.csv")
    for family, names in (("primary", stats.PRIMARY), ("secondary", stats.SECONDARY)):
        if tuple(r["contrast"] for r in tests if r["family"] == family) != names:
            raise ValueError("Missing mechanism tests.")
    for table, field, expected in [
        ("alignment", "method", {"raw", "translation", "threshold"}),
        (
            "ablations",
            "representation",
            {"erd_central_both", "erd_posterior_both", *mechanisms.BANK},
        ),
    ]:
        rows = read_csv(archive, table + ".csv")
        for pid in people:
            found = {
                r[field]
                for r in rows
                if r["participant"] == pid
                and r["first_trial"] == "17"
                and r.get("model", "logistic16") == "logistic16"
            }
            if not expected.issubset(found):
                raise ValueError("Missing S5 comparison.")


def _summary(rows, tests, simulated):
    name = (
        "SIMULAÇÃO · sinais artificiais"
        if simulated
        else "Stieger 2021 · imagética horizontal"
    )
    lines = [
        f"# {name} · S3 → S5",
        "",
        f"{len(rows)} participantes processados. Confira as ausências e falhas em manifest.json.",
        "Este relatório é exploratório. As sessões a partir de S7 permanecem reservadas.",
        "",
        "## Figura principal",
        "",
        "| Contraste | n | Estimativa | IC 95% | p de Holm |",
        "|---|---:|---:|---:|---:|",
    ]

    def fmt(x, k=2):
        if x is None:
            return "—"
        value = 0.0 if abs(x) < 0.5 * 10 ** (-k) else x
        return f"{value:.{k}f}".replace(".", ",").replace("-", "−")

    labels = [
        "A · BACC de S3 × BACC alinhada de S5 (ρ)",
        "B · ERD/ERS central − posterior (pp)",
        "C · CORAL − translação (pp)",
    ]
    for label, r in zip(labels, tests[:3], strict=True):
        ci = "—" if r["lo"] is None else f"{fmt(r['lo'])} a {fmt(r['hi'])}"
        lines.append(
            f"| {label} | {r['n']} | {fmt(r['estimate'])} | {ci} | {fmt(r['p_holm'], 5)} |"
        )

    def average(key):
        v = [r[key] for r in rows if r.get(key) is not None]
        return fmt(np.mean(v)) if v else "—"

    complete = [r["coral_increment"] for r in rows if r["coral_increment"] is not None]
    better = sum(x > 1e-10 for x in complete)
    worse = sum(x < -1e-10 for x in complete)
    tied = len(complete) - better - worse
    lines.extend(
        [
            "",
            f"Com logística PCA16, a BACC média em S5 passou de {average('raw_pct')}% sem ajuste para {average('target_pct')}% com translação.",
            "",
            f"A previsão individual feita em S3 teve erro absoluto médio de {average('abs_error_pp')} pp. Usar a média de S3 das demais pessoas como previsão resultou em erro de {average('peers_abs_error_pp')} pp.",
            "",
            f"Em {len(complete)} comparações com a translação, CORAL melhorou a BACC em {better}, piorou em {worse} e empatou em {tied}.",
            "",
            f"Na logística PCA16, ajustar apenas o limiar mudou a BACC em {average('threshold_gain')} pp frente ao modelo original. No SVM-RBF, a diferença entre translação e ajuste de limiar foi de {average('rbf_beyond_threshold')} pp.",
            "",
            """A. A previsão é a própria acurácia balanceada (BACC) obtida na segunda metade
de S3 por um modelo ajustado na primeira. O teste de Spearman avalia a ordem
das pessoas. O erro absoluto avalia a precisão em pontos percentuais (pp).
O cosseno compara os vetores direita menos esquerda das duas metades de S3.
L é a lateralização central em dB, ipsilateral menos contralateral.
Em source, ganho significa BACC com translação menos BACC sem ajuste em S5.

B. Comparamos classificadores que recebem apenas as mudanças de potência
em C3/C4 ou em O1/O2. O contraste principal usa mu e beta, com base de
−1,5 a −0,5 s. B2 usa −1 a 0 s. A janela ativa vai de 0,75 a 1,75 s.
Em features cada diferença compara dois modelos reajustados em S3. Uma
queda ao retirar sinais sugere contribuição para a tarefa, sem identificar
a origem neural. Os controles incluem as bandas de frequência, a retirada
de pares de canais e o acréscimo das correlações entre canais às potências.

C. Comparamos nas mesmas tentativas de S5 a translação da média e o
alinhamento adicional das covariâncias (CORAL). Cada barra é uma pessoa.
A linha tracejada indica a média. Em alignment, o ajuste do limiar desloca
a pontuação por uma constante. Na logística, isso equivale à translação.
O arquivo checks.csv audita a equivalência. AUC mede a ordenação dos escores.
Na análise principal, calibramos com as primeiras 16 tentativas de S5 e
avaliamos a partir da 17ª. Nas comparações com 32 tentativas de calibração,
ambos os modelos são avaliados a partir da 33ª. Nenhum ajuste usa rótulos de S5.

O losango identifica um dos três testes principais. Os oito testes
secundários formam outra família. Os valores de p são bilaterais, ajustados
por Holm dentro de cada família. Um traço indica ausência de teste ou
estimativa. Os intervalos de 95% são pontuais por bootstrap de participantes.
Consulte statistics.csv para os testes e descrições, cohort.csv para os
valores absolutos e paired.csv para os resultados individuais.
O protocolo completo está em docs/mechanisms.md no repositório.""",
        ]
    )
    return ("\n".join(lines) + "\n").encode()


def summarize(tables, simulated):
    rows = stats.paired(tables)
    tests = stats.contrasts(rows)
    files = {k + ".csv": csv_bytes(v) for k, v in tables.items()}
    files.update(
        {
            "paired.csv": csv_bytes(rows),
            "statistics.csv": csv_bytes(tests),
            "cohort.csv": csv_bytes(list(stats.groups(tables))),
            "README.md": _summary(rows, tests, simulated),
        }
    )
    files.update(mechanism_figures.figures(rows, tests, simulated))
    return files
