"""Portable site-level comparisons. No trial arrays, input paths or fitted weights."""

import hashlib
import json
import zipfile

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure

from .. import replay_figures as fig
from ..report import csv_bytes, publish, read_csv
from . import PROTOCOL, inference, readers

NAMES = {
    "stieger": "Stieger S3 → S5",
    "stieger_validation": "Stieger S5 → S7–11",
    "openbmi": "OpenBMI",
    "bnci2a": "BCI IV 2a",
    "bnci2b": "2b sem feedback",
    "bnci2b_feedback": "2b com feedback",
    "ma2022": "Ma2022",
}
LABELS = [
    "Banco − sem beta (pp)",
    "Beta em C3/C4 × BACC (ρ)",
    "Translação − original (pp)",
]


def _interval(r):
    if not r or r["estimate"] is None:
        return "—"
    val = fig._num(r["estimate"])
    if r["lo"] is not None:
        val += f" [{fig._num(r['lo'])}, {fig._num(r['hi'])}]"
    return val


def figures(stats, partial):
    sites = [key for key in inference.ORDER if any(r["dataset"] == key for r in stats)]
    if not sites:
        return {}
    with rc_context(fig.STYLE):
        height = 1.35 + 0.65 * len(sites)
        canvas = Figure(figsize=(10.8, height))
        for j, key in enumerate(inference.EFFECTS):
            x = 0.14 + j * 0.29
            ax = canvas.add_axes([x, 0.40 / height, 0.255, 0.65 * len(sites) / height])
            fig._axis_style(ax)
            ax.axvline(0, color=fig.GREY, ls=(0, (3, 3)), lw=0.8, zorder=0)
            ax.set_yticks(range(len(sites)), [NAMES[s] if not j else "" for s in sites])
            ax.set_ylim(len(sites) - 0.46, -0.54)
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0, pad=8)
            canvas.text(
                x,
                1 - 0.6 / height,
                "ABC"[j] + "    " + LABELS[j],
                weight="bold",
                fontsize=9.8,
            )
            for i, site in enumerate(sites):
                r = next(
                    (v for v in stats if v["contrast"] == key and v["dataset"] == site),
                    None,
                )
                if i:
                    ax.axhline(i - 0.50, color="#d9e3e7", lw=0.5)
                if r and r["estimate"] is not None:
                    color = (
                        fig.GREEN
                        if r["family"] == "external"
                        else fig.BLUE
                        if site in ("stieger", inference.TEMPORAL)
                        else "#607883"
                    )
                    if r["lo"] is not None:
                        ax.hlines(i - 0.18, r["lo"], r["hi"], color=color, lw=2)
                    ax.plot(
                        r["estimate"],
                        i - 0.18,
                        "D"
                        if r["family"] == "external"
                        else "s"
                        if r["family"] == "temporal"
                        else "o",
                        color=color,
                        ms=5.1,
                        mec="white",
                        mew=0.45,
                    )
                tail = "" if not r else f"    n = {r['n']}"
                if r and r["p_holm"] is not None:
                    tail += f"   $p_H$ {fig._p(r['p_holm'])}"
                ax.text(
                    0.5,
                    i + 0.17,
                    _interval(r) + tail,
                    ha="center",
                    va="center",
                    fontsize=7.6,
                    bbox={"facecolor": "white", "pad": 0.5, "edgecolor": "none"},
                    transform=ax.get_yaxis_transform(),
                )
            if key == "beta_performance":
                ax.set_xlim(-1.05, 1.05)
            else:
                ax.margins(x=0.12)
        canvas.text(
            0.012,
            1 - 0.23 / height,
            "SÍNTESE PARCIAL" if partial else "EEG   /   IMAGÉTICA DAS MÃOS",
            color=fig.ORANGE if partial else fig.INK,
            weight="bold",
        )
        canvas.text(
            0.976,
            1 - 0.23 / height,
            "IC 95%    ·    losango = externa    ·    quadrado = temporal    ·    círculo = descritivo"
            if inference.TEMPORAL in sites
            else "IC 95%    ·    losango = externa    ·    círculo = descritivo",
            ha="right",
        )
        return fig.export(canvas, "figures/comparison", False)


def _summary(tables, manifest):
    lines = ["# Imagética das mãos · Replicação entre bases", ""]
    if manifest["partial"]:
        lines += [
            "**Execução parcial.** Confira coverage.csv e failures em manifest.json antes de interpretar os resultados.",
            "",
        ]
    if manifest["history_only"]:
        lines += [
            "**Somente relatórios históricos do Stieger. A replicação externa está pendente.**",
            "",
        ]
    lines += [
        "## Contrastes por base",
        "",
        "| Base | Medida | n | Estimativa [IC 95%] | p de Holm |",
        "|---|---|---:|---:|---:|",
    ]
    for row in tables["statistics"]:
        if row["contrast"] not in inference.EFFECTS:
            continue
        label = LABELS[inference.EFFECTS.index(row["contrast"])]
        p = fig._p(row["p_holm"]).removeprefix("= ")
        lines.append(
            f"| {NAMES[row['dataset']]} | {label} | {row['n']} | {_interval(row)} | {p} |"
        )
    lines += [
        "",
        "A compara a BACC do banco completo e a do banco sem beta, após calibração. B relaciona a lateralização central de beta na sessão de treino à BACC de banda larga nas visitas de teste. C compara a BACC com e sem translação. A regressão logística permite obter as mesmas decisões ajustando o limiar.",
        "",
        "Os intervalos são pontuais, por participante. Os seis testes planejados de OpenBMI e BCI IV 2a formam uma família de Holm. Stieger S3 e S5 orientaram as hipóteses. As estimativas dessa etapa e das bases complementares são descritivas. Um traço indica indisponibilidade. Não há média geral entre protocolos.",
        "",
        "A BACC mede a identificação da mão instruída. O controle do cursor é avaliado separadamente.",
    ]
    if "bnci2a" in manifest["public_sites"]:
        lines += [
            "",
            "Em 2a, a calibração inclui as quatro classes e a avaliação binária é condicional aos alvos de mão.",
        ]
    if "bnci2b" in manifest["public_sites"]:
        lines += [
            "",
            "Em 2b, as condições com e sem feedback estão separadas. A presença de feedback coincide com a ordem das sessões.",
        ]
    if any(r["dataset"] == "ma2022" for r in tables["performance"]):
        lines += ["", "O Ma2022 é offline, sem linha de base para ERD/ERS."]
    if tables["performance"]:
        lines += [
            "",
            "## Identificação da mão (%)",
            "",
            "| Base | BACC original | BACC calibrada | AUC calibrada | Acerto direita | Acerto esquerda |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for site in inference.ORDER:
            arm = {
                r["method"]: r
                for r in tables["performance"]
                if r["dataset"] == site and r["model"] == "broad"
            }
            if "translation" in arm:
                v = arm["translation"]
                numbers = [
                    arm["raw"]["bacc"],
                    v["bacc"],
                    v["auc"],
                    v["right"],
                    v["left"],
                ]
                lines.append(
                    "| "
                    + NAMES[site]
                    + " | "
                    + " | ".join(fig._num(x) for x in numbers)
                    + " |"
                )
        lines += [
            "",
            "Médias por pessoa do modelo de banda larga nas mesmas tentativas de teste. A translação ajusta o limiar e preserva a ordenação dos escores dentro de cada visita.",
        ]
    if manifest["temporal_validation"]:
        lines += [
            "",
            "## Validação temporal do Stieger",
            "",
            "O modelo de S5 permanece fixo para S7–S11. Cada sessão tem sua própria calibração sem rótulos. A média por pessoa usa todas as sessões disponíveis. A, B e C formam uma família de Holm separada. Trata-se de seguimento das mesmas pessoas.",
            "",
            "As correlações descritivas abaixo comparam mudanças desde S5 na lateralização central dos três primeiros blocos e no acerto do cursor dos três últimos. Cada pessoa contribui com um par de mudanças médias.",
            "",
        ]
        for r in tables["statistics"]:
            if r["contrast"].startswith("delta_"):
                lines.append(f"- {r['contrast']} · ρ = {_interval(r)} · n = {r['n']}")
    if any(r["trained_on"] != r["dataset"] for r in tables["transfer_statistics"]):
        lines += [
            "",
            "## Transferência de um modelo entre bases",
            "",
            "| Treino → teste | n | BACC − 50% [IC 95%] | p de Holm |",
            "|---|---:|---:|---:|",
        ]
        for r in tables["transfer_statistics"]:
            if (
                r["contrast"] == "external_minus_chance"
                and r["trained_on"] != r["dataset"]
            ):
                p = fig._p(r["p_holm"]).removeprefix("= ")
                lines.append(
                    f"| {NAMES[r['trained_on']]} → {NAMES[r['dataset']]} | {r['n']} | {_interval(r)} | {p} |"
                )
        lines += [
            "",
            "O eixo beta usa sete sensores comuns e exclui a base de destino do ajuste supervisionado. Só as 16 primeiras tentativas do destino calibram a referência sem rótulos. A inferência é condicional ao modelo treinado. As duas direções entre OpenBMI e 2a formam outra família de Holm. Em transfer.csv também há modelos individuais, combinações e exclusão de cada participante do treino coletivo na própria base.",
        ]
    if tables["stieger/longitudinal"]:
        lines += [
            "",
            "## Stieger · S1 a S5",
            "",
            "| Desfecho | Preditor | Pessoas | Visitas | Coeficiente [IC 95%] |",
            "|---|---|---:|---:|---:|",
        ]
        for r in tables["stieger/longitudinal"]:
            lines.append(
                f"| {r['outcome']} | {r['predictor']} | {r['n']} | {r['visits']} | {_interval(r)} |"
            )
        lines += [
            "",
            "Modelos exploratórios com intercepto aleatório por pessoa, estimados por REML. A inclinação por sessão usa a numeração original. Os preditores de lateralização são centrados na pessoa, com ajuste pela média pessoal e pela sessão. As variáveis de potência de overnight usam log natural sem linha de base. Os intervalos de Wald são aproximados. Não se pode atribuir a tendência ao treino.",
        ]
    lines += ["", "## Auditoria", ""]
    for k, item in manifest["history"].items():
        lines.append(
            f"- {k}.zip · {item['n']} participantes · importado sem refazer a análise."
        )
    if "mechanisms" not in manifest["history"]:
        lines.append(
            "- Sem mechanisms.zip, os três contrastes históricos S3 → S5 ficam indisponíveis."
        )
    if "transfer" not in manifest["history"]:
        lines.append("- O relatório coletivo nativo do Stieger não foi importado.")
    lines.append(
        "\nConsulte coverage.csv para ausências e manifest.json para as versões e os parâmetros. O protocolo está em docs/replication.md. O MI-12 e a sessão 6 do Stieger ficaram fora da análise."
    )
    if not manifest["temporal_validation"]:
        lines.append("S7 a S11 permanecem reservadas.")
    return "\n".join(lines).encode()


def verify(path):
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read("manifest.json"))
        if (
            meta["protocol"] != PROTOCOL
            or meta["zip_bytes"] != path.stat().st_size
            or set(z.namelist()) != set(meta["checksums"]) | {"manifest.json"}
            or len(z.namelist()) != len(set(z.namelist()))
        ):
            raise ValueError("invalid replication archive")
        for key, digest in meta["checksums"].items():
            if hashlib.sha256(z.read(key)).hexdigest() != digest:
                raise ValueError("checksum mismatch")
        if "paired.csv" in z.namelist():
            pairs = read_csv(z, "paired.csv")
            keys = {
                (r["dataset"], r["participant"], r["source"], r["target"])
                for r in pairs
            }
            if len(keys) != len(pairs):
                raise ValueError("duplicate pair")
            for site, _, source, target in keys:
                if site == inference.TEMPORAL:
                    if (
                        not meta["temporal_validation"]
                        or int(source) != 5
                        or int(target) not in readers.VALIDATION
                    ):
                        raise ValueError("invalid temporal validation pair")
                elif not 1 <= int(source) < int(target) <= 5:
                    raise ValueError("invalid development pair")
            for r in pairs:
                if not np.allclose(
                    [float(r["beta_removed"]), float(r["translation_gain"])],
                    [
                        float(r["bank"]) - float(r["bank_no_beta"]),
                        float(r["target_pct"]) - float(r["raw_pct"]),
                    ],
                    atol=1e-8,
                    rtol=0,
                ):
                    raise ValueError("invalid contrasts")
            people = inference.participants(pairs)
            if len(people) != len(read_csv(z, "participants.csv")):
                raise ValueError("invalid participant counts")
            for r in read_csv(z, "statistics.csv"):
                if r["contrast"] == "beta_removed" and r["estimate"]:
                    values = [
                        a["beta_removed"]
                        for a in people
                        if a["dataset"] == r["dataset"]
                    ]
                    if len(values) != int(r["n"]) or not np.isclose(
                        np.mean(values), float(r["estimate"])
                    ):
                        raise ValueError("inconsistent effect")
    return meta


def save(path, tables, meta, *, replace=False):
    tables["performance"] = inference.performance(tables.get("scores", []))
    tables["participants"] = inference.participants(tables.get("paired", []))
    tables["statistics"] = inference.estimates(tables["participants"])
    tables["transfer_statistics"] = inference.transfer_estimates(
        tables.get("transfer", [])
    )
    tables["stieger/longitudinal"] = inference.longitudinal(
        tables.get("stieger/visits", [])
    )
    files = {f"{k}.csv": csv_bytes(rows) for k, rows in tables.items() if rows}
    files["README.md"] = _summary(tables, meta)
    files.update(figures(tables["statistics"], meta["partial"]))
    meta.update(
        zip_bytes=0,
        checksums={k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
    )
    return publish(path, files, meta, replace, verify)
