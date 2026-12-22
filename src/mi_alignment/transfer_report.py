"""Resumable two-stage training and evaluation. No trial arrays in the ZIP."""

import hashlib
import json
import time
import zipfile
import zlib
from functools import partial

import numpy as np
from scipy.io.matlab import MatReadError
from threadpoolctl import threadpool_limits

from . import checkpoints, replay, replay_stats, stieger, transfer, transfer_stats
from .report import csv_bytes, provenance, publish, read_csv

DAYS = (*transfer.TRAIN, transfer.TEST)
ERRORS = (
    OSError,
    EOFError,
    ValueError,
    TypeError,
    IndexError,
    KeyError,
    AttributeError,
    RuntimeError,
    MatReadError,
    zlib.error,
    np.linalg.LinAlgError,
)


def pid(i):
    return f"P{i:03}"


def inventory(root, n):
    """Donor eligibility is independent of S5 availability."""
    history, targets = {}, []
    for i in range(1, n + 1):
        if root is None:
            present = (1, 3, 5)
        else:
            present = [
                d
                for d in DAYS
                if stieger.session_path(root, i, d, longitudinal=True).is_file()
            ]
        days = [d for d in transfer.TRAIN if d in present]
        if days:
            history[i] = days
        if transfer.TEST in present:
            targets.append(i)
    return history, targets


def verify(path):
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if (
            manifest["mode"] != "transfer"
            or manifest["sessions"] != list(DAYS)
            or manifest["zip_bytes"] != path.stat().st_size
            or set(archive.namelist()) != set(manifest["checksums"]) | {"manifest.json"}
        ):
            raise ValueError("invalid transfer report")
        for name, digest in manifest["checksums"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError("invalid checksum")
        participants = set(manifest["participants"])
        folds = read_csv(archive, "folds.csv")
        if (
            not participants
            or {r["participant"] for r in folds} != participants
            or len(folds) != len(participants)
        ):
            raise ValueError("incomplete folds")
        for row in folds:
            donors = row["donors"].split()
            if (
                not donors
                or row["participant"] in donors
                or len(set(donors)) != int(row["n_donors"])
                or not set(donors) <= set(manifest["sources"])
            ):
                raise ValueError("invalid external template")
        visits = read_csv(archive, "visits.csv")
        if not all(int(r["session"]) in DAYS for r in visits):
            raise ValueError("unexpected session")
        scores = read_csv(archive, "scores.csv")
        shared = [r for r in scores if r["task"] == "LR" and r["method"] == "beta"]
        if (
            len(shared) != len(participants)
            or {r["participant"] for r in shared} != participants
        ):
            raise ValueError("incomplete shared scores")
        tests = read_csv(archive, "statistics.csv")
        expected = list(transfer_stats.PRIMARY) + list(transfer_stats.CONTROLS)
        if [r["contrast"] for r in tests] != expected or int(tests[0]["n"]) != len(
            shared
        ):
            raise ValueError("invalid contrasts")
        if tests[0]["estimate"] and not np.isclose(
            float(tests[0]["estimate"]),
            np.mean([float(r["bacc"]) for r in shared]) - 50,
        ):
            raise ValueError("invalid primary estimate")
    return manifest


def _readme(tests, cohort, rows, simulated, failures):
    title = "SIMULAÇÃO · sinais artificiais" if simulated else "Stieger 2021"
    lines = [f"# {title} · Transferência de beta para S5", ""]
    if failures:
        lines += [
            "**Relatório parcial. Confira failures em manifest.json e repita o comando.**",
            "",
        ]
    lines += [
        (
            "Cada participante tem o mesmo peso. Os modelos aprendem apenas com a tarefa horizontal (LR) até S4. "
            "Cada modelo coletivo exclui todos os registros da pessoa avaliada. As primeiras 16 tentativas de S5 "
            "de cada tarefa calibram o modelo sem rótulos. A avaliação começa na 17ª, antes do feedback."
        ),
        "",
        "## Figura principal",
        "",
        "| Diferença em pontos percentuais | n | Média | IC 95% | p de Holm |",
        "|---|---:|---:|---:|---:|",
    ]

    def fmt(x, d=2):
        return "—" if x is None else f"{x:.{d}f}".replace(".", ",")

    for r in tests[:3]:
        lines.append(
            f"| {transfer_stats.PRIMARY[r['contrast']]} | {r['n']} | {fmt(r['estimate'])} | "
            f"{fmt(r['lo'])} a {fmt(r['hi'])} | {fmt(r['p_holm'], 5)} |"
        )
    lines += [
        "",
        (
            "A e B usam o mesmo eixo coletivo. A tarefa 2D inclui quatro alvos. Todas as tentativas elegíveis entram na sequência, "
            "independentemente do alvo. Avaliamos somente os alvos direita e esquerda depois de fixar as decisões. "
            "C compara a média dos escores coletivo e pessoal com o pessoal sozinho, nas mesmas tentativas de LR."
        ),
        "",
        "| Tarefa | Modelo | n | Tentativas avaliadas | BACC (%) | AUC (%) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    labels = {
        "beta": "Coletivo",
        "personal": "Pessoal",
        "hybrid": "Combinação",
        "s3_pca16": "Referência individual de S3",
    }
    for r in cohort:
        if r["method"] in labels:
            lines.append(
                f"| {r['task']} | {labels[r['method']]} | {r['n']} | {r['trials']} | "
                f"{fmt(r['bacc'])} | {fmt(r['auc'])} |"
            )
    comparison = [
        r["hybrid"] - r["s3_pca16"]
        for r in rows
        if r["s3_pca16"] is not None and r["hybrid"] is not None
    ]
    if comparison:
        lines.extend(
            [
                "",
                (
                    f"Em LR, a combinação menos a referência beta PCA16 de S3 foi de {fmt(np.mean(comparison))} pp "
                    f"nas {len(comparison)} pessoas com ambos os resultados. Essa comparação é descritiva."
                ),
            ]
        )
    lines.append("""
## Figuras e controles

- **primary** apresenta as três comparações. A e B usam a mesma ordem de participantes, definida pela BACC em LR. Em C a ordem segue o ganho individual. A linha tracejada é a média.
- **time** mostra a BACC média ao treinar e avaliar o modelo coletivo em diferentes janelas de beta de um segundo. Os eixos indicam o início das janelas em segundos relativos à pista. As janelas se sobrepõem. O mapa é descritivo.
- **controls** inclui o controle pré-pista, beta versus mu, o efeito do branqueamento antes da translação e o vínculo fisiológico. O último contraste usa o escore coletivo recalculado sem C3/C4/O1/O2. Dentro de cada pessoa, retiramos as médias de cada mão em cada série e correlacionamos o escore com ERD/ERS em beta, C3 − C4 ou O1 − O2. Valores positivos do contraste indicam uma correlação mais positiva no par central.

A BACC é a média dos acertos das duas mãos. Cada porcentagem de AUC mede a ordenação dos escores. A referência individual de S3 é a logística PCA16 da análise anterior na banda beta com translação. Os controles não servem para escolher outro modelo em S5.

Os intervalos principais reamostram participantes e recompõem os modelos coletivos, sempre excluindo todas as cópias da pessoa avaliada. Os testes bilaterais por inversão de sinais são condicionais aos modelos ajustados. Holm corrige três testes principais e quatro controles em famílias separadas. A incerteza é exploratória, pois resultados anteriores de S5 motivaram a escolha de beta. Pistas visuais e artefatos ainda podem contribuir. Uma direção transferível não estabelece um código motor único nem um efeito do treino.

Veja folds.csv para os doadores, visits.csv para as sessões, scores.csv para as métricas, paired.csv para as comparações, temporal.csv para os mapas e statistics.csv para os testes. Não há dados de S7 em diante nesta análise. O protocolo está em docs/transfer.md.
""")
    return "\n".join(lines).encode()


def summarize(visits, sources, targets, simulated, failures):
    from .transfer_figures import figures

    tables = {"visits": visits, "scores": [], "temporal": [], "folds": []}
    for i, result in targets.items():
        tables["folds"].append(
            {
                "participant": pid(i),
                "donors": " ".join(map(pid, result["donors"])),
                "n_donors": len(result["donors"]),
                "personal_days": " ".join(map(str, result["own_days"])),
            }
        )
        for name in ("scores", "visits", "temporal"):
            tables[name].extend(dict(participant=pid(i), **r) for r in result[name])
    rows = transfer_stats.paired(tables)
    tests = transfer_stats.inference(rows, sources, targets)
    cohort = list(transfer_stats.cohort(tables["scores"]))
    tables.update(paired=rows, statistics=tests, cohort=cohort)
    files = {f"{name}.csv": csv_bytes(rows) for name, rows in tables.items()}
    files["README.md"] = _readme(tests, cohort, rows, simulated, failures)
    files.update(figures(tables, simulated))
    return files


def run_transfer(path, root, n, overwrite):
    start = time.monotonic()
    simulated = root is None
    title = "SIMULATION" if simulated else "Stieger"
    info = provenance()
    software = checkpoints.software_hash(info["code_sha256"])

    def inputs():
        history, targets = inventory(root, n)
        tokens = {
            (i, d): checkpoints.fingerprint(root, i, ["transfer", d, software], (d,))
            for i in range(1, n + 1)
            for d in (history.get(i, []) + ([5] if i in targets else []))
        }
        return history, targets, tokens

    history, target_ids, tokens = inputs()
    signature = checkpoints.digest(["transfer", n, list(tokens.values())])
    retry = path.exists() and not overwrite
    if retry:
        try:
            meta = verify(path)
        except (KeyError, ValueError, OSError, zipfile.BadZipFile) as exc:
            raise SystemExit(f"Cannot verify {path}. Choose a new --output.") from exc
        if meta["signature"] != signature:
            raise SystemExit(f"Different report at {path}. Choose a new --output.")
        if not meta["failures"]:
            print(f"{title} · verified completed report {path}", flush=True)
            return
    folder = path.with_suffix(".parts")
    if folder.is_symlink() or (
        root is not None and folder.resolve().is_relative_to(root.resolve())
    ):
        raise SystemExit("Use a local checkpoint directory outside the dataset.")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    visits, failures, sources, targets = [], {}, {}, {}
    fitted = []

    def error(label, exc):
        failures[label] = type(exc).__name__
        print(f"{label} · {type(exc).__name__} · {exc}", flush=True)

    def progress(label):
        print(f"{title} · {label} · {time.monotonic() - start:.0f} s", flush=True)

    with threadpool_limits(limits=1):
        # Freeze every source before opening the first S5 recording.
        for j, (i, days) in enumerate(history.items(), 1):
            values = {}
            for d in days:
                label = f"{pid(i)} S{d}"
                progress(f"LR · {j}/{len(history)} · {label}")
                try:
                    values[d] = checkpoints.part(
                        folder,
                        root,
                        i,
                        tokens[i, d],
                        overwrite,
                        partial(transfer.train_day, day=d),
                    )
                except ERRORS as exc:
                    error(label, exc)
            if not values:
                continue
            try:
                sources[i] = transfer.combine(values)
            except ERRORS as exc:
                error(f"{pid(i)} sources", exc)
                continue
            for d, v in values.items():
                fitted.append(tokens[i, d])
                visits.append(dict(participant=pid(i), **v["visit"]))
        if len(sources) < 2:
            raise SystemExit(
                "Need at least two usable source participants. Check the log and retry."
            )
        for j, i in enumerate(target_ids, 1):
            progress(f"S5 · LR + 2D · {j}/{len(target_ids)} · {pid(i)}")
            # A change in *any* fitted donor invalidates every dependent fold.
            token = checkpoints.digest([tokens[i, 5], fitted])
            try:
                targets[i] = checkpoints.part(
                    folder,
                    root,
                    i,
                    token,
                    overwrite,
                    partial(transfer.evaluate, sources=sources),
                )
            except ERRORS as exc:
                error(f"{pid(i)} S5", exc)
        if not targets:
            raise SystemExit("No usable S5 participants. Check the log and retry.")
        if inputs() != (history, target_ids, tokens):
            raise SystemExit(
                "Input files changed during the study. Retry with stable inputs."
            )
        progress("joint bootstrap · tests · figures")
        files = summarize(visits, sources, targets, simulated, failures)
    manifest = {
        "mode": "transfer",
        "simulated": simulated,
        "signature": signature,
        "software": software,
        "provenance": info,
        "participants": list(map(pid, targets)),
        "sources": list(map(pid, sources)),
        "sessions": DAYS,
        "validation_sessions": list(range(7, 12)),
        "failures": failures,
        "missing_sessions": {
            pid(i): [d for d in DAYS if (i, d) not in tokens] for i in range(1, n + 1)
        },
        "train_sessions": transfer.TRAIN,
        "train_task": "LR",
        "test_session": 5,
        "tasks": ["LR", "2D"],
        "calibration": transfer.K,
        "calibration_labels": False,
        "predictions_before_task_mask": True,
        "bands_hz": replay.BANDS,
        "decision_ms": 2000,
        "active_ms": [500, 2000],
        "baseline_ms": [-1500, -500],
        "erd_active_ms": [750, 1750],
        "temporal_starts_ms": transfer.STARTS,
        "temporal_width_ms": 1000,
        "primary": list(transfer_stats.PRIMARY),
        "secondary": list(transfer_stats.CONTROLS),
        "bootstrap": replay_stats.BOOTSTRAPS,
        "permutations": replay_stats.PERMUTATIONS,
        "seed": transfer_stats.SEED,
        "elapsed_seconds": round(time.monotonic() - start, 1),
        "zip_bytes": 0,
        "checksums": {
            name: hashlib.sha256(blob).hexdigest() for name, blob in files.items()
        },
    }
    publish(path, files, manifest, overwrite or retry, verify)
    progress(f"{len(sources)} sources · {len(targets)} evaluated · {path}")
    if failures:
        raise SystemExit(
            f"Partial transfer report. Check failures in {path} and rerun."
        )
