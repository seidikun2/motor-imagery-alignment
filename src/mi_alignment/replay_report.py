"""Resumable, strictly S3/S5 reports for horizontal Stieger recordings."""

import hashlib
import json
import time
import zipfile
import zlib
from collections import defaultdict
from functools import partial

import numpy as np
from scipy.io.matlab import MatReadError
from threadpoolctl import threadpool_limits

from . import checkpoints, replay, replay_figures, replay_stats, stieger
from .report import csv_bytes, provenance, publish, read_csv


def _captions(simulated):
    title = (
        "SIMULATION · generated signals, no cursor outcomes"
        if simulated
        else "Stieger 2021 · S3 → S5"
    )
    return f"""# {title}

Estudo exploratório de imagética das mãos. Consulte manifest.json para
pares ausentes e falhas. Os ICs de 95% são pontuais, por reamostragem de
participantes. p_H indica o valor de p bilateral com ajuste de Holm em
cada família de testes. Um traço ou n/d indica um resultado indisponível.

## Figura 1 · primary

A. Correlação de Spearman entre mudanças de S3 para S5 na lateralização das
três primeiras séries e na taxa de acerto do cursor nas três últimas.
B. Redução percentual média do erro quadrático médio (EQM) na predição da
assimetria em S5 (C4 − C3 ou O2 − O1, em dB). Comparamos um modelo que usa
mão e potência basal com o mesmo modelo acrescido dos componentes tangentes
de S3. Os componentes excluem C3, C4, O1 e O2. Valores positivos indicam
menor erro com os componentes.
Em A e B, os losangos indicam o contraste principal de mu em C3/C4.
Os círculos mostram estimativas descritivas. As linhas indicam ICs de 95%.
Veja context.csv para os valores e tamanhos das amostras de cada linha.

C. Uma barra por participante, da maior perda ao maior ganho de acurácia
balanceada (BACC) em S5 com a translação, em pontos percentuais (pp).
O traço horizontal descontínuo indica a média das diferenças. A seta liga
as médias sem e com translação. A regressão logística usa 16 componentes de
S3 e filtro causal. As 16 primeiras tentativas elegíveis de S5 calibram a
translação sem rótulos. A avaliação começa na 17ª tentativa.

## Figura 2 · lateralization

Mudança média individual (S5 − S3) na lateralização de mu e beta em C3/C4
e no controle posterior O1/O2 nas três primeiras séries. A lateralização
é a diferença ipsilateral menos contralateral das respostas relativas à
linha de base, em dB, com pesos iguais para as mãos.

## Figura 3 · geometry

A. Para cada pessoa, calculamos a média da representação da mão direita
menos a da esquerda em cada sessão, nos mesmos 16 eixos de S3, com todos os
sensores. O cosseno entre os dois vetores vale +1 para a mesma direção,
0 para direções ortogonais e −1 para direções opostas. A linha tracejada
marca a mediana. Contrastes nulos ou com menos de duas tentativas por mão
ficam sem estimativa. Veja geometry.csv e cosine_summary.csv.
B. Cada coluna liga o cosseno acima ao ganho de BACC da mesma pessoa abaixo.
A ordem usa os rótulos de S5 a partir da 17ª tentativa, após as previsões.
O ganho e o cosseno usam as mesmas tentativas de S5. A figura é descritiva
e não avalia se o cosseno prevê quem se beneficia da translação.

## PDFs individuais na pasta local de resultados parciais

A e B. Losangos marcam a linha de base. Círculos crescentes indicam médias
por mão (D e E) em seis janelas de um segundo com passo de 200 ms. Os dois
componentes das log-covariâncias são ajustados nas séries iniciais de S3.
Ambos os gráficos mostram as séries finais. C. Resposta central nas séries
finais, em dB relativos à linha de base.

Os três testes principais e os quatro de lateralização formam famílias
separadas em statistics.csv. A figura 1A usa permutação entre participantes.
Os demais testes usam inversão de sinais sob simetria das diferenças.
O cursor reflete o comportamento registrado. O teste pseudo-online produz
uma previsão por tentativa e não mede o efeito de mudar o feedback.
O protocolo e as exclusões estão em docs/s3-s5.md.
""".encode()


def verify(path, *, mode="s3-s5"):
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if (
            manifest["mode"] != mode
            or manifest["sessions"] != list(replay.DAYS)
            or manifest["zip_bytes"] != path.stat().st_size
        ):
            raise ValueError("Invalid S3/S5 report.")
        for name, expected in manifest["checksums"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch: {name}")
        visits = read_csv(archive, "visits.csv")
        pairs = {(r["participant"], int(r["session"])) for r in visits}
        expected = {(p, d) for p in manifest["participants"] for d in replay.DAYS}
        if pairs != expected or len(pairs) != len(visits):
            raise ValueError("Incomplete S3/S5 pairing.")
        if mode == "mechanisms":
            from .mechanism_report import validate_tables

            validate_tables(archive, manifest)
        elif len(read_csv(archive, "statistics.csv")) != 7:
            raise ValueError("Missing tests.")
    return manifest


def _available(root, n):
    if root is None:
        return list(range(1, n + 1)), {}
    missing = {}
    ids = []
    for person in range(1, n + 1):
        absent = [
            day
            for day in replay.DAYS
            if not stieger.session_path(root, person, day, longitudinal=True).is_file()
        ]
        if absent:
            missing[f"P{person:03}"] = absent
        else:
            ids.append(person)
    return ids, missing


def _summarize(tables, simulated):
    indicators = replay_stats.indicators(tables)
    stats = replay_stats.tests(indicators)
    context = replay_stats.context(indicators, stats)
    cosine = replay_stats.cosine_summary([r["cos_right_left"] for r in indicators])
    files = {name + ".csv": csv_bytes(rows) for name, rows in tables.items()}
    files.update(
        {
            "cohort.csv": csv_bytes(list(replay_stats.cohort(tables["replay"]))),
            "indicators.csv": csv_bytes(indicators),
            "statistics.csv": csv_bytes(stats),
            "context.csv": csv_bytes(context),
            "cosine_summary.csv": csv_bytes([cosine]),
            "README.md": _captions(simulated),
        }
    )
    files.update(
        replay_figures.group_figures(indicators, stats, context, cosine, simulated)
    )
    return files


def run_replay(path, root, n, overwrite, *, mode="s3-s5"):
    if mode == "mechanisms":
        from . import mechanism_report, mechanisms

        compute = mechanisms.participant
        summarize = mechanism_report.summarize
    elif mode == "s3-s5":
        compute, summarize = replay.participant, _summarize
    else:
        raise ValueError("unknown paired study")
    validate = partial(verify, mode=mode)
    simulated = root is None
    title = "SIMULATION" if simulated else "Stieger LR"
    start = time.monotonic()
    info = provenance()
    software = checkpoints.software_hash(info["code_sha256"])

    software_key = [mode, software] if mode == "mechanisms" else software

    def inputs():
        ids, missing = _available(root, n)
        tokens = {
            i: checkpoints.fingerprint(root, i, software_key, replay.DAYS) for i in ids
        }
        return tokens, missing

    tokens, missing = inputs()
    if not tokens:
        raise SystemExit("No S3/S5 pairs.")
    signature = checkpoints.digest([mode, tokens, missing])
    retry = path.exists() and not overwrite
    if retry:
        try:
            meta = validate(path)
        except (KeyError, ValueError, OSError, zipfile.BadZipFile) as exc:
            raise SystemExit(f"Cannot verify {path}. Choose a new --output.") from exc
        if meta.get("signature") != signature:
            raise SystemExit(f"Different report at {path}. Choose a new --output.")
        if not meta["failures"]:
            print(f"{title} · verified completed report {path}", flush=True)
            return
        # Previously failed files are retried. Successful peers are checkpointed.
        print(f"{title} · retrying incomplete report", flush=True)
    folder = path.with_suffix(".parts")
    if folder.is_symlink() or (
        root is not None and folder.resolve().is_relative_to(root.resolve())
    ):
        raise SystemExit("Use a local checkpoint directory outside the dataset.")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    local = folder / signature[:16] if mode == "s3-s5" else folder
    if local.is_symlink():
        raise SystemExit("Choose a local output directory.")
    local.mkdir(mode=0o700, exist_ok=True)
    tables = defaultdict(list)
    completed = []
    failures = {}
    with threadpool_limits(limits=1):
        for index, (person, token) in enumerate(tokens.items(), 1):
            pid = f"P{person:03}"
            print(
                f"{title} · S3 → S5 · {index}/{len(tokens)} · {pid} · {time.monotonic() - start:.0f} s",
                flush=True,
            )
            try:
                rows = checkpoints.part(folder, root, person, token, overwrite, compute)
            except (
                ValueError,
                TypeError,
                AttributeError,
                IndexError,
                KeyError,
                RuntimeError,
                EOFError,
                OSError,
                MatReadError,
                zlib.error,
                np.linalg.LinAlgError,
            ) as error:
                failures[pid] = type(error).__name__
                print(f"{pid} · {type(error).__name__} · {error}", flush=True)
                continue
            # One local file per participant. No raw EEG or trial rows in the ZIP.
            if mode == "s3-s5":
                (local / f"{pid}_local_trials.csv").write_bytes(
                    csv_bytes(rows.pop("local_trials"))
                )
                (local / f"{pid}.pdf").write_bytes(
                    replay_figures.trajectory(rows, pid, simulated)
                )
            for key, records in rows.items():
                tables[key].extend(dict(participant=pid, **r) for r in records)
            completed.append(pid)
        if not completed:
            raise SystemExit(
                "No usable S3/S5 pairs. Check trial timing, montage and horizontal runs."
            )
        if inputs() != (tokens, missing):
            raise SystemExit(
                "S3/S5 files changed during the run. Repeat with stable inputs."
            )
        print(f"{title} · participant tests and figures", flush=True)
        files = summarize(tables, simulated)
    manifest = {
        "mode": mode,
        "simulated": simulated,
        "eligible_pairs": len(tokens),
        "sessions": replay.DAYS,
        "validation_sessions": list(range(7, 12)),
        "signature": signature,
        "participants": completed,
        "missing_sessions": missing,
        "failures": failures,
        "software": software,
        "provenance": info,
        "task": "LR",
        "sample_rate_hz": replay.FS,
        "baseline_ms": replay.WINS[0],
        "alternate_baseline_ms": (-1000, 0),
        "active_ms": (750, 1750),
        "bands_hz": replay.BANDS,
        "decision_ms": 2000,
        "calibration": replay.K,
        "models": replay.MODELS,
        "primary": {
            "mode": "causal",
            "model": "logistic16",
            "first_trial": replay.K + 1,
        },
        "inference": {
            "bootstrap": replay_stats.BOOTSTRAPS,
            "permutations": replay_stats.PERMUTATIONS,
            "correction": "Holm per family",
            "seed": replay_stats.SEED,
        },
        "elapsed_seconds": round(time.monotonic() - start, 1),
        "zip_bytes": 0,
        "checksums": {
            name: hashlib.sha256(blob).hexdigest() for name, blob in files.items()
        },
    }
    if mode == "mechanisms":
        manifest.update(mechanism_report.protocol())
    publish(path, files, manifest, overwrite or retry, validate)
    print(f"{title} · {len(completed)}/{len(tokens)} · {path} · {local}", flush=True)
    if failures:
        raise SystemExit(f"Partial S3/S5 report. Check failures in {path} and rerun.")
