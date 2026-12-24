"""Personal, prospective decoding with paired UBM and covariance controls."""

import json
import sys
from time import perf_counter

import numpy as np
from pyriemann.utils.tangentspace import tangent_space

from .. import checkpoints, mechanisms
from ..data import Unavailable
from ..replication import practice
from . import encoder, pipeline, recordings
from . import representation as rep

SIZES = ("tiny", "xtiny")
SIGNALS = ("beta_asymmetry_db", "mu_asymmetry_db", "eeg_ptp_uv", "aux_rms_uv")


def features(data, model, tuned):
    """All five probes see the same trials. Only UBM inputs are robustly scaled."""
    eeg = data["eeg"]
    yield "Beta", data["x"]
    yield "Broadband", tangent_space(mechanisms._oas(eeg.astype(float)), np.eye(7))
    yield "Random", model.transform(eeg, random=True)
    yield "Frozen", model.transform(eeg)
    yield "Tuned", tuned.transform(eeg)


def evaluate(cache, model, site, pid, days):
    start = perf_counter()
    source = recordings.SOURCES[site]
    _, train = pipeline.read(cache, days[source]["token"])
    keep = train["y"] <= 2
    tuned = model.finetune(train["eeg"][keep], train["y"][keep])
    probes = {
        name: rep.probe(x, train["y"], normalize=True)
        for name, x in features(train, model, tuned)
    }
    trained = perf_counter()
    rows = []
    for day in pipeline.targets(site, days):
        _, test = pipeline.read(cache, days[day]["token"])
        y, first = test["y"], test["first"]
        signals = {key: test[key] for key in SIGNALS if key in test}
        for name, x in features(test, model, tuned):
            row = {
                "dataset": site,
                "participant": pid,
                "session": day,
                "source": source,
                "representation": name,
                "features": x.shape[1],
            }
            row.update(rep.replay(probes[name], x, y, first))
            row.update(rep.hand_metrics(x, y, first))
            row.update(rep.cka(x, y, first, signals))
            rows.append(row)
    audit = {
        "dataset": site,
        "participant": pid,
        "train_seconds": trained - start,
        "test_seconds": perf_counter() - trained,
        "source_trials": int(keep.sum()),
        "status": "Scored",
        **{
            k: v
            for k, v in tuned.metadata.items()
            if k not in model.metadata or k == "tuned_sha256"
        },
    }
    return {"audit": audit, "rows": rows}


def run(cache, visits, model, size):
    """Resume at a participant boundary. Never export embeddings or trained weights."""
    version = checkpoints.software_hash(
        pipeline.source_hash(
            sys.modules[__name__], pipeline, encoder, practice, rep, mechanisms
        )
    )
    rows, audit = [], []
    for (site, pid), days in pipeline.cohorts(visits).items():
        source = recordings.SOURCES[site]
        targets = pipeline.targets(site, days)
        if source not in days or not targets:
            continue
        tokens = [days[i]["token"] for i in [source, *targets]]
        key = checkpoints.digest([version, model.metadata, site, pid, tokens])
        dest = cache / f"model-{key}.json"
        print(f"UBM {size} · {site} · {pid}", end=" · ", flush=True)
        try:
            result = json.loads(dest.read_text())
            if result["key"] != key or result["digest"] != checkpoints.digest(
                result["data"]
            ):
                raise ValueError("Model cache mismatch")
            result = result["data"]
            print("Reused", flush=True)
        except (FileNotFoundError, KeyError, ValueError):
            try:
                result = json.loads(
                    pipeline.dump(evaluate(cache, model, site, pid, days))
                )
            except Unavailable as exc:
                # A degenerate input invalidates the matched set for this person.
                print(f"Excluded · {exc}", flush=True)
                audit.append(
                    {
                        "dataset": site,
                        "participant": pid,
                        "size": size,
                        "status": str(exc),
                    }
                )
                continue
            pipeline.atomic_json(
                dest, {"key": key, "data": result, "digest": checkpoints.digest(result)}
            )
            print("Scored", flush=True)
        rows.extend(dict(size=size, **r) for r in result["rows"])
        audit.append(dict(size=size, **result["audit"]))
    return rows, audit
