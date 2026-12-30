"""Chronological replay on the native MI-12 roster and comparable local cohorts."""

import sys
from collections import Counter
from functools import partial
from hashlib import sha256
from pathlib import Path

import activation
import calibration as cal
import native
import numpy as np

from mi_alignment import checkpoints
from mi_alignment.comparison import cache, neural, sources
from mi_alignment.comparison.features import tangent
from mi_alignment.comparison.learning import validation

HERE = Path(__file__).resolve().parent
TRAIN, BAR = sources.SITES[:2]
ERRORS = (*sources.ERRORS, ImportError, FloatingPointError, OverflowError)


def public(job, site, folder, version, checkpoint):
    person, day, paths, _, load = job
    token = checkpoints.digest(
        [version, site, person, day, [cache.sha(p) for p in paths]]
    )

    def read():
        data = load()
        checks = {"sfreq_hz": 200}
        x = cal.prepare(data, {"task": data["eeg"]}, checks)
        return {
            "checks": checks,
            "fingerprint": sha256(np.ascontiguousarray(data["eeg"])).hexdigest(),
        }, x

    meta, x, hit = checkpoint(folder, token, read)
    return meta, x, token, hit


def replay(source, target, stamp, score_models):
    src, earlier = source
    if earlier["day"] >= stamp["day"] or earlier["person"] != stamp["person"]:
        raise ValueError("Invalid source day or participant")
    ix = cal.source_indices(src)
    if len(target["day_y"]):
        source_hashes = src["digests"][
            np.searchsorted(src["day_pos"], src["position"][ix])
        ]
        if np.intersect1d(source_hashes, target["digests"]).size:
            raise native.Rejected("repeated_source_epoch")
    row = {
        **stamp,
        "source_day": earlier["day"],
        "source_token": earlier["token"],
        "source_ids": src["position"][ix].tolist(),
        "source_y": src["y"][ix].tolist(),
        "muscle": stamp.get("muscle_report", "unknown"),
        "scores": {},
    }
    if not cal.enough(target["day_y"]):
        return row
    fixed = activation.fit(tangent(src["cov"][ix]), src["y"][ix])
    row["from_start"] = {
        "ids": target["day_pos"].tolist(),
        "truth": target["day_y"].tolist(),
        "score": fixed.decision_function(tangent(target["day_cov"])).tolist(),
    }
    y = target["y"]
    if not cal.enough(y[cal.PREFIX :]):
        return row
    scores, axis, aligned = cal.conventional(src, target, fixed.decision_function)
    extra, info = score_models(src, target)
    aligned_cosine = cal.decoding.cosine(axis, cal.contrast(aligned, y[cal.PREFIX :]))
    scores.update(extra)
    pos = target["position"]
    row.update(
        calibration_s=float(target["calibration_s"])
        if "calibration_s" in target
        else None,
        prefix=pos[: cal.PREFIX].tolist(),
        prefix_y=y[: cal.PREFIX].tolist(),
        ids=pos[cal.PREFIX :].tolist(),
        truth=y[cal.PREFIX :].tolist(),
        strict=target["strict"][cal.PREFIX :].tolist(),
        strict_training=bool(
            src["strict"][ix].all() and target["strict"][: cal.PREFIX].all()
        ),
        scores={k: v.tolist() for k, v in scores.items()},
        markers={**cal.markers(target, axis), "aligned_cosine": aligned_cosine},
        **info,
    )
    return row


def verify(row):
    """Check trial lineage before scoring. The zero-calibration branch has its own support."""
    if (
        row["source_day"] >= row["day"]
        or np.any(np.diff(row["source_ids"]) <= 0)
        or not np.array_equal(np.bincount(row["source_y"]), [cal.PER_SIDE] * 2)
        or len(row["source_ids"]) != 2 * cal.PER_SIDE
    ):
        raise ValueError("Source chronology or training budget")
    stream = row["from_start"]
    if not cal.valid_score(stream["score"], len(stream["ids"])) or set(
        stream["truth"]
    ) != {0, 1}:
        raise ValueError("Invalid full-day scores")
    if np.any(np.diff(stream["ids"]) <= 0) or len(stream["ids"]) != len(
        stream["truth"]
    ):
        raise ValueError("Invalid full-day support")
    if row["scores"]:
        if any(not cal.valid_score(z, len(row["ids"])) for z in row["scores"].values()):
            raise ValueError("Invalid suffix score")
        pos = row["prefix"] + row["ids"]
        if (
            len(row["prefix"]) != cal.PREFIX
            or len(row["prefix_y"]) != cal.PREFIX
            or np.any(np.diff(pos) <= 0)
            or len(row["ids"]) != len(row["truth"])
            or len(row["ids"]) != len(row["strict"])
            or not {"align", "center", "fixed", "refit", "intercept", "order"}
            <= row["scores"].keys()
        ):
            raise ValueError("Invalid calibration split")
        indices = np.searchsorted(stream["ids"], pos)
        if (
            np.any(indices >= len(stream["ids"]))
            or not np.array_equal(np.array(stream["ids"])[indices], pos)
            or not np.array_equal(
                np.array(stream["truth"])[indices], row["prefix_y"] + row["truth"]
            )
            or not np.allclose(
                np.array(stream["score"])[indices[cal.PREFIX :]],
                row["scores"]["fixed"],
                rtol=0,
                atol=1e-8,
            )
        ):
            raise ValueError("Trial or frozen score mismatch")


def run_calibration(args, cached_native, checkpoint, check_identity):
    from calibration_report import publish

    folder = args.results / "calibration.parts"
    folder.mkdir(parents=True, exist_ok=True)
    (args.results / "study.parts").mkdir(exist_ok=True)
    jobs, issues, *_ = sources.inventory(args)
    sites = list(args.datasets)
    if BAR in sites and TRAIN not in sites:
        sites.append(TRAIN)
    suite = neural.Suite()
    models = list(dict.fromkeys(args.models))
    versions = {}
    if models and any(jobs.get(site) for site in sites):
        try:
            import braindecode
            import torch

            versions.update(
                torch=str(torch.__version__), braindecode=braindecode.__version__
            )
        except ERRORS as error:
            issues.append(
                {
                    "dataset": "models",
                    "reason": "Neural dependencies unavailable / "
                    + type(error).__name__,
                }
            )
            models = []
    if "cbramod" in models and versions:
        suite = neural.setup(["cbramod"], args.cb_weights, issues, args.foundation)
        if len(suite.frozen) != 4 or not suite.metadata.get("cbramod_sha256"):
            suite.frozen = []
            issues.append(
                {"dataset": "models", "reason": "Incomplete CBraMod controls"}
            )
    code = [p for p in HERE.glob("*.py") if not p.name.startswith("test_")]
    code += [
        Path(validation.__file__),
        HERE.parent / "study.py",
        HERE.parent / "audit/questions.py",
        HERE / "Calibration.md",
    ]
    identity = {
        "tasks": list(args.datasets),
        "models": args.models,
        "encoder": suite.metadata,
        "versions": versions,
        "software": cache.software(args.foundation),
        "code": {p.name: cache.sha(p) for p in code},
        "lock": cache.sha(HERE.parents[1] / "uv.lock"),
    }
    raw_version = checkpoints.digest(
        [
            identity["software"],
            *[
                identity["code"][k]
                for k in (
                    "native.py",
                    "validation.py",
                    "calibration.py",
                    "prospective.py",
                    "__main__.py",
                )
            ],
        ]
    )
    network_version = checkpoints.digest(
        [
            raw_version,
            models,
            suite.signature,
            versions,
            identity["code"]["activation.py"],
        ]
    )
    counts = {s: Counter() for s in sites}
    records, rows, people, last, seen = [], [], {}, {}, set()
    # Read feedback first on ties so that same-date training can never replace an older source.
    queue = sorted(
        ((s, j) for s in sites for j in jobs.get(s, [])),
        key=lambda pair: (
            pair[0] not in (TRAIN, BAR),
            TRAIN if pair[0] == BAR else pair[0],
            pair[1][0],
            pair[1][1],
            pair[0] != BAR,
        ),
    )
    for site in sites:
        if not jobs.get(site):
            issues.append({"dataset": site, "reason": "No local input"})
    for n, (site, job) in enumerate(queue, 1):
        person, day = job[:2]
        stamp = {"dataset": site, "person": person, "day": int(day)}
        log = dict(stamp)
        records.append(log)
        if n == 1 or n % 25 == 0 or n == len(queue):
            print(
                f"{site} · {n}/{len(queue)} recordings · {len(rows)} later blocks",
                flush=True,
            )
        try:
            if site in (TRAIN, BAR):
                meta, x, key, hit = cached_native(
                    job,
                    folder,
                    raw_version,
                    reader=partial(native.read, process=cal.prepare),
                )
                check_identity(people, stamp, meta)
            else:
                meta, x, key, hit = public(job, site, folder, raw_version, checkpoint)
            counts[site]["reused"] += int(hit)
            log.update(meta["checks"], token=key)
            if meta["fingerprint"] in seen:
                log["status"] = "duplicate_recording"
                continue
            seen.add(meta["fingerprint"])
            log["status"] = "checked"
            source_key = (
                TRAIN if site == BAR else site,
                person,
                meta["checks"]["sfreq_hz"],
            )
            source = last.get(source_key)
            stamp.update(token=key, muscle_report=log.get("muscle_report", "unknown"))
            if site != BAR and cal.enough(x["y"], cal.PER_SIDE):
                last[source_key] = (x, stamp)
            if site not in args.datasets or source is None:
                log["eligibility"] = (
                    "source_only" if site not in args.datasets else "no_earlier_source"
                )
                continue

            def score_models(src, target, source=source, key=key, site=site):
                token = checkpoints.digest([network_version, source[1]["token"], key])

                def compute():
                    failures = []

                    def note(name, error):
                        failures.append(name + "_" + type(error).__name__)

                    scores, info = cal.competitors(src, target, models, suite, note)
                    return dict(info, failures=failures), scores

                def validate(scores):
                    if (
                        any(
                            not cal.valid_score(z, len(target["y"]) - cal.PREFIX)
                            for z in scores.values()
                        )
                        or "fbcsp" not in scores
                    ):
                        raise ValueError("Invalid cached scores")

                info, scores, reused = checkpoint(
                    folder, token, compute, validate=validate
                )
                counts[site]["models_reused"] += int(reused)
                counts[site].update(info["failures"])
                return scores, info

            row = replay(source, x, stamp, score_models)
            if "from_start" not in row:
                log["eligibility"] = "too_few_valid_trials"
                continue
            verify(row)
            rows.append(row)
            log["eligibility"] = "paired" if row["scores"] else "full_day_only"
        except native.Rejected as error:
            log["status"] = str(error)
        except ERRORS as error:
            log["status"] = "failed_" + type(error).__name__
    sys.path.insert(0, str(HERE.parent / "audit"))
    from questions import calibration_questions

    return publish(
        args.results, identity, rows, records, counts, issues, calibration_questions()
    )
