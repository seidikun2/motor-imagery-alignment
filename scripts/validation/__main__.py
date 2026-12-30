"""One private analysis from native MI-12 and the local public study archives."""

import argparse
import json
import os
import sys
import zlib
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import activation
import native
import numpy as np
import transfer
from threadpoolctl import threadpool_limits

from mi_alignment import checkpoints
from mi_alignment.comparison import cache, mi12, neural, sources
from mi_alignment.comparison.learning import validation

HERE = Path(__file__).parent.resolve()
MI = sources.SITES[:2]
ERRORS = (
    *sources.ERRORS,
    ImportError,
    AttributeError,
    OverflowError,
    EOFError,
    BadZipFile,
    zlib.error,
)


def arguments(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--calibration",
        action="store_true",
        help="Compare personal calibration on later days.",
    )
    cli.add_argument(
        "--foundation",
        type=Path,
        default=Path.cwd().parent / "motor-imagery-foundation-models",
    )
    cli.add_argument("--results", type=Path, default=Path("results"))
    cli.add_argument("--native", type=Path, help="Stieger recording directory")
    for option in ("root", "zhou", "farabbi", "zuo", "imu"):
        cli.add_argument("--" + option, type=Path)
    cli.add_argument(
        "--datasets", choices=sources.SITES, nargs="+", default=sources.SITES
    )
    cli.add_argument(
        "--models",
        nargs="*",
        choices=["cbramod", "eegnet"],
        help="Optional models. Leave empty to run conventional methods only.",
    )
    cli.add_argument(
        "--cb-weights", type=Path, help="Local directory containing model.safetensors"
    )
    args = cli.parse_args(argv)
    if args.models is None:
        args.models = ["eegnet", "cbramod"] if args.calibration else ["cbramod"]
    if not args.calibration and "eegnet" in args.models:
        cli.error("EEGNet requires --calibration")
    args.datasets = tuple(dict.fromkeys(args.datasets))
    args.native = args.native or sources.stieger_directory()
    return args


def checkpoint(folder, key, compute, *, validate=None):
    """Atomic numeric arrays and JSON only. Resume completed recordings after interruption."""
    path = folder / (key + ".npz")
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as archive:
                data = dict(archive)
            info = json.loads(str(data.pop("manifest")))
            if info["key"] == key and set(data) == set(info["arrays"]):
                if validate is not None:
                    validate(data)
                return info["metadata"], data, True
        except ERRORS:
            pass
    meta, arrays = compute()
    if meta.get("failures"):
        return meta, arrays, False
    manifest = json.dumps(
        {"key": key, "arrays": sorted(arrays), "metadata": meta},
        allow_nan=False,
        default=lambda v: v.item(),
    )
    with TemporaryDirectory(dir=folder) as temp:
        dest = Path(temp) / path.name
        np.savez_compressed(dest, manifest=manifest, **arrays)
        dest.replace(path)
    return meta, arrays, False


def cached_native(job, folder, version, *, reader=None):
    person, day, paths, token, load = job
    if len(paths) != len(mi12.WINDOWS) + 1:
        raise native.Rejected("no_verified_recording")
    selection = load.args[1]
    key = checkpoints.digest(
        [
            version,
            person,
            day,
            token,
            load.args[0],
            [(name, idx, cache.sha(path)) for name, (path, idx) in selection.items()],
            cache.sha(paths[-1]),
        ]
    )

    def compute():
        meta, features, fingerprint, subject, session = (reader or native.read)(job)
        return {
            "checks": meta,
            "fingerprint": fingerprint,
            "subject": subject,
            "session": session,
        }, features

    meta, x, reused = checkpoint(folder, key, compute)
    return meta, x, key, reused


def embed(v, suite, folder, version):
    """Frozen CBraMod embeddings for the identical six early and later test trials."""
    idx = np.r_[v.train, v.test]
    key = checkpoints.digest(
        [version, suite.signature, v.qc["input_token"], idx.tolist()]
    )

    def compute():
        tokens = {}
        times = []
        for name, model in zip(("cb", *transfer.CB_RANDOM), suite.frozen, strict=True):
            z, ms = suite.backend.embed(model, v.x["_epochs"][idx])
            if not np.isfinite(z).all() or len(z) != len(idx):
                raise ValueError("Invalid features")
            tokens[name] = z
            times.append(ms)
        return {"ms_per_trial": times[0], "dimensions": tokens["cb"].shape[1]}, tokens

    meta, arrays, reused = checkpoint(folder, key, compute)
    for name, z in arrays.items():
        full = np.zeros((len(v.y), z.shape[1]), np.float32)
        full[idx] = z
        v.x[name] = full
    return meta, reused


def versions(args):
    # Legacy study caches predate the extraction-independent window comparison plan.
    current = cache.software(args.foundation)
    module = Path(cache.__file__).resolve().parent
    core = sorted(p for p in module.parent.rglob("*.py") if "comparison" not in p.parts)
    code = core + [p for p in sorted(module.glob("*.py")) if p.name != "window_plan.py"]
    code += sorted((args.foundation / "src/motor_imagery").rglob("*.py"))
    legacy = checkpoints.software_hash(checkpoints.digest([cache.sha(p) for p in code]))
    return current, legacy


def public_visit(site, job, study, software):
    person, day, paths, token, load = job
    key = (site, person, day, token)
    hashes = [cache.sha(p) for p in paths]
    for version in software:
        identity = checkpoints.digest([version, key, hashes])
        path = study / (identity + ".npz")
        if path.is_file():
            try:
                v = cache._read(path, identity)
                if (
                    v.person == person
                    and v.day == day
                    and v.qc["input_token"] == identity
                ):
                    return v, True
            except ERRORS:
                pass
    v = cache.visit(study, software[0], key, paths, load)[0]
    if v and (v.person, v.day, v.qc["input_token"]) != (
        person,
        day,
        checkpoints.digest([software[0], key, hashes]),
    ):
        raise ValueError("Inconsistent visit identity")
    return v, False


def check_identity(people, stamp, meta):
    person, subject = stamp["person"], meta["subject"]
    if (
        people.get(("subject", subject), person) != person
        or people.get(("person", person), subject) != subject
    ):
        raise native.Rejected("inconsistent_subject")
    key = (stamp["dataset"], person)
    prev = people.get(key)
    if prev and (prev[0] >= stamp["day"] or prev[1] >= meta["session"]):
        raise native.Rejected("inconsistent_chronology")
    people["subject", subject] = person
    people["person", person] = subject
    people[key] = (stamp["day"], meta["session"])


def analyze(site, jobs, folder, software, version, suite, people):
    rows, records, visits = [], [], []
    counters = Counter()
    histories = defaultdict(dict)
    seen = set()
    for n, job in enumerate(sorted(jobs, key=lambda j: j[:2]), 1):
        person, day = job[:2]
        stamp = {"dataset": site, "person": person, "day": int(day)}
        log = dict(stamp)
        records.append(log)
        if n == 1 or n % 25 == 0 or n == len(jobs):
            print(
                f"{site} · {n}/{len(jobs)} recordings · {counters['reused']} reused so far",
                flush=True,
            )
        try:
            if site in MI:
                meta, x, key, hit = cached_native(job, folder, version)
                check_identity(people, stamp, meta)
                qc = meta["checks"]
                log.update(qc, token=key)
                fingerprint = meta["fingerprint"]
            else:
                v, hit = public_visit(
                    site, job, folder.parent / "study.parts", software
                )
                if v is None:
                    log["status"] = "insufficient_classes"
                    continue
                log.update(token=v.qc["input_token"], trials=len(v.y))
                fingerprint = v.qc["fingerprint"]
            counters["reused"] += int(hit)
            if fingerprint in seen:
                log["status"] = "duplicate_recording"
                continue
            seen.add(fingerprint)
            log["status"] = "checked"
            if site in MI:
                history = histories[person, qc["sfreq_hz"]]
                block = list(activation.evaluate(x, qc, history, day))
                rows.extend(
                    dict(
                        r,
                        **stamp,
                        muscle=qc["muscle_report"],
                        early_waveform_r=qc["early_waveform_r"],
                    )
                    for r in block
                )
                if not block:
                    log["status"] = (
                        "no_unrepaired_trials"
                        if qc["trials"] == qc["repaired"]
                        else "insufficient_after_qc"
                    )
            else:
                visits.append(v)
        except native.Rejected as error:
            log["status"] = str(error)
        except ERRORS as error:
            log["status"] = "failed_" + type(error).__name__
    if visits:
        logs = {r["token"]: r for r in records if r["status"] == "checked"}

        def encode(v):
            # Release the four high-dimensional feature matrices after each visit.
            view = replace(v, x=v.x.copy())
            try:
                info, old = embed(view, suite, folder, version)
                logs[v.qc["input_token"]].update(info)
                counters["cb_reused"] += int(old)
                return view
            except ERRORS as error:
                counters["encoder_failed_" + type(error).__name__] += 1
                return v

        for row in transfer.evaluate(
            visits,
            select=site not in ("imu", "zuo"),
            encoder=encode if suite.frozen else None,
        ):
            counters.update(row["issues"])
            rows.append(dict(row, dataset=site, kind="public", sample="all"))
    return rows, records, counters


def run(args):
    if getattr(args, "calibration", False):
        from prospective import run_calibration

        return run_calibration(args, cached_native, checkpoint, check_identity)
    from results import publish

    # Use the same questions as the earlier independent review.
    audit = HERE.parent / "audit"
    sys.path.insert(0, str(audit))
    from questions import validation_questions

    folder = args.results / "validation.parts"
    for dest in (folder, args.results / "study.parts"):
        dest.mkdir(parents=True, exist_ok=True)
    software = versions(args)
    files = [
        *sorted(HERE.glob("*.py")),
        HERE / "README.md",
        Path(validation.__file__),
        audit / "questions.py",
        HERE.parent / "study.py",
    ]
    identity = {
        "software": software[0],
        "code": {p.name: cache.sha(p) for p in files if not p.name.startswith("test_")},
        "lock": cache.sha(HERE.parents[1] / "uv.lock"),
    }
    raw_version = checkpoints.digest(
        [
            software[0],
            cache.sha(Path(validation.__file__)),
            cache.sha(Path(native.__file__)),
            cache.sha(Path(__file__)),
        ]
    )
    records, rows, issues = [], [], []
    counts = {}
    people = {}
    suite = neural.Suite()
    for private in (True, False):
        selected = [s for s in args.datasets if (s in MI) == private]
        if not selected:
            continue
        print(
            "Checking original MI-12 recordings"
            if private
            else "Preparing public-cohort transfer",
            flush=True,
        )
        config = argparse.Namespace(**vars(args))
        config.datasets = selected
        jobs, problems, *_ = sources.inventory(config)
        issues.extend(problems)
        if not private and args.models and any(jobs.get(site) for site in selected):
            suite = neural.setup(args.models, args.cb_weights, issues, args.foundation)
            if len(suite.frozen) != 4 or not suite.metadata.get("cbramod_sha256"):
                suite.frozen = []
                issues.append(
                    {
                        "dataset": "models",
                        "reason": "No complete CBraMod and random weight set",
                    }
                )
        for site in selected:
            counts[site] = Counter()
            if jobs.get(site):
                try:
                    out, log, counts[site] = analyze(
                        site, jobs[site], folder, software, raw_version, suite, people
                    )
                    rows.extend(out)
                    records.extend(log)
                except ERRORS as error:
                    issues.append(
                        {
                            "dataset": site,
                            "reason": "cohort_failed_" + type(error).__name__,
                        }
                    )
            else:
                issues.append({"dataset": site, "reason": "No local input"})
    identity.update(
        tasks=list(args.datasets), models=args.models, encoder=suite.metadata
    )
    return publish(
        args.results, rows, records, counts, issues, identity, validation_questions()
    )


if __name__ == "__main__":
    os.umask(0o077)
    with threadpool_limits(limits=1):
        raise SystemExit(run(arguments()))
