"""One chronological study of motor EEG, calibration and instructed control."""

import argparse
import os
import runpy
import sys
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
VALIDATION = HERE.parent / "validation"
sys.path.insert(0, str(VALIDATION))

import archive_check
import calibration as cal
import capacity
import control
import experiment
import native
import numpy as np
import prospective
import quality
import sessions
from threadpoolctl import threadpool_limits

from mi_alignment import checkpoints
from mi_alignment.comparison import cache, sources
from mi_alignment.comparison.learning import validation

# Use the original readers unchanged. Their source digests are part of both prior cache keys.
cli = runpy.run_path(str(VALIDATION / "__main__.py"))
TRAIN, BAR = prospective.TRAIN, prospective.BAR
ERRORS = cli["ERRORS"]


def versions(args, net, prior):
    scripts = [
        p
        for d in (HERE, VALIDATION)
        for p in d.glob("*.py")
        if not p.name.startswith("test_")
    ]
    scripts.extend(
        [
            HERE.parent / "study.py",
            HERE / "Methods.md",
            HERE.parent / "audit/questions.py",
        ]
    )
    code = {str(p.relative_to(HERE.parent)): cache.sha(p) for p in scripts}
    software = cache.software(args.foundation)
    learning = cache.sha(Path(validation.__file__))
    raw = checkpoints.digest(
        [
            software,
            code["validation/native.py"],
            learning,
            code["validation/calibration.py"],
            code["validation/prospective.py"],
            code["validation/__main__.py"],
        ]
    )
    phase = checkpoints.digest(
        [
            software,
            learning,
            code["validation/native.py"],
            code["validation/__main__.py"],
        ]
    )
    return {
        "tasks": list(args.datasets),
        "models": args.models,
        "network": net,
        "code": code,
        "software": software,
        "calibration_cache": raw,
        "phase_cache": phase,
        "previous_analysis": prior,
        "lock": cache.sha(HERE.parents[1] / "uv.lock"),
        "network_version": checkpoints.digest(
            [net, raw, code["trajectory/capacity.py"]]
        ),
    }


class _CacheMiss(Exception):
    """Stop a historical checkpoint before its writer runs."""


def _missing(*args):
    raise _CacheMiss


def _native(job, folder, version, reader=None):
    if folder.is_dir():
        try:
            return cli["cached_native"](job, folder, version, reader=_missing)
        except _CacheMiss:
            pass
    return cli["cached_native"](
        job, folder.parent / "trajectory.parts", version, reader=reader
    )


def _public_checkpoint(folder, key, compute):
    try:
        return cli["checkpoint"](folder, key, _missing)
    except _CacheMiss:
        return cli["checkpoint"](folder.parent / "trajectory.parts", key, compute)


def read(site, job, root, identity):
    folder = root / "calibration.parts"
    version = identity["calibration_cache"]
    if site in (TRAIN, BAR):
        meta, x, key, hit = _native(
            job, folder, version, reader=partial(native.read, process=cal.prepare)
        )
    else:
        meta, x, key, hit = prospective.public(
            job, site, folder, version, _public_checkpoint
        )
        # Calibration stores task features, but hand asymmetry is in the public visit archive.
        if len(x["y"]) and site in sources.SITES[2:7]:
            data = job[-1]()
            idx = x["position"]
            if not np.array_equal(data["y"][idx], x["y"]):
                raise ValueError("Hand marker order")
            for band in ("mu_asymmetry_db", "beta_asymmetry_db"):
                if band in data:
                    x[band] = data[band][idx]
    return meta, x, key, hit


def replay_control(job, root, identity, block, meta, hist):
    v, x, key, hit = _native(job, root / "validation.parts", identity["phase_cache"])
    if any(v[k] != meta[k] for k in ("fingerprint", "subject", "session")):
        raise ValueError("Recording mismatch between calibration and phase caches")
    pos = block.x.get("position", [])
    index = np.searchsorted(x["position"], pos)
    if (
        np.any(index >= len(x["y"]))
        or not np.array_equal(x["position"][index], pos)
        or not np.array_equal(x["y"][index], block.x["y"])
    ):
        raise ValueError("Unequal trial positions or labels")
    day = block.stamp["day"]
    if "fixed_hashes" in hist and not hist["fixed_hashes"].isdisjoint(
        block.x.get("digests", ())
    ):
        raise native.Rejected("repeated_control_epoch")
    row = control.evaluate(x, v["checks"], day, hist)
    if hist.get("control_day") == day:
        hist["fixed_hashes"] = set(block.x.get("digests", ()))
    return dict(row, phase_token=key), hit


def analyze(args, jobs, identity, lookup, sites):
    root = args.results
    counts = {site: Counter() for site in sites}
    records, rows = [], []
    people, seen = {}, set()
    queue = sorted(
        ((site, job) for site in sites for job in jobs.get(site, [])),
        key=lambda item: (
            TRAIN if item[0] == BAR else item[0],
            item[1][0],
            item[1][1],
            item[0] != BAR,
        ),
    )
    active = None
    for i, (site, job) in enumerate(queue, 1):
        person, day = job[:2]
        site_key = TRAIN if site == BAR else site
        if active != (site_key, person):
            active = site_key, person
            history = defaultdict(list)
            frozen = defaultdict(dict)
        count = counts[site]
        stamp = {"dataset": site, "person": person, "day": int(day)}
        log = dict(stamp)
        records.append(log)
        if i == 1 or i % 20 == 0 or i == len(queue):
            print(
                f"{site} · {i}/{len(queue)} recordings · {len(rows)} visits · {sum(c['reused'] for c in counts.values())} feature hits",
                flush=True,
            )
        try:
            meta, x, key, hit = read(site, job, root, identity)
            if site in (TRAIN, BAR):
                cli["check_identity"](people, stamp, meta)
            qc = meta["checks"]
            rate = qc["sfreq_hz"]
            stamp.update(
                token=key, rate=rate, muscle_report=qc.get("muscle_report", "unknown")
            )
            log.update(qc, token=key)
            count["reused"] += int(hit)
            if meta["fingerprint"] in seen:
                raise native.Rejected("duplicate_recording")
            b = experiment.Block(stamp, x)
            seen.add(meta["fingerprint"])
            log["status"] = "checked"
        except native.Rejected as e:
            log["status"] = str(e)
            continue
        except ERRORS as e:
            log["status"] = "input_" + type(e).__name__
            continue
        if site in args.datasets:
            result = dict(stamp)
            if site in (TRAIN, BAR):
                try:
                    row, hit = replay_control(
                        job, root, identity, b, meta, frozen[site, rate]
                    )
                    count["phase_reused"] += int(hit)
                    result.update(row)
                except ERRORS as e:
                    log["phase_error"] = type(e).__name__
            if cal.enough(x["y"][cal.PREFIX :]):
                try:
                    pool = experiment.earlier(history[site_key, rate], b)
                    if pool:
                        previous = pool[0][0]
                        prior = lookup.get((key, previous.stamp["token"]))
                        if prior is not None:
                            archive_check.check(
                                prior, (previous.x, previous.stamp), x, stamp
                            )
                            log["matched_ledger"] = True
                        net = None
                        if identity["network"]:
                            net = capacity.predictor(
                                root / "trajectory.parts",
                                identity["network_version"],
                                cli["checkpoint"],
                                count,
                            )
                        output = experiment.evaluate(pool, b, neural=net, prior=prior)
                        if site == BAR:
                            output.update(
                                experiment.same_context(
                                    b, history[TRAIN, rate], history[BAR, rate]
                                )
                            )
                        result.update(output)
                        count.update(output["failures"])
                        log["eligibility"] = "paired"
                    else:
                        log["eligibility"] = "no_source"
                except native.Rejected as e:
                    log["eligibility"] = str(e)
                except ERRORS as e:
                    log["eligibility"] = "replay_" + type(e).__name__
            else:
                log["eligibility"] = "insufficient_suffix"
            if "refit" in result or "decisions" in result:
                rows.append(result)
        if b.pairs >= 2:
            history[site, rate].append(b)
    return rows, records, counts


def run(args):
    import trajectory_report
    from measures import publish

    (args.results / "trajectory.parts").mkdir(parents=True, exist_ok=True)
    sites = list(args.datasets)
    if BAR in sites and TRAIN not in sites:
        sites.append(TRAIN)
    issues = []
    primary = BAR in args.datasets
    net = capacity.setup("eegnet" in args.models, issues)
    prior, lookup = archive_check.load(args.results, issues)
    identity = versions(args, net, prior)
    if primary:
        identity["tasks"].insert(0, quality.DATASET)
        import mne

        with mne.use_log_level("ERROR"):
            first, inputs, stats = sessions.run(
                args, identity, cli["checkpoint"], issues
            )
    jobs, missing, *_ = sources.inventory(args)
    issues.extend(missing)
    for site in sites:
        if not jobs.get(site):
            issues.append({"dataset": site, "reason": "No local input"})
    print("Checking chronological trial sets and cached signal features", flush=True)
    rows, records, counts = analyze(args, jobs, identity, lookup, sites)
    if primary:
        rows = first + rows
        records = inputs + records
        counts = {quality.DATASET: stats, **counts}
    return publish(
        args.results, identity, rows, records, counts, issues, trajectory_report.render
    )


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--foundation", type=Path, default=Path("../motor-imagery-foundation-models")
    )
    parser.add_argument(
        "--wap",
        type=Path,
        help="Trusted WAP project with config.yaml and wap/preprocessing.py",
    )
    parser.add_argument(
        "--wap-root",
        type=Path,
        help="Override the original GDF directory in WAP config.yaml",
    )
    parser.add_argument("--results", type=Path, default=Path("results"))
    for name in ("native", "root", "zhou", "farabbi", "zuo", "imu"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument(
        "--datasets",
        choices=sources.SITES,
        nargs="+",
        default=sources.SITES,
        help="mi12_BarTrn1 also runs the full WAP session analysis.",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        choices=["eegnet"],
        default=["eegnet"],
        help="Leave empty to skip new neural fits. CBraMod uses verified previous predictions only.",
    )
    args = parser.parse_args(argv)
    args.datasets = tuple(dict.fromkeys(args.datasets))
    args.native = args.native or sources.stieger_directory()
    if args.wap is None:
        options = [
            Path("..") / name
            for name in (
                "WAP-China-Analysis",
                "WAP-Data-Analysis",
                "WAP-Analysis",
                "WAP Data Analysis",
            )
        ]
        args.wap = next(
            (x for x in options if (x / "wap/preprocessing.py").is_file()), options[0]
        )
    return args


if __name__ == "__main__":
    os.umask(0o077)
    with threadpool_limits(limits=1):
        raise SystemExit(run(arguments(sys.argv[1:])))
