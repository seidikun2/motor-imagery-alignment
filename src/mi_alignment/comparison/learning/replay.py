"""Load the study cache with its original identities. Keep new checks separate."""

from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

from mi_alignment import checkpoints

from .. import cache, decoding, neural, sources
from ..__main__ import strict_results
from . import validation


def _audit(folder, v, paths, load, qc, version):
    # Round 4 jobs bind (key, window selections, flags, index) to mi12.session.
    indices = load.args[1]["start250"][1]
    token = checkpoints.digest([version, qc["input_token"], indices, v is not None])

    def inspect(_root, _person):
        return validation.audit(v, paths, indices)

    path = folder / "audit"
    path.mkdir(exist_ok=True)
    # A transient native read failure must be retried after the drive returns.
    result = checkpoints.part(path, None, 0, token, False, inspect)
    if result.get("native") == "unreadable" or result["header"] == "unverified":
        (path / f"P000-{token}.json.gz").unlink(missing_ok=True)
    return result


def recordings(site, jobs, study, folder, version, issue):
    """Gate incompatible blocks before constructing any historical training set."""
    roster, groups = {}, defaultdict(list)
    counts, seen, audit = Counter(), set(), []
    validation_version = cache.sha(Path(validation.__file__))
    for i, (person, day, paths, token, load) in enumerate(
        sorted(jobs, key=lambda j: j[:2]), 1
    ):
        if i == 1 or i % 50 == 0 or i == len(jobs):
            print(f"{site} · checking {i}/{len(jobs)} recordings", flush=True)
        roster.setdefault(person, day)
        key = (site, person, day, token)

        def extract(load=load):
            counts["extracted"] += 1
            return load()

        try:
            v, qc = cache.visit(study, version, key, paths, extract)
        except sources.ERRORS as exc:
            issue("read / " + type(exc).__name__)
            continue
        if qc["fingerprint"] in seen:
            issue("Repeated EEG payload")
            continue
        seen.add(qc["fingerprint"])
        counts.update({k: n for k, n in qc.items() if isinstance(n, int)})
        counts["read"] += 1
        if site.startswith("mi12_"):
            try:
                check = _audit(folder, v, paths, load, qc, validation_version)
            except validation.READ_ERRORS as exc:
                issue("audit / " + type(exc).__name__)
                continue
            audit.append(dict(person=person, day=day, **check))
            for field in ("header", "cache", "timing"):
                if check[field] == "mismatch":
                    issue(field + " mismatch")
            if "mismatch" in (check["cache"], check["header"], check["timing"]):
                counts["incompatible"] += 1
                continue
            if check["timing"] != "matched" or check["header"] != "matches_mne":
                counts["unverified"] += 1
        if v is None:
            issue("Insufficient trials per class in a half")
        else:
            groups[person].append(v)
    initial = {p: g[0] for p, g in groups.items() if g[0].day == roster[p]}
    return groups, initial, counts, audit


def _identity(site, version, seeds, suite, groups, initial):
    """Preserve the exact --study participant key, including the original donor pool."""
    return checkpoints.digest(
        [
            version,
            site,
            seeds,
            suite.signature,
            [
                (
                    p,
                    v.day,
                    v.qc["input_token"],
                    v.qc["reported"],
                    v.qc["report_known"],
                    v.markers,
                    v.early.tolist(),
                    v.test.tolist(),
                    v.clean.tolist(),
                )
                for p, g in groups.items()
                for v in g
            ],
            [(p, v.day) for p, v in initial.items()],
        ]
    )


def replay(site, study, version, predictions, seeds, suite, groups, initial, issue):
    signature = _identity(site, version, seeds, suite, groups, initial)
    visits, rows = [], []
    refits = 0
    for n, (p, g) in enumerate(sorted(groups.items()), 1):
        print(f"{site} · replay {n}/{len(groups)}", flush=True)
        pred = [
            (day, k, y.tolist(), score)
            for (person, day), values in predictions.items()
            if person == p
            for k, (y, score) in values.items()
        ]
        token = checkpoints.digest([signature, p, pred])

        def compute(_root, _person, g=g):
            nonlocal refits
            refits += 1
            scores = decoding.participant(
                g, initial, predictions, seeds, partial(neural.assess, suite)
            )
            return scores, [r for v in g if (r := strict_results(v))]

        try:
            result, _ = checkpoints.part(study, None, n, token, False, compute)
            if len(result) != len(g) or any(
                (r["person"], r["day"], r["ids"]) != (p, v.day, v.test.tolist())
                for r, v in zip(result, g, strict=True)
            ):
                raise ValueError("Incompatible held-out trials")
        except sources.ERRORS as exc:
            issue("replay / " + type(exc).__name__)
            continue
        visits.extend(g)
        rows.extend(result)
        for r in result:
            for reason in r["issues"]:
                issue(reason)
    return visits, rows, refits
