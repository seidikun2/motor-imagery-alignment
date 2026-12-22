"""Cue-negative control with independent windows and a run-by-previous-target check."""

from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .. import checkpoints, mechanisms, replay, stieger, transfer
from .. import replay_stats as stats
from ..replication import analysis, catalog, history, readers
from ..replication.__main__ import _token, software
from .evidence import SOURCE

K = replay.K


def continuous(site, path):
    """Preserve acquisition indices across exclusions. OpenBMI has one labeled phase."""
    options = {"squeeze_me": True, "struct_as_record": False}
    if site == "openbmi":
        train = loadmat(path, variable_names=["EEG_MI_train"], **options)[
            "EEG_MI_train"
        ]
        labels = readers._ints(train.y_dec)
        names = [readers._text(v) for v in np.ravel(train.chan)]
        mapping = {
            readers._text(s): float(readers._text(v))
            for v, s in getattr(train, "class")
        }
        if (
            train.fs != 1000
            or mapping != {"RIGHT": 1, "LEFT": 2}
            or not np.isin(labels, (1, 2)).all()
            or len(names) != train.x.shape[1]
        ):
            raise ValueError("Unexpected OpenBMI recording")
        yield train.x, readers._ints(train.t), labels, names, 1000
    elif site == "bnci2a":
        data = loadmat(path, variable_names=["data"], **options)["data"]
        for run in np.asarray(data, dtype=object).ravel(order="F"):
            starts = readers._ints(run.trial)
            if not len(starts):
                continue
            y = readers._ints(run.y)
            if (
                run.fs != 250
                or run.X.shape[1] != 25
                or not np.isin(y, (1, 2, 3, 4)).all()
            ):
                raise ValueError("Unexpected 2a recording")
            if hasattr(run, "classes"):
                names = [
                    readers._text(v).replace("_", " ") for v in np.ravel(run.classes)
                ]
                if names[:2] != ["LEFT HAND", "RIGHT HAND"]:
                    raise ValueError("Unexpected hand coding")
            yield (
                run.X,
                starts - 1 + 500,
                np.where(y <= 2, 3 - y, y),
                readers.A_CHANNELS,
                250,
            )
    else:
        raise ValueError("Unsupported dataset")


def external_windows(site, path):
    """Qualify the pre-cue window using only samples strictly before the cue."""
    trials = {"pre": [], "post": []}
    index = 0
    for run, (x, cues, labels, names, fs) in enumerate(continuous(site, path), 1):
        if len(set(names)) != len(names) or np.any(np.diff(cues) <= 0):
            raise ValueError("Invalid montage or chronology")
        keep = [names.index(c) for c in readers.COMMON]
        for j, (cue, y) in enumerate(zip(cues, labels, strict=True)):
            index += 1
            if cue < 2 * fs:
                continue
            for key, stop in (("pre", cue), ("post", cue + 2 * fs)):
                if stop > len(x):
                    continue
                raw = x[cue - 2 * fs : stop, : len(names)].T.astype(float)
                if np.isfinite(raw).all() and np.all(np.ptp(raw, axis=1) > 0):
                    trials[key].append(
                        (raw[keep], index, run, y, labels[j - 1] if j else 0)
                    )
    for key, values in trials.items():
        if not values:
            raise ValueError("No usable trials")
        x, i, r, y, last = zip(*values, strict=True)
        yield key, np.stack(x), fs, np.array([i, r, y, last]).T


def native_windows(root, person, day):
    s = replay.load_contexts(root, person, day)["LR"]
    # All LR trials were complete in the discovery cohort. Reject changed inputs
    # rather than letting eligibility for the pre-cue test depend on later samples.
    if s.counts["invalid_prefix"] or np.any(np.diff(s.runs) < 0):
        raise ValueError("Incomplete or reordered native trials")
    prior = np.r_[0, np.where(np.diff(s.runs) == 0, s.labels[:-1], 0)]
    events = np.column_stack([np.arange(len(s.x)), s.runs, s.labels, prior])
    return s.channels, [
        (key, s.x[:, :, :end], replay.FS, events)
        for key, end in [("pre", 2000), ("post", 4000)]
    ]


def covariance(x, fs, native):
    """Start the causal filter at −2 s. Each input ends exactly at 0 s or 2 s."""
    cue = x.shape[-1] - 2 * fs
    if cue not in (0, 2 * fs):
        raise ValueError("Invalid window length")
    z = analysis._window(x, fs, cue, replay.BANDS["beta"], rate=200 if native else 250)
    return mechanisms._oas(z)


def participant(root, person, *, site, files):
    native = site == "stieger"
    fitted = defaultdict(list)
    result = {"test": {}}
    for day, path in sorted(files.items()):
        if native:
            names, windows = native_windows(root, person, day)
            if result.setdefault("channels", names) != names:
                raise ValueError("Montage changed")
        else:
            windows = external_windows(site, path)
        for key, x, fs, events in windows:
            cov = covariance(x, fs, native)
            if day == (5 if native else 2):
                if len(cov) <= K:
                    raise ValueError("No trials after calibration")
                z = transfer._features(cov, K)[K:]
                result["test"][key] = {"x": z.tolist(), "events": events[K:].tolist()}
            else:
                fitted[key].append(analysis.bridge_train(cov, events[:, 2]))
    result["weights"] = {
        k: transfer._unit(np.mean(w, axis=0)).tolist() for k, w in fitted.items()
    }
    return result


def bacc(predicted, y):
    if not mechanisms._both(y):
        return None
    return float(50 * sum((predicted[y == k] == k).mean() for k in (1, 2)))


def score(test, weights):
    """Freeze predictions first. Only the diagnostic checks see previous targets."""
    predictions = {}
    for key in ("pre", "post"):
        x = np.asarray(test[key]["x"])
        predictions[key] = np.where(x @ weights[key] > 0, 2, 1)
    pre, post = (np.asarray(test[k]["events"]) for k in ("pre", "post"))
    _, a, b = np.intersect1d(pre[:, 0], post[:, 0], return_indices=True)
    if not np.array_equal(pre[a], post[b]):
        raise ValueError("Inconsistent event stream")

    def hands(events):
        return np.isin(events[:, 2], (1, 2))

    ia, ib = hands(pre), hands(post)
    matched = hands(pre[a])
    a, b = a[matched], b[matched]
    _, runs, y, prev = pre[a].T
    before, after = predictions["pre"][a], predictions["post"][b]
    # Use exactly the same observations for the marginal and stratified estimates.
    cells = []
    for run, last in np.unique(np.column_stack([runs, prev]), axis=0):
        ix = (runs == run) & (prev == last)
        if last and mechanisms._both(y[ix]):
            cells.append(ix)
    valid = np.any(cells, axis=0) if cells else np.zeros(len(y), bool)
    known = np.isin(prev, (1, 2))
    row = {
        "n_pre": int(ia.sum()),
        "n_post": int(ib.sum()),
        "n_matched": len(y),
        "n_transitions": int(known.sum()),
        "n_strata": len(cells),
        "n_balanced": int(valid.sum()),
        "pre": bacc(predictions["pre"][ia], pre[ia, 2]),
        "post": bacc(predictions["post"][ib], post[ib, 2]),
        "switch": bacc(3 - prev[known], y[known]),
        "previous_hand": bacc(before[known], prev[known]),
    }
    for key, pred in (("pre", before), ("post", after)):
        row[key + "_matched"] = bacc(pred, y)
        row[key + "_eligible"] = bacc(pred[valid], y[valid])
        row[key + "_balanced"] = (
            float(np.mean([bacc(pred[ix], y[ix]) for ix in cells])) if cells else None
        )
    return row


def summarize(rows):
    primary = []
    secondary = []
    for i, site in enumerate(SOURCE):
        group = [r for r in rows if r["dataset"] == site]

        def values(key, group=group):
            return np.array([r[key] for r in group], float)

        seed = 870215 + i * 20
        main = stats.estimate("pre_minus_chance", values("pre") - 50, "pp", seed=seed)
        primary.append(dict(dataset=site, **main))
        effects = {
            "post_minus_chance": values("post") - 50,
            "post_minus_pre": values("post_matched") - values("pre_matched"),
            "switch_minus_chance": values("switch") - 50,
            "previous_hand_minus_chance": values("previous_hand") - 50,
            "balanced_pre_minus_chance": values("pre_balanced") - 50,
            "balanced_post_minus_chance": values("post_balanced") - 50,
            "pre_balancing_change": values("pre_balanced") - values("pre_eligible"),
            "balanced_post_minus_pre": values("post_balanced") - values("pre_balanced"),
        }
        for j, (key, x) in enumerate(effects.items(), 1):
            secondary.append(
                dict(
                    dataset=site,
                    contrast=key,
                    unit="pp",
                    family="descriptive",
                    seed=seed + j,
                    **stats.descriptive(x, seed=seed + j),
                )
            )
    return stats.holm(primary, "cue_audit") + secondary


def inventory(study, root, native):
    files = {}
    for site in catalog.PRIMARY:
        pairs, _ = catalog.inventory(root, site, False)
        for r in study.transfers(site):
            pid = r["participant"]
            i = int(pid[1:])
            if i not in pairs:
                raise ValueError(f"Missing {site} files for {pid}")
            files[site, pid] = dict(enumerate(pairs[i], 1))
    for row in study.tables["stieger/transfer_visits"]:
        if row["task"] == "LR":
            pid = row["participant"]
            day = int(row["session"])
            path = stieger.session_path(native, int(pid[1:]), day, longitudinal=True)
            if not path.is_file():
                raise ValueError(f"Missing {path.name}")
            files.setdefault(("stieger", pid), {})[day] = path
    return files


def run(study, root, native, cache):
    groups = defaultdict(dict)
    files = inventory(study, root, native)
    cache.mkdir(parents=True, exist_ok=True)
    version = [software()[1], history.digest(Path(__file__))]
    for n, ((site, pid), days) in enumerate(files.items(), 1):
        i = int(pid[1:])
        print(f"Cue audit {n}/{len(files)} · {site} · {pid}", flush=True)
        paths = list(days.values())
        token = _token(version, site, i, paths)
        worker = partial(participant, site=site, files=days)
        groups[site][pid] = checkpoints.part(cache, native, i, token, False, worker)
        if token != _token(version, site, i, paths):
            raise ValueError("Recording changed during analysis")
    rows = []
    for site, subjects in groups.items():
        expected = {
            r["participant"]: r
            for r in (
                study.tables["stieger/transfer_paired"]
                if site == "stieger"
                else study.transfers(site)
            )
        }
        for pid, sample in subjects.items():
            if pid not in expected:
                continue
            donors = [
                v["weights"]
                for p, v in groups[SOURCE[site]].items()
                if v["weights"]
                and (
                    site != "stieger"
                    or (p != pid and v["channels"] == sample["channels"])
                )
            ]
            if not donors:
                raise ValueError("No eligible donors")
            weights = {
                k: transfer._unit(np.mean([v[k] for v in donors], axis=0))
                for k in ("pre", "post")
            }
            row = score(sample["test"], weights)
            ref = expected.pop(pid)
            if site == "stieger":
                matches = np.allclose(
                    [row["pre"], row["post"]],
                    [50 + float(ref["pre_cue"]), float(ref["beta_lr"])],
                    rtol=0,
                    atol=1e-7,
                )
            else:
                matches = (
                    row["n_post"] == int(ref["n_test"])
                    and len(donors) == int(ref["donors"])
                    and abs(row["post"] - float(ref["external_bacc"])) < 1e-7
                )
            if not matches:
                raise ValueError(f"{site}/{pid}: could not reproduce original decoder")
            rows.append(
                dict(
                    dataset=site,
                    participant=pid,
                    trained_on=SOURCE[site],
                    donors=len(donors),
                    **row,
                )
            )
        if expected:
            raise ValueError("Missing audit participants")
    return {"statistics": summarize(rows), "participants": rows}
