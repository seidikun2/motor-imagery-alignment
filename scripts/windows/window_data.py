"""Local trial segments. No downloads or participant information in the audit.

Stieger and BNCI start at cue +0.5 s. MI-12 starts at event 781.
One denotes right, bilateral (UD), or either unilateral hand (2D).
Zero denotes left or instructed rest. The 2D task excludes bilateral imagery.

Visit scope: available Stieger S1-S11 and both BNCI files, even if unpaired.
MI-12 uses every entry in the selected Round 4 folds.json common roster.
The archived design includes the first 80% of paired dates per person.
Later dates and uncached recordings are outside this reader's MI-12 results.

MI-12 excludes trials repaired in any selected window. Each recording has one
source. Prefer validated native samples. Without a local original, use a 1.5 s
cache segment only when every overlap matches exactly. Otherwise use three
independent 1 s views starting at 0, 250 and 500 ms after 781, all with the
same trial mask. For source="views", x is the actual middle view, not a basis
for extracting longer intervals. Failed native validation never enables fallback.
"""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.io import loadmat

from mi_alignment import stieger
from mi_alignment.comparison import mi12, sources
from mi_alignment.comparison.learning import validation
from mi_alignment.paper.longitudinal import find_root
from mi_alignment.replication import catalog, readers


@dataclass(repr=False)
class Block:
    dataset: str
    subject: str
    visit: str
    x: np.ndarray
    fs: int
    y: np.ndarray
    early: np.ndarray
    channels: list[str]
    flagged: bool | None = None
    source: str = "public"
    fixation: np.ndarray | None = None
    views: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None


PRIVATE = ("mi12_Trn1", "mi12_BarTrn1")
TASKS = {"stieger_LR": 1, "stieger_UD": 2, "stieger_2D": 3}
DATASETS = (*PRIVATE, *TASKS, "bnci2a")
ERRORS = (*sources.ERRORS, ImportError, OverflowError)


def add_arguments(parser):
    project = Path.cwd()
    if not (project / "src/mi_alignment").is_dir():
        checkout = Path(stieger.__file__).resolve().parents[2]
        if (checkout / "src/mi_alignment").is_dir():
            project = checkout
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--native", type=Path, help="Local Stieger MAT directory")
    parser.add_argument("--root", type=Path, help="BNCI root or 001-2014 directory")
    parser.add_argument(
        "--foundation",
        type=Path,
        default=project.parent / "motor-imagery-foundation-models",
        help="MI-12 foundation checkout. Only selected Round 4 dates enter.",
    )
    parser.add_argument("--results", type=Path, default=project / "results")


def _block(
    site,
    subject,
    visit,
    x,
    fs,
    y,
    early,
    channels,
    counts,
    *,
    views=None,
    fixation=None,
):
    """Complete, finite, nonflat segments. Never move the original split."""
    y, early = np.asarray(y, int), np.asarray(early, bool)
    x = np.asarray(x, dtype=float)
    samples = fs if views is not None else round(1.5 * fs)
    if (
        x.shape != (len(y), len(channels), samples)
        or y.ndim != 1
        or early.shape != y.shape
        or not np.isin(y, [0, 1]).all()
        or np.any(early[1:] & ~early[:-1])
    ):
        raise ValueError("Invalid trial layout")
    ok = np.ones(len(y), dtype=bool)
    for window in (x,) if views is None else views:
        if window.shape != x.shape:
            raise ValueError("Inconsistent views")
        ok &= np.isfinite(window).all(axis=(1, 2)) & (np.ptp(window, axis=2) > 0).all(
            axis=1
        )
    counts[site, "invalid_signal_trials"] += int((~ok).sum())
    # A duplicate in the test half must not repeat a calibration trial.
    seen = set()
    for i in np.flatnonzero(ok):
        digest = sha256(np.ascontiguousarray(x[i])).digest()
        if digest in seen:
            ok[i] = False
            counts[site, "duplicate_trials"] += 1
        seen.add(digest)
    if not ok.any():
        return None
    retained = None if views is None else tuple(w[ok] for w in views)
    return Block(
        site,
        str(subject),
        str(visit),
        x[ok] if retained is None else retained[1],
        int(fs),
        y[ok],
        early[ok],
        list(channels),
        views=retained,
        fixation=None if fixation is None else fixation[ok],
    )


def _stieger_session(path, selected, counts):
    """Use the result marker as an epoch boundary. Ignore success and artifact flags."""
    b = loadmat(path, variable_names=["BCI"], squeeze_me=True, struct_as_record=False)[
        "BCI"
    ]
    labels = [str(c).strip().upper() for c in np.ravel(b.chaninfo.label)]
    if b.SRATE != 1000 or len(set(labels)) != len(labels):
        raise ValueError("Invalid Stieger rate or channels")
    picks = [labels.index(c) for c in readers.COMMON]
    events = np.atleast_1d(b.TrialData).ravel(order="F")
    signals = b.data.ravel(order="F")
    clocks = b.time.ravel(order="F")
    if len(events) != len(signals) or len(events) != len(clocks):
        raise ValueError("Misaligned Stieger cells")
    out = {}
    for site in selected:
        task = TASKS[site]
        indices = [i for i, t in enumerate(events) if t.tasknumber == task]
        runs = np.array(
            [stieger.optional_scalar(events[i], "runnumber") for i in indices]
        )
        order = np.unique(runs)
        if (
            len(order) != 6
            or not np.isfinite(runs).all()
            or np.any(runs % 1)
            or np.any(np.diff(runs) < 0)
        ):
            counts[site, "invalid_runs_blocks"] += 1
            continue
        rows = []
        for i, run in zip(indices, runs, strict=True):
            target = stieger.optional_scalar(events[i], "targetnumber")
            if target not in stieger.CLASSES[stieger.TASKS[task]]:
                counts[site, "invalid_target_trials"] += 1
                continue
            if task == 3 and target == 3:
                counts[site, "bilateral_excluded_trials"] += 1
                continue
            signal, clock = signals[i], clocks[i].ravel()
            if signal.shape != (len(labels), len(clock)) or len(clock) < 4000:
                counts[site, "short_or_misaligned_trials"] += 1
                continue
            try:
                stieger.time_unit(clock[:4000])
            except sources.Unavailable:
                counts[site, "invalid_clock_trials"] += 1
                continue
            try:
                stieger.check_result(events[i], len(clock), [])
            except sources.Unavailable:
                counts[site, "invalid_result_boundary_trials"] += 1
                continue
            y = int(target == 1 if task == 1 else target != 4)
            rows.append((signal[picks, 2500:4000], y, run < order[3]))
        if rows:
            out[site] = tuple(zip(*rows, strict=True))
    return out


def _public_stieger(native, selected, counts):
    if not native.is_dir():
        for site in selected:
            counts[site, "directory_unavailable"] += 1
        return
    for person in range(1, 63):
        for day in range(1, 12):
            path = native / f"S{person}_Session_{day}.mat"
            if not path.is_file():
                for site in selected:
                    counts[site, "missing_blocks"] += 1
                continue
            try:
                records = _stieger_session(path, selected, counts)
            except ERRORS:
                for site in selected:
                    counts[site, "unreadable_blocks"] += 1
                continue
            for site, (x, y, early) in records.items():
                yield _block(
                    site, person, day, x, 1000, y, early, readers.COMMON, counts
                )


def _bnci_session(path, person, day, counts):
    site = "bnci2a"
    runs = list(readers.continuous(site, path))
    half = sum(len(r[1]) for r in runs) // 2
    rows, position = [], 0
    for signal, cues, labels, channels, fs in runs:
        if fs != 250:
            raise ValueError("Unexpected BNCI rate")
        picks = [channels.index(c) for c in readers.COMMON]
        for j, (cue, target) in enumerate(zip(cues, labels, strict=True)):
            first = position < half
            position += 1
            if target not in (1, 2):
                counts[site, "nonhand_trials"] += 1
                continue
            start, end = int(cue) + fs // 2, int(cue) + 2 * fs
            # The next BNCI trial starts two seconds before its cue.
            limit = cues[j + 1] - 2 * fs if j + 1 < len(cues) else len(signal)
            if start < 0 or end > min(limit, len(signal)):
                counts[site, "boundary_trials"] += 1
                continue
            # readers.continuous has already changed native right=2 to right=1.
            rows.append((signal[start:end, picks].T, int(target == 1), first))
    if rows:
        x, y, early = zip(*rows, strict=True)
        return _block(site, person, day, x, 250, y, early, readers.COMMON, counts)


def _public_bnci(native, root, counts):
    site = "bnci2a"
    folder = find_root(native, root, allow_partial=True)
    if folder is None or not folder.is_dir():
        counts[site, "directory_unavailable"] += 1
        return
    if (folder / catalog.FOLDERS[site]).is_dir():
        folder = folder / catalog.FOLDERS[site]
    for person in range(1, catalog.COUNTS[site] + 1):
        for day, (name, _) in enumerate(catalog.links(site, person), 1):
            path = folder / name
            if not path.is_file():
                counts[site, "missing_blocks"] += 1
                continue
            try:
                yield _bnci_session(path, person, day, counts)
            except ERRORS:
                counts[site, "unreadable_blocks"] += 1


def _overlap(data):
    """Windows can be filtered independently. Require exact shared samples."""
    a, b, c = (data[k] for k in ("start0", "eeg", "start500"))
    if any(w.shape != (len(data["y"]), len(mi12.CHANNELS), 200) for w in (a, b, c)):
        raise ValueError("Invalid Round 4 array")
    return (a[..., 50:] == b[..., :150]).all(axis=(1, 2)) & (
        b[..., 50:] == c[..., :150]
    ).all(axis=(1, 2))


class _NativeRejected(ValueError):
    """Only fixed audit codes, never paths or identifiers."""


def _native_mi12(path, selection):
    """Re-extract complete intervals from validated raw sources at the native rate."""
    from motor_imagery.datasets import wap

    keys, y, pos, n, delay, _, _ = mi12.read_window(*selection["start250"])
    checks, rows, _ = validation._native(path, keys, y, pos, delay, n)
    expected_header = "matches_mne" if path.suffix.lower() == ".gdf" else "not_gdf"
    if checks.get("header") != expected_header:
        raise _NativeRejected("native_header_error_blocks")
    if checks.get("order_errors") != 0 or not np.array_equal(rows, np.arange(len(y))):
        raise _NativeRejected("native_order_error_blocks")
    if (
        checks.get("timing") != "matched"
        or checks.get("native_cues") != n
        or checks.get("matched_trials") != len(y)
    ):
        raise _NativeRejected("native_timing_error_blocks")
    with wap._open(path) as raw:
        if path.suffix.lower() == ".gdf":
            wap._apply_template(raw, {"channel_source": "fif_labels"})
        rate = float(raw.info["sfreq"])
        if not rate.is_integer() or rate < 100 or checks.get("sfreq_hz") != rate:
            raise _NativeRejected("native_rate_error_blocks")
        fs = int(rate)
        events, cuts = mi12._timeline(raw)
        x = np.full((len(y), len(mi12.CHANNELS), round(1.5 * fs)), np.nan)
        fixation = np.full((len(y), len(mi12.CHANNELS), fs), np.nan)
        for i, key in enumerate(keys):
            cue = int(key[-1])
            start = cue + round(delay[i] * fs)
            stop = start + x.shape[-1]
            inside = [(t, c) for t, c in events if cue <= t < stop]
            if (
                inside != [(cue, 769 + y[i]), (start, 781)]
                or start < raw.first_samp
                or stop > raw.first_samp + raw.n_times
                or any(a < stop and b >= start for a, b in cuts)
            ):
                continue
            x[i] = (
                raw.get_data(
                    picks=list(mi12.CHANNELS),
                    start=start - raw.first_samp,
                    stop=stop - raw.first_samp,
                    reject_by_annotation="NaN",
                )
                * 1e6
            )
            pre = cue + round(mi12.INTERVAL[0] * fs)
            if (
                pre >= raw.first_samp
                and mi12._verified(
                    events, cuts, cue, delay[i], fs, raw.first_samp + raw.n_times
                )
                and not any(
                    t < cue and c == 781 and t + x.shape[-1] > pre for t, c in events
                )
            ):
                fixation[i] = (
                    raw.get_data(
                        picks=list(mi12.CHANNELS),
                        start=pre - raw.first_samp,
                        stop=pre - raw.first_samp + fs,
                        reject_by_annotation="NaN",
                    )
                    * 1e6
                )
    return x, fs, fixation


def _private_block(site, job, counts):
    subject, visit, paths, _, load = job
    key, selection, reported = load.args[:3]
    # Enforce trial keys, order, original positions and delays in all four windows.
    data = mi12.session(key, selection, reported, None)
    matched = _overlap(data)
    counts[site, "cache_overlap_mismatch_trials"] += int((~matched).sum())
    keep = ~data["repair"]
    counts[site, "repaired_excluded_trials"] += int((~keep).sum())
    if not keep.any():
        counts[site, "no_unrepaired_trials_blocks"] += 1
        return None
    views = fixation = None
    available = len(paths) > len(mi12.WINDOWS)
    if available:
        try:
            x, fs, fixation = _native_mi12(paths[-1], selection)
        except (FileNotFoundError, PermissionError):
            available = False
        except _NativeRejected as error:
            counts[site, str(error)] += 1
            return None
        except ERRORS:
            counts[site, "native_unverified_blocks"] += 1
            return None
    if available:
        counts[site, "native_blocks"] += 1
        x = x[keep]
        fixation = fixation[keep]
        source = "native"
    elif matched.all():
        x = np.concatenate(
            (data["start0"][keep], data["start500"][keep, :, 100:]), axis=2
        )
        fs = 200
        counts[site, "matched_cache_blocks"] += 1
        source = "cache"
    else:
        # A partial mismatch switches the entire recording, never just one trial.
        views = tuple(data[k][keep] for k in ("start0", "eeg", "start500"))
        x, fs, source = views[1], 200, "views"
        counts[site, "independent_views_blocks"] += 1
    block = _block(
        site,
        subject,
        visit,
        x,
        fs,
        data["y"][keep],
        data["first"][keep],
        data["channels"],
        counts,
        views=views,
        fixation=fixation,
    )
    if block is not None:
        block.source = source
        if data["report_known"]:
            block.flagged = bool(data["reported"])
    return block


def _private(args, selected, counts):
    config = SimpleNamespace(
        datasets=selected,
        models=(),
        foundation=args.foundation,
        results=args.results,
        native=args.native or args.results,
        zuo=None,
        imu=None,
    )
    try:
        jobs, _, _, _ = sources.inventory(config)
    except ERRORS:
        jobs = {}
    for site in selected:
        if not jobs.get(site):
            counts[site, "round4_unavailable"] += 1
        counts[site, "round4_roster_blocks"] += len(jobs.get(site, []))
        for job in sorted(jobs.get(site, []), key=lambda j: j[:2]):
            try:
                yield _private_block(site, job, counts)
            except ERRORS:
                counts[site, "invalid_round4_blocks"] += 1


def blocks(args, audit):
    """Yield one visit at a time. Emit only pooled counts on completion."""
    sites = tuple(dict.fromkeys(args.datasets))
    counts = Counter()
    streams = []
    private = [s for s in sites if s in PRIVATE]
    public = [s for s in sites if s in TASKS]
    if private:
        streams.append(_private(args, private, counts))
    if public or "bnci2a" in sites:
        native = args.native or sources.stieger_directory()
        if public:
            streams.append(_public_stieger(native, public, counts))
        if "bnci2a" in sites:
            streams.append(_public_bnci(native, args.root, counts))
    seen = set()
    for stream in streams:
        for block in stream:
            if block is not None:
                fingerprint = (
                    block.dataset,
                    sha256(np.ascontiguousarray(block.x)).digest(),
                )
                if fingerprint in seen:
                    counts[block.dataset, "duplicate_blocks"] += 1
                    continue
                seen.add(fingerprint)
                counts[block.dataset, "loaded_blocks"] += 1
                counts[block.dataset, "loaded_trials"] += len(block.y)
                yield block
    audit.extend(
        {"dataset": site, "status": status, "count": int(n)}
        for (site, status), n in sorted(counts.items())
        if n
    )
