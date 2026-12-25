"""Decode left versus right leg imagery within each cached MI-12 block."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from .. import replay_stats
from . import analysis, report, workflow

PER_SIDE = 3
DRAWS = 256
CONTRASTS = ("above_chance_pp", "task_cue_pp", "task_hf_pp", "cosine")


def _balanced(y, k):
    """First k examples of each leg, using only the early labels."""
    return np.sort(np.concatenate([np.flatnonzero(y == side)[:k] for side in (0, 1)]))


def _geometry(v, train, mid, record):
    """Match sample sizes for geometry only. All late trials score BACC."""
    early = analysis._direction(v.x[train], v.y[train])
    rng = np.random.default_rng([replay_stats.SEED, record])

    def sample(side):
        indices = mid + np.flatnonzero(v.y[mid:] == side)
        draws = rng.permuted(np.tile(indices, (DRAWS, 1)), axis=1)
        return v.x[draws[:, :PER_SIDE]]

    left, right = sample(0), sample(1)
    late = right.mean(axis=1) - left.mean(axis=1)
    distances = np.linalg.norm(late, axis=1)
    norms = np.linalg.norm(early) * distances
    # Same pooled scatter as analysis._markers, evaluated per balanced draw.
    scatter = (left.var(axis=1, ddof=1) + right.var(axis=1, ddof=1)).sum(axis=1) / 2
    valid = norms > 0
    cosine = np.clip((late[valid] @ early) / norms[valid], -1, 1)
    valid = scatter > 0
    separation = distances[valid] / np.sqrt(scatter[valid])
    return {
        "cosine": cosine.mean() if len(cosine) else np.nan,
        "late_separation": separation.mean() if len(separation) else np.nan,
    }


def decode(v, record, flagged):
    """One independent fit per block. The split never moves to improve balance."""
    y = v.y
    mid = len(y) // 2
    early, late = analysis._counts(y[:mid]), analysis._counts(y[mid:])
    block = {
        "person": v.person,
        "task": v.task,
        "day": v.day,
        "record": record,
        "flagged": flagged,
        "retained": len(y),
        "switch_pct": 100 * np.mean(np.diff(y) != 0),
        "early_left": early[0],
        "early_right": early[1],
        "late_left": late[0],
        "late_right": late[1],
        "status": "OK",
    }
    if min(*early, *late) < PER_SIDE:
        block["status"] = "Too few per leg in " + (
            "early half" if min(early) < PER_SIDE else "late half"
        )
        return block, []

    train = _balanced(y[:mid], PER_SIDE)
    expanded = _balanced(y[:mid], min(early))
    test = np.arange(mid, len(y))
    block.update(expanded_per_leg=min(early), increased=len(expanded) > len(train))
    block.update(_geometry(v, train, mid, record))
    for phase, rows in (("early", train), ("late", test)):
        markers = analysis._markers(v.x[rows], y[rows], v.erd[rows])
        block[phase + "_erd_n"] = np.isfinite(v.erd[rows]).all(axis=1).sum()
        for key, value in markers.items():
            if phase == "late" and key == "separation":
                continue  # Late separation already uses matched draws.
            block[f"{phase}_{key}"] = value

    trials = [
        {
            "person": v.person,
            "task": v.task,
            "day": v.day,
            "trial": i + 1,
            "leg": int(label),
            "mu_db": v.erd[i, 0],
            "beta_db": v.erd[i, 1],
            "phase": "early" if i < mid else "late",
            "trained": i in train,
            "expanded": i in expanded,
        }
        for i, label in enumerate(y)
    ]
    # Retained-trial parity probes a simple alternating cue schedule without EEG.
    parity = np.arange(len(y))[:, None] % 2
    for name, x, fit in (
        ("task", v.x, train),
        ("cue", v.cue, train),
        ("hf", v.hf, train),
        ("parity", parity, train),
        ("expanded", v.x, expanded),
    ):
        score = np.nan
        if x is not None:
            model = analysis.fit_decoder(x[fit], y[fit])
            pred = model.predict(x[test])
            score = 100 * balanced_accuracy_score(y[test], pred)
            for i, label in zip(test, pred, strict=True):
                trials[i][name + "_pred"] = int(label)
        block[name + "_pct"] = score
    task = block["task_pct"]
    block.update(
        above_chance_pp=task - 50,
        task_cue_pp=task - block["cue_pct"],
        task_hf_pp=task - block["hf_pct"],
        matched_task_pct=task if v.hf is not None else np.nan,
        expanded_gain_pp=block["expanded_pct"] - task,
    )
    return block, trials


def summarize(blocks):
    """Pair within block, then give each participant equal weight within task."""
    ok = blocks.loc[blocks.status.eq("OK")]
    if ok.empty:
        raise ValueError("No blocks have at least three trials per leg in both halves.")
    groups = ok.groupby(["person", "task", "flagged"])
    metrics = [c for c in ok if c.endswith(("_pct", "_pp", "_db", "_separation"))]
    means = groups[[*metrics, "cosine", "expanded_per_leg"]].mean()
    counts = groups.agg(
        blocks=("day", "size"),
        increased_blocks=("increased", "sum"),
        hf_blocks=("hf_pct", "count"),
        cosine_blocks=("cosine", "count"),
        early_erd_n=("early_erd_n", "sum"),
        late_erd_n=("late_erd_n", "sum"),
        early_erd_blocks=("early_mu_db", "count"),
        late_erd_blocks=("late_mu_db", "count"),
    )
    people = counts.join(means).reset_index()
    effects, samples = [], []
    for task in analysis.TASKS:
        group = people[people.task.eq(task)]
        for col in CONTRASTS:
            values = group[col].dropna()
            effect = replay_stats.estimate(
                col, values, "cosine" if col == "cosine" else "pp"
            )
            if 0 < len(values) < 3:
                effect["estimate"] = values.mean()
            effects.append(dict(task=task, **effect))
        for sample, rows in (("All", group), ("Unflagged", group[~group.flagged])):
            values = rows[metrics + ["cosine", "expanded_per_leg"]].mean().to_dict()
            samples.append(
                dict(
                    task=task,
                    sample=sample,
                    n=len(rows),
                    blocks=rows.blocks.sum(),
                    hf_n=rows.hf_pct.count(),
                    hf_blocks=rows.hf_blocks.sum(),
                    increased_blocks=rows.increased_blocks.sum(),
                    **values,
                )
            )
    return {
        "Summary": pd.DataFrame(samples),
        "Effects": pd.DataFrame(replay_stats.holm(effects, "within_block")),
        "People": people,
    }


def run(source, output):
    if output.suffix != ".zip" or source.resolve() == output.resolve():
        raise ValueError("Choose a separate .zip output for the within-block analysis.")
    index, version = workflow.relative_index(source)
    blocks, trials = [], []
    print(
        f"Reading {len(index)} approved blocks from the relative QC cache", flush=True
    )
    for i, r in enumerate(index.itertuples(), 1):
        block, rows = decode(workflow.cached_visit(r), r.record, r.flagged)
        blocks.append(block)
        trials.extend(rows)
        if i % 100 == 0:
            print(f"{i}/{len(index)} blocks checked", flush=True)
    blocks = pd.DataFrame(blocks)
    tables = summarize(blocks)
    tables["Blocks"] = blocks
    tables["Trials"] = pd.DataFrame(trials)
    tables["Run"] = pd.DataFrame(
        [
            dict(
                feature_version=version,
                per_leg=PER_SIDE,
                cosine_draws=DRAWS,
                seed=replay_stats.SEED,
                source_sha256=sha256(source.read_bytes()).hexdigest(),
                **{
                    f"code_{p.stem}": sha256(p.read_bytes()).hexdigest()
                    for p in sorted(Path(__file__).parent.glob("*.py"))
                },
            )
        ]
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    report.write_within(output, tables)
    n = blocks.status.eq("OK").sum()
    print(
        f"{output} · {n}/{len(blocks)} eligible blocks · {tables['Trials'].phase.eq('late').sum()} test trials"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("results/mi12-relative.zip"),
        help="Relative QC ZIP with its matching .parts directory",
    )
    parser.add_argument("--output", type=Path, default=Path("results/mi12-within.zip"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        try:
            run(args.report.expanduser(), args.output.expanduser())
        except (ValueError, FileNotFoundError) as error:
            parser.error(str(error))
        except (BadZipFile, KeyError, EOFError):
            parser.error(
                "Incomplete MI-12 relative report or private audit. Check the original files."
            )


if __name__ == "__main__":
    main()
