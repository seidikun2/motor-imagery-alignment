"""Generate a small Round 4 cache with artificial, label-independent noise.

Use synthetic(Path(tmp)) in a new TemporaryDirectory. The returned namespace
goes directly to window_data.blocks(args, audit). No recording, weights, or
external foundation checkout are required. No existing results are replaced.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import window_data as wd


def synthetic(root, identical=False, *, people=2, days=2, trials=24):
    """Create both MI-12 tasks. Trn1 uses separate views and BarTrn1 matches.

    With identical=True all later dates reuse the first date's EEG, retaining
    separate recording keys. The reader should drop those duplicate blocks.
    """
    if not (1 <= people <= 12 and days >= 1 and trials >= 12 and trials % 4 == 0):
        raise ValueError("Use 1–12 people, positive days and 4k trials with k >= 3")

    root = Path(root)
    results = root / "results"
    results.mkdir(parents=True, exist_ok=False)
    archive = results / "MI-12-round4"
    run = archive / "synthetic"
    run.mkdir(parents=True)

    def write_json(name, data):
        with (run / name).open("x", encoding="utf-8") as file:
            json.dump(data, file)

    config = {
        "windows": {
            "start0": ["781", 0.0],
            "start250": ["781", 0.25],
            "start500": ["781", 0.5],
            "cue": ["cue", 0.0],
        },
        "channels": list(wd.mi12.CHANNELS),
        "sfreq": 200,
        "dataset": "MI-12",
        "reference": "average",
        "duration": 1,
        "band": [0.1, 75],
    }
    tasks = ("Trn1", "BarTrn1")
    total = days * people * trials * len(tasks)
    write_json("summary.json", {"config": config, "common_trials": total})
    folds = {name: [] for name in wd.mi12.WINDOWS}
    directories = {}
    for i, name in enumerate(folds):
        token = f"{i:064x}"
        write_json(f"{name}.json", {"input_cache": token})
        directory = archive / "cache" / token
        directory.mkdir(parents=True)
        directories[name] = directory

    labels = np.arange(trials) % 2
    for person in range(1, people + 1):
        for day in range(1, days + 1):
            for task_id, task in enumerate(tasks):
                seed = [person, 1 if identical else day, task_id]
                rng = np.random.default_rng(seed)
                shape = (trials, len(config["channels"]), 300)
                eeg = rng.normal(size=shape).astype(np.float32) * 1e-5
                eeg -= eeg.mean(axis=1, keepdims=True)
                cue = rng.normal(size=(*shape[:2], 200)).astype(np.float32) * 1e-5
                cue -= cue.mean(axis=1, keepdims=True)
                windows = {
                    "start0": eeg[:, :, :200].copy(),
                    "start250": eeg[:, :, 50:250],
                    "start500": eeg[:, :, 100:],
                    "cue": cue,
                }
                if task == "Trn1":
                    # A single inconsistent overlap must switch the entire block.
                    windows["start0"][0, 0, -1] += 1e-7

                ledger = [
                    {
                        "key": ["wap", f"S{person}", task, day, "artificial", 1600 * i],
                        "label": int(label),
                        "exclusions": [],
                        "interpolated": [],
                        "next_781_s": 1.25,
                    }
                    for i, label in enumerate(labels)
                ]
                record = json.dumps(ledger)
                for name, values in windows.items():
                    path = directories[name] / f"{person}-{day}-{task}.npz"
                    np.savez(path, ledger=record, x=values, y=labels)
                    folds[name].append([[person, day, task], list(range(trials))])

    write_json("folds.json", {"selection": folds})
    parser = argparse.ArgumentParser()
    wd.add_arguments(parser)
    return parser.parse_args(
        [
            "--datasets",
            *wd.PRIVATE,
            "--foundation",
            str(root),
            "--results",
            str(results),
        ]
    )
