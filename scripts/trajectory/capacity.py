"""Measure the effect of update count with an unchanged EEGNet and training set."""

from hashlib import sha256

import calibration as cal
import numpy as np

from mi_alignment import checkpoints

STEPS = (12, 60)


def setup(requested, issues):
    if not requested:
        return {}
    try:
        import braindecode
        import torch
        from braindecode.models import EEGNet

        torch.set_num_threads(1)
        return {
            "torch": str(torch.__version__),
            "braindecode": braindecode.__version__,
            "model": EEGNet.__name__,
            "seeds": cal.SEEDS,
            "updates": STEPS,
        }
    except (ImportError, RuntimeError, OSError, AttributeError, ValueError) as error:
        issues.append(
            {
                "dataset": "models",
                "reason": "EEGNet unavailable / " + type(error).__name__,
            }
        )
        return {}


def _inputs(epochs, labels):
    """One second at 200 Hz, with labels covering only the training prefix."""
    x, y = np.asarray(epochs), np.asarray(labels)
    if (
        x.ndim != 3
        or x.shape[1] < 1
        or x.shape[2] != 200
        or x.dtype.kind != "f"
        or y.ndim != 1
        or y.dtype.kind not in "biu"
        or set(y) != {0, 1}
        or len(y) >= len(x)
    ):
        raise ValueError("Invalid EEGNet input or split")
    with np.errstate(over="ignore"):
        x = np.ascontiguousarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite EEGNet input")
    return x, np.ascontiguousarray(y, dtype=np.int64)


def train(epochs, labels):
    epochs, labels = _inputs(epochs, labels)
    import torch
    from braindecode.models import EEGNet

    n = len(labels)
    x = torch.tensor(epochs, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)
    x = (x - x[:n].mean((0, 2), keepdim=True)) / x[:n].std(
        (0, 2), keepdim=True
    ).clamp_min(1e-6)
    scores = {f"eegnet{k}": [] for k in STEPS}
    for seed in cal.SEEDS:
        torch.manual_seed(seed)
        model = EEGNet(n_chans=x.shape[1], n_times=200, sfreq=200, n_outputs=2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        for k in range(1, max(STEPS) + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x[:n]), y)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite EEGNet loss")
            loss.backward()
            optimizer.step()
            if k in STEPS:
                with torch.inference_mode():
                    z = model.eval()(x[n:])
                    scores[f"eegnet{k}"].append((z[:, 1] - z[:, 0]).numpy())
    return {}, {k: np.mean(v, axis=0) for k, v in scores.items()}


def predictor(folder, version, checkpoint, counts):
    def predict(epochs, labels):
        counts["network_requests"] += 1
        epochs, labels = _inputs(epochs, labels)
        # The key includes the ordered training labels and all input samples, never test labels.
        key = checkpoints.digest(
            [
                version,
                STEPS,
                cal.SEEDS,
                epochs.shape,
                sha256(epochs).hexdigest(),
                labels.tolist(),
            ]
        )

        def validate(data):
            if set(data) != {f"eegnet{k}" for k in STEPS} or not all(
                cal.valid_score(v, len(epochs) - len(labels)) for v in data.values()
            ):
                raise ValueError("Invalid cached EEGNet scores")

        def compute():
            meta, scores = train(epochs, labels)
            # The shared checkpoint validates on load only. Never persist a partial ensemble.
            validate(scores)
            return meta, scores

        _, scores, hit = checkpoint(folder, key, compute, validate=validate)
        validate(scores)
        counts["network_fits"] += int(not hit)
        counts["network_reused"] += int(hit)
        return scores

    return predict
