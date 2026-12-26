"""Optional Braindecode models. Keep a fixed calibration budget within each comparison."""

from dataclasses import dataclass, field, replace
from importlib.util import module_from_spec, spec_from_file_location

import numpy as np

from . import cache, decoding
from .features import balanced

OPTIONS = ("ubm", "cbramod", "eegnex", "conformer")


@dataclass
class Suite:
    backend: object = None
    enabled: tuple = ()
    frozen: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def signature(self):
        return self.enabled, self.metadata


def setup(models, weights, issues, foundation):
    suite = Suite()
    if not set(models) - {"ubm"}:
        return suite
    try:
        import braindecode
        import torch

        plugin = foundation / "src" / "motor_imagery" / "paired_models.py"
        spec = spec_from_file_location("paired_models", plugin)
        backend = module_from_spec(spec)
        spec.loader.exec_module(backend)
        suite.backend = backend
        torch.set_num_threads(1)
        suite.metadata.update(
            torch=str(torch.__version__),
            braindecode=braindecode.__version__,
            seeds=str(backend.SEEDS),
            epochs=backend.EPOCHS,
            extension_sha256=cache.sha(plugin),
        )
        suite.enabled = tuple(k for k in models if k in backend.SUPERVISED)
        if "cbramod" in models:
            suite.frozen, info = backend.cbramod(weights)
            suite.metadata.update(info)
    except Exception as error:  # noqa: BLE001 - optional external loaders use provider-specific errors
        # Optional packages and external checkpoints must not stop the classical analysis.
        name = (
            "CBraMod release" if suite.metadata else "Braindecode or paired_models.py"
        )
        issues.append(
            {
                "dataset": "models",
                "reason": name + " unavailable / " + type(error).__name__,
            }
        )
        print(name, "unavailable", type(error).__name__, flush=True)
    return suite


def pool(v, past):
    """Up to 24 samples per class and visit. No future trials in training."""
    parts = []
    for block in [*past[-3:], v]:
        idx = block.early if block is v else np.r_[block.early, block.test]
        count = min(24, np.bincount(block.y[idx], minlength=2).min())
        parts.append((block, balanced(block.y, idx, count)))
    return parts


def _average(values):
    return {
        k: float(np.mean([v[k] for v in values]))
        for k in values[0]
        if values[0][k] is not None
    }


def _supervised(suite, name, v, parts, seed):
    train = np.concatenate([s.x["_epochs"][idx] for s, idx in parts])
    labels = np.concatenate([s.y[idx] for s, idx in parts])
    pred, cost = suite.backend.predict(
        name, train, labels, v.x["_epochs"][v.test], seed
    )
    return dict(decoding.score(v, pred), **cost)


def _probe(suite, model, v):
    idx = np.r_[v.train, v.test]
    x, ms = suite.backend.embed(model, v.x["_epochs"][idx])
    z = np.zeros((len(v.y), x.shape[1]), np.float32)
    z[idx] = x
    target = replace(v, x={"tokens": z})
    return dict(decoding.fit(target, "tokens", [(target, v.train)]), extract_ms=ms)


def assess(suite, v, past, scores, issues):
    """No architecture selection on these outcomes. Failures are local to a model."""
    if suite.frozen:
        try:
            values = [_probe(suite, m, v) for m in suite.frozen]
            scores["cbramod"] = values[0]
            scores["cbramod_random"] = _average(values[1:])
        except decoding.ERRORS as error:
            issues.append("cbramod_" + type(error).__name__)
    if suite.enabled:
        parts = pool(v, past)
        if sum(len(idx) for _, idx in parts) < 24:
            return
        for name in ("power", "oas", *suite.enabled):
            try:
                if name in suite.enabled:
                    scores[name] = _average(
                        [
                            _supervised(suite, name, v, parts, seed)
                            for seed in suite.backend.SEEDS
                        ]
                    )
                else:
                    scores["pool_" + name] = decoding.fit(v, name, parts)
            except decoding.ERRORS as error:
                issues.append(name + "_pool_" + type(error).__name__)
