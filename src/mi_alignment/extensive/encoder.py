"""Optional UBM XTiny and Tiny adapter. Each fine-tune starts from the same released encoder."""

import hashlib
import os
import re
from copy import deepcopy
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np

from ..data import Unavailable

SIZES = {"xtiny": (6, 128), "tiny": (12, 192)}
REVISION = "ac2d45b0aa5da5dd93c96b5ae90b2204d1b9a769"
FILES = ("config.json", "model.safetensors")
CHANNELS = ("FC1", "FC2", "C3", "Cz", "C4", "CP1", "CP2")
TOKENS = 14
BATCH = 16


def _release(weights, size, pins):
    """Use the companion Tiny revision and pin XTiny on its first successful download."""
    if size not in SIZES:
        raise ValueError(f"Unsupported UBM size {size}")
    repo = f"facebook/universal-brain-{size}"
    revision = None
    pin = None
    if weights == "hub":
        from huggingface_hub import constants, model_info, snapshot_download

        revision = REVISION
        if size == "xtiny":
            if pins is None:
                pins = Path(constants.HF_HOME) / "motor_imagery" / "round4"
            pin = Path(pins).expanduser() / "xtiny.txt"
            if pin.is_file():
                revision = pin.read_text().strip()
            else:
                try:
                    revision = model_info(repo).sha
                except Exception as exc:
                    raise RuntimeError(
                        f"Cannot resolve {repo}. Provide the local release folder."
                    ) from exc
            if not re.fullmatch(r"[a-f0-9]{40}", revision or ""):
                raise ValueError("Expected an immutable UBM XTiny commit SHA")
        options = {"repo_id": repo, "revision": revision, "allow_patterns": list(FILES)}
        try:
            path = Path(snapshot_download(**options, local_files_only=True))
            if not all((path / name).is_file() for name in FILES):
                raise FileNotFoundError
        except (ValueError, OSError):
            try:
                path = Path(snapshot_download(**options))
            except Exception as exc:
                raise RuntimeError(
                    f"Cannot download {repo}@{revision}. Provide the local release folder."
                ) from exc
    else:
        path = Path(weights).expanduser().resolve()
    if not all((path / name).is_file() for name in FILES):
        raise FileNotFoundError("UBM requires config.json and model.safetensors")
    if pin is not None and not pin.exists():
        pin.parent.mkdir(parents=True, exist_ok=True)
        with pin.open("x") as stream:
            stream.write(revision + "\n")
    return path, repo, revision


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _fingerprint(model):
    import torch

    state = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        state.update(name.encode())
        state.update(
            tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        )
    return state.hexdigest()


def _positions(device):
    import mne
    import torch
    from neuralset.extractors.channels import fsaverage_head_to_mni

    info = mne.create_info(list(CHANNELS), 200, "eeg").set_montage("colin27_1005")
    head = np.stack([ch["loc"][:3] for ch in info["chs"]])
    xyz = mne.transforms.apply_trans(fsaverage_head_to_mni(), head)
    if not np.isfinite(xyz).all() or np.max(np.abs(xyz)) >= 0.2:
        raise ValueError("Invalid MNI305 coordinates in metres")
    return torch.as_tensor(xyz, dtype=torch.float32, device=device)


def _block_three(model, device, size):
    """Stop at the third residual stream before the final RMS normalization."""
    import torch

    trunk = model.model.encoder
    shape = (
        len(trunk.layers),
        model.model.config.encoder_dim,
        model.time_patch_size,
        model.spatial_patch_size,
    )
    if shape != (*SIZES[size], 100, 1):
        raise ValueError(f"Unexpected UBM {size} architecture {shape}")
    trunk.layers = torch.nn.ModuleDict(dict(list(trunk.layers.items())[:3]))
    trunk.norm = torch.nn.Identity()
    return model.requires_grad_(False).eval().to(device)


def _scale(x, device):
    """Independent per-window and per-channel scaling, as in the companion benchmark."""
    import torch

    x = np.asarray(x)
    if x.ndim != 3 or x.shape[1:] != (7, 200) or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite, nonempty N × 7 × 200 EEG in microvolts")
    low, center, high = np.percentile(x, [25, 50, 75], axis=-1, keepdims=True)
    if (high <= low).any():
        raise Unavailable("Zero channel IQR")
    scaled = np.clip((x - center) / (high - low), -20, 20)
    return torch.as_tensor(scaled, dtype=torch.float32, device=device)


@dataclass
class UBM:
    _encoder: object
    _control: object
    _positions: object
    metadata: dict

    def _features(self, encoder, x):
        tokens = encoder(x, self._positions.repeat(len(x), 1, 1))
        if (
            tokens.shape != (len(x), TOKENS, self.metadata["width"])
            or not tokens.isfinite().all()
        ):
            raise ValueError("Unexpected or nonfinite UBM tokens")
        return tokens.flatten(1)

    def transform(self, x, *, random=False):
        """Flatten two time patches per channel, excluding register tokens."""
        import torch

        encoder = self._control if random else self._encoder
        batches = _scale(x, self._positions.device).split(BATCH)
        with torch.inference_mode():
            return (
                torch.cat([self._features(encoder, b) for b in batches]).cpu().numpy()
            )

    def finetune(self, x_source, y_source):
        """Adapt only block 3 on one person's labelled source session. Discard the head."""
        import torch

        if self.metadata["stage"] != "frozen":
            raise ValueError("Start each adaptation from the frozen encoder")
        device = self._positions.device
        x = _scale(x_source, device)
        y = np.asarray(y_source)
        if y.shape != (len(x),) or np.unique(y).tolist() not in ([1, 2], [0, 1]):
            raise ValueError(
                "Expected one binary hand label per source trial and both hands"
            )
        labels = torch.as_tensor(y.astype(np.int64), device=device)
        labels = labels - labels.min()
        loss = torch.nn.CrossEntropyLoss(weight=1.0 / labels.bincount().float())
        encoder = deepcopy(self._encoder)
        block = encoder.model.encoder.layers["2"].requires_grad_(True)
        seed = self.metadata["seed"]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            head = torch.nn.Linear(self.metadata["features"], 2).to(device)
        params = [
            {"params": block.parameters(), "lr": 1e-4},
            {"params": head.parameters(), "lr": 1e-3},
        ]
        optimizer = torch.optim.AdamW(params, weight_decay=0.01)
        rng = torch.Generator().manual_seed(seed)
        epochs = 3
        for _ in range(epochs):
            for idx in torch.randperm(len(x), generator=rng).split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                logits = head(self._features(encoder, x[idx]))
                loss(logits, labels[idx]).backward()
                torch.nn.utils.clip_grad_norm_(
                    block.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
        encoder.zero_grad(set_to_none=True)
        encoder.requires_grad_(False)
        metadata = dict(
            self.metadata,
            stage="source_tuned",
            source_trials=len(x),
            tuned_sha256=_fingerprint(encoder),
            epochs=epochs,
            batch_size=BATCH,
            optimizer="AdamW",
            block_lr=params[0]["lr"],
            discarded_head_lr=params[1]["lr"],
            weight_decay=0.01,
            block_gradient_clip=1.0,
            loss="balanced cross-entropy",
        )
        return UBM(encoder, self._control, self._positions, metadata)


def load_model(weights="hub", seed=42, *, size="tiny", pins=None):
    """Load a pinned Hub release or local safetensors and a matched random encoder."""
    path, repo, revision = _release(weights, size, pins)
    depth, width = SIZES[size]
    import torch
    import universal_brain  # Registers the CPU fallback before importing NeuralTrain.
    from neuraltrain.pretrain.encoder import load_encoder as initialize

    device = os.environ.get("MI_ENCODER_DEVICE", "cpu")
    if device not in ("cpu", "cuda") or (
        device == "cuda" and not torch.cuda.is_available()
    ):
        raise ValueError("MI_ENCODER_DEVICE must be cpu or an available cuda device")
    frozen = _block_three(
        universal_brain.load_encoder(path, device="eeg", progress=False), device, size
    )
    random = initialize(path, device="eeg", load_weights=False, random_init_seed=seed)
    control = _block_three(random, device, size)
    metadata = {
        "model": repo,
        "size": size,
        "depth": depth,
        "width": width,
        "source": "hub" if weights == "hub" else "local_unverified",
        "revision": revision,
        "device": device,
        "seed": int(seed),
        "config_sha256": _digest(path / FILES[0]),
        "weights_sha256": _digest(path / FILES[1]),
        "frozen_sha256": _fingerprint(frozen),
        "random_sha256": _fingerprint(control),
        "stage": "frozen",
        "layer": 3,
        "features": TOKENS * width,
        "tokens": TOKENS,
        "channels": [c.upper() for c in CHANNELS],
        "montage": "colin27_1005 template, MNI305 metres",
        "sampling_hz": 200,
        "scaling": "median/IQR per trial and channel, clipped to ±20",
        "pretraining": "Stieger, OpenBMI and BNCI2014_001 eligible. Actual exposure unknown.",
        "versions": {
            k: version(k)
            for k in ("torch", "universal-brain", "neuraltrain", "neuralset")
        },
    }
    return UBM(frozen, control, _positions(device), metadata)
