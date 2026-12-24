"""Offline controls. All checkpoint weights here are synthetic random initializations."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from mi_alignment.extensive import encoder


class ReleaseTests(unittest.TestCase):
    def test_missing_local_weights_fail(self):
        with TemporaryDirectory() as path, self.assertRaises(FileNotFoundError):
            encoder.load_model(path)


@unittest.skipUnless(
    find_spec("universal_brain"), "Run bash scripts/encoder.sh --test-encoder"
)
class TinyTests(unittest.TestCase):
    size, depth, width = "tiny", 12, 192

    @classmethod
    def setUpClass(cls):
        import universal_brain.launch
        from neuraltrain.pretrain.encoder import load_pretrained_model
        from safetensors.torch import save_model

        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.path = Path(folder.name)
        brain = universal_brain.launch.build_config(["eeg"], size=cls.size)[
            "brain_model_config"
        ]
        spec = {
            "kind": "continuous",
            "in_dim": 1400,
            "shape": [7, 200],
            "frequency": 200.0,
        }
        config = {"brain_model_config": brain, "feature_specs": {"eeg": spec}}
        (cls.path / "config.json").write_text(json.dumps(config))
        fixture = load_pretrained_model(
            cls.path, device="eeg", load_weights=False, random_init_seed=67
        )
        save_model(fixture, cls.path / "model.safetensors")
        cls.model = encoder.load_model(cls.path, size=cls.size)
        cls.x = np.random.default_rng(77).normal(size=(22, 7, 200))
        cls.y = np.tile([1, 2], 11)

    def test_unavailable_cuda_fails_explicitly(self):
        with (
            patch.dict("os.environ", MI_ENCODER_DEVICE="cuda"),
            patch("torch.cuda.is_available", return_value=False),
            self.assertRaises(ValueError),
        ):
            encoder.load_model(self.path, size=self.size)

    def test_release_is_pinned_and_cannot_fall_back_to_random(self):
        with patch(
            "huggingface_hub.snapshot_download",
            side_effect=[FileNotFoundError, self.path],
        ) as hub:
            self.assertEqual(encoder._release("hub", "tiny", None)[0], self.path)
            self.assertTrue(hub.call_args_list[0].kwargs["local_files_only"])
            self.assertEqual(hub.call_args.kwargs["revision"], encoder.REVISION)
        with (
            patch("huggingface_hub.snapshot_download", side_effect=OSError),
            self.assertRaises(RuntimeError),
        ):
            encoder.load_model()

    def test_matches_full_encoder_third_block_before_norm(self):
        import torch
        from universal_brain import load_encoder

        full = load_encoder(self.path, device="eeg", progress=False)
        packed = []
        hook = full.model.encoder.layers["2"].register_forward_hook(
            lambda _model, _inputs, out: packed.append(out.clone())
        )
        with torch.no_grad():
            full(
                encoder._scale(self.x, "cpu"),
                self.model._positions.cpu().repeat(len(self.x), 1, 1),
            )
        hook.remove()
        width = 14 + full.model.config.n_register_tokens
        raw = torch.cat(packed, dim=1).reshape(len(self.x), width, self.width)[:, :14]
        features = self.model.transform(self.x)
        self.assertEqual(features.shape, (22, 14 * self.width))
        np.testing.assert_allclose(
            features, raw.flatten(1).numpy(), atol=2e-5, rtol=2e-5
        )
        np.testing.assert_allclose(
            features[:1], self.model.transform(3 * self.x[:1] + 5), atol=2e-5
        )
        self.assertFalse(
            np.allclose(features, self.model.transform(self.x, random=True))
        )
        meta = self.model.metadata
        self.assertEqual(meta["source"], "local_unverified")
        self.assertEqual(meta["size"], self.size)
        self.assertEqual(meta["depth"], self.depth)
        self.assertEqual(meta["features"], 14 * self.width)
        self.assertIsNone(meta["revision"])
        self.assertNotEqual(meta["frozen_sha256"], meta["random_sha256"])
        json.dumps(meta, allow_nan=False)

    def test_source_only_adaptation_is_independent_and_repeatable(self):
        x, y = self.x[:18], self.y[:18]
        tuned = self.model.finetune(x, y)
        reference = self.model._encoder.state_dict()
        changed = {
            k
            for k, v in tuned._encoder.state_dict().items()
            if not v.equal(reference[k])
        }
        self.assertTrue(changed)
        self.assertTrue(all(k.startswith("model.encoder.layers.2.") for k in changed))
        self.assertEqual(
            self.model.metadata["frozen_sha256"],
            encoder._fingerprint(self.model._encoder),
        )
        self.assertEqual(tuned.metadata["source_trials"], len(x))
        self.assertEqual(
            tuned.metadata["tuned_sha256"],
            self.model.finetune(x, y - 1).metadata["tuned_sha256"],
        )
        held = self.x[18:]
        self.assertFalse(np.allclose(tuned.transform(held), self.model.transform(held)))
        np.testing.assert_array_equal(
            tuned.transform(held, random=True), self.model.transform(held, random=True)
        )
        with self.assertRaises(ValueError):
            tuned.finetune(held, self.y[18:])

    def test_reject_invalid_windows_and_labels(self):
        for x in (self.x[:, :6], self.x[:0], self.x * np.nan, np.zeros_like(self.x)):
            with self.assertRaises(ValueError):
                self.model.transform(x)
        for labels in (self.y[1:], self.y * 0, self.y + 1):
            with self.assertRaises(ValueError):
                self.model.finetune(self.x, labels)


class XTinyTests(TinyTests):
    size, depth, width = "xtiny", 6, 128

    def test_pins_first_successful_hub_download_and_checks_revision(self):
        with (
            TemporaryDirectory() as folder,
            patch("huggingface_hub.model_info") as info,
            patch("huggingface_hub.snapshot_download", return_value=self.path) as hub,
        ):
            pins = Path(folder)
            revision = info.return_value.sha = "a" * 40
            path, repo, sha = encoder._release("hub", "xtiny", pins)
            self.assertEqual(
                (path, repo, sha),
                (self.path, "facebook/universal-brain-xtiny", revision),
            )
            pin = pins / "xtiny.txt"
            self.assertEqual(pin.read_text().strip(), revision)
            info.return_value.sha = "b" * 40
            self.assertEqual(encoder._release("hub", "xtiny", pins)[2], revision)
            info.assert_called_once_with(repo)
            self.assertEqual(hub.call_args.kwargs["revision"], revision)
            pin.write_text("main")
            with self.assertRaises(ValueError):
                encoder._release("hub", "xtiny", pins)

    def test_wrong_size_fails(self):
        with self.assertRaisesRegex(ValueError, "Unexpected UBM tiny architecture"):
            encoder.load_model(self.path, size="tiny")
