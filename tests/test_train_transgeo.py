import csv
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from torch import nn

from lunar_xview.transgeo_dataset import load_transgeo_panorama
from lunar_xview.transgeo_model import TransGeoModel
from lunar_xview.train_transgeo import check_config, parse_args
from lunar_xview.train_finetune import IndexedPanoramas, train_epoch
from lunar_xview.validate import model_from_config
from test_train_finetune import Images, TinyGrid


class TinyVisionTransformer(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.blocks = nn.ModuleList(nn.Linear(3, 3) for _ in range(4))
        self.norm = nn.LayerNorm(3)
        self.head = nn.Linear(3, num_classes)
        self.head_dist = nn.Linear(3, num_classes)
        self.checkpointing = False

    def set_grad_checkpointing(self, enable=True):
        self.checkpointing = enable

    def forward(self, images):
        features = images.mean((-1, -2))
        for block in self.blocks:
            features = block(features)
        features = self.norm(features)
        return (self.head(features) + self.head_dist(features)) / 2


class TransGeoTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(
            backbone="deit_small_distilled_patch16_224",
            drop_path=0.1,
            gradient_checkpointing=True,
            mixed_precision=False,
            image_batch_size=2,
            embedding_dim=4,
            pretrained=True,
            panorama_trainable_blocks=2,
            map_trainable_blocks=1,
        )
        self.factory = patch(
            "lunar_xview.transgeo_model.timm.create_model",
            side_effect=lambda *args, **kwargs: TinyVisionTransformer(kwargs["num_classes"]),
        )
        self.mock_factory = self.factory.start()
        self.addCleanup(self.factory.stop)

    def test_two_independent_branches_and_normalized_outputs(self):
        model = TransGeoModel(self.cfg)
        self.assertNotEqual(
            model.pano_encoder.head.weight.data_ptr(),
            model.map_encoder.head.weight.data_ptr(),
        )
        self.assertEqual(
            [block.weight.requires_grad for block in model.pano_encoder.blocks],
            [False, False, True, True],
        )
        self.assertEqual(
            [block.weight.requires_grad for block in model.map_encoder.blocks],
            [False, False, False, True],
        )
        self.assertTrue(model.pano_encoder.head.weight.requires_grad)
        self.assertTrue(model.map_encoder.head_dist.weight.requires_grad)
        panorama = torch.randn(3, 3, 16, 24)
        maps = torch.randn(5, 3, 16, 16)
        q, m = model(panorama, maps)
        self.assertEqual(q.shape, (3, 4))
        self.assertEqual(m.shape, (5, 4))
        torch.testing.assert_close(q.norm(dim=1), torch.ones(3))
        torch.testing.assert_close(m.norm(dim=1), torch.ones(5))
        (q @ m.T).sum().backward()
        self.assertIsNotNone(model.pano_encoder.head.weight.grad)
        self.assertIsNotNone(model.map_encoder.head.weight.grad)
        self.assertTrue(all(call.kwargs["pretrained"] is True
                            for call in self.mock_factory.call_args_list))
        restored = model_from_config(dict(self.cfg, model_type="transgeo"))
        restored.load_state_dict(model.state_dict(), strict=True)
        self.assertTrue(all(call.kwargs["pretrained"] is False
                            for call in self.mock_factory.call_args_list[-2:]))
        model.eval()
        restored.eval()
        with torch.inference_mode():
            torch.testing.assert_close(model.encode_panorama(panorama),
                                       restored.encode_panorama(panorama))

    def test_requires_grad_checkpoint_support_when_enabled(self):
        class NoCheckpointing(TinyVisionTransformer):
            set_grad_checkpointing = None

        with patch("lunar_xview.transgeo_model.timm.create_model",
                   side_effect=lambda *args, **kwargs: NoCheckpointing(kwargs["num_classes"])):
            with self.assertRaisesRegex(ValueError, "gradient checkpointing"):
                TransGeoModel(self.cfg)

    def test_full_panorama_resize_and_dedicated_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "panorama.png"
            Image.new("RGB", (96, 24), color=(100, 120, 140)).save(path)
            image = load_transgeo_panorama(
                path, dict(ground_width=48, ground_height=16)
            )
        self.assertEqual(image.shape, (3, 16, 48))
        self.assertTrue(torch.isfinite(image).all())

        with patch("sys.argv", ["train_transgeo"]):
            _, cfg = parse_args()
        self.assertEqual(cfg["model_type"], "transgeo")
        self.assertEqual(cfg["footprint_m"], 2048)
        self.assertTrue(cfg["pretrained"])
        check_config(cfg)

    def test_all_blocks_is_full_encoder_finetuning(self):
        cfg = dict(self.cfg, panorama_trainable_blocks=4, map_trainable_blocks=4)
        model = TransGeoModel(cfg)
        self.assertTrue(all(parameter.requires_grad for parameter in model.pano_encoder.parameters()))
        self.assertTrue(all(parameter.requires_grad for parameter in model.map_encoder.parameters()))

    def test_zero_blocks_keeps_deit_heads_trainable(self):
        cfg = dict(self.cfg, panorama_trainable_blocks=0, map_trainable_blocks=0)
        model = TransGeoModel(cfg)
        for encoder in (model.pano_encoder, model.map_encoder):
            self.assertTrue(all(not parameter.requires_grad for block in encoder.blocks
                                for parameter in block.parameters()))
            self.assertTrue(all(parameter.requires_grad for parameter in encoder.head.parameters()))
            self.assertTrue(all(parameter.requires_grad for parameter in encoder.head_dist.parameters()))

    def test_old_checkpoints_default_to_full_encoder(self):
        cfg = dict(self.cfg, pretrained=False)
        cfg.pop("panorama_trainable_blocks")
        cfg.pop("map_trainable_blocks")
        model = TransGeoModel(cfg)
        self.assertEqual(model.panorama_trainable_blocks, len(model.pano_encoder.blocks))
        self.assertEqual(model.map_trainable_blocks, len(model.map_encoder.blocks))

    def test_accumulation_flushes_the_final_partial_group(self):
        model = TransGeoModel(self.cfg)
        grid = TinyGrid()
        dataset = Images(torch.randn(3, 3, 4, 4), [])
        loader = torch.utils.data.DataLoader(
            IndexedPanoramas(dataset), batch_size=1, shuffle=False
        )
        positive = torch.zeros(3, len(grid), dtype=torch.bool)
        positive[:, :2] = True
        bank = torch.nn.functional.normalize(torch.randn(len(grid), 4), dim=1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        cfg = dict(positives=2, random_negatives=1, hard_negatives=1, temperature=0.07)
        stats = train_epoch(
            model, loader, grid, torch.arange(len(grid)), positive, bank, optimizer,
            scaler, torch.Generator().manual_seed(4), cfg, 1, csv.writer(io.StringIO()),
            gradient_accumulation=2,
        )
        self.assertEqual(stats["optimizer_steps"], 2)
        self.assertEqual(stats["skipped_steps"], 0)


if __name__ == "__main__":
    unittest.main()
