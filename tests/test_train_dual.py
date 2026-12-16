"""Indipendenza dei rami, stadi selettivi, BatchNorm e checkpoint duali."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from lunar_xview.config import MEAN, STD, load_config
from lunar_xview.dual_model import ENCODER, STAGES, DualEncoderModel, parse_stages
from lunar_xview.train_dual import main, parse_config
from lunar_xview.train_grid import grid_loss
from lunar_xview.validate import model_from_config
from test_train_finetune import Images, TinyGrid


class TinyEfficientNet(nn.Module):
    num_features = 12
    pretrained_cfg = dict(mean=MEAN, std=STD)

    def __init__(self):
        super().__init__()
        self.conv_stem = nn.Conv2d(3, 8, 1)
        self.bn1 = nn.BatchNorm2d(8)
        self.blocks = nn.Sequential(*[nn.Sequential(nn.Conv2d(8, 8, 1), nn.BatchNorm2d(8), nn.SiLU())
                                      for _ in range(7)])
        self.conv_head = nn.Conv2d(8, 12, 1)
        self.bn2 = nn.BatchNorm2d(12)

    def forward(self, images):
        x = self.blocks(self.bn1(self.conv_stem(images)))
        return self.bn2(self.conv_head(x)).mean((-1, -2))


class DualTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8)
        self.cfg = load_config()
        self.cfg.update(encoder=ENCODER, model_type='dual_efficientnet_b0', sectors=2,
                        embedding_dim=4, mixed_precision=False, image_batch_size=2,
                        panorama_stages=['5', '6', 'head'], map_stages=['6', 'head'])
        self.factory = patch('lunar_xview.dual_model.timm.create_model',
                             side_effect=lambda *a, **k: TinyEfficientNet())
        self.factory.start()
        self.addCleanup(self.factory.stop)

    def test_stage_selection_validation(self):
        self.assertEqual(parse_stages('6,head,5'), ['5', '6', 'head'])
        self.assertEqual(parse_stages('all'), list(STAGES))
        self.assertEqual(parse_stages('none'), [])
        self.assertEqual(parse_stages('last:2'), ['5', '6', 'head'])
        self.assertEqual(parse_stages('last:1', ['stem', '0', '1', 'head']), ['1', 'head'])
        for invalid in ('7', 'all,6', 'none,head', '5,5', ''):
            with self.assertRaises(ValueError):
                parse_stages(invalid)

    def test_independent_weights_gradients_and_frozen_buffers(self):
        model = DualEncoderModel(self.cfg, pretrained=False).train()
        for p, m in zip(model.pano_encoder.parameters(), model.map_encoder.parameters()):
            self.assertTrue(torch.equal(p, m))
            self.assertNotEqual(p.data_ptr(), m.data_ptr())
        before = {n: t.detach().clone() for n, t in model.state_dict().items()}
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
        q, m = model(torch.randn(2, 2, 3, 4, 4), torch.randn(3, 3, 4, 4))
        loss = grid_loss(q @ m.T, torch.tensor([[True, False, False], [False, True, False]]), .07)
        loss.backward()
        optimizer.step()
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            else:
                self.assertIsNone(parameter.grad, name)
                self.assertTrue(torch.equal(parameter, before[name]), name)
        for name, buffer in model.named_buffers():
            self.assertTrue(torch.equal(buffer, before[name]), name)
        for name in ('pano_encoder.blocks.5.0.weight', 'pano_encoder.blocks.6.0.weight',
                     'map_encoder.blocks.6.0.weight', 'pano_projection.weight', 'map_projection.weight'):
            self.assertFalse(torch.equal(model.state_dict()[name], before[name]), name)
        self.assertFalse(model.map_encoder.blocks[5][0].weight.requires_grad)
        self.assertTrue(all(not m.training for m in model.modules() if isinstance(m, nn.BatchNorm2d)))
        # Un forward della mappa non deve usare il ramo panoramiche.
        with torch.no_grad():
            maps = torch.randn(2, 3, 4, 4)
            old_maps = model.encode_map(maps)
            model.pano_encoder.conv_head.weight.add_(1.)
            torch.testing.assert_close(old_maps, model.encode_map(maps), atol=0, rtol=0)
        restored = model_from_config(self.cfg)
        restored.load_state_dict(model.state_dict(), strict=True)
        model.eval()
        restored.eval()
        with torch.inference_mode():
            torch.testing.assert_close(model.encode_map(maps), restored.encode_map(maps))

    def test_none_freezes_both_encoders(self):
        cfg = dict(self.cfg, panorama_stages=[], map_stages=[])
        model = DualEncoderModel(cfg, pretrained=False).train()
        self.assertTrue(all(not p.requires_grad for p in model.pano_encoder.parameters()))
        self.assertTrue(all(not p.requires_grad for p in model.map_encoder.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.pano_projection.parameters()))

    def test_two_epochs_keep_train_val_metrics_and_dual_checkpoint(self):
        grid = TinyGrid()
        grid.xy = np.array([(float(x), float(y)) for y in (0, 10, 20) for x in range(4)])
        grid.g = SimpleNamespace(gy=.1)
        train = Images(torch.randn(2, 2, 3, 4, 4),
                       [dict(x=.5, y=0., panorama_id='a'), dict(x=2.5, y=0., panorama_id='b')])
        train.max_center_y = 0.
        val = Images(torch.randn(2, 2, 3, 4, 4),
                     [dict(x=.5, y=20., panorama_id='c'), dict(x=2.5, y=20., panorama_id='d')])
        with tempfile.TemporaryDirectory() as temporary:
            cfg = dict(self.cfg, footprint_m=2., stride_m=1., output_dir=Path(temporary))
            argv = ['train_dual', '--epochs', '2', '--batch-size', '2', '--num-workers', '0',
                    '--positives', '2', '--random-negatives', '1', '--hard-negatives', '1',
                    '--panorama-stages', '5,6,head', '--map-stages', '6,head']
            with patch('sys.argv', argv), \
                    patch('lunar_xview.train_dual.load_config', return_value=cfg), \
                    patch('lunar_xview.train_finetune.RoverDataset', side_effect=[train, val]), \
                    patch('lunar_xview.train_finetune.CandidateGrid', return_value=grid), \
                    patch('torch.cuda.is_available', return_value=False), redirect_stdout(io.StringIO()):
                main()
            folder, = Path(temporary).glob('train_dual_*')
            checkpoint = torch.load(folder / 'checkpoint.pt', weights_only=True)
            self.assertEqual(checkpoint['config']['model_type'], 'dual_encoder')
            self.assertEqual(checkpoint['config']['resolved_panorama_stages'], ['5', '6', 'head'])
            self.assertEqual(checkpoint['config']['resolved_map_stages'], ['6', 'head'])
            self.assertEqual(checkpoint['validation']['epoch'], 2)
            self.assertEqual(checkpoint['training_metrics']['split'], 'train')
            self.assertEqual(checkpoint['validation']['candidates'], 12)
            restored = model_from_config(checkpoint['config'])
            restored.load_state_dict(checkpoint['model'], strict=True)
            for name in ('best_patch.pt', 'best_distance.pt', 'train_epoch_2/metrics.json',
                         'val_epoch_2/metrics.json'):
                self.assertTrue((folder / name).is_file(), name)

    def test_json_controls_defaults_and_cli_overrides_only_explicit_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = dict(self.cfg, data_root='data', output_dir='results', batch_size=6,
                          epochs=7, learning_rate=.0003, positives=3, image_batch_size=12,
                          panorama_encoder=ENCODER, map_encoder='resnet18.a1_in1k',
                          panorama_stages='last:2', map_stages='last:1',
                          panorama_weights='weights.pt', num_workers=0)
            path = Path(temporary) / 'config.json'
            path.write_text(json.dumps(config), encoding='utf-8')
            with patch('sys.argv', ['train_dual', '--config', str(path), '--epochs', '9']):
                args, cfg = parse_config()
            self.assertEqual(args.batch_size, 6)
            self.assertEqual(args.epochs, 9)
            self.assertEqual(args.projection_lr, .0003)
            self.assertEqual(cfg['positives'], 3)
            self.assertEqual(cfg['image_batch_size'], 12)
            self.assertEqual(cfg['map_encoder'], 'resnet18.a1_in1k')
            self.assertEqual(cfg['map_stages'], 'last:1')
            self.assertEqual(cfg['panorama_weights'], str(Path(temporary) / 'weights.pt'))

    def test_dedicated_default_config_is_complete(self):
        with patch('sys.argv', ['train_dual']):
            args, cfg = parse_config()
        self.assertEqual(cfg['panorama_encoder'], ENCODER)
        self.assertEqual(cfg['map_encoder'], ENCODER)
        self.assertEqual(cfg['temperature'], .07)
        self.assertEqual(cfg['panorama_stages'], 'last:1')
        self.assertEqual(args.batch_size, cfg['batch_size'])

    def test_real_mobile_and_resnet_have_compatible_embeddings_and_gradients(self):
        self.factory.stop()
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            cfg = dict(self.cfg, panorama_encoder='mobilenetv4_conv_small.e2400_r224_in1k',
                       map_encoder='resnet18.a1_in1k', panorama_stages='last:1', map_stages='last:1')
            model = DualEncoderModel(cfg, pretrained=False).train()
            self.assertEqual(model.pano_projection.in_features, 2 * 1280)
            self.assertEqual(model.map_projection.in_features, 512)
            q, m = model(torch.randn(2, 2, 3, 32, 48), torch.randn(3, 3, 64, 64))
            self.assertEqual(q.shape, (2, 4))
            self.assertEqual(m.shape, (3, 4))
            grid_loss(q @ m.T, torch.tensor([[True, False, False], [False, True, False]]), .07).backward()
            for name, parameter in model.named_parameters():
                if parameter.requires_grad:
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                else:
                    self.assertIsNone(parameter.grad, name)
            restored = model_from_config(cfg)
            restored.load_state_dict(model.state_dict(), strict=True)
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == '__main__':
    unittest.main()
