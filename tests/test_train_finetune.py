"""Controlli del campionamento, dei gradienti e della valutazione aggiornata."""

import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from lunar_xview.model import LunarModel
from lunar_xview.config import load_config
from lunar_xview.train_finetune import (FineTuneModel, IndexedPanoramas, evaluate_epoch,
                                       main, mining_bank, sample_candidates, train_epoch,
                                       training_geometry)


class TinyEncoder(nn.Module):
    num_features = 6

    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Linear(3, 6)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(6, 6), nn.Tanh()) for _ in range(4)])
        self.norm = nn.LayerNorm(6)
        self.requires_grad_(False)

    def forward(self, images):
        x = self.patch_embed(images.mean((-1, -2)))
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class Images(Dataset):
    def __init__(self, images, rows):
        self.images, self.rows = images, rows

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return self.images[index]


class TinyGrid(Images):
    def __init__(self):
        super().__init__(torch.randn(12, 3, 4, 4), [])
        self.xy = np.array([(float(i), 0.) for i in range(12)])
        self.cfg = dict(footprint_m=2., stride_m=1.)

    def nearest(self, x, y):
        distances = np.linalg.norm(self.xy - (x, y), axis=1)
        index = int(distances.argmin())
        return index, float(distances[index])


class FineTuneTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.cfg = dict(sectors=2, aggregation="concat", embedding_dim=4,
                        mixed_precision=False, eval_batch_size=2, num_workers=0,
                        positives=2, random_negatives=1, hard_negatives=1, temperature=.07)
        self.factory = patch("lunar_xview.model.build_encoder", side_effect=lambda *a, **k: TinyEncoder())
        self.factory.start()
        self.addCleanup(self.factory.stop)

    def test_sampling_no_false_negatives_no_duplicates_and_hardest(self):
        positive = torch.tensor([[True, True, False, False, False, False],
                                 [False, True, True, False, False, False]])
        scores = torch.tensor([[100., 90., 4., 3., 2., 1.], [1., 90., 100., 2., 3., 4.]])
        args = (scores, positive, 2, 1, 2)
        unique, inverse, mask = sample_candidates(*args, torch.Generator().manual_seed(4))
        selected = unique[inverse]
        self.assertEqual(selected.shape, (2, 5))
        self.assertTrue(torch.equal(mask, positive.gather(1, selected)))
        self.assertEqual(mask.sum(1).tolist(), [2, 2])
        for i, ids in enumerate(selected):
            self.assertEqual(len(ids.unique()), 5)
            remaining = ~positive[i].clone()
            remaining[ids[2]] = False
            expected = scores[i].masked_fill(~remaining, -torch.inf).argsort(descending=True)[:2]
            self.assertTrue(torch.equal(ids[3:], expected))
        repeated = sample_candidates(*args, torch.Generator().manual_seed(4))
        self.assertTrue(torch.equal(unique, repeated[0]))
        self.assertTrue(torch.equal(inverse, repeated[1]))
        with self.assertRaises(ValueError):
            sample_candidates(scores, positive, 3, 1, 1, torch.Generator())

    def test_geographic_exclusion_and_inclusive_boundary(self):
        dataset = SimpleNamespace(max_center_y=0., rows=[dict(x=0., y=0.)])
        validation = SimpleNamespace(rows=[dict(x=0., y=10.)])
        grid = SimpleNamespace(xy=np.array([[0., 0.], [1., 0.], [0., 10.]]),
                               g=SimpleNamespace(gy=.1))
        allowed, positive = training_geometry(dataset, validation, grid, 2.)
        self.assertEqual(allowed.tolist(), [0, 1])
        self.assertEqual(positive.tolist(), [[True, True]])
        dataset.max_center_y = 10.
        with self.assertRaises(ValueError):
            training_geometry(dataset, validation, grid, 2.)

    def test_actual_step_freezing_both_branches_and_checkpoint_compatibility(self):
        for blocks in (0, 2):
            with self.subTest(blocks=blocks):
                model = FineTuneModel(self.cfg, blocks, image_batch_size=2, pretrained=False)
                grid = TinyGrid()
                rows = [dict(x=1., y=0., panorama_id="a"), dict(x=5., y=0., panorama_id="b")]
                dataset = Images(torch.randn(2, 2, 3, 4, 4), rows)
                loader = DataLoader(IndexedPanoramas(dataset), batch_size=2)
                positive = torch.tensor([[abs(r['x'] - x) <= 1 for x, _ in grid.xy] for r in rows])
                model.eval()
                with torch.inference_mode():
                    bank = mining_bank(model, model.extract_features(grid.images), torch.device('cpu'), 2)
                before = {n: p.detach().clone() for n, p in model.named_parameters()}
                # Confirma che entrambi i forward dell'encoder producano gradienti.
                outputs = []
                hook = model.encoder.register_forward_hook(lambda m, a, out: outputs.append(out.requires_grad))
                optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
                stats = train_epoch(model, loader, grid, torch.arange(12), positive, bank, optimizer,
                                    torch.amp.GradScaler('cuda', enabled=False), torch.Generator(),
                                    self.cfg, 1, csv.writer(io.StringIO()))
                hook.remove()
                self.assertEqual(stats['skipped_steps'], 0)
                self.assertEqual(set(outputs), {bool(blocks)})
                for name, parameter in model.named_parameters():
                    if not parameter.requires_grad:
                        self.assertIsNone(parameter.grad)
                        self.assertTrue(torch.equal(parameter, before[name]), name)
                    else:
                        self.assertIsNotNone(parameter.grad, name)
                        self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                for name in ('pano_projection.weight', 'map_projection.weight'):
                    self.assertFalse(torch.equal(dict(model.named_parameters())[name], before[name]))
                if blocks:
                    for index in (2, 3):
                        name = f'encoder.blocks.{index}.0.weight'
                        self.assertFalse(torch.equal(dict(model.named_parameters())[name], before[name]))
                    self.assertTrue(model.encoder.blocks[-1].training)
                self.assertFalse(model.encoder.blocks[0].training)
                restored = LunarModel(self.cfg, pretrained=False)
                restored.load_state_dict(model.state_dict(), strict=True)
                model.eval()
                restored.eval()
                with torch.inference_mode():
                    torch.testing.assert_close(model.encode_panorama(dataset.images),
                                               restored.encode_panorama(dataset.images))

    def test_evaluation_recomputes_features_without_updating_weights_or_gradients(self):
        model = FineTuneModel(self.cfg, 2, pretrained=False)
        grid = TinyGrid()
        rows = [dict(x=1., y=0., panorama_id="a"), dict(x=5., y=0., panorama_id="b")]
        dataset = Images(torch.randn(2, 2, 3, 4, 4), rows)
        for p in model.parameters():
            if p.requires_grad:
                p.grad = torch.ones_like(p)
        before = {n: p.clone() for n, p in model.named_parameters()}
        gradients = {n: p.grad.clone() if p.grad is not None else None for n, p in model.named_parameters()}
        with tempfile.TemporaryDirectory() as temporary:
            train, val, bank = evaluate_epoch(model, dataset, dataset, grid, torch.arange(10),
                                              self.cfg, Path(temporary), 1)
            self.assertEqual(train['split'], 'train')
            self.assertEqual(val['split'], 'val')
            self.assertEqual(train['candidates'], 12)
            self.assertTrue((Path(temporary) / 'train_epoch_1/metrics.json').is_file())
            for name, p in model.named_parameters():
                torch.testing.assert_close(p, before[name], rtol=0, atol=0)
                if gradients[name] is None:
                    self.assertIsNone(p.grad)
                else:
                    torch.testing.assert_close(p.grad, gradients[name], rtol=0, atol=0)
            with torch.no_grad():
                model.encoder.blocks[-1][0].weight.add_(torch.randn_like(model.encoder.blocks[-1][0].weight))
            _, _, updated_bank = evaluate_epoch(model, dataset, dataset, grid, torch.arange(10),
                                                self.cfg, Path(temporary), 2)
            self.assertFalse(torch.allclose(bank, updated_bank))

    def test_two_epochs_save_metrics_and_loadable_checkpoints(self):
        grid = TinyGrid()
        grid.xy = np.array([(float(x), float(y)) for y in (0, 10, 20) for x in range(4)])
        grid.g = SimpleNamespace(gy=.1)
        train = Images(torch.randn(2, 2, 3, 4, 4),
                       [dict(x=.5, y=0., panorama_id='a'), dict(x=2.5, y=0., panorama_id='b')])
        train.max_center_y = 0.
        val = Images(torch.randn(2, 2, 3, 4, 4),
                     [dict(x=.5, y=20., panorama_id='c'), dict(x=2.5, y=20., panorama_id='d')])
        cfg = load_config()
        cfg.update(self.cfg, footprint_m=2., stride_m=1.)
        with tempfile.TemporaryDirectory() as temporary:
            cfg['output_dir'] = Path(temporary)
            argv = ['train_finetune', '--epochs', '2', '--batch-size', '2', '--num-workers', '0',
                    '--positives', '2', '--random-negatives', '1', '--hard-negatives', '1']
            with patch('sys.argv', argv), \
                    patch('lunar_xview.train_finetune.load_config', return_value=cfg), \
                    patch('lunar_xview.train_finetune.RoverDataset', side_effect=[train, val]), \
                    patch('lunar_xview.train_finetune.CandidateGrid', return_value=grid), \
                    patch('torch.cuda.is_available', return_value=False), redirect_stdout(io.StringIO()):
                main()
            folder, = Path(temporary).glob('train_finetune_*')
            checkpoint = torch.load(folder / 'checkpoint.pt', weights_only=True)
            self.assertEqual(checkpoint['epoch'], 2)
            self.assertEqual(checkpoint['validation']['epoch'], 2)
            self.assertEqual(checkpoint['training_metrics']['split'], 'train')
            self.assertEqual(checkpoint['validation']['candidates'], 12)
            self.assertEqual(checkpoint['config']['train_candidates'], 4)
            restored = LunarModel(cfg, pretrained=False)
            restored.load_state_dict(checkpoint['model'], strict=True)
            for name in ('best_patch.pt', 'best_distance.pt', 'train_epoch_2/metrics.json',
                         'val_epoch_2/metrics.json'):
                self.assertTrue((folder / name).is_file(), name)
            with (folder / 'validation.csv').open() as file:
                history = list(csv.DictReader(file))
            self.assertEqual(len(history), 2)
            self.assertEqual(history[-1]['epoch'], '2')


if __name__ == '__main__':
    unittest.main()
