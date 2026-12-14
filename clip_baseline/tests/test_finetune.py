"""Offline synthetic checks: no real images, CLIP download, or real training."""
import copy
import json
import sys
from contextlib import redirect_stdout
from io import StringIO
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from PIL import Image

from clip_baseline.finetune import (ClipClassifier, ViewDataset, make_optimizer, train_epoch,
    checkpoint_payload, restore_checkpoint, atomic_checkpoint, build_parser, run_training, score_views, main)
from artwork_classifier_refactor.artwork_classifier.data.io import sha256, write_csv, write_json
from clip_baseline.images import TRAIN_VIEWS


class TinyVisual(nn.Module):
    """Small surrogate with the same block and frozen post-projection boundaries."""
    output_dim = 4

    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(3, 6)
        self.transformer = nn.Module()
        self.transformer.resblocks = nn.Sequential(nn.Linear(6, 6), nn.Linear(6, 6))
        self.ln_post = nn.LayerNorm(6)
        self.proj = nn.Parameter(torch.randn(6, 4))

    def forward(self, x):
        x = self.stem(x.mean(dim=(-2, -1)))
        return self.ln_post(self.transformer.resblocks(x)) @ self.proj


def transform(image):
    return torch.from_numpy(np.array(image, dtype=np.float32)).permute(2, 0, 1) / 255


class FinetuneTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_only_last_block_and_head_update(self):
        model = ClipClassifier(TinyVisual())
        before = copy.deepcopy(model.state_dict())
        optimizer = make_optimizer(model, .01, .01, .01)
        batch = (torch.randn(4, 3, 4, 4), torch.tensor([0., 1., 1., 0.]), torch.ones(4))
        train_epoch(model, [batch], optimizer, torch.device('cpu'))
        changed = {n for n, v in model.state_dict().items() if not torch.equal(v, before[n])}
        self.assertTrue(any(n.startswith('visual.transformer.resblocks.1.') for n in changed))
        self.assertTrue(any(n.startswith('head.') for n in changed))
        self.assertTrue(all(n.startswith(('visual.transformer.resblocks.1.', 'head.')) for n in changed))
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                self.assertIsNone(parameter.grad, name)
        self.assertFalse(model.visual.training)
        self.assertTrue(model.visual.transformer.resblocks[-1].training)

    def test_frozen_control_and_identical_initialization(self):
        visual = TinyVisual()
        torch.manual_seed(7)
        frozen = ClipClassifier(copy.deepcopy(visual), 'frozen')
        torch.manual_seed(7)
        tuned = ClipClassifier(copy.deepcopy(visual), 'last-block')
        pixels = torch.randn(4, 3, 4, 4)
        torch.testing.assert_close(frozen(pixels), tuned(pixels))
        before = copy.deepcopy(frozen.visual.state_dict())
        train_epoch(frozen, [(pixels, torch.ones(4), torch.ones(4))],
                    make_optimizer(frozen, .01, .01, .01), torch.device('cpu'))
        for name, value in frozen.visual.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]))
        self.assertEqual(frozen.parameter_report()['trainable_names'], ['head.weight', 'head.bias'])

    def test_checkpoint_roundtrip_and_configuration_guard(self):
        visual = TinyVisual()
        model = ClipClassifier(copy.deepcopy(visual))
        pixels = torch.randn(2, 3, 4, 4)
        train_epoch(model, [(pixels, torch.ones(2), torch.ones(2))],
                    make_optimizer(model, .01, .01, .01), torch.device('cpu'))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'last.pt'
            atomic_checkpoint(path, checkpoint_payload(model, {'seed': 42}, 1))
            payload = torch.load(path, weights_only=True)
            restored = ClipClassifier(copy.deepcopy(visual))
            restore_checkpoint(restored, payload)
            torch.testing.assert_close(model(pixels), restored(pixels), rtol=0, atol=0)
            with self.assertRaises(ValueError):
                restore_checkpoint(ClipClassifier(copy.deepcopy(visual), 'frozen'), payload)

    def test_weighted_loss_does_not_cancel_single_sample_weight(self):
        model = ClipClassifier(TinyVisual())
        pixels = torch.randn(1, 3, 4, 4)
        label = torch.tensor([1.])
        expected = torch.nn.functional.binary_cross_entropy_with_logits(model(pixels), label).item() * 3
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0)
        actual = train_epoch(model, [(pixels, label, torch.tensor([3.]))], optimizer, torch.device('cpu'))
        self.assertAlmostEqual(actual, expected, places=5)

    def test_views_and_scoring_are_ordered_and_no_grad(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f'{i}.png' for i in range(2)]
            for path, color in zip(paths, ['red', 'blue']):
                Image.new('RGB', (30, 20), color).save(path)
            rows = [{'label': 0}, {'label': 1}]
            dataset = ViewDataset(paths, rows, np.array([.5, 1.5]), transform, TRAIN_VIEWS)
            self.assertEqual(len(dataset), 8)
            self.assertEqual([dataset[i][1] for i in range(8)], [0.] * 4 + [1.] * 4)
            self.assertAlmostEqual(sum(dataset[i][2] for i in range(8)) / 8, 1)
            model = ClipClassifier(TinyVisual())
            scores = score_views(model, transform, paths, rows, torch.device('cpu'), 1, 0)
            self.assertEqual(len(scores), 5)
            self.assertTrue(all(v.shape == (2,) for v in scores.values()))
            self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_synthetic_end_to_end_and_final_epoch_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows, assignments = [], []
            for i, category in enumerate(['real', 'inpainting', 'text2image'] * 2):
                path = root / f'{i}.png'
                Image.new('RGB', (20, 24), (i * 30, 80, 100)).save(path)
                rows.append(dict(sample_id=str(i), path=path.name, category=category,
                                 label=int(category != 'real'), sha256=sha256(path),
                                 source_id=str(i), group_id=str(i), width=20, height=24, format='PNG'))
                assignments.append(dict(sample_id=str(i), split='train' if i < 3 else 'validation',
                                        leakage_group=str(i)))
            manifest, split = root / 'manifest.csv', root / 'split.csv'
            write_csv(manifest, rows, list(rows[0]))
            write_csv(split, assignments, list(assignments[0]))
            write_json(split.with_suffix('.json'), dict(status='official', provenance_confirmed=True,
                                                       manifest_sha256=sha256(manifest), split_sha256=sha256(split)))
            with patch.object(sys, 'argv', ['finetune', 'preflight', '--root', str(root),
                              '--manifest', str(manifest), '--split', str(split), '--device', 'cpu']), \
                 patch('clip_baseline.finetune.load_backbone') as load, redirect_stdout(StringIO()) as stdout:
                main()
                load.assert_not_called()
                self.assertFalse(json.loads(stdout.getvalue())['training_started'])
            output = root / 'output'
            args = build_parser().parse_args(['train', '--root', str(root), '--manifest', str(manifest),
                '--split', str(split), '--output', str(output), '--device', 'cpu', '--epochs', '2', '--batch-size', '4'])

            def checked_score(*a, **kw):
                checkpoint = torch.load(output / 'last.pt', weights_only=True)
                self.assertEqual(checkpoint['epoch'], 2)
                return score_views(*a, **kw)

            with patch('clip_baseline.finetune.load_backbone', return_value=(TinyVisual(), transform)), \
                 patch('clip_baseline.finetune.version', return_value='synthetic-test'), \
                 patch('clip_baseline.finetune.score_views', side_effect=checked_score) as score:
                run_training(args)
                self.assertEqual(score.call_count, 1)
            self.assertEqual(json.loads((output / 'status.json').read_text())['state'], 'complete')
            report = json.loads((output / 'metrics.json').read_text())
            self.assertEqual(report['validation']['canonical']['count'], 3)
            self.assertEqual(len(report['validation']['paired_stress_tests']), 4)
            self.assertTrue((output / 'predictions.csv').is_file())
            self.assertEqual(len(json.loads((output / 'history.json').read_text())), 2)

    def test_existing_output_refused_before_model_load(self):
        with tempfile.TemporaryDirectory() as directory:
            args = build_parser().parse_args(['train', '--output', directory])
            with patch('clip_baseline.finetune.load_backbone') as load:
                with self.assertRaises(FileExistsError):
                    run_training(args)
                load.assert_not_called()


if __name__ == '__main__':
    unittest.main()
