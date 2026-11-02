import copy
import inspect
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cmose_joint_training as training
from cmose_visual import load_numbered

runner = load_numbered('09_train_cmose_joint.py', 'runner09_tests')
TEST_ROOT = (training.ROOT / 'data/cmose_cache/test_joint_tmp').resolve()
assert TEST_ROOT.is_relative_to(training.ROOT.resolve())
TEST_ROOT.mkdir(parents=True, exist_ok=True)


def fixture():
    generator = torch.Generator().manual_seed(123)
    def partition(count, offset):
        return {'visual': (torch.randn(count, 147, 5, generator=generator), torch.randn(count, 1024, generator=generator), torch.ones(count, 5, dtype=torch.bool)), 'mlp': (torch.randn(count, 196, generator=generator),), 'labels': torch.arange(count) % 4, 'ids': torch.arange(offset, offset + count)}
    return partition(16, 100), partition(8, 1000)


def config():
    value = json.loads((training.ROOT / 'configs/cmose_joint_training_v2.json').read_text(encoding='utf-8'))
    value.update(max_epochs=3, early_stopping_patience=20, batch_size=7, num_threads=2)
    value['model'] = dict(hidden_dim=4, levels=1, kernel_size=3, dropout=.2)
    value['mocorank']['pool_size'] = 8
    return value


class TrainingTests(unittest.TestCase):
    def test_checkpoint_resume_matches_uninterrupted_training_with_dropout_and_tail_batch(self):
        train, val = fixture()
        for method in ('mlp', 'ce', 'mocorank'):
            with self.subTest(method=method), tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
                root = Path(temporary)
                settings = config()
                fingerprint = {'fixture': 1, 'method': method, 'seed': 42}
                full = training.train_one(method, 42, train, val, settings, root / 'full', fingerprint)
                first = training.train_one(method, 42, train, val, settings, root / 'resume', fingerprint, stop_after_epoch=1)
                self.assertEqual(first['status'], 'interrupted_for_test')
                resumed = training.train_one(method, 42, train, val, settings, root / 'resume', fingerprint)
                self.assertEqual(full['best_epoch'], resumed['best_epoch'])
                self.assertEqual(full['selected_validation'], resumed['selected_validation'])
                a = torch.load(root / 'full/best_model.pt', weights_only=True)
                b = torch.load(root / 'resume/best_model.pt', weights_only=True)
                for key in a:
                    torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
                pointer_a = training._resume(root / 'full', fingerprint)
                pointer_b = training._resume(root / 'resume', fingerprint)
                self.assertEqual(pointer_a['history'], pointer_b['history'])
                for key in pointer_a['model']:
                    torch.testing.assert_close(pointer_a['model'][key], pointer_b['model'][key], rtol=0, atol=0)
                if method == 'mocorank':
                    self.assertTrue(set(pointer_b['model']['pool.sample_ids'].tolist()).issubset(set(train['ids'].tolist())))
                    self.assertEqual(resumed['initial_pool']['class_counts'], [2] * 4)

    def test_completed_training_reuses_without_calling_optimizer(self):
        train, val = fixture()
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
            path = Path(temporary)
            first = training.train_one('mlp', 42, train, val, config(), path, {'fixture': 2})
            with patch.object(torch.optim.AdamW, 'step', side_effect=AssertionError('unexpected retraining')):
                second = training.train_one('mlp', 42, train, val, config(), path, {'fixture': 2})
            self.assertEqual(first, second)

    def test_modified_resume_fingerprint_is_refused(self):
        train, val = fixture()
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
            path = Path(temporary)
            training.train_one('mlp', 42, train, val, config(), path, {'fixture': 2}, stop_after_epoch=1)
            with self.assertRaises(ValueError):
                training.train_one('mlp', 42, train, val, config(), path, {'fixture': 3})

    def test_training_api_does_not_accept_test_inputs(self):
        names = inspect.signature(training.train_one).parameters
        self.assertNotIn('test', names)
        self.assertIn('train', names)
        self.assertIn('validation', names)

    def test_best_checkpoint_matches_recorded_validation_not_last_epoch_assumption(self):
        train, val = fixture()
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
            path = Path(temporary)
            result = training.train_one('ce', 42, train, val, config(), path, {'fixture': 4})
            model = training.make_online('ce', config())
            model.load_state_dict(torch.load(path / 'best_model.pt', weights_only=True))
            predictions, _ = training.predict(model, 'ce', val['visual'], 3)
            self.assertEqual(training.baseline.compute_metrics(val['labels'].numpy(), predictions), result['selected_validation'])

    def test_evaluation_uses_one_supertest_prediction_and_reuses_subsets(self):
        train, val = fixture()
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
            path = Path(temporary)
            settings = config()
            trained = training.train_one('mlp', 42, train, val, settings, path, {'fixture': 5})
            data = {'train': train, 'protocols': {'official_available_joint_visual': {'test': val['ids'].numpy()}, 'full_csv_overlap_filtered_joint_visual': {'test': val['ids'].numpy()[:6]}}, 'manifest': [{'sample_id': str(i)} for i in range(1100)]}
            with patch.object(runner, 'predict', wraps=training.predict) as inference:
                first = runner.evaluate_one('mlp', 42, path, trained, val, data, settings, {'fixture': 5})
                second = runner.evaluate_one('mlp', 42, path, trained, val, data, settings, {'fixture': 5})
            self.assertEqual(inference.call_count, 1)
            self.assertEqual(first, second)
            self.assertEqual(first['metrics']['full_csv_overlap_filtered_joint_visual']['sample_count'], 6)


if __name__ == '__main__':
    unittest.main()
