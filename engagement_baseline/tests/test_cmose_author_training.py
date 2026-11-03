import copy
import inspect
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cmose_author_training as training

ROOT = Path(__file__).resolve().parents[1]


class TinyOnline(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(3, 128), nn.Dropout(.25))
        self.head = nn.Linear(128, 1)

    def forward(self, inputs):
        embedding = self.body(inputs[0])
        return torch.tanh(self.head(embedding)), embedding


def fixtures():
    generator = torch.Generator().manual_seed(48)
    def partition(n, offset):
        return {'visual': (torch.randn(n, 3, generator=generator),),
                'labels': torch.arange(n)%4, 'ids': torch.arange(offset, offset+n)}
    config = json.loads((ROOT/'configs/cmose_author_training_v1.json').read_text(encoding='utf-8'))
    config.update(max_epochs=4, validation_interval=2, batch_size=7, num_threads=2)
    return partition(16, 0), partition(8, 100), config


def factory(config):
    return TinyOnline()


class MetricTests(unittest.TestCase):
    def test_histogram_edges_and_out_of_range_follow_author(self):
        scores = np.array([-1., -.5, 0., .5, 1., 1.001, -1.001])
        labels = np.array([0, 1, 2, 3, 3, 3, 0])
        result = training.author_metrics(labels, scores)
        self.assertAlmostEqual(result['accuracy'], 5/7)
        self.assertAlmostEqual(result['avgacc'], (.5+1+1+2/3)/4)
        self.assertEqual(result['out_of_range_count'], 2)

    def test_checkpoint_selection_accuracy_first_then_avgacc(self):
        best = {'accuracy': .7, 'avgacc': .6}
        self.assertTrue(training.better_validation({'accuracy': .71, 'avgacc': .2}, best))
        self.assertFalse(training.better_validation({'accuracy': .69, 'avgacc': .9}, best))
        self.assertTrue(training.better_validation({'accuracy': .7, 'avgacc': .61}, best))
        self.assertFalse(training.better_validation(dict(best), best))


class TrainerTests(unittest.TestCase):
    def test_api_accepts_no_test_data(self):
        self.assertNotIn('test', inspect.signature(training.train_one).parameters)

    def test_pilot_has_no_validation_or_best_and_tail_is_skipped(self):
        train, val, config = fixtures()
        with tempfile.TemporaryDirectory(dir=ROOT/'results') as tmp:
            with patch.object(training, 'evaluate', side_effect=AssertionError('pilot validated')):
                report = training.train_one(train, val, config, tmp, {'fixture': 1}, stop_after_epoch=1, online_factory=factory)
            state = training.read_resume(Path(tmp), {'fixture': 1})
            self.assertEqual(report['status'], 'pilot_complete')
            self.assertEqual(report['validation_inference_count'], 0)
            self.assertEqual(report['test_inference_count'], 0)
            self.assertFalse((Path(tmp)/'best_model.pt').exists())
            # batch7 and batch7 skipped, tail2 divides2048 and is enqueued.
            self.assertEqual(state['history'][0]['skipped_enqueue_samples'], 14)
            self.assertEqual(state['history'][0]['queue_pointer'], 2)
            self.assertFalse(state['modes']['key'])
            self.assertEqual(state['scheduler']['T_max'], 4)

    def test_resume_is_exact_before_and_after_first_validation(self):
        train, val, config = fixtures()
        for stop in (1, 2):
            with self.subTest(stop=stop), tempfile.TemporaryDirectory(dir=ROOT/'results') as tmp:
                root = Path(tmp)
                fingerprint = {'fixture': 2}
                with patch.object(training, 'better_validation', wraps=training.better_validation):
                    full = training.train_one(train, val, config, root/'full', fingerprint, online_factory=factory)
                    training.train_one(train, val, config, root/'resume', fingerprint, stop_after_epoch=stop, online_factory=factory)
                    resumed = training.train_one(train, val, config, root/'resume', fingerprint, online_factory=factory)
                a, b = [training.read_resume(root/name, fingerprint) for name in ('full', 'resume')]
                self.assertEqual(a['history'], b['history'])
                self.assertEqual(full['best_epoch'], resumed['best_epoch'])
                self.assertEqual(full['validation_inference_count'], 16)
                self.assertEqual(full['epochs_run'], 4)
                self.assertEqual([r['key_train_during_epoch'] for r in a['history']], [False, False, True, True])
                self.assertEqual([r['validation_performed'] for r in a['history']], [False, True, False, True])
                for name in a['model']:
                    torch.testing.assert_close(a['model'][name], b['model'][name], rtol=0, atol=0)
                self.assertTrue(a['modes']['key'])

    def test_selected_checkpoint_is_not_forced_to_last_epoch_and_complete_reuses(self):
        train, val, config = fixtures()
        metrics = [dict(accuracy=.75, avgacc=.6), dict(accuracy=.5, avgacc=.9)]
        with tempfile.TemporaryDirectory(dir=ROOT/'results') as tmp:
            with patch.object(training, 'evaluate', side_effect=metrics):
                result = training.train_one(train, val, config, tmp, {'fixture': 3}, online_factory=factory)
            self.assertEqual(result['best_epoch'], 2)
            self.assertEqual(result['epochs_run'], 4)
            with patch.object(torch.optim.AdamW, 'step', side_effect=AssertionError('retrained')):
                reused = training.train_one(train, val, config, tmp, {'fixture': 3}, online_factory=factory)
            self.assertEqual(result, reused)

    def test_wrong_resume_fingerprint_is_rejected(self):
        train, val, config = fixtures()
        with tempfile.TemporaryDirectory(dir=ROOT/'results') as tmp:
            training.train_one(train, val, config, tmp, {'fixture': 4}, stop_after_epoch=1, online_factory=factory)
            with self.assertRaises(ValueError):
                training.train_one(train, val, config, tmp, {'fixture': 5}, online_factory=factory)

    def test_final_epoch_csv_interruption_recovers_complete_history(self):
        train, val, config = fixtures()
        real_write = training.write_csv
        def interrupt_final_history(path, rows, fields):
            if len(rows) == config['max_epochs']:
                raise OSError('simulated interruption after final resume commit')
            return real_write(path, rows, fields)
        with tempfile.TemporaryDirectory(dir=ROOT/'results') as tmp:
            with patch.object(training, 'write_csv', side_effect=interrupt_final_history):
                with self.assertRaisesRegex(OSError, 'simulated interruption'):
                    training.train_one(train, val, config, tmp, {'fixture': 6}, online_factory=factory)
            self.assertEqual(training.read_resume(Path(tmp), {'fixture': 6})['epoch'], 4)
            result = training.train_one(train, val, config, tmp, {'fixture': 6}, online_factory=factory)
            import csv
            with (Path(tmp)/'training_history.csv').open(encoding='utf-8-sig', newline='') as f:
                epochs = [int(row['epoch']) for row in csv.DictReader(f)]
            self.assertEqual(epochs, [1, 2, 3, 4])
            self.assertEqual(result['epochs_run'], len(epochs))

    def test_pilot_csv_interruption_recovers_history_before_budget_return(self):
        train, val, config = fixtures()
        with tempfile.TemporaryDirectory(dir=ROOT/'results') as tmp:
            with patch.object(training, 'write_csv', side_effect=OSError('interrupted pilot history')):
                with self.assertRaises(OSError):
                    training.train_one(train, val, config, tmp, {'fixture': 7}, stop_after_epoch=1, online_factory=factory)
            report = training.train_one(train, val, config, tmp, {'fixture': 7}, stop_after_epoch=1, online_factory=factory)
            self.assertTrue((Path(tmp)/'training_history.csv').is_file())
            self.assertEqual(report['epochs_run'], 1)


if __name__ == '__main__':
    unittest.main()
