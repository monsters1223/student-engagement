import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cmose_author_compat import (SourceCompatibleRanker, load_author_classes,
                                 source_multi_margin_loss, verify_reference)
from cmose_mocorank import multi_margin_loss
from cmose_visual import load_numbered


class TinyBackbone(nn.Module):
    def __init__(self, bn=False):
        super().__init__()
        self.proj = nn.Linear(3, 128)
        self.dropout = nn.Dropout(.3)
        self.norm = nn.BatchNorm1d(128) if bn else nn.Identity()
        self.head = nn.Linear(128, 1)

    def forward(self, x):
        embedding = self.dropout(self.norm(self.proj(x)))
        return torch.tanh(self.head(embedding)), embedding


def make_pair(bn=False):
    torch.manual_seed(64)
    base = TinyBackbone(bn)
    loss_class, predictor_class = load_author_classes(lambda *args: copy.deepcopy(base))
    state = torch.get_rng_state()
    original = predictor_class('ResnetTCN', 'mocorank', CUDA='cpu', labels=[0, 1, 2, 3])
    torch.set_rng_state(state)
    compat = SourceCompatibleRanker(copy.deepcopy(base), embedding_dim=128)
    return original, compat, loss_class


class ReferenceLossTests(unittest.TestCase):
    def test_audit_refuses_to_overwrite_existing_results(self):
        audit = load_numbered('11_audit_cmose_author.py', 'author_audit_test_output')
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=root / 'results') as temp:
            marker = Path(temp, 'report.json')
            marker.write_text('preserved')
            with self.assertRaisesRegex(ValueError, 'already exists'):
                audit.run(temp)
            self.assertEqual(marker.read_text(), 'preserved')

    def test_reference_integrity(self):
        files = verify_reference()
        self.assertIn('loss.py', files)
        self.assertIn('train.py', files)

    def test_manifest_cannot_drop_pinned_files(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=root / 'results') as temp:
            Path(temp, 'manifest.json').write_text(json.dumps({
                'pin': '23a56b73af5c99a9c463a15483ed5444f9f22907',
                'snapshots': [{'commit': '23a56b73af5c99a9c463a15483ed5444f9f22907', 'files': []}]}))
            with self.assertRaisesRegex(ValueError, 'pinned'):
                verify_reference(temp)

    def test_direct_loss_and_score_gradient_for_edge_cases(self):
        author_loss, _ = load_author_classes()
        for dtype in (torch.float32, torch.float64):
            for case in ('all_gaps', 'same_class', 'missing_gaps', 'zero', 'tiny', 'opposite'):
                with self.subTest(dtype=dtype, case=case):
                    torch.manual_seed(7)
                    scores = torch.tensor([-.3, .2, .4, -.1], dtype=dtype, requires_grad=True)
                    labels = torch.arange(4)
                    refs = torch.tensor([.2, -.1, .3, -.2, .5], dtype=dtype)
                    ref_labels = torch.tensor([0, 0, 1, 2, 3])
                    emb = torch.randn(4, 6, dtype=dtype, requires_grad=True)
                    ref_emb = torch.randn(5, 6, dtype=dtype)
                    if case == 'same_class':
                        labels.zero_(); ref_labels.zero_()
                    if case == 'missing_gaps':
                        labels.fill_(1); ref_labels.fill_(2)
                    if case == 'zero':
                        emb = torch.zeros_like(emb, requires_grad=True); ref_emb.zero_()
                    if case == 'tiny':
                        emb = (emb.detach() * 1e-10).requires_grad_(); ref_emb *= 1e-10
                    if case == 'opposite':
                        emb = torch.ones_like(emb, requires_grad=True); ref_emb.fill_(-1)
                    expected = author_loss(tol=.5, flexible_margin=True, CUDA='cpu')(
                        refs[None], ref_labels, ref_emb, scores[:, None], labels, emb)
                    actual = source_multi_margin_loss(scores, labels, emb, refs, ref_labels, ref_emb)
                    torch.testing.assert_close(actual, expected)
                    a = torch.autograd.grad(actual, (scores, emb), allow_unused=True)
                    b = torch.autograd.grad(expected, (scores, emb), allow_unused=True)
                    torch.testing.assert_close(a[0], b[0])
                    self.assertIsNone(a[1]); self.assertIsNone(b[1])

    def test_old_grouped_loss_differs_for_tiny_embeddings(self):
        args = (torch.tensor([0.]), torch.tensor([1]), torch.tensor([[1e-10, 0.]]),
                torch.tensor([0.]), torch.tensor([0]), torch.tensor([[1e-10, 0.]]))
        old = multi_margin_loss(*args, reduction='gap_mean_sum')
        exact = source_multi_margin_loss(*args)
        self.assertGreater(abs(float(old - exact)), .2)


class StateTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.original, self.compat, _ = make_pair()

    def assert_states_equal(self):
        for name in ('queue', 'queue_label', 'queue_lstm', 'queue_ptr'):
            torch.testing.assert_close(getattr(self.original, name), getattr(self.compat, name), rtol=0, atol=0)
        for model_name in ('model_q', 'model_k'):
            a, b = getattr(self.original, model_name), getattr(self.compat, model_name)
            self.assertEqual(a.training, b.training)
            for x, y in zip(a.state_dict().values(), b.state_dict().values()):
                torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_initial_centers_zero_embeddings_and_key_modes(self):
        self.assert_states_equal()
        self.assertEqual(torch.bincount(self.compat.queue_label).tolist(), [512]*4)
        torch.testing.assert_close(self.compat.queue[0], self.compat.queue_label.float()/2 - .75)
        self.assertFalse(self.compat.model_k.training)
        self.assertTrue(self.compat.model_q.training)
        self.assertTrue(all(not p.requires_grad for p in self.compat.model_k.parameters()))

    def test_main_validation_mode_transition(self):
        # main.py starts without model.train(); validation then outer train changes key mode.
        self.assertFalse(self.original.model_k.training)
        for model in (self.original, self.compat):
            model.eval(); model.train()
        self.assertTrue(self.original.model_k.training)
        self.assert_states_equal()

    def test_ema_parameters_only_does_not_copy_bn_buffers(self):
        self.original, self.compat, _ = make_pair(bn=True)
        for model in (self.original, self.compat):
            with torch.no_grad():
                for p in model.model_q.parameters():
                    p.add_(.5)
                model.model_q.norm.running_mean.fill_(9)
            model._momentum_update_key_encoder()
        self.assert_states_equal()
        torch.testing.assert_close(self.compat.model_k.norm.running_mean, torch.zeros(128))

    def test_divisible_batches_wrap_and_nondivisible_tail_is_skipped(self):
        for n in (256,)*9 + (3, 1):
            keys = torch.linspace(-.6, .6, n)[:, None]
            features = torch.ones(n, 128)
            labels = torch.arange(n) % 4
            for model in (self.original, self.compat):
                model._dequeue_and_enqueue_queue(keys, features, labels)
            self.assert_states_equal()
        self.assertEqual(int(self.compat.queue_ptr), 257)

    def test_mixed_divisible_batches_crossing_boundary_preserves_source_error(self):
        for model in (self.original, self.compat):
            for n in (256, 1024):
                model._dequeue_and_enqueue_queue(torch.zeros(n, 1), torch.zeros(n, 128), torch.zeros(n, dtype=torch.long))
            with self.assertRaises(RuntimeError):
                model._dequeue_and_enqueue_queue(torch.zeros(1024, 1), torch.zeros(1024, 128), torch.zeros(1024, dtype=torch.long))

    def test_forward_enqueue_before_backward_online_gradients_and_adamw_states(self):
        x, labels = torch.randn(8, 3), torch.arange(8) % 4
        optimizers = [torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=.001)
                      for m in (self.original, self.compat)]
        for step in range(3):
            initial_rng = torch.get_rng_state()
            losses, grads = [], []
            for model, optimizer in zip((self.original, self.compat), optimizers):
                torch.set_rng_state(initial_rng)
                optimizer.zero_grad(set_to_none=True)
                loss, extra = model.training_step(x, labels, None)
                self.assertEqual(int(model.queue_ptr), (step+1)*8)
                self.assertEqual(extra, 0)
                loss.backward()
                self.assertTrue(all(p.grad is None for p in model.model_k.parameters()))
                losses.append(loss.detach())
                grads.append([p.grad.clone() for p in model.model_q.parameters()])
                optimizer.step()
            torch.testing.assert_close(*losses, rtol=0, atol=0)
            for a, b in zip(*grads):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assert_states_equal()
            if step == 0:
                for m in (self.original, self.compat):
                    m.eval(); m.train()

    def test_state_dict_roundtrip_after_enqueue(self):
        self.compat.training_step(torch.randn(8, 3), torch.arange(8)%4, None)
        restored = SourceCompatibleRanker(TinyBackbone(), embedding_dim=128)
        restored.load_state_dict(copy.deepcopy(self.compat.state_dict()))
        for a, b in zip(self.compat.state_dict().values(), restored.state_dict().values()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
