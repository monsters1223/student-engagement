import copy
import math
import sys
import unittest
from collections import deque
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cmose_mocorank import MomentumRanker, ScorePool, balanced_initial_indices, multi_margin_loss
from cmose_visual import VisualModel


class LossTests(unittest.TestCase):
    def test_both_reductions_match_independent_scalar_oracle(self):
        scores = torch.tensor([-.6, .1, .7], dtype=torch.float64)
        labels = torch.tensor([0, 1, 3])
        embeddings = torch.tensor([[1., 0.], [0., 1.], [1., 1.]], dtype=torch.float64)
        refs = torch.tensor([-.5, -.3, .4, .8], dtype=torch.float64)
        ref_labels = torch.tensor([0, 0, 2, 3])
        ref_embeddings = torch.tensor([[1., 0.], [-1., 0.], [1., 1.], [0., 0.]], dtype=torch.float64)
        grouped = {gap: [] for gap in range(4)}
        for i in range(len(scores)):
            for j in range(len(refs)):
                a, b = embeddings[i].numpy(), ref_embeddings[j].numpy()
                cosine = float(a.dot(b) / (max(np.linalg.norm(a), 1e-12) * max(np.linalg.norm(b), 1e-12)))
                gap = abs(int(labels[i] - ref_labels[j]))
                if not gap:
                    value = abs(float(scores[i] - refs[j]))
                else:
                    margin = .5 * (gap - 1) + .25 * (cosine + 1)
                    sign = 1 if labels[i] > ref_labels[j] else -1
                    value = max(0, margin - sign * float(scores[i] - refs[j]))
                grouped[gap].append(value)
        actual = multi_margin_loss(scores, labels, embeddings, refs, ref_labels, ref_embeddings)
        self.assertAlmostEqual(float(actual), np.mean([v for values in grouped.values() for v in values]), places=12)
        actual_group = multi_margin_loss(scores, labels, embeddings, refs, ref_labels, ref_embeddings, 'gap_mean_sum')
        self.assertAlmostEqual(float(actual_group), sum(np.mean(v) for v in grouped.values() if v), places=12)
        self.assertNotAlmostEqual(float(actual), float(actual_group))

    def test_margin_extremes_for_label_gaps_one_two_three(self):
        for gap in (1, 2, 3):
            for cosine, ref in ((1., [1., 0.]), (-1., [-1., 0.]), (0., [0., 1.])):
                loss = multi_margin_loss(torch.tensor([0.]), torch.tensor([gap]), torch.tensor([[1., 0.]]), torch.tensor([0.]), torch.tensor([0]), torch.tensor([ref]))
                self.assertAlmostEqual(float(loss), .5 * (gap - 1) + .25 * (cosine + 1))

    def test_order_violation_pushes_scores_in_correct_direction(self):
        for label, expected_sign in ((3, -1), (0, 1)):
            score = torch.tensor([0.], requires_grad=True)
            loss = multi_margin_loss(score, torch.tensor([label]), torch.ones(1, 2), torch.tensor([0.]), torch.tensor([3 - label]), torch.ones(1, 2))
            loss.backward()
            self.assertEqual(float(score.grad), expected_sign)

    def test_same_class_is_l1_and_pool_is_always_detached(self):
        score = torch.tensor([.3], requires_grad=True)
        ref = torch.tensor([-.2], requires_grad=True)
        emb = torch.ones(1, 2, requires_grad=True)
        ref_emb = torch.ones(1, 2, requires_grad=True)
        loss = multi_margin_loss(score, torch.tensor([1]), emb, ref, torch.tensor([1]), ref_emb)
        self.assertAlmostEqual(float(loss), .5)
        loss.backward()
        self.assertEqual(float(score.grad), 1)
        self.assertIsNone(ref.grad)
        self.assertIsNone(ref_emb.grad)

    def test_detach_margin_controls_online_embedding_gradient(self):
        for detach in (True, False):
            score = torch.tensor([0.], requires_grad=True)
            embedding = torch.tensor([[1., .2]], requires_grad=True)
            ref_embedding = torch.tensor([[.3, 1.]], requires_grad=True)
            loss = multi_margin_loss(score, torch.tensor([2]), embedding, torch.tensor([0.]), torch.tensor([0]), ref_embedding, detach_margin=detach)
            loss.backward()
            if detach:
                self.assertIsNone(embedding.grad)
            else:
                self.assertGreater(float(embedding.grad.abs().sum()), 0)
            self.assertIsNone(ref_embedding.grad)

    def test_absent_gap_groups_and_single_reference_are_supported(self):
        loss = multi_margin_loss(torch.tensor([.2]), torch.tensor([0]), torch.zeros(1, 2), torch.tensor([.1]), torch.tensor([0]), torch.zeros(1, 2), 'gap_mean_sum')
        self.assertAlmostEqual(float(loss), .1, places=6)

    def test_invalid_labels_and_empty_pool_raise(self):
        args = [torch.tensor([0.]), torch.tensor([4]), torch.ones(1, 2), torch.tensor([0.]), torch.tensor([0]), torch.ones(1, 2)]
        with self.assertRaises(ValueError):
            multi_margin_loss(*args)
        with self.assertRaises(ValueError):
            multi_margin_loss(torch.tensor([0.]), torch.tensor([0]), torch.ones(1, 2), torch.tensor([]), torch.tensor([], dtype=torch.long), torch.empty(0, 2))


class PoolTests(unittest.TestCase):
    def test_fifo_matches_python_deque_including_oversized_and_tail_batches(self):
        pool, expected = ScorePool(7, 2), deque(maxlen=7)
        cursor = 0
        for length in (3, 2, 1, 5, 17, 4, 1):
            ids = torch.arange(cursor, cursor + length)
            scores = ids.float() / 100
            embeddings = torch.stack([scores, -scores], 1).requires_grad_()
            pool.enqueue(scores.requires_grad_(), ids % 4, embeddings, ids)
            expected.extend(ids.tolist())
            actual_s, actual_l, actual_e, actual_ids = pool.snapshot()
            self.assertEqual(actual_ids.tolist(), list(expected))
            torch.testing.assert_close(actual_l, actual_ids % 4)
            torch.testing.assert_close(actual_s, actual_ids.float() / 100)
            self.assertFalse(actual_s.requires_grad or actual_e.requires_grad)
            cursor += length

    def test_snapshot_is_stable_when_queue_mutates_before_backward(self):
        pool = ScorePool(4, 2)
        ids = torch.arange(4)
        pool.enqueue(torch.zeros(4), ids, torch.ones(4, 2), ids)
        snapshot = pool.snapshot()
        pool.enqueue(torch.ones(4), ids, -torch.ones(4, 2), ids + 4)
        torch.testing.assert_close(snapshot[0], torch.zeros(4))
        score = torch.tensor([.2], requires_grad=True)
        multi_margin_loss(score, torch.tensor([0]), torch.ones(1, 2), *snapshot[:3]).backward()
        self.assertTrue(torch.isfinite(score.grad).all())

    def test_state_dict_restores_partial_and_wrapped_queue(self):
        for n in (2, 9):
            pool = ScorePool(4, 2)
            ids = torch.arange(n)
            pool.enqueue(ids.float(), ids % 4, torch.ones(n, 2), ids)
            other = ScorePool(4, 2)
            other.load_state_dict(copy.deepcopy(pool.state_dict()))
            for a, b in zip(pool.snapshot(), other.snapshot()):
                torch.testing.assert_close(a, b)
            self.assertEqual(int(pool.pointer), int(other.pointer))


class MomentumTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        torch.set_num_threads(2)
        self.model = VisualModel(dict(hidden_dim=4, levels=1, kernel_size=3, dropout=.3), 'score')

    def test_key_starts_identical_stays_eval_and_ema_is_exact(self):
        ranker = MomentumRanker(self.model, capacity=4, momentum=.75)
        ranker.train()
        self.assertFalse(ranker.key.training)
        self.assertTrue(ranker.online.training)
        old = [p.clone() for p in ranker.key.parameters()]
        with torch.no_grad():
            for p in ranker.online.parameters():
                p.add_(1)
        ranker.update_key()
        for key, value in zip(ranker.key.parameters(), old):
            torch.testing.assert_close(key, value + .25)
            self.assertFalse(key.requires_grad)

    def test_real_backward_updates_online_only_and_enqueue_happens_explicitly(self):
        ranker = MomentumRanker(self.model, capacity=4)
        ids = torch.arange(4)
        ranker.pool.enqueue(torch.tensor([-.6, -.2, .2, .6]), ids, torch.zeros(4, 8), ids)
        old_pool = copy.deepcopy(ranker.pool.state_dict())
        inputs = (torch.randn(3, 147, 20), torch.randn(3, 1024), torch.ones(3, 20, dtype=torch.bool))
        loss, pending = ranker.loss_and_pending(inputs, torch.tensor([0, 1, 3]), torch.tensor([10, 11, 12]))
        loss.backward()
        self.assertTrue(all(p.grad is None for p in ranker.key.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in ranker.online.parameters()))
        for name, value in ranker.pool.state_dict().items():
            torch.testing.assert_close(value, old_pool[name])
        ranker.pool.enqueue(*pending)
        self.assertEqual(ranker.pool.snapshot()[3].tolist(), [3, 10, 11, 12])

    def test_balanced_pool_uses_only_supplied_training_local_indices(self):
        labels = torch.tensor([0, 1, 1, 2, 2, 2, 3, 3])
        first = balanced_initial_indices(labels, 2048, torch.Generator().manual_seed(42))
        second = balanced_initial_indices(labels, 2048, torch.Generator().manual_seed(42))
        torch.testing.assert_close(first, second)
        self.assertTrue(((first >= 0) & (first < len(labels))).all())
        self.assertEqual(torch.bincount(labels[first], minlength=4).tolist(), [512] * 4)


if __name__ == '__main__':
    unittest.main()
