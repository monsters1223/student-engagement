"""验证论文重建中容易悄悄改变语义的统计、时间、mask、评分及梯度。"""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cmose_visual import (VisualBackbone, VisualModel, chunk_statistics,
                          fit_normalization, normalize_inputs, scores_to_labels)


class ChunkTests(unittest.TestCase):
    def test_short_sequence_repeats_whole_timeline_until_above_250(self):
        x = np.tile(np.arange(125)[:, None], (1, 49))
        stats, counts = chunk_statistics(x, np.ones(125, bool), chunks=3)
        np.testing.assert_array_equal(counts, [125, 125, 125])
        np.testing.assert_allclose(stats[:49], 0)
        np.testing.assert_allclose(stats[49:98], 124)
        np.testing.assert_allclose(stats[98:], np.var(np.arange(125)), rtol=1e-6)

    def test_exact_250_is_not_repeated(self):
        _, counts = chunk_statistics(np.ones((250, 49)), np.ones(250, bool), 20)
        self.assertEqual(counts.sum(), 250)

    def test_failed_middle_block_preserves_time_and_has_zero_statistics(self):
        x = np.repeat(np.array([1., 9999., 3.]), 100)[:, None] * np.ones((1, 49))
        valid = np.repeat([True, False, True], 100)
        stats, counts = chunk_statistics(x, valid, 3)
        np.testing.assert_array_equal(counts, [100, 0, 100])
        np.testing.assert_array_equal(stats[:, 1], np.zeros(147))
        np.testing.assert_array_equal(stats[:49, [0, 2]], np.tile([1., 3.], (49, 1)))

    def test_variance_is_not_standard_deviation(self):
        x = np.tile(np.arange(300)[:, None], (1, 49))
        stats, _ = chunk_statistics(x, np.ones(300, bool), 1)
        np.testing.assert_allclose(stats[98:, 0], np.var(np.arange(300)), rtol=1e-6)
        self.assertNotAlmostEqual(stats[98, 0], np.std(np.arange(300)))

    def test_all_failed_input_stays_masked_even_if_values_finite(self):
        stats, counts = chunk_statistics(np.ones((10, 49)), np.zeros(10, bool))
        self.assertFalse(counts.any())
        self.assertFalse(stats.any())

    def test_nonfinite_valid_frame_is_rejected(self):
        x = np.ones((300, 49)); x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            chunk_statistics(x, np.ones(300, bool))


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        self.config = dict(hidden_dim=8, levels=2, kernel_size=3, dropout=0.)
        self.x = torch.randn(3, 147, 20)
        self.low = torch.randn(3, 1024)
        self.mask = torch.ones(3, 20, dtype=torch.bool)
        self.mask[:, 6:9] = False

    def test_tcn_is_causal_and_preserves_length(self):
        model = VisualBackbone(**self.config).eval()
        future = self.x.clone(); future[:, :, 10:] += 1000
        a, b = model.tcn(self.x), model.tcn(future)
        self.assertEqual(a.shape, (3, 8, 20))
        torch.testing.assert_close(a[:, :, :10], b[:, :, :10])

    def test_empty_chunk_is_ignored_by_convolution_input_and_attention(self):
        model = VisualBackbone(**self.config).eval()
        changed = self.x.clone(); changed[:, :, 6:9] = 1e6
        a, weights = model(self.x, self.low, self.mask)
        b, other = model(changed, self.low, self.mask)
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(weights, other)
        self.assertEqual(torch.count_nonzero(weights[~self.mask]), 0)
        torch.testing.assert_close(weights.sum(1), torch.ones(3))

    def test_all_masked_sample_raises_instead_of_nan_softmax(self):
        self.mask[1] = False
        with self.assertRaises(ValueError):
            VisualBackbone(**self.config)(self.x, self.low, self.mask)

    def test_ce_and_scalar_heads_backpropagate_to_all_branches(self):
        for head in ('ce', 'score'):
            model = VisualModel(self.config, head)
            output, embedding, weights = model(self.x, self.low, self.mask)
            self.assertEqual(embedding.shape, (3, 16))
            if head == 'ce':
                self.assertEqual(output.shape, (3, 4))
                loss = torch.nn.functional.cross_entropy(output, torch.tensor([0, 1, 3]))
            else:
                self.assertEqual(output.shape, (3,))
                self.assertTrue((output.abs() <= 1.000001).all())
                loss = (output - .123).square().mean()
            loss.backward()
            for module in (model.backbone.tcn, model.backbone.attention_query, model.backbone.i3d_projection, model.head):
                gradients = [p.grad for p in module.parameters()]
                self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
                self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0)

    def test_thresholds_include_endpoints_and_use_upper_class_on_equality(self):
        scores = torch.tensor([-1., -.5001, -.5, -.001, 0., .4999, .5, 1.])
        self.assertEqual(scores_to_labels(scores).tolist(), [0, 0, 1, 1, 2, 2, 3, 3])


class NormalizationTests(unittest.TestCase):
    def test_fit_uses_only_supplied_training_valid_blocks_and_masks_empty_after_transform(self):
        x = np.ones((2, 147, 2), dtype=np.float32)
        x[0, :, 1] = 1e6
        x[1] = 3
        mask = np.array([[True, False], [True, True]])
        low = np.tile(np.array([1., 3.])[:, None], (1, 1024))
        scaler = fit_normalization(x, mask, low)
        self.assertEqual(scaler['fit_sample_count'], 2)
        self.assertAlmostEqual(scaler['chunks_mean'][0], 7 / 3)
        held_out = np.ones((1, 147, 2)) * 100
        transformed, _ = normalize_inputs(held_out, np.array([[True, False]]), np.ones((1, 1024)) * 100, scaler)
        self.assertGreater(transformed[0, 0, 0], 10)
        np.testing.assert_array_equal(transformed[:, :, 1], 0)
        self.assertAlmostEqual(scaler['chunks_mean'][0], 7 / 3)


if __name__ == '__main__':
    unittest.main()
