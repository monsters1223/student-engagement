import json
import math
import unittest

from emoe_pilot_diagnostics import summarize_predictions


def sample(sid, target, prediction, state, mask, weights, experts):
    return dict(sample_id=sid, target=target, prediction=prediction,
                modality_state=state, mask=mask, weights=weights, expert_predictions=experts)


class PilotDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            sample('one', 0, 1, 'no_speech_marked', [True, False, False],
                   [1, 0, 0], [0, None, None]),
            sample('two', 1, 1, 'audio_and_text_observed', [True, True, True],
                   [0, 0, 1], [0, 1, 2]),
            sample('three', 1, 2, 'audio_observed_text_empty', [True, True, False],
                   [.5, .5, 0], [1, 2, None]),
            sample('four', 3, 3, 'metadata_unknown', [True, False, False],
                   [1, 0, 0], [3, None, None]),
            sample('five', 3, 0, 'metadata_unknown', [True, False, False],
                   [1, 0, 0], [1, None, None]),
        ]

    def test_frozen_metrics_and_subgroup_denominators(self):
        d = summarize_predictions(iter(self.rows))
        self.assertEqual(d['overall']['accuracy'], 2 / 5)
        self.assertIsNone(d['overall']['balanced_accuracy'])
        self.assertEqual(d['by_mask']['V']['n'], 3)
        self.assertIsNone(d['by_mask']['V+T'])
        self.assertEqual(d['by_modality_state']['metadata_unknown']['n'], 2)
        self.assertEqual(d['by_modality_state']['no_speech_marked']['n'], 1)
        self.assertEqual(d['experts']['V']['n'], 5)
        self.assertEqual(d['experts']['A']['n'], 2)
        self.assertEqual(d['experts']['T']['n'], 1)
        self.assertEqual(d['experts']['A']['per_class'][1]['recall'], .5)
        self.assertEqual(d['multimodal']['n'], 2)
        self.assertEqual(d['multimodal_experts']['V']['n'], 2)
        self.assertEqual(json.loads(json.dumps(d, allow_nan=False)), d)

    def test_paired_correctness_on_identical_rows_and_true_classes(self):
        pair = summarize_predictions(self.rows)['paired_vs_visual_expert']
        self.assertEqual([pair['all'][key] for key in
                          ('n', 'gained', 'lost', 'both_correct', 'both_wrong')], [5, 1, 2, 1, 1])
        self.assertEqual(pair['multimodal']['by_true_class']['1']['gained'], 1)
        self.assertEqual(pair['multimodal']['by_true_class']['1']['lost'], 1)
        self.assertIsNone(pair['multimodal']['by_true_class']['0'])
        self.assertIsNone(pair['by_mask']['V+T'])

    def test_routing_reports_only_real_expert_choices(self):
        routing = summarize_predictions(self.rows)['routing_multimodal']
        self.assertEqual(routing['overall']['mean_weights'], {'V': .25, 'A': .25, 'T': .5})
        self.assertEqual(routing['overall']['n'], 2)
        self.assertEqual(routing['overall']['mean_normalized_entropy'], .5)
        self.assertAlmostEqual(routing['overall']['mean_entropy_nats'], math.log(2) / 2)
        self.assertEqual(routing['overall']['saturation_count'], 1)
        self.assertEqual(routing['overall']['saturation_fraction'], .5)
        self.assertEqual(routing['by_true_class']['1'], routing['overall'])
        self.assertIsNone(routing['by_true_class']['0'])
        self.assertAlmostEqual(routing['by_mask']['V+A']['mean_entropy_nats'], math.log(2))

    def test_empty_groups_have_no_metrics(self):
        d = summarize_predictions([])
        self.assertIsNone(d['overall'])
        self.assertIsNone(d['by_modality_state']['no_speech_marked'])
        self.assertIsNone(d['by_modality_state']['metadata_unknown'])
        self.assertIsNone(d['experts']['A'])
        self.assertIsNone(d['paired_vs_visual_expert']['all'])
        self.assertIsNone(d['routing_multimodal']['overall'])
        single = summarize_predictions(self.rows[:1])
        self.assertIsNone(single['multimodal'])
        self.assertIsNone(single['routing_multimodal']['overall'])

    def test_invalid_rows_rejected(self):
        base = self.rows[0]
        with self.assertRaises(ValueError):
            summarize_predictions([base, base])
        for edits in [
            {'sample_id': ' '}, {'target': True}, {'prediction': 1.0}, {'target': 4},
            {'modality_state': ''}, {'mask': [1, False, False]}, {'mask': []},
            {'mask': [False, False, False]}, {'mask': [False, True, False]},
            {'weights': [1]}, {'weights': [True, 0, 0]}, {'weights': [float('nan'), 0, 0]},
            {'weights': [float('inf'), 0, 0]}, {'weights': [.9, .1, 0]},
            {'weights': [.8, 0, 0]}, {'weights': [1.1, -.1, 0]},
            {'expert_predictions': [None, None, None]}, {'expert_predictions': [1, 1, None]},
            {'expert_predictions': [4, None, None]}, {'expert_predictions': [1.0, None, None]},
        ]:
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                summarize_predictions([base | edits])
