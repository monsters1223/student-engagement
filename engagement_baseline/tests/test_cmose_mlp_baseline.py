"""Small training/protocol checks; fixtures never read the real CMOSE cache."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import torch


TEST_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TEST_DIR.parent
SPEC = importlib.util.spec_from_file_location(
    "cmose_mlp_baseline", PROJECT_DIR / "05_train_cmose_mlp.py"
)
BASELINE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = BASELINE
SPEC.loader.exec_module(BASELINE)


def clone_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def separable_data():
    centers = np.asarray([[-3, -3], [-3, 3], [3, -3], [3, 3]], dtype=np.float32)
    labels = np.arange(4, dtype=np.int64)
    training = np.repeat(centers, 8, axis=0)
    offsets = np.linspace(-0.1, 0.1, 8, dtype=np.float32)
    training += np.tile(offsets, 4)[:, None]
    return training, np.repeat(labels, 8), centers, labels


def training_config(**overrides):
    config = dict(BASELINE.DEFAULT_CONFIG)
    config.update(
        input_dim=2,
        hidden_dim=16,
        dropout=0.0,
        batch_size=32,
        max_epochs=30,
        early_stopping_patience=8,
        learning_rate=0.05,
        weight_decay=0.0,
        seed=42,
        num_threads=1,
    )
    config.update(overrides)
    return config


class ScalingAndMetricsTests(unittest.TestCase):
    def test_scaler_fits_training_only_and_preserves_held_out_shift(self):
        base = np.arange(196, dtype=np.float32)
        training = base[None, :] + np.asarray([0, 2, 4], dtype=np.float32)[:, None]
        validation = base[None, :] + 1000
        test = base[None, :] - 1000
        scaler = BASELINE.fit_train_scaler(training)
        np.testing.assert_allclose(scaler.mean_, base + 2)
        np.testing.assert_allclose(scaler.var_, np.full(196, 8 / 3))
        self.assertEqual(int(scaler.n_samples_seen_), len(training))
        original_mean, original_scale = scaler.mean_.copy(), scaler.scale_.copy()
        standardized = BASELINE.transform_features(scaler, training)
        transformed_validation = BASELINE.transform_features(scaler, validation)
        transformed_test = BASELINE.transform_features(scaler, test)
        self.assertEqual(standardized.dtype, np.dtype("float32"))
        np.testing.assert_allclose(standardized.mean(axis=0), 0, atol=1e-7)
        np.testing.assert_allclose(standardized.std(axis=0), 1, atol=1e-7)
        np.testing.assert_allclose(transformed_validation, (validation - (base + 2)) / np.sqrt(8 / 3), rtol=1e-6)
        np.testing.assert_allclose(transformed_test, (test - (base + 2)) / np.sqrt(8 / 3), rtol=1e-6)
        np.testing.assert_array_equal(scaler.mean_, original_mean)
        np.testing.assert_array_equal(scaler.scale_, original_scale)
        self.assertEqual(int(scaler.n_samples_seen_), len(training))

    def test_metrics_include_absent_classes_and_confusion_invariants(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            metrics = BASELINE.compute_metrics([0, 0, 1, 1], [0, 1, 1, 1])
        self.assertFalse(caught, [str(item.message) for item in caught])
        self.assertEqual(metrics["sample_count"], 4)
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["macro_f1"], 11 / 30)
        self.assertAlmostEqual(metrics["balanced_accuracy"], 0.375)
        matrix = np.asarray(metrics["confusion_matrix"])
        np.testing.assert_array_equal(matrix, [[1, 1, 0, 0], [0, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        self.assertEqual(matrix.shape, (4, 4))
        self.assertEqual(int(matrix.sum()), metrics["sample_count"])
        self.assertEqual(float(np.trace(matrix) / matrix.sum()), metrics["accuracy"])
        classes = metrics["per_class"]
        self.assertEqual([item["label_id"] for item in classes], [0, 1, 2, 3])
        self.assertTrue(all(item["label_name"] for item in classes))
        self.assertEqual([item["support"] for item in classes], [2, 2, 0, 0])
        for item in classes[2:]:
            self.assertEqual((item["precision"], item["recall"], item["f1"]), (0, 0, 0))

    def test_a_single_observed_class_still_has_four_class_macro_f1(self):
        metrics = BASELINE.compute_metrics([2, 2], [2, 2])
        self.assertEqual(metrics["accuracy"], 1)
        self.assertEqual(metrics["macro_f1"], 0.25)
        self.assertEqual(metrics["balanced_accuracy"], 0.25)
        self.assertEqual(len(metrics["per_class"]), 4)
        self.assertEqual(np.asarray(metrics["confusion_matrix"]).shape, (4, 4))

    def test_majority_is_from_training_and_ties_choose_smallest_label(self):
        self.assertEqual(BASELINE.majority_class(np.asarray([3, 3, 0], dtype=np.int64)), 3)
        self.assertEqual(BASELINE.majority_class(np.asarray([2, 1, 2, 1], dtype=np.int64)), 1)
        self.assertEqual(BASELINE.majority_class(np.asarray([3, 0, 2, 1], dtype=np.int64)), 0)


class PredictionTests(unittest.TestCase):
    def test_prediction_disables_dropout_and_autograd(self):
        class Probe(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.dropout = torch.nn.Dropout(0.9)
                self.linear = torch.nn.Linear(2, 4)
                self.observed = []

            def forward(self, values):
                self.observed.append((self.training, torch.is_grad_enabled(), torch.is_inference_mode_enabled()))
                return self.linear(self.dropout(values))

        torch.manual_seed(7)
        model = Probe()
        model.train()
        values = np.arange(34, dtype=np.float32).reshape(17, 2) / 20
        first = BASELINE.predict_proba(model, values, batch_size=5)
        second = BASELINE.predict_proba(model, values, batch_size=5)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (17, 4))
        np.testing.assert_allclose(first.sum(axis=1), 1, atol=1e-7)
        self.assertFalse(model.training)
        self.assertTrue(model.observed)
        self.assertTrue(all(flags == (False, False, True) for flags in model.observed))

    def test_evaluate_loss_and_predictions_match_probability_output(self):
        torch.manual_seed(13)
        model = BASELINE.MLP(input_dim=2, hidden_dim=8, num_classes=4, dropout=0.8)
        values = np.asarray([[1, -2], [2, 1], [-1, 0], [0, 2]], dtype=np.float32)
        labels = np.arange(4, dtype=np.int64)
        probabilities = BASELINE.predict_proba(model, values, batch_size=3)
        metrics = BASELINE.evaluate_model(model, values, labels, batch_size=3)
        self.assertAlmostEqual(metrics["loss"], float(-np.log(probabilities[np.arange(4), labels]).mean()), places=6)
        expected = BASELINE.compute_metrics(labels, probabilities.argmax(axis=1))
        self.assertEqual(metrics["confusion_matrix"], expected["confusion_matrix"])
        self.assertFalse(model.training)

    def test_official_1221_is_predicted_once_and_filtered_1219_reuses_results(self):
        official_indices = np.arange(10000, 11221, dtype=np.int64)
        filtered_indices = np.delete(official_indices, [5, 1220])[::-1]
        labels = np.arange(1221, dtype=np.int64) % 4
        values = np.eye(4, dtype=np.float32)[labels]
        model = torch.nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.eye(4) * 4)
        protocol_indices = {
            "official_available_openface": official_indices,
            "full_csv_overlap_filtered": filtered_indices,
        }
        with mock.patch.object(BASELINE, "predict_proba", wraps=BASELINE.predict_proba) as predict:
            result = BASELINE.evaluate_test_protocols(
                model, values, labels, official_indices, protocol_indices, 3, batch_size=256
            )
        self.assertEqual(predict.call_count, 1)
        np.testing.assert_array_equal(predict.call_args.args[1], values)
        np.testing.assert_array_equal(result["mlp_predictions"], labels)
        np.testing.assert_array_equal(result["majority_predictions"], np.full(1221, 3))
        self.assertEqual(result["probabilities"].shape, (1221, 4))
        expected_mask = np.ones(1221, dtype=bool)
        expected_mask[[5, 1220]] = False
        np.testing.assert_array_equal(result["protocol_masks"]["official_available_openface"], np.ones(1221, dtype=bool))
        np.testing.assert_array_equal(result["protocol_masks"]["full_csv_overlap_filtered"], expected_mask)
        for name, count, mask in (
            ("official_available_openface", 1221, np.ones(1221, dtype=bool)),
            ("full_csv_overlap_filtered", 1219, expected_mask),
        ):
            metrics = result["metrics"][name]
            self.assertEqual(metrics["mlp"]["sample_count"], count)
            self.assertEqual(metrics["mlp"]["accuracy"], 1)
            self.assertEqual(metrics["mlp"]["macro_f1"], 1)
            self.assertAlmostEqual(metrics["majority"]["accuracy"], float(np.mean(labels[mask] == 3)))
            matrix = np.asarray(metrics["majority"]["confusion_matrix"])
            self.assertEqual(int(matrix.sum()), count)
            self.assertAlmostEqual(float(np.trace(matrix) / count), metrics["majority"]["accuracy"])


class TrainingTests(unittest.TestCase):
    def assert_states_equal(self, first, second):
        self.assertEqual(set(first), set(second))
        for name in first:
            self.assertTrue(torch.equal(first[name], second[name]), name)

    def test_real_training_changes_weights_and_learns_small_separable_fixture(self):
        training, labels, validation, validation_labels = separable_data()
        torch.manual_seed(42)
        model = BASELINE.MLP(input_dim=2, hidden_dim=16, num_classes=4, dropout=0)
        initial = clone_state(model)
        initial_loss = BASELINE.evaluate_model(model, validation, validation_labels)["loss"]
        result = BASELINE.train_mlp(
            training, labels, validation, validation_labels,
            training_config(), model=model, verbose=False,
        )
        self.assertTrue(any(not torch.equal(initial[name], result["best_state"][name]) for name in initial))
        self.assert_states_equal(result["model"].state_dict(), result["best_state"])
        probabilities = BASELINE.predict_proba(result["model"], validation)
        np.testing.assert_array_equal(probabilities.argmax(axis=1), validation_labels)
        self.assertEqual(result["selected_validation"]["macro_f1"], 1)
        self.assertLess(BASELINE.evaluate_model(result["model"], validation, validation_labels)["loss"], initial_loss)
        self.assertFalse(result["model"].training)

    def test_equal_macro_f1_keeps_earliest_epoch_and_stops_after_eight_misses(self):
        training, labels, validation, validation_labels = separable_data()
        evaluated_states = []

        def validation_only(model, features, targets, batch_size=256):
            np.testing.assert_array_equal(features, validation)
            np.testing.assert_array_equal(targets, validation_labels)
            evaluated_states.append(clone_state(model))
            metrics = BASELINE.compute_metrics(validation_labels, validation_labels)
            metrics.update(macro_f1=0.5, loss=1.0)
            return metrics

        with tempfile.TemporaryDirectory(dir=TEST_DIR) as directory:
            checkpoint = Path(directory) / "best_model.pt"
            with mock.patch.object(BASELINE, "evaluate_model", side_effect=validation_only):
                with mock.patch.object(BASELINE.torch, "save", wraps=torch.save) as save:
                    result = BASELINE.train_mlp(
                        training, labels, validation, validation_labels,
                        training_config(max_epochs=30), checkpoint_path=checkpoint, verbose=False,
                    )
            self.assertTrue(checkpoint.is_file())
            self.assertEqual(save.call_count, 1)
            self.assertEqual(result["best_epoch"], 1)
            self.assertEqual(len(result["history"]), 9)
            self.assertEqual(len(evaluated_states), 9)
            self.assertTrue(result["stopped_early"])
            self.assert_states_equal(result["best_state"], evaluated_states[0])
            self.assert_states_equal(result["model"].state_dict(), evaluated_states[0])
            saved_checkpoint = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.assert_states_equal(saved_checkpoint, evaluated_states[0])
            self.assertTrue(any(not torch.equal(evaluated_states[0][name], evaluated_states[-1][name]) for name in evaluated_states[0]))
            saved_best = {name: value.clone() for name, value in result["best_state"].items()}
            with torch.no_grad():
                next(result["model"].parameters()).add_(1)
            self.assert_states_equal(result["best_state"], saved_best)

    def test_only_strict_macro_f1_improvement_replaces_best_weights(self):
        training, labels, validation, validation_labels = separable_data()
        scores = iter([0.25, 0.75, 0.75, 0.5])
        evaluated_states = []

        def controlled_validation(model, features, targets, batch_size=256):
            evaluated_states.append(clone_state(model))
            metrics = BASELINE.compute_metrics(validation_labels, validation_labels)
            metrics.update(macro_f1=next(scores), loss=float(5 - len(evaluated_states)))
            return metrics

        with mock.patch.object(BASELINE, "evaluate_model", side_effect=controlled_validation):
            result = BASELINE.train_mlp(
                training, labels, validation, validation_labels,
                training_config(max_epochs=4), verbose=False,
            )
        self.assertEqual(result["best_epoch"], 2)
        self.assertEqual(result["selected_validation"]["macro_f1"], 0.75)
        self.assertEqual(len(result["history"]), 4)
        self.assertFalse(result["stopped_early"])
        self.assert_states_equal(result["best_state"], evaluated_states[1])
        self.assert_states_equal(result["model"].state_dict(), evaluated_states[1])


if __name__ == "__main__":
    unittest.main()
