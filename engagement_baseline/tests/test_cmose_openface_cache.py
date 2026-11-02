"""Deterministic preprocessing checks using tiny CSV/ZIP fixtures only."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np


TEST_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TEST_DIR.parent
SPEC = importlib.util.spec_from_file_location(
    "cmose_openface_cache", PROJECT_DIR / "04_prepare_cmose_openface.py"
)
CACHE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = CACHE
SPEC.loader.exec_module(CACHE)

FEATURE_COLUMNS = (
    [f"gaze_{eye}_{axis}" for eye in (0, 1) for axis in "xyz"]
    + ["gaze_angle_x", "gaze_angle_y"]
    + [f"pose_{prefix}{axis}" for prefix in ("T", "R") for axis in "xyz"]
    + [f"AU{x:02d}_r" for x in (1, 2, 4, 5, 6, 7, 9, 10, 12, 14, 15, 17, 20, 23, 25, 26, 45)]
    + [f"AU{x:02d}_c" for x in (1, 2, 4, 5, 6, 7, 9, 10, 12, 14, 15, 17, 20, 23, 25, 26, 28, 45)]
)
SELECTED_COLUMNS = ["frame", "face_id", "timestamp", "confidence", "success"] + FEATURE_COLUMNS


def frame(number=1, values=None, *, face_id=0, timestamp=None, confidence=0.9, success=1):
    values = np.arange(49, dtype=np.float64) if values is None else values
    timestamp = (number - 1) * 0.04 if timestamp is None else timestamp
    result = dict(zip(FEATURE_COLUMNS, values))
    result.update(
        frame=number,
        face_id=face_id,
        timestamp=timestamp,
        confidence=confidence,
        success=success,
    )
    return result


def csv_payload(rows, columns=None):
    columns = SELECTED_COLUMNS if columns is None else columns
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def expected_stats(values):
    values = np.asarray(values, dtype=np.float64)
    return np.concatenate(
        [values.mean(axis=0), values.std(axis=0, ddof=0), values.min(axis=0), values.max(axis=0)]
    ).astype(np.float32)


class OpenFacePayloadTests(unittest.TestCase):
    def parse(self, rows, **kwargs):
        return CACHE.parse_openface_payload(csv_payload(rows), "video1_1_person0", **kwargs)

    def test_feature_order_is_the_documented_49_column_schema(self):
        self.assertEqual(list(CACHE.FEATURE_COLUMNS), FEATURE_COLUMNS)
        self.assertEqual(len(FEATURE_COLUMNS), 49)

    def test_invalid_rows_are_retained_but_do_not_affect_statistics(self):
        first = np.arange(49, dtype=np.float64) + 2
        last = first + 4
        nonfinite = np.full(49, 2000.0)
        nonfinite[17] = np.nan
        rows = [
            frame(1, first, timestamp=0.12, confidence=0.01),
            frame(3, np.full(49, 1000.0), timestamp=0.20, success=0),
            frame(5, nonfinite, timestamp=0.36),
            frame(10, last, timestamp=0.40, confidence=0.0),
        ]
        result = self.parse(rows)
        expected_sequence = np.asarray(
            [[row[name] for name in FEATURE_COLUMNS] for row in rows], dtype=np.float32
        )
        self.assertEqual(result["features"].dtype, np.dtype("float32"))
        self.assertEqual(result["features"].shape, (4, 49))
        np.testing.assert_array_equal(result["features"], expected_sequence)
        np.testing.assert_array_equal(result["valid_mask"], [True, False, False, True])
        self.assertEqual(result["valid_mask"].dtype, np.dtype("bool"))
        np.testing.assert_array_equal(result["frame_numbers"], [1, 3, 5, 10])
        np.testing.assert_array_equal(result["face_ids"], [0, 0, 0, 0])
        np.testing.assert_array_equal(result["success"], [1, 0, 1, 1])
        np.testing.assert_allclose(result["confidence"], [0.01, 0.9, 0.9, 0.0])
        np.testing.assert_array_equal(result["timestamps"], [0.12, 0.20, 0.36, 0.40])
        self.assertEqual(result["timestamps"].dtype, np.dtype("float64"))
        self.assertEqual(result["stats196"].dtype, np.dtype("float32"))
        np.testing.assert_array_equal(result["stats196"], expected_stats([first, last]))

    def test_all_failed_sequence_has_nan_statistics_and_keeps_every_frame(self):
        result = self.parse([frame(1, success=0), frame(2, success=0)])
        self.assertEqual(result["features"].shape, (2, 49))
        self.assertFalse(result["valid_mask"].any())
        self.assertEqual(result["stats196"].shape, (196,))
        self.assertTrue(np.isnan(result["stats196"]).all())
        np.testing.assert_array_equal(result["success"], [0, 0])

    def test_success_one_nonfinite_feature_does_not_become_valid(self):
        nan_row = np.zeros(49)
        nan_row[0] = np.nan
        inf_row = np.zeros(49)
        inf_row[-1] = np.inf
        result = self.parse([frame(values=nan_row), frame(2, inf_row)])
        np.testing.assert_array_equal(result["valid_mask"], [False, False])
        self.assertTrue(np.isnan(result["features"][0, 0]))
        self.assertTrue(np.isposinf(result["features"][1, -1]))
        self.assertTrue(np.isnan(result["stats196"]).all())

    def test_low_confidence_is_not_a_filter_and_one_frame_has_zero_std(self):
        values = np.linspace(-4, 8, 49)
        result = self.parse([frame(values=values, confidence=0.001)])
        np.testing.assert_array_equal(result["valid_mask"], [True])
        np.testing.assert_array_equal(result["stats196"], expected_stats([values]))
        np.testing.assert_array_equal(result["stats196"][49:98], np.zeros(49, dtype=np.float32))

    def test_statistics_use_source_float64_before_sequence_quantization(self):
        values = np.repeat(np.array([[100000000.0], [100000001.0], [100000002.0]]), 49, axis=1)
        result = self.parse([frame(i + 1, row) for i, row in enumerate(values)])
        # All three source values round to the same float32 sequence value.
        np.testing.assert_array_equal(result["features"], np.full((3, 49), 100000000, dtype=np.float32))
        np.testing.assert_array_equal(result["stats196"], expected_stats(values))
        self.assertGreater(float(result["stats196"][49]), 0.8)

    def test_finite_float32_overflow_is_rejected_even_for_failed_frames(self):
        values = np.zeros(49)
        values[4] = 1e39
        for success in (0, 1):
            with self.subTest(success=success):
                with self.assertRaises(ValueError):
                    self.parse([frame(values=values, success=success)])

    def test_complete_csv_hash_includes_unselected_columns(self):
        first = frame()
        first["unused_openface_column"] = "first payload"
        second = dict(first, unused_openface_column="different payload")
        columns = SELECTED_COLUMNS + ["unused_openface_column"]
        payloads = [csv_payload([row], columns) for row in (first, second)]
        parsed = [CACHE.parse_openface_payload(payload, "sample") for payload in payloads]
        for payload, result in zip(payloads, parsed):
            self.assertEqual(result["source_csv_sha256"], hashlib.sha256(payload).hexdigest())
        self.assertNotEqual(parsed[0]["source_csv_sha256"], parsed[1]["source_csv_sha256"])
        self.assertEqual(parsed[0]["sequence49_mask_sha256"], parsed[1]["sequence49_mask_sha256"])
        self.assertEqual(parsed[0]["statistics_sha256"], parsed[1]["statistics_sha256"])

    def test_supplied_audit_expectations_are_checked(self):
        payload = csv_payload([frame(), frame(2, success=0)])
        digest = hashlib.sha256(payload).hexdigest()
        result = CACHE.parse_openface_payload(
            payload, "sample", expected_sha256=digest, expected_row_count=2, expected_valid_count=1
        )
        self.assertEqual(result["source_csv_sha256"], digest)
        for kwargs in (
            {"expected_sha256": "0" * 64},
            {"expected_row_count": 3},
            {"expected_valid_count": 2},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    CACHE.parse_openface_payload(payload, "sample", **kwargs)

    def test_reordered_columns_do_not_change_features_or_statistics(self):
        rows = [frame(), frame(2, np.arange(49) + 3)]
        regular = CACHE.parse_openface_payload(csv_payload(rows), "sample")
        reordered = CACHE.parse_openface_payload(csv_payload(rows, list(reversed(SELECTED_COLUMNS))), "sample")
        np.testing.assert_array_equal(regular["features"], reordered["features"])
        np.testing.assert_array_equal(regular["stats196"], reordered["stats196"])


class StatisticsTests(unittest.TestCase):
    def test_mask_is_applied_before_accumulation(self):
        values = np.asarray([
            np.arange(49, dtype=np.float64),
            np.full(49, 1e300),
            np.arange(49, dtype=np.float64) + 6,
            np.full(49, np.nan),
        ])
        result = CACHE.compute_stats196(values, np.array([True, False, True, False]))
        np.testing.assert_array_equal(result, expected_stats(values[[0, 2]]))
        self.assertTrue(np.isfinite(result).all())

    def test_no_valid_frame_returns_196_nan_values(self):
        for row_count in (0, 2):
            with self.subTest(row_count=row_count):
                result = CACHE.compute_stats196(
                    np.zeros((row_count, 49), dtype=np.float64), np.zeros(row_count, dtype=bool)
                )
                self.assertEqual(result.shape, (196,))
                self.assertEqual(result.dtype, np.dtype("float32"))
                self.assertTrue(np.isnan(result).all())


class ProtocolTests(unittest.TestCase):
    def samples(self):
        specifications = [
            ("test_a", "test", 3, 1, "a"),
            ("validation_a", "validation", 0, 2, "a"),
            ("train_a_first", "train", 2, 1, "a"),
            ("train_a_second", "train", 1, 1, "a"),
            ("test_b", "test", 1, 1, "b"),
            ("validation_b_first", "validation", 3, 1, "b"),
            ("validation_b_second", "validation", 0, 1, "b"),
            ("test_unique", "test", 0, 1, "c"),
            ("train_no_valid_frames", "train", 2, 0, "d"),
        ]
        return [
            dict(
                cache_index=100 + i,
                sample_id=sample_id,
                split=split,
                label_id=label,
                valid_frame_count=count,
                source_csv_sha256=digest * 64,
            )
            for i, (sample_id, split, label, count, digest) in enumerate(specifications)
        ]

    def test_priority_keeps_every_duplicate_in_the_best_split(self):
        samples = self.samples()
        indices, rows, counts = CACHE.build_protocols(samples)
        np.testing.assert_array_equal(indices["official_available_openface"], np.arange(8))
        np.testing.assert_array_equal(indices["full_csv_overlap_filtered"], [2, 3, 5, 6, 7])
        for selected in indices.values():
            self.assertEqual(selected.dtype, np.dtype("int64"))
        self.assertEqual(counts["official_available_openface"], {"train": 2, "validation": 3, "test": 3})
        self.assertEqual(counts["full_csv_overlap_filtered"], {"train": 2, "validation": 2, "test": 1})
        self.assertEqual(len(rows), len(samples))
        for source, row in zip(samples, rows):
            for name in ("cache_index", "sample_id", "split", "label_id"):
                self.assertEqual(row[name], source[name])
        self.assertEqual(rows[-1]["official_available_openface"], 0)
        self.assertEqual(rows[-1]["full_csv_overlap_filtered"], 0)
        self.assertEqual(rows[-1]["auxiliary_exclusion_reason"], "no_valid_frames")
        retained_hashes = {split: set() for split in ("train", "validation", "test")}
        for i in indices["full_csv_overlap_filtered"]:
            retained_hashes[samples[i]["split"]].add(samples[i]["source_csv_sha256"])
        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
            self.assertFalse(retained_hashes[left] & retained_hashes[right])

    def test_conflicting_labels_do_not_change_protocol_membership(self):
        samples = self.samples()
        original_indices, _, original_counts = CACHE.build_protocols(samples)
        relabeled = [dict(row, label_id=3 - row["label_id"]) for row in samples]
        changed_indices, changed_rows, changed_counts = CACHE.build_protocols(relabeled)
        self.assertEqual(original_counts, changed_counts)
        for name in original_indices:
            np.testing.assert_array_equal(original_indices[name], changed_indices[name])
        self.assertEqual([row["label_id"] for row in changed_rows], [row["label_id"] for row in relabeled])

    def test_unknown_split_is_rejected(self):
        samples = self.samples()
        samples[0]["split"] = "unrecognized"
        with self.assertRaises(ValueError):
            CACHE.build_protocols(samples)


class PackedCacheTests(unittest.TestCase):
    def fixture(self, directory):
        directory = Path(directory)
        raw_dir, audit_dir = directory / "raw", directory / "audit"
        quality_dir = audit_dir / "full_csv_quality"
        raw_dir.mkdir()
        quality_dir.mkdir(parents=True)
        precision_values = np.arange(49, dtype=np.float64) + 100000000
        shared_rows = [
            frame(1, precision_values, confidence=0.01),
            frame(3, np.full(49, -1000), timestamp=0.15, success=0),
            frame(5, precision_values + 2, timestamp=0.31),
        ]
        unique_rows = [frame(values=np.arange(49, dtype=np.float64) - 4)]
        failed_rows = [frame(success=0), frame(4, success=0, timestamp=0.25)]
        specifications = [
            ("video9_1_person0", "test", 3, unique_rows),
            ("video1_1_person0", "train", 1, shared_rows),
            ("video2_1_person0", "validation", 2, shared_rows),
            ("video3_1_person0", "train", 0, shared_rows),
            ("video8_1_person0", "test", 2, failed_rows),
        ]
        samples, quality, payloads, source_rows = [], [], {}, {}
        with zipfile.ZipFile(raw_dir / "secondFeature.zip", "w", compression=zipfile.ZIP_STORED) as archive:
            for i, (sample_id, split, label, rows) in enumerate(specifications):
                member = f"secondFeature/{sample_id}.csv"
                payload = csv_payload(rows)
                archive.writestr(member, payload)
                payloads[sample_id] = payload
                source_rows[sample_id] = rows
                samples.append(dict(
                    sample_id=sample_id, split=split, label_id=label,
                    session_id=str(i + 10), person_id_within_session=str(i), zip_member=member,
                ))
                quality.append(dict(
                    sample_id=sample_id, split=split, label_id=label, row_count=len(rows),
                    usable_feature_rows=sum(row["success"] == 1 for row in rows),
                    sha256=hashlib.sha256(payload).hexdigest(),
                ))
        (raw_dir / "final_data_1.json").write_text("{}", encoding="utf-8")
        for path, rows in ((audit_dir / "manifest.csv", samples), (quality_dir / "csv_quality.csv", quality)):
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        (audit_dir / "openface_columns.txt").write_text("\n".join(FEATURE_COLUMNS) + "\n", encoding="utf-8")
        summary = dict(
            all_zip_file_crc_passed=True, source_changed_during_run=False,
            missing_csv_samples=[], extra_csv_samples=[], duplicate_csv_sample_ids=[],
            csv_structure_problem_samples=[],
            manifest_sha256=hashlib.sha256((audit_dir / "manifest.csv").read_bytes()).hexdigest(),
            frame_totals={"row_count": sum(len(rows) for _, _, _, rows in specifications)},
        )
        (quality_dir / "quality_summary.json").write_text(json.dumps(summary), encoding="utf-8")
        policy_path = directory / "policy.json"
        policy_path.write_bytes((PROJECT_DIR / "configs" / "openface_preprocessing_v1.json").read_bytes())
        return raw_dir, audit_dir, policy_path, samples, payloads, source_rows

    def test_packed_offsets_labels_metadata_and_reuse_are_consistent(self):
        with tempfile.TemporaryDirectory(dir=TEST_DIR) as tmp:
            root = Path(tmp)
            raw_dir, audit_dir, policy_path, source_samples, payloads, source_rows = self.fixture(root)
            cache_dir, report_dir = root / "cache", root / "report"
            original_bytes = {path.name: path.read_bytes() for path in raw_dir.iterdir()}
            with contextlib.redirect_stdout(io.StringIO()):
                metadata = CACHE.build_cache(raw_dir, audit_dir, cache_dir, report_dir, policy_path, workers=1)
            self.assertEqual(metadata["status"], "complete")
            self.assertEqual(metadata["sample_count"], 5)
            self.assertEqual(metadata["frame_count"], 12)
            self.assertEqual(metadata["valid_frame_count"], 7)
            self.assertEqual(metadata["no_valid_frame_sample_count"], 1)
            arrays = {path.stem: np.load(path, allow_pickle=False) for path in cache_dir.glob("*.npy")}
            np.testing.assert_array_equal(arrays["offsets"], [0, 1, 4, 7, 10, 12])
            np.testing.assert_array_equal(arrays["labels"], [3, 1, 2, 0, 2])
            np.testing.assert_array_equal(arrays["split_codes"], [2, 0, 1, 0, 2])
            np.testing.assert_array_equal(arrays["indices_official_available_openface"], [0, 1, 2, 3])
            np.testing.assert_array_equal(arrays["indices_full_csv_overlap_filtered"], [0, 1, 3])
            self.assertEqual(arrays["features"].shape, (12, 49))
            self.assertEqual(arrays["features"].dtype, np.dtype("float32"))
            self.assertEqual(arrays["timestamps"].dtype, np.dtype("float64"))
            self.assertEqual(arrays["stats196"].shape, (5, 196))
            self.assertTrue(np.isnan(arrays["stats196"][-1]).all())
            with (cache_dir / "cached_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
                cached_samples = list(csv.DictReader(stream))
            self.assertEqual(len(cached_samples), len(source_samples))
            for i, (source, cached) in enumerate(zip(source_samples, cached_samples)):
                for name, value in source.items():
                    self.assertEqual(cached[name], str(value))
                self.assertEqual(int(cached["cache_index"]), i)
                begin, end = arrays["offsets"][i:i + 2]
                self.assertEqual(int(cached["start_offset"]), begin)
                self.assertEqual(int(cached["end_offset"]), end)
                self.assertEqual(int(cached["frame_count"]), end - begin)
                rows = source_rows[source["sample_id"]]
                expected_features = np.asarray([[row[name] for name in FEATURE_COLUMNS] for row in rows])
                expected_mask = np.asarray([row["success"] == 1 for row in rows])
                np.testing.assert_array_equal(arrays["features"][begin:end], expected_features.astype(np.float32))
                np.testing.assert_array_equal(arrays["valid_mask"][begin:end], expected_mask)
                for array_name, field_name in (
                    ("timestamps", "timestamp"), ("frame_numbers", "frame"),
                    ("face_ids", "face_id"), ("success", "success"),
                ):
                    np.testing.assert_array_equal(arrays[array_name][begin:end], [row[field_name] for row in rows])
                np.testing.assert_allclose(arrays["confidence"][begin:end], [row["confidence"] for row in rows])
                self.assertEqual(int(cached["valid_frame_count"]), expected_mask.sum())
                self.assertEqual(cached["source_csv_sha256"], hashlib.sha256(payloads[source["sample_id"]]).hexdigest())
                if expected_mask.any():
                    np.testing.assert_array_equal(arrays["stats196"][i], expected_stats(expected_features[expected_mask]))
            self.assertEqual([int(row["source_csv_label_conflict"]) for row in cached_samples], [0, 1, 1, 1, 0])
            self.assertEqual([int(row["source_csv_group_size"]) for row in cached_samples], [1, 3, 3, 3, 1])
            self.assertFalse(list(cache_dir.glob("*.partial")))
            stored_cache = {path.name: (path.stat().st_mtime_ns, path.read_bytes()) for path in cache_dir.iterdir()}
            with contextlib.redirect_stdout(io.StringIO()):
                reused = CACHE.build_cache(raw_dir, audit_dir, cache_dir, report_dir, policy_path, workers=1)
            self.assertEqual(reused["input_fingerprints"], metadata["input_fingerprints"])
            self.assertTrue(reused["validation"]["all_offsets_labels_masks_checked"])
            report = json.loads((report_dir / "cache_report.json").read_text(encoding="utf-8"))
            self.assertTrue(report["last_action_reused_existing_cache"])
            self.assertEqual(stored_cache, {path.name: (path.stat().st_mtime_ns, path.read_bytes()) for path in cache_dir.iterdir()})
            self.assertEqual(original_bytes, {path.name: path.read_bytes() for path in raw_dir.iterdir()})


if __name__ == "__main__":
    unittest.main(verbosity=2)
