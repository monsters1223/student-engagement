"""Small, deterministic checks for the CSV/ZIP audit; no real dataset is read."""

from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import json
import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock


TEST_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TEST_DIR.parent
SPEC = importlib.util.spec_from_file_location(
    "cmose_csv_quality", PROJECT_DIR / "03_audit_cmose_csv_quality.py"
)
AUDIT = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = AUDIT
SPEC.loader.exec_module(AUDIT)


def frame(number=1, face_id=0, timestamp=0.0, confidence=0.9, success=1):
    values = {name: 1.0 for name in AUDIT.FEATURE_COLUMNS}
    values.update(
        frame=number,
        face_id=face_id,
        timestamp=timestamp,
        confidence=confidence,
        success=success,
    )
    return values


def csv_payload(rows, columns=None):
    columns = columns or AUDIT.SELECTED_COLUMNS
    text = io.StringIO(newline="")
    writer = csv.writer(text)
    writer.writerow(columns)
    for row in rows:
        writer.writerow([row[name] for name in columns] if isinstance(row, dict) else row)
    return text.getvalue().encode("utf-8")


class CsvQualityTests(unittest.TestCase):
    def inspect(self, rows, columns=None):
        return AUDIT.inspect_csv_bytes(csv_payload(rows, columns), "video1_1_person0")

    def test_normal_sequence_uses_all_49_features(self):
        self.assertEqual(len(AUDIT.FEATURE_COLUMNS), 49)
        self.assertEqual(len(set(AUDIT.FEATURE_COLUMNS)), 49)
        previous_schema = (PROJECT_DIR / "data/cmose_audit/openface_columns.txt").read_text(
            encoding="utf-8"
        ).splitlines()
        self.assertEqual(AUDIT.FEATURE_COLUMNS, previous_schema)
        result = self.inspect([frame(1, timestamp=0), frame(2, timestamp=0.04)])
        self.assertEqual(result["csv_status"], "ok")
        self.assertEqual(result["row_count"], 2)
        self.assertEqual(result["usable_feature_rows"], 2)
        self.assertEqual(result["usable_feature_fraction"], 1)
        self.assertAlmostEqual(result["estimated_fps"], 25)

    def test_failure_nonfinite_and_non_numeric_rows_are_separate(self):
        rows = [frame(1, confidence=0.1), frame(2), frame(3), frame(4, success=0)]
        rows[1][AUDIT.FEATURE_COLUMNS[0]] = "NaN"
        rows[2][AUDIT.FEATURE_COLUMNS[1]] = "not-a-number"
        result = self.inspect(rows)
        self.assertEqual(result["success_1_rows"], 3)
        self.assertEqual(result["success_0_rows"], 1)
        self.assertEqual(result["nonfinite_feature_rows"], 2)
        self.assertEqual(result["nonfinite_feature_rows_when_success_1"], 2)
        self.assertEqual(result["numeric_conversion_error_rows"], 1)
        self.assertEqual(result["usable_feature_rows"], 1)
        self.assertEqual(result["usable_feature_fraction"], 0.25)
        # Low confidence is counted, not silently used as a filtering threshold.
        self.assertEqual(result["confidence_below_0_5_rows"], 1)
        feature_counts = json.loads(result["nonfinite_feature_columns"])
        self.assertEqual(feature_counts[AUDIT.FEATURE_COLUMNS[0]], 1)
        self.assertEqual(feature_counts[AUDIT.FEATURE_COLUMNS[1]], 1)

    def test_invalid_metadata_is_reported_without_changing_core_definition(self):
        rows = [frame(0, face_id=-1, timestamp="NaN", confidence=1.2, success=2)]
        result = self.inspect(rows)
        for field in (
            "invalid_frame_rows", "invalid_face_id_rows", "invalid_timestamp_rows",
            "invalid_confidence_rows", "invalid_success_rows",
        ):
            self.assertEqual(result[field], 1, field)
        self.assertEqual(result["nonfinite_feature_rows"], 0)
        self.assertEqual(result["usable_feature_rows"], 0)
        self.assertIn("no_usable_feature_rows", result["issue_codes"])

    def test_missing_column_is_a_structure_error(self):
        columns = [name for name in AUDIT.SELECTED_COLUMNS if name != "AU01_r"]
        result = self.inspect([frame()], columns)
        self.assertEqual(result["csv_status"], "structure_error")
        self.assertIn("AU01_r", result["missing_columns"])
        self.assertEqual(result["row_count"], 1)
        self.assertEqual(result["parsed_rows"], 0)

    def test_bad_width_is_not_silently_dropped_from_denominator(self):
        good = [frame()[name] for name in AUDIT.SELECTED_COLUMNS]
        result = self.inspect([good, good[:-1]])
        self.assertEqual(result["row_count"], 2)
        self.assertEqual(result["parsed_rows"], 1)
        self.assertEqual(result["bad_width_rows"], 1)
        self.assertEqual(result["usable_feature_fraction"], 0.5)
        self.assertEqual(result["csv_status"], "structure_error")

    def test_multiple_faces_do_not_create_false_timeline_duplicates(self):
        result = self.inspect([
            frame(1, face_id=0, timestamp=0), frame(1, face_id=1, timestamp=0),
            frame(2, face_id=0, timestamp=0.04), frame(2, face_id=1, timestamp=0.04),
        ])
        self.assertEqual(result["face_id_count"], 2)
        self.assertEqual(result["multi_face_frame_count"], 2)
        for field in (
            "duplicate_frames_within_face", "backwards_frames_within_face",
            "duplicate_timestamps_within_face", "backwards_timestamps_within_face",
        ):
            self.assertEqual(result[field], 0, field)
        self.assertAlmostEqual(result["estimated_fps"], 25)

    def test_duplicates_and_backwards_time_are_detected_within_face(self):
        result = self.inspect([
            frame(1, timestamp=0), frame(3, timestamp=0.08),
            frame(2, timestamp=0.04), frame(2, timestamp=0.04),
        ])
        self.assertEqual(result["duplicate_frames_within_face"], 1)
        self.assertEqual(result["backwards_frames_within_face"], 1)
        self.assertEqual(result["duplicate_timestamps_within_face"], 1)
        self.assertEqual(result["backwards_timestamps_within_face"], 1)

    def test_empty_and_invalid_encoding_are_explicit_errors(self):
        empty = AUDIT.inspect_csv_bytes(b"", "empty")
        self.assertEqual(empty["csv_status"], "structure_error")
        invalid = AUDIT.inspect_csv_bytes(b"\xff\xfe\x00", "invalid")
        self.assertEqual(invalid["csv_status"], "parse_error")

    def test_all_zero_features_are_recorded_without_automatic_filtering(self):
        row = frame()
        row.update({name: 0 for name in AUDIT.FEATURE_COLUMNS})
        result = self.inspect([row])
        self.assertEqual(result["all_zero_feature_rows"], 1)
        self.assertEqual(result["usable_feature_rows"], 1)
        self.assertIn("all_zero_features", result["issue_codes"])

    def test_duration_is_full_span_for_interleaved_faces(self):
        result = self.inspect([frame(1, face_id=0, timestamp=10), frame(1, face_id=1, timestamp=0)])
        self.assertEqual(result["duration_seconds"], 10)
        self.assertEqual(result["backwards_timestamps_within_face"], 0)


class ArchiveAuditTests(unittest.TestCase):
    def fixture(self, directory, csv_bytes=None):
        directory = Path(directory)
        archive_path = directory / "fixture.zip"
        manifest_path = directory / "manifest.csv"
        with manifest_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["sample_id", "split", "label_id", "session_id"])
            writer.writeheader()
            writer.writerow(dict(sample_id="video1_1_person0", split="train", label_id="2", session_id="1"))
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr("secondFeature/", b"")
            archive.writestr("secondFeature/video1_1_person0.csv", csv_bytes if csv_bytes is not None else csv_payload([frame()]))
            archive.writestr("__MACOSX/._secondFeature", b"nonempty-resource-fork")
            archive.writestr("__MACOSX/secondFeature/._video1_1_person0.csv", b"not-a-feature-csv")
            archive.writestr("notes.txt", b"auxiliary payload")
        return archive_path, manifest_path

    def run_audit(self, archive_path, manifest_path, output):
        with contextlib.redirect_stdout(io.StringIO()):
            return AUDIT.audit_archive(archive_path, manifest_path, output)

    def test_crc_checks_every_file_including_macos_and_auxiliary(self):
        with tempfile.TemporaryDirectory(dir=TEST_DIR) as tmp:
            archive_path, manifest_path = self.fixture(tmp)
            summary = self.run_audit(archive_path, manifest_path, Path(tmp) / "output")
            self.assertTrue(summary["all_zip_file_crc_passed"])
            self.assertEqual(summary["zip_entry_count"], 5)
            self.assertEqual(summary["zip_file_count"], 4)
            self.assertEqual(summary["zip_crc_passed_files"], 4)
            self.assertEqual(summary["csv_files_checked"], 1)
            self.assertEqual(summary["missing_csv_samples"], [])
            self.assertEqual(summary["status"], "completed")

    def test_corrupted_macos_payload_is_detected_even_when_csv_is_valid(self):
        with tempfile.TemporaryDirectory(dir=TEST_DIR) as tmp:
            archive_path, manifest_path = self.fixture(tmp)
            with zipfile.ZipFile(archive_path) as archive:
                target = archive.getinfo("__MACOSX/._secondFeature")
            content = bytearray(archive_path.read_bytes())
            name_length, extra_length = struct.unpack_from("<HH", content, target.header_offset + 26)
            payload_offset = target.header_offset + 30 + name_length + extra_length
            content[payload_offset] ^= 1
            archive_path.write_bytes(content)
            summary = self.run_audit(archive_path, manifest_path, Path(tmp) / "output")
            self.assertFalse(summary["all_zip_file_crc_passed"])
            self.assertEqual(summary["zip_crc_passed_files"], 3)
            self.assertEqual(summary["csv_files_checked"], 1)
            self.assertEqual(len(summary["zip_crc_failed_files"]), 1)
            self.assertEqual(summary["zip_crc_failed_files"][0]["zip_member"], "__MACOSX/._secondFeature")
            self.assertEqual(summary["status"], "needs_attention")

    def test_csv_encoding_failure_is_not_a_crc_failure(self):
        with tempfile.TemporaryDirectory(dir=TEST_DIR) as tmp:
            archive_path, manifest_path = self.fixture(tmp, b"\xff\xfe\x00")
            summary = self.run_audit(archive_path, manifest_path, Path(tmp) / "output")
            self.assertTrue(summary["all_zip_file_crc_passed"])
            self.assertEqual(summary["zip_crc_failed_files"], [])
            self.assertEqual(summary["csv_structure_problem_samples"], ["video1_1_person0"])
            self.assertEqual(summary["status"], "needs_attention")

    def test_unexpected_analysis_error_does_not_undo_crc_success(self):
        with tempfile.TemporaryDirectory(dir=TEST_DIR) as tmp:
            archive_path, manifest_path = self.fixture(tmp)
            with mock.patch.object(AUDIT, "inspect_csv_bytes", side_effect=ValueError("synthetic failure")):
                summary = self.run_audit(archive_path, manifest_path, Path(tmp) / "output")
            self.assertTrue(summary["all_zip_file_crc_passed"])
            self.assertEqual(summary["zip_crc_failed_files"], [])
            self.assertEqual(summary["csv_structure_problem_samples"], ["video1_1_person0"])
            self.assertEqual(summary["status"], "needs_attention")


if __name__ == "__main__":
    unittest.main(verbosity=2)
