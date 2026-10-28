"""第二步：全面检查 OpenFace CSV，并完整读取 ZIP 的所有文件以校验 CRC。

在 PyCharm 中右键运行。只读取原始文件；不解压、不删样本、不训练模型。
每次只保留一个 CSV 的数据，输出位于 data/cmose_audit/full_csv_quality。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import zipfile
import zlib
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


FEATURE_COLUMNS = (
    [f"gaze_{eye}_{axis}" for eye in (0, 1) for axis in "xyz"]
    + ["gaze_angle_x", "gaze_angle_y"]
    + [f"pose_{prefix}{axis}" for prefix in ("T", "R") for axis in "xyz"]
    + [f"AU{x:02d}_r" for x in (1, 2, 4, 5, 6, 7, 9, 10, 12, 14, 15, 17, 20, 23, 25, 26, 45)]
    + [f"AU{x:02d}_c" for x in (1, 2, 4, 5, 6, 7, 9, 10, 12, 14, 15, 17, 20, 23, 25, 26, 28, 45)]
)
META_COLUMNS = ["frame", "face_id", "timestamp", "confidence", "success"]
SELECTED_COLUMNS = META_COLUMNS + FEATURE_COLUMNS
COUNT_FIELDS = [
    "row_count", "blank_rows", "parsed_rows", "bad_width_rows", "numeric_conversion_error_rows",
    "success_1_rows", "success_0_rows", "invalid_success_rows", "nonfinite_feature_rows",
    "nonfinite_feature_rows_when_success_1", "usable_feature_rows", "all_zero_feature_rows",
    "invalid_frame_rows", "invalid_face_id_rows", "invalid_timestamp_rows", "invalid_confidence_rows",
    "confidence_below_0_5_rows", "confidence_below_0_8_rows", "duplicate_frames_within_face",
    "backwards_frames_within_face", "duplicate_timestamps_within_face", "backwards_timestamps_within_face",
    "multi_face_frame_count",
]


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def empty_quality_row(sample_id, metadata=None, digest=""):
    metadata = metadata or {}
    return {
        "sample_id": sample_id, "split": metadata.get("split", "unknown"),
        "label_id": metadata.get("label_id", "unknown"), "session_id": metadata.get("session_id", "unknown"),
        "csv_status": "ok", "column_count": 0, "sha256": digest,
        **{name: 0 for name in COUNT_FIELDS},
        "success_1_fraction": 0.0, "usable_feature_fraction": 0.0,
        "confidence_min": None, "confidence_mean": None, "confidence_max": None,
        "first_timestamp": None, "last_timestamp": None, "duration_seconds": None,
        "median_positive_time_step": None, "estimated_fps": None,
        "face_id_count": 0, "face_ids": "", "missing_columns": "", "duplicate_columns": "",
        "nonfinite_feature_columns": "{}", "issue_codes": "", "error": "",
    }


def inspect_csv_bytes(payload, sample_id, metadata=None):
    """完整解析一个 CSV；候选有效帧固定为 success=1 且49维特征均有限。

    confidence 0.5/0.8仅用于预设的描述统计，不据此筛帧或筛样本。
    时间/帧号的重复和倒序按 face_id 分组检查，避免把多脸误当倒序。
    """
    result = empty_quality_row(sample_id, metadata, hashlib.sha256(payload).hexdigest())
    issues = []
    selected_rows = []
    try:
        reader = csv.reader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
        header = [x.strip() for x in next(reader, [])]
        result["column_count"] = len(header)
        duplicates = [key for key, count in Counter(header).items() if count > 1]
        missing = [x for x in SELECTED_COLUMNS if x not in header]
        result["duplicate_columns"] = ";".join(duplicates)
        result["missing_columns"] = ";".join(missing)
        if missing or duplicates:
            issues.append("header_schema")
        index = {name: i for i, name in enumerate(header)}
        for row in reader:
            if not row or all(not cell.strip() for cell in row):
                result["blank_rows"] += 1
                continue
            result["row_count"] += 1
            if len(row) != len(header):
                result["bad_width_rows"] += 1
                continue
            if not missing and not duplicates:
                selected_rows.append([row[index[x]] for x in SELECTED_COLUMNS])
    except (UnicodeError, csv.Error) as exc:
        result["csv_status"] = "parse_error"
        result["error"] = str(exc)
        result["issue_codes"] = "csv_parse_error"
        return result
    if result["bad_width_rows"]:
        issues.append("row_width")
    if not selected_rows:
        issues.append("no_parseable_rows")
        result["csv_status"] = "structure_error"
        result["issue_codes"] = ";".join(issues)
        return result
    try:
        values = np.asarray(selected_rows, dtype=np.float64)
        conversion_errors = np.zeros(len(selected_rows), dtype=bool)
    except (ValueError, OverflowError):
        values = np.full((len(selected_rows), len(SELECTED_COLUMNS)), np.nan, dtype=np.float64)
        conversion_errors = np.zeros(len(selected_rows), dtype=bool)
        for i, row in enumerate(selected_rows):
            for j, cell in enumerate(row):
                try:
                    values[i, j] = float(cell)
                except (ValueError, OverflowError):
                    conversion_errors[i] = True
    result["parsed_rows"] = len(values)
    result["numeric_conversion_error_rows"] = int(conversion_errors.sum())
    frames, faces, timestamps, confidence, success = values[:, :5].T
    core = values[:, 5:]
    finite_cells = np.isfinite(core)
    finite_core = finite_cells.all(axis=1)
    success_1 = success == 1
    success_0 = success == 0
    frame_ok = np.isfinite(frames) & (frames >= 1) & (frames == np.floor(frames))
    face_ok = np.isfinite(faces) & (faces >= 0) & (faces == np.floor(faces))
    time_ok = np.isfinite(timestamps) & (timestamps >= 0)
    confidence_ok = np.isfinite(confidence) & (confidence >= 0) & (confidence <= 1)
    usable = success_1 & finite_core
    result.update({
        "success_1_rows": int(success_1.sum()), "success_0_rows": int(success_0.sum()),
        "invalid_success_rows": int((~(success_1 | success_0)).sum()),
        "nonfinite_feature_rows": int((~finite_core).sum()),
        "nonfinite_feature_rows_when_success_1": int((success_1 & ~finite_core).sum()),
        "usable_feature_rows": int(usable.sum()),
        "all_zero_feature_rows": int((finite_core & (core == 0).all(axis=1)).sum()),
        "invalid_frame_rows": int((~frame_ok).sum()), "invalid_face_id_rows": int((~face_ok).sum()),
        "invalid_timestamp_rows": int((~time_ok).sum()), "invalid_confidence_rows": int((~confidence_ok).sum()),
        "confidence_below_0_5_rows": int((confidence_ok & (confidence < 0.5)).sum()),
        "confidence_below_0_8_rows": int((confidence_ok & (confidence < 0.8)).sum()),
        "success_1_fraction": int(success_1.sum()) / result["row_count"],
        "usable_feature_fraction": int(usable.sum()) / result["row_count"],
        "nonfinite_feature_columns": json.dumps({name: int(count) for name, count in zip(FEATURE_COLUMNS, (~finite_cells).sum(axis=0)) if count}, ensure_ascii=False),
    })
    if confidence_ok.any():
        valid_confidence = confidence[confidence_ok]
        result.update(confidence_min=float(valid_confidence.min()), confidence_mean=float(valid_confidence.mean()), confidence_max=float(valid_confidence.max()))
    if time_ok.any():
        valid_time = timestamps[time_ok]
        result.update(first_timestamp=float(valid_time[0]), last_timestamp=float(valid_time[-1]))
        result["duration_seconds"] = float(valid_time.max() - valid_time.min())
    face_ids = np.unique(faces[face_ok])
    result["face_id_count"] = len(face_ids)
    result["face_ids"] = ";".join(str(int(x)) for x in face_ids)
    positive_steps = []
    for face_id in face_ids:
        face_mask = face_ok & (faces == face_id)
        f = frames[face_mask & frame_ok]
        t = timestamps[face_mask & time_ok]
        result["duplicate_frames_within_face"] += len(f) - len(np.unique(f))
        result["backwards_frames_within_face"] += int((np.diff(f) < 0).sum())
        result["duplicate_timestamps_within_face"] += len(t) - len(np.unique(t))
        steps = np.diff(t)
        result["backwards_timestamps_within_face"] += int((steps < 0).sum())
        positive_steps.extend(steps[steps > 0].tolist())
    if positive_steps:
        median = float(np.median(positive_steps))
        result["median_positive_time_step"] = median
        result["estimated_fps"] = 1.0 / median
    valid_pairs = values[frame_ok & face_ok, :2]
    if len(valid_pairs):
        pairs = np.unique(valid_pairs, axis=0)
        _, face_count_per_frame = np.unique(pairs[:, 0], return_counts=True)
        result["multi_face_frame_count"] = int((face_count_per_frame > 1).sum())
    for count_field, code in [
        ("success_0_rows", "detection_failure"), ("invalid_success_rows", "invalid_success"),
        ("all_zero_feature_rows", "all_zero_features"), ("blank_rows", "blank_lines"),
        ("nonfinite_feature_rows", "nonfinite_features"), ("numeric_conversion_error_rows", "non_numeric"),
        ("invalid_frame_rows", "invalid_frame"), ("invalid_face_id_rows", "invalid_face_id"),
        ("invalid_timestamp_rows", "invalid_timestamp"), ("invalid_confidence_rows", "invalid_confidence"),
        ("duplicate_frames_within_face", "duplicate_frames"), ("backwards_frames_within_face", "backwards_frames"),
        ("duplicate_timestamps_within_face", "duplicate_time"), ("backwards_timestamps_within_face", "backwards_time"),
    ]:
        if result[count_field]:
            issues.append(code)
    if not result["usable_feature_rows"]:
        issues.append("no_usable_feature_rows")
    if result["face_id_count"] > 1:
        issues.append("multiple_face_ids")
    result["issue_codes"] = ";".join(issues)
    result["csv_status"] = "structure_error" if (missing or duplicates or result["bad_width_rows"]) else ("with_observations" if issues else "ok")
    return result


def safe_inspect_csv_bytes(payload, sample_id, metadata=None):
    """CSV分析错误与ZIP CRC错误分开记录。"""
    try:
        return inspect_csv_bytes(payload, sample_id, metadata)
    except Exception as exc:
        row = empty_quality_row(sample_id, metadata, hashlib.sha256(payload).hexdigest())
        row.update(csv_status="analysis_error", issue_codes="csv_analysis_error", error=f"{type(exc).__name__}: {exc}")
        return row


def aggregate_quality(rows, group_fields):
    groups = {}
    for row in rows:
        key = tuple(row[x] for x in group_fields)
        if key not in groups:
            groups[key] = {**dict(zip(group_fields, key)), "sample_count": 0, **{name: 0 for name in COUNT_FIELDS}, "samples_with_no_usable_rows": 0}
        group = groups[key]
        group["sample_count"] += 1
        for name in COUNT_FIELDS:
            group[name] += row[name]
        group["samples_with_no_usable_rows"] += int(row["usable_feature_rows"] == 0)
    result = []
    for key in sorted(groups):
        group = groups[key]
        n = group["row_count"]
        group["success_1_fraction"] = group["success_1_rows"] / n if n else None
        group["usable_feature_fraction"] = group["usable_feature_rows"] / n if n else None
        result.append(group)
    return result


def git_head(project):
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project, capture_output=True, text=True, timeout=5)
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def audit_archive(archive_path, manifest_path, output_dir, workers=1):
    started = time.monotonic()
    head_at_start = git_head(Path(__file__).resolve().parent)
    script_hash_at_start = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    source_stat = archive_path.stat()
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        manifest_rows = list(csv.DictReader(stream))
    metadata = {row["sample_id"]: row for row in manifest_rows}
    if len(metadata) != len(manifest_rows) or not metadata:
        raise ValueError("manifest.csv 为空或存在重复样本ID，请先运行02检查。")
    output_dir.mkdir(parents=True, exist_ok=True)
    quality, crc_rows = [], []
    encountered, payload_groups = Counter(), defaultdict(list)
    pending = deque()

    def collect(row):
        quality.append(row)
        if row["sha256"]:
            payload_groups[row["sha256"]].append(row["sample_id"])

    if workers < 1:
        raise ValueError("workers 必须至少为1")
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext(None)
    with executor as pool, zipfile.ZipFile(archive_path) as archive:
        entries = archive.infolist()
        total_files = sum(not info.is_dir() for info in entries)
        print(f"开始：{total_files} 个ZIP文件，逐个完整读取；CSV分析进程数 {workers}；不会解压。", flush=True)
        files_read = 0
        for info in entries:
            record = {"zip_member": info.filename, "is_directory": int(info.is_dir()), "uncompressed_bytes": info.file_size, "expected_crc32": f"{info.CRC:08x}", "crc_status": "directory_no_payload", "error": ""}
            if info.is_dir():
                crc_rows.append(record)
                continue
            files_read += 1
            sample_id = Path(info.filename).stem
            is_feature_csv = info.filename.lower().endswith(".csv") and not info.filename.startswith("__MACOSX/")
            if is_feature_csv:
                encountered[sample_id] += 1
            try:
                # ZipExtFile 完整读到 EOF 时会核对实际 CRC 与 ZIP 目录中的 CRC。
                # 当前包最大条目约6.26MiB；只在内存中保留一个成员的内容。
                with archive.open(info) as stream:
                    payload = stream.read()
                if len(payload) != info.file_size:
                    raise ValueError("读取字节数与 ZIP 文件目录不一致")
            except (zipfile.BadZipFile, OSError, EOFError, RuntimeError, NotImplementedError, ValueError, zlib.error) as exc:
                record["crc_status"] = "failed"
                record["error"] = str(exc)
            else:
                record["crc_status"] = "passed"
                if is_feature_csv:
                    if pool is None:
                        collect(safe_inspect_csv_bytes(payload, sample_id, metadata.get(sample_id)))
                    else:
                        pending.append(pool.submit(safe_inspect_csv_bytes, payload, sample_id, metadata.get(sample_id)))
                        # 队列上限保证不会把整个数据集预加载到内存。
                        if len(pending) >= workers * 2:
                            collect(pending.popleft().result())
            crc_rows.append(record)
            if files_read % 250 == 0 or files_read == total_files:
                elapsed = time.monotonic() - started
                speed = files_read / elapsed if elapsed else 0
                eta = (total_files - files_read) / speed if speed else 0
                print(f"已完整读取 {files_read}/{total_files}；已检查CSV {len(quality)}；用时 {elapsed:.0f}s；预计剩余 {eta:.0f}s", flush=True)
        while pending:
            collect(pending.popleft().result())
    failures = [row for row in crc_rows if row["crc_status"] == "failed"]
    missing = sorted(set(metadata) - set(encountered))
    extra = sorted(set(encountered) - set(metadata))
    duplicates = sorted(key for key, count in encountered.items() if count > 1)
    structures = [row["sample_id"] for row in quality if row["csv_status"] in {"parse_error", "structure_error", "analysis_error"}]
    identical = [{"sha256": digest, "sample_ids": ids} for digest, ids in payload_groups.items() if len(ids) > 1]
    totals = {name: sum(row[name] for row in quality) for name in COUNT_FIELDS}
    n = totals["row_count"]
    observations = {field: sum(row[field] > 0 for row in quality) for field in COUNT_FIELDS if field not in {"row_count", "parsed_rows"}}
    no_usable = [row["sample_id"] for row in quality if row["usable_feature_rows"] == 0]
    total_samples = len(quality)
    fractions = np.asarray([row["usable_feature_fraction"] for row in quality])
    usable_histogram = {
        "exactly_0": int((fractions == 0).sum()),
        "above_0_below_0_5": int(((fractions > 0) & (fractions < 0.5)).sum()),
        "from_0_5_below_0_9": int(((fractions >= 0.5) & (fractions < 0.9)).sum()),
        "from_0_9_below_1": int(((fractions >= 0.9) & (fractions < 1)).sum()),
        "exactly_1": int((fractions == 1).sum()),
    }
    ending_stat = archive_path.stat()
    source_changed_during_run = (source_stat.st_size, source_stat.st_mtime_ns) != (ending_stat.st_size, ending_stat.st_mtime_ns)
    blocker = bool(failures or missing or extra or duplicates or structures or source_changed_during_run)
    warning = bool(no_usable or any(row["issue_codes"] for row in quality) or identical)
    status = "needs_attention" if blocker else ("completed_with_observations" if warning else "completed")
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "status": status,
        "source_zip": str(archive_path), "source_zip_bytes": source_stat.st_size,
        "source_changed_during_run": source_changed_during_run, "workers": workers,
        "manifest": str(manifest_path), "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "script_sha256": script_hash_at_start,
        "git_head_at_run": head_at_start,
        "elapsed_seconds": round(time.monotonic() - started, 2), "zip_entry_count": len(crc_rows),
        "zip_file_count": sum(not row["is_directory"] for row in crc_rows),
        "zip_crc_passed_files": sum(row["crc_status"] == "passed" for row in crc_rows), "zip_crc_failed_files": failures,
        "all_zip_file_crc_passed": not failures and sum(row["crc_status"] == "passed" for row in crc_rows) == total_files,
        "manifest_sample_count": len(metadata), "csv_files_checked": total_samples,
        "missing_csv_samples": missing, "extra_csv_samples": extra, "duplicate_csv_sample_ids": duplicates,
        "csv_structure_problem_samples": structures, "column_count_distribution": dict(Counter(str(row["column_count"]) for row in quality)),
        "frame_totals": totals, "success_1_fraction": totals["success_1_rows"] / n if n else None,
        "usable_feature_fraction": totals["usable_feature_rows"] / n if n else None,
        "samples_with_observation": observations, "samples_with_no_usable_feature_rows": no_usable,
        "samples_with_multiple_face_ids": [row["sample_id"] for row in quality if row["face_id_count"] > 1],
        "usable_feature_fraction_histogram": usable_histogram,
        "identical_csv_byte_groups": identical, "identical_csv_byte_group_count": len(identical),
        "feature_columns": FEATURE_COLUMNS,
        "definitions": {
            "usable_feature_row": "success == 1 and all 49 core feature values are finite; no confidence threshold applied",
            "confidence_thresholds": "0.5 and 0.8 are fixed descriptive counts, not filters or tuned thresholds",
            "timeline_checks": "duplicate/backward frame and timestamp checks are performed within each face_id",
            "crc": "Every non-directory ZIP entry was read to EOF through zipfile; CRC verified by ZipExtFile",
            "duplicates": "Matching SHA256 identifies identical CSV bytes, not identical original videos",
        },
        "limits": ["未修改、筛除或补齐任何样本或帧", "没有训练模型或拟合标准化参数", "没有解析BERT/声学/9GB语音JSON", "没有核实跨会话真实身份映射", "CRC通过表明压缩包内部完整性，不代表与作者外部校验值比对或标注正确"],
    }
    quality_fields = list(quality[0]) if quality else ["sample_id", "csv_status", "error"]
    write_csv(output_dir / "csv_quality.csv", quality, quality_fields)
    write_csv(output_dir / "zip_crc.csv", crc_rows, ["zip_member", "is_directory", "uncompressed_bytes", "expected_crc32", "crc_status", "error"])
    write_csv(output_dir / "samples_to_review.csv", [row for row in quality if row["issue_codes"]], quality_fields)
    for name, fields in [("quality_by_split_label.csv", ["split", "label_id"]), ("quality_by_session.csv", ["session_id"])]:
        aggregate = aggregate_quality(quality, fields)
        write_csv(output_dir / name, aggregate, list(aggregate[0]) if aggregate else fields)
    (output_dir / "quality_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    percent = lambda value: f"{value:.2%}" if value is not None else "未知"
    lines = ["# CMOSE 全部 CSV 质量与 ZIP CRC 检查", "", f"- 状态：`{status}`", f"- ZIP文件CRC通过：{summary['zip_crc_passed_files']}/{summary['zip_file_count']}", f"- 已检查有效CSV：{total_samples}；清单样本：{len(metadata)}", f"- CSV缺失：{len(missing)}；多余：{len(extra)}；重复ID：{len(duplicates)}", f"- CSV结构问题：{len(structures)}", f"- 总数据行：{n:,}", f"- success=1比例（按行加权）：{percent(summary['success_1_fraction'])}", f"- 候选有效特征行比例（按行加权）：{percent(summary['usable_feature_fraction'])}", f"- 没有候选有效特征行的样本：{len(no_usable)}", f"- 相同CSV字节内容组：{len(identical)}", f"- 用时：{summary['elapsed_seconds']}秒", "", "## 候选有效特征帧的定义", "", "固定定义为 success=1 且49维核心视觉特征都为有限数值。本轮没有以confidence筛帧。success只是检测标记，不是参与度标签，也不保证特征完全正确。", "", "## 样本有效帧比例分布", "", "| 候选有效帧比例 | 样本数 |", "|---|---:|", f"| 0 | {usable_histogram['exactly_0']} |", f"| 大于0且小于50% | {usable_histogram['above_0_below_0_5']} |", f"| 50%至不足90% | {usable_histogram['from_0_5_below_0_9']} |", f"| 90%至不足100% | {usable_histogram['from_0_9_below_1']} |", f"| 100% | {usable_histogram['exactly_1']} |", "", "## 有相关现象的样本数", ""]
    for field, label in [("success_0_rows", "检测失败帧"), ("nonfinite_feature_rows", "49维特征含非有限值"), ("numeric_conversion_error_rows", "非数字内容"), ("invalid_success_rows", "success异常"), ("invalid_confidence_rows", "confidence异常"), ("backwards_frames_within_face", "同脸帧号倒序"), ("duplicate_frames_within_face", "同脸帧号重复"), ("backwards_timestamps_within_face", "同脸时间倒序"), ("duplicate_timestamps_within_face", "同脸时间重复")]:
        lines.append(f"- {label}：{observations[field]}")
    lines += [f"- 多个face_id：{len(summary['samples_with_multiple_face_ids'])}", "", "## 解释与下一步", "", "CRC失败、CSV结构问题或样本对应问题需先排查。失效帧、低置信度、全零特征以及字节相同的CSV均先记录，不自动删除。全无有效帧样本在特征处理前需要确定显式策略。", "", "confidence 0.5/0.8仅作预设描述统计，未按测试集分布挑选阈值。按集合/类别的表格用于数据审计，不是模型性能结果。", "", "CRC通过只说明ZIP内部校验一致；相同CSV字节不等于相同原视频。本轮没有训练模型、重划数据或核实跨会话身份，也没有解析其他模态的JSON。", "", "原始数据保持原样。下一阶段依据本报告制定统一的失效帧和缺失样本处理规则，再提取49维视觉特征缓存。", ""]
    (output_dir / "quality_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n检查完成：{status}；CRC通过 {summary['zip_crc_passed_files']}/{summary['zip_file_count']}；CSV {total_samples}；总行数 {n:,}", flush=True)
    print(f"没有候选有效帧的样本：{len(no_usable)}；CSV结构问题：{len(structures)}", flush=True)
    print(f"先阅读：{output_dir / 'quality_summary.md'}", flush=True)
    return summary


def review_exceptions(output_dir):
    """从已生成的小型报告核对全失败样本和相同CSV，无需重新读取ZIP。"""
    summary_path = output_dir / "quality_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    with (output_dir / "csv_quality.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    by_id = {row["sample_id"]: row for row in rows}
    if len(rows) != len(by_id):
        raise ValueError("质量报告存在重复sample_id，请先检查CSV对应问题。")
    unusable = [row for row in rows if int(row["usable_feature_rows"]) == 0]
    duplicate_rows = []
    cross_split = train_test = label_conflict = 0
    for index, group in enumerate(summary["identical_csv_byte_groups"], 1):
        members = [by_id[sample_id] for sample_id in group["sample_ids"]]
        splits = {row["split"] for row in members}
        labels = {row["label_id"] for row in members}
        cross_split += int(len(splits) > 1)
        train_test += int("train" in splits and "test" in splits)
        label_conflict += int(len(labels) > 1)
        for row in members:
            duplicate_rows.append({
                "group_id": index, "sha256": group["sha256"], "group_size": len(members),
                "cross_split": int(len(splits) > 1), "includes_train_and_test": int("train" in splits and "test" in splits),
                "label_conflict": int(len(labels) > 1), "sample_id": row["sample_id"],
                "split": row["split"], "label_id": row["label_id"], "row_count": row["row_count"],
            })
    write_csv(output_dir / "unusable_samples.csv", unusable, fields)
    write_csv(output_dir / "identical_csv_groups.csv", duplicate_rows, ["group_id", "sha256", "group_size", "cross_split", "includes_train_and_test", "label_conflict", "sample_id", "split", "label_id", "row_count"])
    summary["exception_review"] = {
        "no_usable_samples_by_split": dict(Counter(row["split"] for row in unusable)),
        "no_usable_samples_by_label": dict(Counter(row["label_id"] for row in unusable)),
        "identical_csv_member_count": len(duplicate_rows), "cross_split_identical_groups": cross_split,
        "train_test_identical_groups": train_test, "conflicting_label_identical_groups": label_conflict,
        "review_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    marker = "## 全无有效帧与相同CSV的补充核查"
    md_path = output_dir / "quality_summary.md"
    original = md_path.read_text(encoding="utf-8").split(marker)[0].rstrip()
    lines = ["", "", marker, "", "全无候选有效帧样本见 `unusable_samples.csv`；相同CSV分组见 `identical_csv_groups.csv`。", "", "| 样本 | 集合 | 标签编号 | 总帧数 |", "|---|---|---:|---:|"]
    for row in unusable:
        lines.append(f"| {row['sample_id']} | {row['split']} | {row['label_id']} | {row['row_count']} |")
    lines += ["", f"- 字节完全相同CSV共{len(summary['identical_csv_byte_groups'])}组、{len(duplicate_rows)}个样本。", f"- 跨集合的相同CSV组：{cross_split}；其中同时含train和test：{train_test}。", f"- 同组CSV相同但标签不同：{label_conflict}组。", "", "这说明部分OpenFace输入完全相同，评估时需要记录并另外检查去重或分组策略；不能直接推断原始视频相同或标签哪一个正确。先保留官方划分和全部原始记录，后续与严格分组/去重敏感性实验分开报告。", ""]
    md_path.write_text(original + "\n".join(lines), encoding="utf-8")
    print(f"补充核查：全无有效帧 {len(unusable)} 个；相同CSV跨集合 {cross_split} 组；标签不同 {label_conflict} 组。", flush=True)
    return summary["exception_review"]


def main():
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=project / "data" / "cmose_raw_data")
    parser.add_argument("--manifest", type=Path, default=project / "data" / "cmose_audit" / "manifest.csv")
    parser.add_argument("--output-dir", type=Path, default=project / "data" / "cmose_audit" / "full_csv_quality")
    parser.add_argument("--workers", type=int, default=min(4, max(1, (os.cpu_count() or 2) // 2)), help="CSV分析进程数；默认最多4个，设为1可串行运行")
    parser.add_argument("--review-only", action="store_true", help="只从已有质量报告补充异常样本分组，不重新读取ZIP")
    args = parser.parse_args()
    data_dir, output_dir = args.data_dir.resolve(), args.output_dir.resolve()
    if data_dir == output_dir or data_dir in output_dir.parents:
        parser.error("输出目录应在原始数据目录之外。")
    try:
        if args.review_only:
            review_exceptions(output_dir)
            return 0
        result = audit_archive(data_dir / "secondFeature.zip", args.manifest.resolve(), output_dir, workers=args.workers)
        review_exceptions(output_dir)
        return 1 if result["status"] == "needs_attention" else 0
    except (OSError, ValueError, zipfile.BadZipFile, KeyError) as exc:
        print(f"[检查未完成] {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
