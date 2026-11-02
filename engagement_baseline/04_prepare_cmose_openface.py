"""第三步：固定视觉预处理规则，生成保留全部帧的49维缓存与196维统计。

默认在PyCharm右键运行。原始数据不变；此步骤不拟合标准化、不训练模型。
完整缓存且输入指纹一致时会校验并复用；不覆盖不同来源或未完成的缓存。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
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
SPLIT_CODES = {"train": 0, "validation": 1, "test": 2}
STATISTICS_COLUMNS = [f"{stat}__{column}" for stat in ("mean", "std", "min", "max") for column in FEATURE_COLUMNS]
SUPPORTED_POLICY = {
    "policy_version": "openface_v1", "feature_schema": "gaze8_pose6_au35",
    "valid_frame_rule": "success_eq_1_and_49_features_finite", "confidence_filter": None,
    "sequence_dtype": "float32", "timestamp_dtype": "float64",
    "preserve_all_frames_and_original_timestamps": True, "interpolation": "none", "resampling": "none",
    "statistics": ["mean", "std", "min", "max"], "statistics_accumulator": "source_float64",
    "statistics_storage_dtype": "float32", "std_ddof": 0,
    "no_valid_frame_policy": "keep_metadata_nan_statistics_ineligible_for_visual_protocols",
    "normalization": "none_at_cache_stage_fit_training_only_later",
    "primary_protocol": "official_available_openface", "auxiliary_protocol": "full_csv_overlap_filtered",
    "overlap_filter_priority": ["train", "validation", "test"], "within_split_duplicates": "keep",
    "conflicting_labels": "record_only_do_not_choose_truth",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_npy(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
    temporary.replace(path)


def save_json_atomic(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def compute_stats196(features, valid_mask):
    source = np.asarray(features, dtype=np.float64)
    mask = np.asarray(valid_mask, dtype=bool)
    if source.ndim != 2 or source.shape[1] != 49 or mask.shape != (len(source),):
        raise ValueError("统计输入应为[N,49]特征和[N]有效帧标记")
    if not mask.any():
        return np.full(196, np.nan, dtype=np.float32)
    selected = source[mask]
    if not np.isfinite(selected).all():
        raise ValueError("有效帧包含非有限特征")
    statistics = np.concatenate([selected.mean(axis=0, dtype=np.float64), selected.std(axis=0, ddof=0, dtype=np.float64), selected.min(axis=0), selected.max(axis=0)])
    with np.errstate(over="ignore", invalid="ignore"):
        stored = statistics.astype(np.float32)
    if not np.isfinite(stored).all():
        raise ValueError("196维统计转换float32发生溢出")
    return stored


def parse_openface_payload(payload, sample_id, expected_sha256=None, expected_row_count=None, expected_valid_count=None):
    digest = hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"CSV内容与已审计版本不同：{sample_id}")
    reader = csv.reader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
    header = [column.strip() for column in next(reader, [])]
    required = META_COLUMNS + FEATURE_COLUMNS
    if len(set(header)) != len(header) or any(column not in header for column in required):
        raise ValueError(f"CSV缺列或存在重复列：{sample_id}")
    positions = [header.index(column) for column in required]
    selected = []
    for row in reader:
        if not row or all(not cell.strip() for cell in row):
            continue
        if len(row) != len(header):
            raise ValueError(f"CSV行宽异常：{sample_id}")
        selected.append([row[index] for index in positions])
    values = np.asarray(selected, dtype=np.float64).reshape(-1, 54)
    if expected_row_count is not None and len(values) != expected_row_count:
        raise ValueError(f"帧数与审计不一致：{sample_id}")
    frames, face_ids, timestamps, confidence, success = values[:, :5].T
    if not np.isfinite(values[:, :5]).all():
        raise ValueError(f"元数据存在非有限值：{sample_id}")
    if np.any((frames < 1) | (frames != np.floor(frames)) | (frames > np.iinfo(np.int32).max)):
        raise ValueError(f"帧号不能安全保存为int32：{sample_id}")
    if np.any((face_ids < 0) | (face_ids != np.floor(face_ids)) | (face_ids > np.iinfo(np.int32).max)) or len(np.unique(face_ids)) > 1:
        raise ValueError(f"人物跟踪ID异常或存在多脸，需先确定目标人物：{sample_id}")
    if np.any(timestamps < 0) or np.any(np.diff(timestamps) <= 0) or np.any(np.diff(frames) <= 0):
        raise ValueError(f"时间或帧顺序异常：{sample_id}")
    if np.any((confidence < 0) | (confidence > 1)) or np.any((success != 0) & (success != 1)):
        raise ValueError(f"confidence或success异常：{sample_id}")
    source_features = values[:, 5:]
    with np.errstate(over="ignore", invalid="ignore"):
        features = source_features.astype(np.float32)
    if np.any(np.isfinite(source_features) & ~np.isfinite(features)):
        raise ValueError(f"49维特征转换float32发生溢出：{sample_id}")
    valid_mask = (success == 1) & np.isfinite(source_features).all(axis=1)
    if expected_valid_count is not None and int(valid_mask.sum()) != expected_valid_count:
        raise ValueError(f"有效帧数与审计不一致：{sample_id}")
    stats = compute_stats196(source_features, valid_mask)
    sequence_hash = hashlib.sha256(features.tobytes(order="C") + valid_mask.tobytes()).hexdigest()
    return {
        "sample_id": sample_id, "source_csv_sha256": digest,
        "features": features, "valid_mask": valid_mask, "timestamps": timestamps.copy(),
        "frame_numbers": frames.astype(np.int32), "face_ids": face_ids.astype(np.int32),
        "confidence": confidence.astype(np.float32), "success": success.astype(np.uint8),
        "stats196": stats, "statistics_sha256": hashlib.sha256(stats.tobytes()).hexdigest(),
        "sequence49_mask_sha256": sequence_hash,
    }


def build_protocols(samples):
    primary = np.asarray([int(row["valid_frame_count"]) > 0 for row in samples], dtype=bool)
    auxiliary = primary.copy()
    priority = {"train": 0, "validation": 1, "test": 2}
    groups = defaultdict(list)
    for index, row in enumerate(samples):
        if row["split"] not in priority:
            raise ValueError("未知数据划分")
        groups[row["source_csv_sha256"]].append(index)
    reasons = ["no_valid_frames" if not eligible else "" for eligible in primary]
    for members in groups.values():
        candidates = [index for index in members if primary[index]]
        if not candidates:
            continue
        best = min(priority[samples[index]["split"]] for index in candidates)
        for index in candidates:
            if priority[samples[index]["split"]] > best:
                auxiliary[index] = False
                reasons[index] = "identical_full_csv_in_higher_priority_split"
    indices = {
        "official_available_openface": np.flatnonzero(primary).astype(np.int64),
        "full_csv_overlap_filtered": np.flatnonzero(auxiliary).astype(np.int64),
    }
    rows = [{
        "cache_index": int(row.get("cache_index", index)), "sample_id": row["sample_id"],
        "split": row["split"], "label_id": int(row["label_id"]),
        "official_available_openface": int(primary[index]),
        "full_csv_overlap_filtered": int(auxiliary[index]), "auxiliary_exclusion_reason": reasons[index],
    } for index, row in enumerate(samples)]
    counts = {name: {split: sum(samples[int(index)]["split"] == split for index in selected) for split in priority} for name, selected in indices.items()}
    return indices, rows, counts


def input_overlap_counts(samples, selected, key):
    groups = defaultdict(set)
    for index in selected:
        row = samples[int(index)]
        groups[row[key]].add(row["split"])
    return {
        "cross_split_groups": sum(len(splits) > 1 for splits in groups.values()),
        "train_test_groups": sum("train" in splits and "test" in splits for splits in groups.values()),
    }


def load_inputs(raw_dir, audit_dir, policy_path):
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    if policy != SUPPORTED_POLICY:
        raise ValueError("配置与当前实现支持的openface_v1规则不同，需显式实现新规则后另建版本。")
    if (audit_dir / "openface_columns.txt").read_text(encoding="utf-8").splitlines() != FEATURE_COLUMNS:
        raise ValueError("49维特征顺序与第一步不一致")
    quality_dir = audit_dir / "full_csv_quality"
    summary = json.loads((quality_dir / "quality_summary.json").read_text(encoding="utf-8"))
    if not summary["all_zip_file_crc_passed"] or summary["source_changed_during_run"]:
        raise ValueError("ZIP完整性检查尚未通过或检查期间原始文件发生变化")
    for key in ("missing_csv_samples", "extra_csv_samples", "duplicate_csv_sample_ids", "csv_structure_problem_samples"):
        if summary[key]:
            raise ValueError(f"尚有未处理的结构问题：{key}")
    manifest_path = audit_dir / "manifest.csv"
    manifest_hash = sha256_file(manifest_path)
    if manifest_hash != summary["manifest_sha256"]:
        raise ValueError("样本清单与全面质量审计使用的版本不一致")
    samples = read_csv(manifest_path)
    quality_rows = read_csv(quality_dir / "csv_quality.csv")
    quality = {row["sample_id"]: row for row in quality_rows}
    if not samples or len({row["sample_id"] for row in samples}) != len(samples):
        raise ValueError("样本清单为空或存在重复ID")
    if len(quality) != len(quality_rows) or {row["sample_id"] for row in samples} != set(quality):
        raise ValueError("质量报告与样本清单的ID不一一对应")
    for row in samples:
        if row["split"] not in SPLIT_CODES or int(row["label_id"]) not in range(4):
            raise ValueError("样本标签或划分异常")
        if quality[row["sample_id"]]["split"] != row["split"] or quality[row["sample_id"]]["label_id"] != row["label_id"]:
            raise ValueError("标签或划分与全面质量审计不一致")
    if sum(int(row["row_count"]) for row in quality_rows) != summary["frame_totals"]["row_count"]:
        raise ValueError("审计帧数不一致")
    fingerprints = {
        "manifest_sha256": manifest_hash,
        "quality_csv_sha256": sha256_file(quality_dir / "csv_quality.csv"),
        "policy_sha256": sha256_file(policy_path),
        "script_sha256": sha256_file(Path(__file__)),
        "source_zip_sha256": sha256_file(raw_dir / "secondFeature.zip"),
        "source_label_json_sha256": sha256_file(raw_dir / "final_data_1.json"),
    }
    return policy, samples, quality, fingerprints


def close_memmaps(arrays):
    for array in arrays.values():
        array.flush()
        array._mmap.close()


def git_head():
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True, timeout=5)
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def validate_cache(cache_dir, metadata, raw_dir=None):
    arrays = {}
    try:
        for name, description in metadata["files"].items():
            if Path(name).name != name:
                raise ValueError("缓存描述包含非法文件路径")
            path = cache_dir / name
            if path.stat().st_size != description["bytes"] or sha256_file(path) != description["sha256"]:
                raise ValueError(f"缓存文件校验失败：{name}")
            if name.endswith(".npy"):
                value = np.load(path, mmap_mode="r", allow_pickle=False)
                arrays[name[:-4]] = value
                if list(value.shape) != description["shape"] or str(value.dtype) != description["dtype"]:
                    raise ValueError(f"缓存形状或类型错误：{name}")
        samples = read_csv(cache_dir / "cached_manifest.csv")
        n = metadata["sample_count"]
        offsets = arrays["offsets"]
        if len(samples) != n or offsets.shape != (n + 1,) or offsets[0] != 0 or offsets[-1] != metadata["frame_count"]:
            raise ValueError("缓存offsets或样本数不一致")
        if np.any(np.diff(offsets) < 0):
            raise ValueError("缓存offsets出现倒序")
        valid_counts = np.asarray([int(arrays["valid_mask"][int(offsets[i]):int(offsets[i + 1])].sum()) for i in range(n)])
        for i, row in enumerate(samples):
            if int(row["cache_index"]) != i or int(row["start_offset"]) != offsets[i] or int(row["end_offset"]) != offsets[i + 1]:
                raise ValueError("样本与packed偏移不对应")
            if int(row["frame_count"]) != offsets[i + 1] - offsets[i] or int(row["valid_frame_count"]) != valid_counts[i]:
                raise ValueError("样本帧数或有效帧数不一致")
            if int(row["label_id"]) != arrays["labels"][i] or SPLIT_CODES[row["split"]] != arrays["split_codes"][i]:
                raise ValueError("缓存标签或划分不对应")
        eligible = valid_counts > 0
        statistics = arrays["stats196"]
        if statistics.shape != (n, 196) or not np.isfinite(statistics[eligible]).all() or not np.isnan(statistics[~eligible]).all():
            raise ValueError("196维统计中的有效/无效样本与NaN规则不一致")
        if int(valid_counts.sum()) != metadata["valid_frame_count"]:
            raise ValueError("全量有效帧数不一致")
        for start in range(0, metadata["frame_count"], 50000):
            stop = min(start + 50000, metadata["frame_count"])
            expected = (arrays["success"][start:stop] == 1) & np.isfinite(arrays["features"][start:stop]).all(axis=1)
            if not np.array_equal(expected, arrays["valid_mask"][start:stop]):
                raise ValueError("valid_mask与缓存帧不一致")
        indices, _, counts = build_protocols(samples)
        for name, value in indices.items():
            if not np.array_equal(value, arrays[f"indices_{name}"]) or counts[name] != metadata["protocol_counts"][name]:
                raise ValueError(f"协议索引错误：{name}")
        if input_overlap_counts(samples, indices["full_csv_overlap_filtered"], "source_csv_sha256")["cross_split_groups"]:
            raise ValueError("辅助协议仍存在完整CSV哈希跨集合重叠")
        checked = []
        if raw_dir is not None:
            candidates = sorted({0, n // 2, n - 1, *np.flatnonzero(~eligible)[:1].tolist()})
            with zipfile.ZipFile(raw_dir / "secondFeature.zip") as archive:
                for i in candidates:
                    row = samples[i]
                    packet = parse_openface_payload(archive.read(row["zip_member"]), row["sample_id"], row["source_csv_sha256"], int(row["frame_count"]), int(row["valid_frame_count"]))
                    start, end = int(offsets[i]), int(offsets[i + 1])
                    for name in ("features", "valid_mask", "timestamps", "frame_numbers", "face_ids", "confidence", "success"):
                        if not np.array_equal(arrays[name][start:end], packet[name], equal_nan=True):
                            raise ValueError(f"缓存序列与原始CSV抽核不一致：{row['sample_id']}/{name}")
                    if not np.array_equal(statistics[i], packet["stats196"], equal_nan=True):
                        raise ValueError("统计特征与原始CSV的float64复算不一致")
                    checked.append(row["sample_id"])
        return {"all_file_hashes_checked": True, "all_offsets_labels_masks_checked": True, "source_csv_samples_rechecked": checked, "invalid_statistics_rows": int((~eligible).sum())}
    finally:
        for value in arrays.values():
            value._mmap.close()


def write_reports(cache_dir, report_dir, metadata, reused):
    report_dir.mkdir(parents=True, exist_ok=True)
    for name in ("cached_manifest.csv", "protocols.csv", "preprocessing_policy.json", "statistics_columns.txt"):
        shutil.copyfile(cache_dir / name, report_dir / name)
    report = dict(metadata)
    report["last_action_reused_existing_cache"] = reused
    (report_dir / "cache_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    lines = ["# CMOSE 视觉缓存与预处理", "", f"- 缓存：`{cache_dir}`", f"- 状态：{metadata['status']}；本次复用已有缓存：{reused}", f"- 原始片段：{metadata['sample_count']}，全部保留在元数据与offsets中", f"- 原始帧：{metadata['frame_count']:,}；候选有效帧：{metadata['valid_frame_count']:,}", f"- 序列：float32、49列；统计矩阵：[{metadata['sample_count']},196]", f"- 没有有效帧的片段：{metadata['no_valid_frame_sample_count']}，其统计为NaN且不进入视觉协议", f"- 缓存文件合计：{metadata['cache_bytes'] / 1024 ** 2:.2f} MiB", "", "## 两个实验协议", "", "| 协议 | train | validation | test | 合计 |", "|---|---:|---:|---:|---:|"]
    for name, counts in metadata["protocol_counts"].items():
        lines.append(f"| {name} | {counts['train']} | {counts['validation']} | {counts['test']} | {sum(counts.values())} |")
    lines += ["", "主协议沿用官方split，仅将全无候选有效帧的片段标记为不适用视觉模型，不是完整论文设置的精确复现。辅助协议按完整CSV哈希，固定train>validation>test优先级排除低优先级集合中的重复输入，同集合内重复保留。两者都不代表跨学生评估，也未选择冲突标签的真值。", "", "## 统计特征与时序", "", "196维按mean49/std49/min49/max49排列；统计直接在源CSV的float64有效帧上计算，std的ddof=0，最后存float32。序列另以float32保存，原始帧序、时间和失效标记均保留，没有插值或重采样。", "", "缓存阶段未做标准化；后续训练只在所选协议的训练集合上拟合标准化参数。统计特征不保留帧顺序，只作为MLP起步基线；TCN等模型使用序列缓存。", "", "## 实际输入重叠", ""]
    for name, overlaps in metadata["input_overlap"].items():
        lines.append(f"- {name}：完整CSV跨集合组{overlaps['source_csv']['cross_split_groups']}；196维统计字节相同的跨集合组{overlaps['statistics196']['cross_split_groups']}。")
    lines += ["", "文件SHA256、所有offset/标签/有效帧数已验证；抽取若干原始CSV复算序列与统计，详情见cache_report.json。原始数据未改，未训练模型。", ""]
    (report_dir / "cache_summary.md").write_text("\n".join(lines), encoding="utf-8")


def build_cache(raw_dir, audit_dir, cache_dir, report_dir, policy_path, workers=1):
    raw_dir, audit_dir, cache_dir, report_dir, policy_path = map(lambda path: Path(path).resolve(), (raw_dir, audit_dir, cache_dir, report_dir, policy_path))
    if workers < 1:
        raise ValueError("workers至少为1")
    for destination in (cache_dir, report_dir):
        if destination == raw_dir or raw_dir in destination.parents:
            raise ValueError("输出不能写入原始数据目录")
    if cache_dir == report_dir or cache_dir in report_dir.parents or report_dir in cache_dir.parents:
        raise ValueError("缓存和报告目录应分开放置")
    started = time.monotonic()
    head_at_start = git_head()
    zip_path = raw_dir / "secondFeature.zip"
    source_stat = zip_path.stat()
    print("[1/4] 核对审计结果、固定配置和输入SHA256。", flush=True)
    policy, manifest, quality, fingerprints = load_inputs(raw_dir, audit_dir, policy_path)
    metadata_path = cache_dir / "cache_metadata.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("status") != "complete" or metadata.get("input_fingerprints") != fingerprints:
            raise ValueError("已有缓存不是本次输入和代码的完整版本，请用--cache-dir指定新的缓存目录。")
        print("输入指纹一致，校验并复用已有缓存。", flush=True)
        metadata["validation"] = validate_cache(cache_dir, metadata, raw_dir)
        write_reports(cache_dir, report_dir, metadata, reused=True)
        return metadata
    if cache_dir.exists() and any(cache_dir.iterdir()):
        raise ValueError("缓存目录含未完成内容，请保留排错并用--cache-dir指定新目录。")
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "build_status.json").write_text(json.dumps({"status": "building", "started_at_utc": datetime.now(timezone.utc).isoformat()}, ensure_ascii=False), encoding="utf-8")
    n = len(manifest)
    frame_counts = np.asarray([int(quality[row["sample_id"]]["row_count"]) for row in manifest], dtype=np.int64)
    offsets = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(frame_counts, dtype=np.int64)])
    total_frames = int(offsets[-1])
    shapes = {"features": ((total_frames, 49), np.float32), "valid_mask": ((total_frames,), np.bool_), "timestamps": ((total_frames,), np.float64), "frame_numbers": ((total_frames,), np.int32), "face_ids": ((total_frames,), np.int32), "confidence": ((total_frames,), np.float32), "success": ((total_frames,), np.uint8)}
    buffers = {}
    statistics = np.full((n, 196), np.nan, dtype=np.float32)
    samples = [None] * n
    print(f"[2/4] 保存全部{total_frames:,}帧，分析进程数{workers}；不插值或重采样。", flush=True)

    def consume(index, packet):
        row = manifest[index]
        begin, end = int(offsets[index]), int(offsets[index + 1])
        if packet["sample_id"] != row["sample_id"] or len(packet["features"]) != end - begin:
            raise ValueError("解析结果与样本偏移不对应")
        for name in shapes:
            buffers[name][begin:end] = packet[name]
        statistics[index] = packet["stats196"]
        count = int(packet["valid_mask"].sum())
        samples[index] = {
            "cache_index": index, "sample_id": row["sample_id"], "split": row["split"], "label_id": int(row["label_id"]),
            "session_id": row["session_id"], "person_id_within_session": row["person_id_within_session"], "zip_member": row["zip_member"],
            "start_offset": begin, "end_offset": end, "frame_count": end - begin,
            "valid_frame_count": count, "valid_frame_fraction": count / (end - begin) if end > begin else 0.0,
            "source_csv_sha256": packet["source_csv_sha256"], "sequence49_mask_sha256": packet["sequence49_mask_sha256"],
            "statistics_sha256": packet["statistics_sha256"],
        }
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext(None)
    pending = deque()
    try:
        for name, (shape, dtype) in shapes.items():
            buffers[name] = np.lib.format.open_memmap(cache_dir / f"{name}.npy.partial", mode="w+", dtype=dtype, shape=shape)
        with executor as pool, zipfile.ZipFile(zip_path) as archive:
            for index, row in enumerate(manifest):
                q = quality[row["sample_id"]]
                payload = archive.read(row["zip_member"])
                arguments = (payload, row["sample_id"], q["sha256"], int(q["row_count"]), int(q["usable_feature_rows"]))
                if pool is None:
                    consume(index, parse_openface_payload(*arguments))
                else:
                    pending.append((index, pool.submit(parse_openface_payload, *arguments)))
                    if len(pending) >= workers * 2:
                        old_index, future = pending.popleft()
                        consume(old_index, future.result())
                if (index + 1) % 250 == 0 or index + 1 == n:
                    print(f"已解析提交 {index + 1}/{n}；已写入 {sum(sample is not None for sample in samples)}/{n}；用时{time.monotonic() - started:.0f}s", flush=True)
            while pending:
                index, future = pending.popleft()
                consume(index, future.result())
    finally:
        close_memmaps(buffers)
    if any(sample is None for sample in samples):
        raise ValueError("存在未完成的样本")
    ending_stat = zip_path.stat()
    if (source_stat.st_size, source_stat.st_mtime_ns) != (ending_stat.st_size, ending_stat.st_mtime_ns):
        raise ValueError("构建期间原始ZIP发生变化")
    for name in shapes:
        (cache_dir / f"{name}.npy.partial").replace(cache_dir / f"{name}.npy")
    duplicate_groups = defaultdict(list)
    for row in samples:
        duplicate_groups[row["source_csv_sha256"]].append(row)
    for members in duplicate_groups.values():
        conflict = int(len({row["label_id"] for row in members}) > 1)
        for row in members:
            row["source_csv_group_size"] = len(members)
            row["source_csv_label_conflict"] = conflict
    indices, protocol_rows, protocol_counts = build_protocols(samples)
    for name, value in {"offsets": offsets, "stats196": statistics, "labels": np.asarray([row["label_id"] for row in samples], dtype=np.int64), "split_codes": np.asarray([SPLIT_CODES[row["split"]] for row in samples], dtype=np.int8), **{f"indices_{name}": value for name, value in indices.items()}}.items():
        save_npy(cache_dir / f"{name}.npy", value)
    for sample, protocol in zip(samples, protocol_rows):
        sample.update({key: protocol[key] for key in ("official_available_openface", "full_csv_overlap_filtered", "auxiliary_exclusion_reason")})
    write_csv(cache_dir / "cached_manifest.csv", samples, list(samples[0]))
    write_csv(cache_dir / "protocols.csv", protocol_rows, list(protocol_rows[0]))
    (cache_dir / "preprocessing_policy.json").write_text(json.dumps(policy, ensure_ascii=False, indent=2), encoding="utf-8")
    (cache_dir / "statistics_columns.txt").write_text("\n".join(STATISTICS_COLUMNS) + "\n", encoding="utf-8")
    print("[3/4] 核对缓存文件、offsets、标签、有效帧和原CSV抽样复算。", flush=True)
    descriptions = {}
    for path in sorted(cache_dir.iterdir()):
        if path.name == "build_status.json":
            continue
        description = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        if path.suffix == ".npy":
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            description.update(shape=list(array.shape), dtype=str(array.dtype))
            array._mmap.close()
        descriptions[path.name] = description
    metadata = {
        "status": "complete", "generated_at_utc": datetime.now(timezone.utc).isoformat(), "cache_dir": str(cache_dir),
        "git_head_at_start": head_at_start, "input_fingerprints": fingerprints, "policy": policy,
        "sample_count": n, "frame_count": total_frames, "valid_frame_count": sum(row["valid_frame_count"] for row in samples),
        "no_valid_frame_sample_count": sum(row["valid_frame_count"] == 0 for row in samples),
        "feature_columns": FEATURE_COLUMNS, "statistics_columns": STATISTICS_COLUMNS, "split_codes": SPLIT_CODES,
        "protocol_counts": protocol_counts, "files": descriptions, "cache_bytes": sum(row["bytes"] for row in descriptions.values()),
        "input_overlap": {name: {"source_csv": input_overlap_counts(samples, value, "source_csv_sha256"), "statistics196": input_overlap_counts(samples, value, "statistics_sha256")} for name, value in indices.items()},
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "limits": ["未拟合标准化或训练模型", "未解析其他模态", "辅助协议不是跨学生评估或完全去重", "没有选择冲突标签真值"],
    }
    metadata["validation"] = validate_cache(cache_dir, metadata, raw_dir)
    metadata["elapsed_seconds"] = round(time.monotonic() - started, 2)
    save_json_atomic(metadata_path, metadata)
    (cache_dir / "build_status.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")
    print("[4/4] 保存小型报告与两套协议索引。", flush=True)
    write_reports(cache_dir, report_dir, metadata, reused=False)
    print(f"缓存完成：{n}片段；{total_frames:,}帧；{metadata['valid_frame_count']:,}有效帧。", flush=True)
    for name, counts in protocol_counts.items():
        print(f"{name}：{counts}，合计{sum(counts.values())}", flush=True)
    print(f"先阅读：{report_dir / 'cache_summary.md'}", flush=True)
    return metadata


def main():
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=project / "data" / "cmose_raw_data")
    parser.add_argument("--audit-dir", type=Path, default=project / "data" / "cmose_audit")
    parser.add_argument("--cache-dir", type=Path, default=project / "data" / "cmose_cache" / "openface_v1")
    parser.add_argument("--report-dir", type=Path, default=project / "data" / "cmose_audit" / "openface_cache")
    parser.add_argument("--policy", type=Path, default=project / "configs" / "openface_preprocessing_v1.json")
    parser.add_argument("--workers", type=int, default=min(4, max(1, (os.cpu_count() or 2) // 2)))
    args = parser.parse_args()
    try:
        build_cache(args.data_dir, args.audit_dir, args.cache_dir, args.report_dir, args.policy, workers=args.workers)
        return 0
    except (OSError, ValueError, KeyError, csv.Error, UnicodeError, zipfile.BadZipFile) as exc:
        print(f"[缓存未完成] {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
