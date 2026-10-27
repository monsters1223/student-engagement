"""CMOSE 第一步：只检查文件、样本对应与少量 CSV，不训练模型。

在 PyCharm 中右键运行即可。只使用 Python 标准库，不需要安装新包。
默认读取本脚本旁的 data/cmose_raw_data，结果写入 data/cmose_audit。
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


LABELS = {
    "Highly Disengage": 0,
    "Disengage": 1,
    "Engage": 2,
    "Highly Engage": 3,
}
SPLITS = {"train": "train", "unlabel": "validation", "test": "test"}
GAZE = [f"gaze_{eye}_{axis}" for eye in (0, 1) for axis in "xyz"] + [
    "gaze_angle_x", "gaze_angle_y"
]
POSE = [f"pose_{prefix}{axis}" for prefix in ("T", "R") for axis in "xyz"]
AU_R = [f"AU{x:02d}_r" for x in (1, 2, 4, 5, 6, 7, 9, 10, 12, 14, 15, 17, 20, 23, 25, 26, 45)]
AU_C = [f"AU{x:02d}_c" for x in (1, 2, 4, 5, 6, 7, 9, 10, 12, 14, 15, 17, 20, 23, 25, 26, 28, 45)]
FEATURE_COLUMNS = GAZE + POSE + AU_R + AU_C
ID_PATTERN = re.compile(r"video(\d+)_(\d+)_person(\d+)")
REQUIRED_FILES = ("final_data_1.json", "secondFeature.zip")
LATER_FILES = ("new_bert_ac_dict.json", "label_results_w_audio_final.json")


def iter_json_object(path: Path, chunk_chars: int = 1024 * 1024):
    """流式读取顶层 JSON 对象，逐条解码；内存不随整个文件大小增长。

    保留顶层重复键，以便审计。严格检查逗号、结尾和尾随内容。
    每次只保留一个样本及有限缓冲区，避免一次加载整个特征文件。
    """
    decoder = json.JSONDecoder()
    with path.open("r", encoding="utf-8-sig") as stream:
        buffer, pos, eof = "", 0, False

        def fill():
            nonlocal buffer, pos, eof
            buffer = buffer[pos:]
            pos = 0
            block = stream.read(chunk_chars)
            buffer += block
            eof = not block

        def peek():
            nonlocal pos
            while True:
                while pos < len(buffer) and buffer[pos].isspace():
                    pos += 1
                if pos < len(buffer):
                    return buffer[pos]
                if eof:
                    return None
                fill()

        def decode():
            nonlocal pos
            if peek() is None:
                raise ValueError(f"JSON 内容意外结束：{path.name}")
            while True:
                try:
                    value, end = decoder.raw_decode(buffer, pos)
                    pos = end
                    return value
                except json.JSONDecodeError as exc:
                    if eof:
                        raise ValueError(f"JSON 格式不完整或损坏：{path.name}；{exc}") from exc
                    fill()

        if peek() != "{":
            raise ValueError(f"预期顶层为 JSON 对象：{path.name}")
        pos += 1
        if peek() == "}":
            pos += 1
        else:
            while True:
                key = decode()
                if not isinstance(key, str):
                    raise ValueError("JSON 顶层样本键必须是字符串")
                if peek() != ":":
                    raise ValueError(f"样本键之后缺少冒号：{key}")
                pos += 1
                value = decode()
                # 读取完一个值后立刻交给调用者，不保留之前的样本。
                yield key, value
                delimiter = peek()
                if delimiter == "}":
                    pos += 1
                    break
                if delimiter != ",":
                    raise ValueError(f"样本之后缺少逗号或右花括号：{key}")
                pos += 1
                if peek() == "}":
                    raise ValueError("JSON 不允许尾随逗号")
        if peek() is not None:
            raise ValueError(f"JSON 对象后存在额外内容：{path.name}")


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def split_overlap(groups):
    result = {}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        common = sorted(k for k, v in groups.items() if left in v and right in v)
        result[f"{left}__{right}"] = {"group_count": len(common), "examples": common[:10]}
    return result


def inspect_csv(archive, member, sample_id):
    """完整扫描抽中的 CSV，仅保留前3行预览；不扫描整个 ZIP。"""
    with archive.open(member) as raw:
        text = io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")
        reader = csv.reader(text)
        header = [x.strip() for x in next(reader, [])]
        index = {name: i for i, name in enumerate(header)}
        missing = [x for x in FEATURE_COLUMNS + ["frame", "timestamp", "success", "confidence"] if x not in index]
        selected = {x: index[x] for x in FEATURE_COLUMNS if x in index}
        count = valid = bad_width = nonfinite_rows = invalid_timestamp = duplicate_time = backwards = 0
        first_time = last_time = previous_time = None
        confidence_min = confidence_max = None
        preview = []
        for row in reader:
            if not row or all(not x.strip() for x in row):
                continue
            count += 1
            if len(row) != len(header):
                bad_width += 1
                continue
            if len(preview) < 3:
                preview.append({"sample_id": sample_id, **{k: row[index[k]] for k in ["frame", "timestamp", "confidence", "success"] + FEATURE_COLUMNS if k in index}})
            if "success" in index:
                try:
                    valid += int(float(row[index["success"]]) == 1.0)
                except ValueError:
                    pass
            if "timestamp" in index:
                try:
                    timestamp = float(row[index["timestamp"]])
                    if not math.isfinite(timestamp):
                        raise ValueError("nonfinite")
                    if first_time is None:
                        first_time = timestamp
                    if previous_time is not None:
                        duplicate_time += int(timestamp == previous_time)
                        backwards += int(timestamp < previous_time)
                    last_time = previous_time = timestamp
                except ValueError:
                    invalid_timestamp += 1
            if "confidence" in index:
                try:
                    c = float(row[index["confidence"]])
                    if math.isfinite(c):
                        confidence_min = c if confidence_min is None else min(confidence_min, c)
                        confidence_max = c if confidence_max is None else max(confidence_max, c)
                except ValueError:
                    pass
            try:
                okay = all(math.isfinite(float(row[i])) for i in selected.values())
            except ValueError:
                okay = False
            nonfinite_rows += int(not okay)
    result = {
        "sample_id": sample_id, "zip_member": member, "column_count": len(header),
        "row_count": count, "missing_required_columns": missing,
        "success_1_rows": valid, "success_1_fraction": valid / count if count else None,
        "first_timestamp": first_time, "last_timestamp": last_time,
        "bad_width_rows": bad_width, "nonfinite_feature_rows": nonfinite_rows,
        "invalid_timestamp_rows": invalid_timestamp, "adjacent_duplicate_timestamps": duplicate_time,
        "backwards_timestamps": backwards, "confidence_min": confidence_min,
        "confidence_max": confidence_max,
    }
    return result, preview


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def audit(data_dir, output_dir):
    files = {name: {"exists": (data_dir / name).is_file(), "bytes": (data_dir / name).stat().st_size if (data_dir / name).is_file() else 0} for name in REQUIRED_FILES + LATER_FILES}
    missing_files = [name for name in REQUIRED_FILES if not files[name]["bytes"]]
    if missing_files:
        raise ValueError(f"第一步所需文件缺失或为空：{', '.join(missing_files)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    fatal, warnings = [], []
    print("[1/4] 读取 ZIP 文件目录（不解压）。", flush=True)
    with zipfile.ZipFile(data_dir / "secondFeature.zip") as archive:
        csv_info = [x for x in archive.infolist() if not x.is_dir() and x.filename.lower().endswith(".csv") and not x.filename.startswith("__MACOSX/")]
        csv_map = defaultdict(list)
        for item in csv_info:
            csv_map[Path(item.filename).stem].append(item.filename)
        duplicate_csv_ids = [k for k, v in csv_map.items() if len(v) > 1]
        if duplicate_csv_ids:
            fatal.append("存在多个 CSV 对应同一 sample_id；需先明确对应规则。")
        print("[2/4] 流式检查全部 final_data_1.json 标签、划分和 I3D。", flush=True)
        manifest, seen, duplicates = [], set(), []
        label_counts, split_counts, i3d_dims = Counter(), Counter(), Counter()
        per_split = defaultdict(Counter)
        session_groups, person_groups = defaultdict(set), defaultdict(set)
        invalid_records, bad_i3d, unknown_labels, unknown_splits, bad_ids = [], [], [], [], []
        example_fields = []
        for number, (sample_id, value) in enumerate(iter_json_object(data_dir / "final_data_1.json"), 1):
            if sample_id in seen:
                duplicates.append(sample_id)
            seen.add(sample_id)
            if not isinstance(value, dict):
                invalid_records.append(sample_id)
                continue
            if not example_fields:
                example_fields = sorted(value)
            label = value.get("label")
            raw_split = value.get("split")
            label_id = LABELS.get(label) if isinstance(label, str) else None
            split = SPLITS.get(raw_split) if isinstance(raw_split, str) else None
            if label_id is None:
                unknown_labels.append(sample_id)
            if split is None:
                unknown_splits.append(sample_id)
            label_counts[str(label)] += 1
            split_counts[str(split if split else raw_split)] += 1
            per_split[str(split if split else raw_split)][str(label)] += 1
            embeds = value.get("embeds")
            dimension = len(embeds) if isinstance(embeds, list) else -1
            i3d_dims[str(dimension)] += 1
            i3d_ok = isinstance(embeds, list) and dimension == 1024 and all(finite_number(x) for x in embeds)
            if not i3d_ok:
                bad_i3d.append(sample_id)
            match = ID_PATTERN.fullmatch(sample_id)
            session_id = person_id = clip_id = ""
            if match:
                session_id, clip_id, person_id = match.groups()
                if split:
                    session_groups[f"video{session_id}"].add(split)
                    person_groups[f"video{session_id}/person{person_id}"].add(split)
            else:
                bad_ids.append(sample_id)
            manifest.append({
                "sample_id": sample_id, "label_text": label, "label_id": label_id,
                "source_split": raw_split, "split": split, "session_id": session_id,
                "person_id_within_session": person_id, "clip_index": clip_id,
                "agreement": value.get("agreement"), "has_openface_csv": int(sample_id in csv_map),
                "zip_member": csv_map[sample_id][0] if sample_id in csv_map else "",
                "i3d_dim": dimension, "i3d_is_finite_1024": int(i3d_ok),
            })
            if number % 3000 == 0:
                print(f"      已检查 {number} 条记录。", flush=True)
        if duplicates or invalid_records or unknown_labels or unknown_splits:
            fatal.append("标签文件含重复键、无效记录或未知标签/划分，需检查报告。")
        if bad_i3d:
            warnings.append("部分 I3D 不满足 1024 维有限值；使用 I3D 前须处理。")
        if bad_ids:
            warnings.append("部分 sample_id 无法按官方命名解析，身份重叠审计不覆盖这些样本。")
        missing_csv = sorted(seen - set(csv_map))
        csv_without_labels = sorted(set(csv_map) - seen)
        if missing_csv:
            warnings.append("部分标签样本没有 CSV；不能不加记录地删除。")
        if csv_without_labels:
            warnings.append("部分 CSV 没有 final_data_1.json 对应标签；训练时以匹配清单为准。")
        print("[3/4] 分别抽查 train/validation/test 的一个 CSV。", flush=True)
        chosen = []
        for split in ("train", "validation", "test"):
            candidates = sorted(x["sample_id"] for x in manifest if x["split"] == split and x["has_openface_csv"])
            if candidates:
                chosen.append(candidates[0])
        checks, previews = [], []
        for sample_id in chosen:
            check, preview = inspect_csv(archive, csv_map[sample_id][0], sample_id)
            checks.append(check)
            previews.extend(preview)
            if check["missing_required_columns"] or check["bad_width_rows"] or check["row_count"] == 0:
                fatal.append(f"抽查 CSV 结构异常：{sample_id}")
            if check["nonfinite_feature_rows"] or check["backwards_timestamps"] or check["invalid_timestamp_rows"] or check["adjacent_duplicate_timestamps"]:
                warnings.append(f"抽查 CSV 有特征或时间异常：{sample_id}")
            if check["success_1_fraction"] is not None and check["success_1_fraction"] < 1:
                warnings.append(f"抽查 CSV 有人脸检测失败帧：{sample_id}；保留质量标记。")
        overlap = {"sessions": split_overlap(session_groups), "session_person_pairs": split_overlap(person_groups)}
        if any(x["group_count"] for x in overlap["session_person_pairs"].values()):
            warnings.append("官方划分存在同一会话内同一人物跨集合；不能称作人物隔离评估。")
        if any(x["group_count"] for x in overlap["sessions"].values()):
            warnings.append("官方划分存在会话跨集合；不能称作会话隔离评估。")
        for name in LATER_FILES:
            if not files[name]["bytes"]:
                warnings.append(f"后续多模态文件缺失：{name}；不阻碍本次视觉检查。")
        report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "data_dir": str(data_dir), "output_dir": str(output_dir), "files": files,
            "label_mapping": LABELS, "split_mapping": SPLITS, "final_record_fields": example_fields,
            "label_record_count": len(manifest), "unique_json_keys": len(seen),
            "label_counts": dict(label_counts), "split_counts": dict(split_counts),
            "split_label_counts": {k: dict(v) for k, v in per_split.items()},
            "i3d_dimension_counts": dict(i3d_dims), "invalid_i3d_samples": bad_i3d,
            "duplicate_json_keys": duplicates, "invalid_record_samples": invalid_records,
            "unknown_label_samples": unknown_labels, "unknown_split_samples": unknown_splits,
            "unparsed_sample_ids": bad_ids, "csv_entry_count": len(csv_info),
            "csv_unique_sample_count": len(csv_map), "duplicate_csv_ids": duplicate_csv_ids,
            "csv_uncompressed_bytes": sum(x.file_size for x in csv_info),
            "label_samples_missing_csv": missing_csv, "csv_samples_without_label": csv_without_labels,
            "split_group_overlap": overlap, "sample_csv_checks": checks,
            "checks_scope": {
                "all_final_json_records_decoded": True, "all_i3d_vectors_checked": True,
                "zip_directory_read": True, "csv_files_fully_read": len(checks),
                "all_csv_quality_checked": False, "all_zip_crc_checked": False,
                "bert_acoustic_json_parsed": False, "large_audio_json_parsed": False,
                "global_person_identity_across_sessions_verified": False,
            },
            "fatal_issues": list(dict.fromkeys(fatal)), "warnings": list(dict.fromkeys(warnings)),
            "status": "needs_attention" if fatal else ("completed_with_warnings" if warnings else "completed"),
        }
    print("[4/4] 保存样本清单和检查报告。", flush=True)
    fields = ["sample_id", "label_text", "label_id", "source_split", "split", "session_id", "person_id_within_session", "clip_index", "agreement", "has_openface_csv", "zip_member", "i3d_dim", "i3d_is_finite_1024"]
    write_csv(output_dir / "manifest.csv", manifest, fields)
    write_csv(output_dir / "sample_rows_preview.csv", previews, ["sample_id", "frame", "timestamp", "confidence", "success"] + FEATURE_COLUMNS)
    (output_dir / "openface_columns.txt").write_text("\n".join(FEATURE_COLUMNS) + "\n", encoding="utf-8")
    (output_dir / "audit_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    lines = ["# CMOSE 第一步检查结果", "", f"- 数据位置：`{data_dir}`", f"- 状态：`{report['status']}`", f"- 标签有效对象记录：{len(manifest)}", f"- CSV 条目：{len(csv_info)}", f"- 有标签但缺 CSV：{len(missing_csv)}", f"- 有 CSV 但无对应标签：{len(csv_without_labels)}", f"- I3D 维度计数：`{dict(i3d_dims)}`", "", "## 官方划分与类别", "", "| 划分 | HD(0) | DE(1) | EG(2) | HE(3) | 合计 |", "|---|---:|---:|---:|---:|---:|"]
    for split in ("train", "validation", "test"):
        counts = [per_split[split][label] for label in LABELS]
        lines.append(f"| {split} | " + " | ".join(str(x) for x in counts) + f" | {sum(counts)} |")
    lines += ["", "## 需要处理的问题", ""] + ([f"- {x}" for x in report["fatal_issues"]] or ["- 本轮未发现阻断性结构问题。"])
    lines += ["", "## 提醒", ""] + ([f"- {x}" for x in report["warnings"]] or ["- 本轮未产生提醒。"])
    lines += ["", "## 抽查 CSV", "", "| 样本 | 行数 | 列数 | success=1比例 | 起止时间(秒) |", "|---|---:|---:|---:|---|"]
    for x in checks:
        fraction = f"{x['success_1_fraction']:.2%}" if x["success_1_fraction"] is not None else "未知"
        lines.append(f"| {x['sample_id']} | {x['row_count']} | {x['column_count']} | {fraction} | {x['first_timestamp']} — {x['last_timestamp']} |")
    lines += ["", "## 这次检查的范围", "", "已读取全部 final_data_1.json，并检查其中的标签、划分、I3D 维度及有限值；已核对 ZIP 内 CSV 文件名。", "", "仅完整读取抽中的3个 CSV，不代表全部 CSV 质量已验证；未验证整个 ZIP 的 CRC，也未解析 BERT/声学 JSON 和9GB音频元数据。人物分组使用（会话，人物编号），没有假定跨会话 person 编号对应同一个人。", "", "本步骤没有训练模型，没有生成论文实验结果。下一阶段再处理全部 CSV 的49维特征、失效帧、归一化与缓存。", ""]
    (output_dir / "audit_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n检查结束：{report['status']}")
    print(f"标签记录：{len(manifest)}；CSV：{len(csv_info)}；缺CSV：{len(missing_csv)}；无标签CSV：{len(csv_without_labels)}")
    print(f"划分：{dict(split_counts)}")
    print(f"I3D维度：{dict(i3d_dims)}")
    for message in report["fatal_issues"]:
        print(f"[需要处理] {message}")
    for message in report["warnings"]:
        print(f"[提醒] {message}")
    print(f"先阅读：{output_dir / 'audit_summary.md'}")
    return 1 if fatal else 0


def main():
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=project / "data" / "cmose_raw_data")
    parser.add_argument("--output-dir", type=Path, default=project / "data" / "cmose_audit")
    args = parser.parse_args()
    data_dir, output_dir = args.data_dir.resolve(), args.output_dir.resolve()
    if data_dir == output_dir or data_dir in output_dir.parents:
        parser.error("输出目录应放在原始数据目录之外，避免混入原始数据。")
    try:
        return audit(data_dir, output_dir)
    except (OSError, ValueError, zipfile.BadZipFile, EOFError, csv.Error) as exc:
        print(f"\n[检查未完成] {exc}", file=sys.stderr)
        print("保留原始文件，按报错核对路径或文件完整性。", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
