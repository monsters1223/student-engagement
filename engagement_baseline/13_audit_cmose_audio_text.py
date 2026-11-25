"""Audit released CMOSE audio/text features without changing raw data or splits.

Run with the existing engagement Python environment. Large JSON is streamed one
record at a time; only scalar diagnostics and fingerprints are retained.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("cmose_inspection", ROOT / "02_inspect_cmose.py")
inspection = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inspection)
LABELS = inspection.LABELS


def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def arr(value):
    if not isinstance(value, list):
        return None
    try:
        a = np.asarray(value, dtype=np.float64)
        return a
    except (TypeError, ValueError):
        return None


def fingerprint(a):
    if a is None:
        return ""
    return hashlib.sha256(str(a.shape).encode() + a.astype("<f8", copy=False).tobytes()).hexdigest()


def vector_stats(value, dim, prefix):
    a = arr(value)
    valid = a is not None and a.shape == (dim,) and bool(np.isfinite(a).all())
    return {f"{prefix}_shape": str(a.shape) if a is not None else "invalid",
            f"{prefix}_valid": int(valid),
            f"{prefix}_all_zero": int(valid and bool((a == 0).all())),
            f"{prefix}_sha256": fingerprint(a),
            f"{prefix}_l2": float(np.linalg.norm(a)) if valid else None}


def seconds(value):
    try:
        hh, mm, ss = str(value).split(":")
        return int(hh) * 3600 + int(mm) * 60 + float(ss)
    except (TypeError, ValueError):
        return None


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def numeric_summary(values):
    a = np.asarray([x for x in values if x is not None and math.isfinite(x)], dtype=np.float64)
    if not len(a):
        return {"n": 0}
    return {"n": len(a), "min": float(a.min()), "median": float(np.median(a)),
            "max": float(a.max()), "mean": float(a.mean()), "std": float(a.std())}


def audit(raw, output):
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    inputs = [raw / n for n in ("final_data_1.json", "new_bert_ac_dict.json", "label_results_w_audio_final.json")]
    inputs += [ROOT / "data/cmose_audit/manifest.csv", ROOT / "data/cmose_audit/visual_cache/manifest.csv"]
    before = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in inputs}
    base = read_csv(inputs[3])
    rows = {r["sample_id"]: {k: r[k] for k in ("sample_id", "label_text", "label_id", "split", "session_id", "person_id_within_session", "clip_index")} for r in base}
    if len(rows) != len(base):
        raise ValueError("Duplicate IDs in base manifest")
    visual = {r["sample_id"]: r for r in read_csv(inputs[4])}
    if set(visual) != set(rows):
        raise ValueError("Visual and label manifest IDs differ")
    for sid, row in rows.items():
        for key in ("joint_visual_available", "official_available_joint_visual", "full_csv_overlap_filtered_joint_visual", "valid_frame_count", "frame_count"):
            row[key] = int(visual[sid][key])
        row.update(feature_record_present=0, metadata_record_present=0)
    issues, seen_sets = [], {}
    schemas = defaultdict(Counter)
    def issue(sid, kind, detail=""):
        issues.append({"sample_id": sid, "kind": kind, "detail": str(detail)})

    print("[1/5] Recheck label/split source and manifest alignment", flush=True)
    seen = set()
    for sid, value in inspection.iter_json_object(inputs[0], chunk_chars=8*1024*1024):
        if sid in seen:
            issue(sid, "duplicate_final_id")
        seen.add(sid)
        if sid not in rows:
            issue(sid, "extra_final_id")
            continue
        r = rows[sid]
        if r["label_text"] != value.get("label") or r["split"] != inspection.SPLITS.get(value.get("split")):
            issue(sid, "manifest_label_split_mismatch")
        r["agreement_source"] = value.get("agreement")
    seen_sets["final"] = seen

    print("[2/5] Check every BERT/acoustic feature vector", flush=True)
    seen, acoustic_vectors = set(), {}
    for sid, value in inspection.iter_json_object(inputs[1], chunk_chars=8*1024*1024):
        if sid in seen:
            issue(sid, "duplicate_feature_id")
        seen.add(sid)
        if not isinstance(value, dict):
            issue(sid, "invalid_feature_record")
            continue
        schemas["feature_fields"]["|".join(sorted(value))] += 1
        if sid not in rows:
            issue(sid, "extra_feature_id")
            continue
        r = rows[sid]
        r["feature_record_present"] = 1
        r.update(vector_stats(value.get("bert"), 768, "bert"))
        r.update(vector_stats(value.get("acoustics"), 6, "ac6"))
        for prefix in ("bert", "ac6"):
            if not r[f"{prefix}_valid"]:
                issue(sid, f"invalid_{prefix}", r[f"{prefix}_shape"])
        if r["ac6_valid"]:
            acoustic_vectors[sid] = arr(value["acoustics"])
    seen_sets["features"] = seen

    print("[3/5] Stream entire audio/transcript JSON (9.15 GB)", flush=True)
    seen = set()
    for number, (sid, value) in enumerate(inspection.iter_json_object(inputs[2], chunk_chars=8*1024*1024), 1):
        if number % 500 == 0:
            print(f"  metadata {number:,} records; elapsed {time.monotonic()-started:.0f}s", flush=True)
        if sid in seen:
            issue(sid, "duplicate_metadata_id")
        seen.add(sid)
        if sid not in rows:
            issue(sid, "extra_metadata_id")
            continue
        if not isinstance(value, dict):
            issue(sid, "invalid_metadata_record")
            continue
        r = rows[sid]
        r["metadata_record_present"] = 1
        schemas["metadata_fields"]["|".join(sorted(value))] += 1
        if value.get("label") != r["label_text"]:
            issue(sid, "metadata_label_mismatch", value.get("label"))
        if value.get("clipIdx") != int(r["clip_index"]):
            issue(sid, "clip_index_mismatch", value.get("clipIdx"))
        ag = value.get("agreement")
        r["agreement_metadata"] = ag
        if finite(ag) and finite(r["agreement_source"]) and abs(ag-r["agreement_source"]) > .0051:
            issue(sid, "agreement_mismatch_beyond_rounding", ag)
        start, end = seconds(value.get("startTime")), seconds(value.get("endTime"))
        duration = end-start if start is not None and end is not None else None
        r.update(start_time=value.get("startTime"), end_time=value.get("endTime"), clip_duration_s=duration,
                 start_frame=value.get("startFrame"), end_frame=value.get("endFrame"))
        if duration is None or duration <= 0:
            issue(sid, "invalid_clip_time", duration)
        if finite(value.get("startFrame")) and finite(value.get("endFrame")):
            r["frame_count_delta_inclusive"] = value["endFrame"] - value["startFrame"] + 1 - r["frame_count"]
        audio = value.get("audio")
        if not isinstance(audio, dict):
            issue(sid, "invalid_audio_object")
            audio = {}
        schemas["audio_fields"]["|".join(sorted(audio))] += 1
        content = audio.get("content")
        if not isinstance(content, str):
            issue(sid, "invalid_transcript_type", type(content).__name__)
        text = content if isinstance(content, str) else ""
        normalized = " ".join(text.split())
        r.update(audio_label=audio.get("label"), transcript_nonempty=int(bool(normalized)),
                 transcript_chars=len(text), transcript_whitespace_words=len(normalized.split()),
                 transcript_sha256=hashlib.sha256(text.encode()).hexdigest(),
                 normalized_transcript_sha256=hashlib.sha256(normalized.encode()).hexdigest(),
                 utterance_duration_s=audio.get("utterance_duration"), utterance_length=audio.get("utterance_length"),
                 laughter=audio.get("laughter"), chatroom_nonempty=int(bool(value.get("chatroom"))))
        r["transcript_word_count_delta"] = audio.get("utterance_length") - len(normalized.split()) if finite(audio.get("utterance_length")) else None
        if r["audio_label"] not in (0, 1):
            issue(sid, "unexpected_audio_label", r["audio_label"])
        if r["audio_label"] != r["transcript_nonempty"]:
            issue(sid, "audio_label_transcript_disagreement")
        ud = r["utterance_duration_s"]
        if not finite(ud) or ud < 0:
            issue(sid, "invalid_utterance_duration", ud)
        r["utterance_exceeds_clip_010s"] = int(finite(ud) and duration is not None and ud > duration+.1)
        if r["utterance_exceeds_clip_010s"]:
            issue(sid, "utterance_exceeds_clip_010s", f"utterance={ud}, clip={duration}")
        ac = audio.get("acoustics")
        if not isinstance(ac, dict):
            issue(sid, "invalid_raw_acoustics_object")
            ac = {}
        schemas["raw_acoustic_fields"]["|".join(sorted(ac))] += 1
        r["raw_acoustics_nonempty"] = int(bool(ac))
        for name in ("time", "volume", "pitch"):
            a = arr(ac.get(name))
            valid = a is not None and a.size > 0 and bool(np.isfinite(a).all())
            r[f"raw_{name}_shape"] = str(a.shape) if a is not None else "absent"
            r[f"raw_{name}_count"] = int(a.size) if a is not None else 0
            r[f"raw_{name}_finite_nonempty"] = int(valid)
            if ac and not valid:
                issue(sid, f"invalid_raw_{name}", r[f"raw_{name}_shape"])
            if not valid:
                continue
            b = a.reshape(-1)
            r[f"raw_{name}_min"] = float(b.min())
            r[f"raw_{name}_max"] = float(b.max())
            if name == "time":
                dt = np.diff(b)
                r["raw_time_strictly_increasing"] = int(bool((dt > 0).all()))
                r["raw_time_step_median"] = float(np.median(dt)) if len(dt) else None
                r["raw_time_step_16khz_max_error"] = float(np.max(np.abs(dt-1/16000))) if len(dt) else None
                r["acoustic_time_end_minus_clip_s"] = float(b[-1]-duration) if duration is not None else None
                if not r["raw_time_strictly_increasing"]:
                    issue(sid, "non_increasing_acoustic_time")
            else:
                r[f"raw_{name}_sha256"] = fingerprint(a)
                r[f"raw_{name}_mean"] = float(b.mean())
                r[f"raw_{name}_std"] = float(b.std())
                r[f"raw_{name}_all_zero"] = int(bool((b == 0).all()))
                if name == "pitch":
                    r["raw_pitch_minus1_count"] = int((b == -1).sum())
                    r["raw_pitch_positive_count"] = int((b > 0).sum())
                    r["raw_pitch_other_nonpositive_count"] = int(((b <= 0) & (b != -1)).sum())
                    r["raw_pitch_positive_fraction"] = float((b > 0).mean())
        r["audio_sequence_structurally_valid"] = int(all(r[f"raw_{n}_finite_nonempty"] for n in ("time", "volume", "pitch")) and bool(r.get("raw_time_strictly_increasing")))
        r["audio_observed_mask"] = int(r["audio_label"] == 1 and bool(r["audio_sequence_structurally_valid"]))
        r["text_observed_mask"] = int(bool(r["transcript_nonempty"]) and bool(r.get("bert_valid")))
        r["released_avt_observed_mask"] = int(bool(r["joint_visual_available"]) and bool(r["audio_observed_mask"]) and bool(r["text_observed_mask"]) and bool(r.get("ac6_valid")))
        if r["audio_label"] != r["raw_acoustics_nonempty"]:
            issue(sid, "audio_label_acoustics_disagreement")
    seen_sets["metadata"] = seen
    for name, ids in seen_sets.items():
        for sid in sorted(set(rows)-ids):
            issue(sid, f"missing_{name}_record")

    print("[4/5] Summarize per-class/per-split availability and repeated vectors", flush=True)
    result_rows = list(rows.values())
    group_rows = []
    for split in ("all", "train", "validation", "test"):
        for label in ("all", "0", "1", "2", "3"):
            group = [r for r in result_rows if (split=="all" or r["split"]==split) and (label=="all" or r["label_id"]==label)]
            g = {"split": split, "label_id": label, "n": len(group)}
            for key in ("feature_record_present", "metadata_record_present", "bert_valid", "ac6_valid", "transcript_nonempty", "raw_acoustics_nonempty", "audio_observed_mask", "text_observed_mask", "joint_visual_available", "released_avt_observed_mask", "chatroom_nonempty"):
                g[key] = sum(int(r.get(key, 0)) for r in group)
                g[key+"_rate"] = g[key]/len(group) if group else None
            g["audio_label_1"] = sum(r.get("audio_label")==1 for r in group)
            group_rows.append(g)
    duplicate_report = {}
    for key in ("bert_sha256", "ac6_sha256", "normalized_transcript_sha256", "raw_volume_sha256", "raw_pitch_sha256"):
        groups = defaultdict(list)
        for r in result_rows:
            if r.get(key):
                groups[r[key]].append(r)
        repeated = []
        for digest, group in groups.items():
            if len(group) < 2:
                continue
            repeated.append({"sha256": digest, "n": len(group), "splits": dict(Counter(r["split"] for r in group)),
                             "labels": dict(Counter(r["label_id"] for r in group)),
                             "text_nonempty_n": sum(r.get("transcript_nonempty",0) for r in group),
                             "audio_label_1_n": sum(r.get("audio_label")==1 for r in group),
                             "session_person_n": len({(r["session_id"],r["person_id_within_session"]) for r in group}),
                             "sample_ids": [r["sample_id"] for r in group]})
        repeated.sort(key=lambda x: (-x["n"],x["sha256"]))
        duplicate_report[key] = {"unique_values": len(groups), "repeated_groups": len(repeated),
                                 "cross_split_groups": sum(len(g["splits"])>1 for g in repeated), "groups": repeated}
    empty = [r for r in result_rows if r.get("metadata_record_present") and not r.get("transcript_nonempty")]
    empty_bert = Counter(r.get("bert_sha256") for r in empty)
    empty_ac6 = Counter(r.get("ac6_sha256") for r in empty)
    placeholder = {"empty_text_n": len(empty), "empty_text_unique_bert": len(empty_bert), "empty_text_unique_ac6": len(empty_ac6),
                   "empty_text_bert_nonzero_n": sum(r.get("bert_valid",0) and not r.get("bert_all_zero",0) for r in empty),
                   "empty_text_ac6_nonzero_n": sum(r.get("ac6_valid",0) and not r.get("ac6_all_zero",0) for r in empty),
                   "nonempty_text_matching_empty_bert_n": sum(bool(r.get("transcript_nonempty")) and r.get("bert_sha256") in empty_bert for r in result_rows)}
    moments = {}
    for name, chosen in (("all",result_rows),("train",[r for r in result_rows if r["split"]=="train"]),("observed_audio",[r for r in result_rows if r.get("audio_observed_mask")])):
        a = np.asarray([acoustic_vectors[r["sample_id"]] for r in chosen if r["sample_id"] in acoustic_vectors])
        moments[name] = {"n": len(a), "mean": a.mean(axis=0).tolist(), "std_ddof0": a.std(axis=0).tolist(), "min": a.min(axis=0).tolist(), "max": a.max(axis=0).tolist()} if len(a) else {"n":0}
    metrics = ["clip_duration_s", "utterance_duration_s", "utterance_length", "transcript_chars", "transcript_word_count_delta", "frame_count_delta_inclusive", "raw_time_count", "raw_volume_count", "raw_pitch_count", "raw_pitch_positive_fraction", "acoustic_time_end_minus_clip_s", "raw_time_step_16khz_max_error"]
    distributions = {key:numeric_summary([r.get(key) for r in result_rows]) for key in metrics}
    cross = Counter((str(r.get("audio_label")),r.get("transcript_nonempty"),r.get("raw_acoustics_nonempty")) for r in result_rows)
    print("[5/5] Fingerprint source files and save completed report", flush=True)
    sources = []
    for p in inputs:
        sources.append({"path":str(p), "bytes":p.stat().st_size,"sha256":sha_file(p)})
        if (p.stat().st_size,p.stat().st_mtime_ns) != before[str(p)]:
            raise RuntimeError(f"Source changed during audit: {p}")
    report = {"status":"completed_with_findings", "created_at":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
              "script_sha256":sha_file(Path(__file__)), "sources":sources, "sample_count":len(rows),
              "source_record_counts":{k:len(v) for k,v in seen_sets.items()}, "elapsed_seconds":time.monotonic()-started,
              "schemas":{k:dict(v) for k,v in schemas.items()}, "issue_counts":dict(Counter(x["kind"] for x in issues)),
              "availability":group_rows, "empty_text_features":placeholder, "ac6_moments":moments,
              "numeric_distributions":distributions, "audio_text_acoustics_crosstab":[{"audio_label":k[0],"text_nonempty":k[1],"acoustics_nonempty":k[2],"n":v} for k,v in cross.items()],
              "limits":["No raw waveform/video: silence, speaker attribution and ASR accuracy cannot be independently verified.",
                        "Observed masks are based on released metadata and structural checks, not manual speech verification.",
                        "Paper equation 6 lists seven audio values including speech length; release contains six unnamed acoustic values.",
                        "No feature normalization parameters or fitting split are established by this audit.",
                        "Repeated empty-text vectors are modality defaults, not proof of duplicated raw video.",
                        "No training, sample deletion, split changes or causal claims performed."]}
    write_csv(output/"manifest.csv",result_rows)
    write_csv(output/"availability_by_split_class.csv",group_rows)
    write_csv(output/"issues.csv",issues)
    write_json(output/"duplicate_groups.json",duplicate_report)
    write_json(output/"report.json",report)
    print(json.dumps({"sample_count":len(rows),"source_record_counts":report["source_record_counts"], "issue_counts":report["issue_counts"],"empty_text_features":placeholder,"all_by_class":[x for x in group_rows if x["split"]=="all"]},ensure_ascii=False),flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT/"data/cmose_raw_data")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"data/cmose_audit/audio_text_v1")
    args = parser.parse_args()
    audit(args.raw_dir, args.output_dir)
