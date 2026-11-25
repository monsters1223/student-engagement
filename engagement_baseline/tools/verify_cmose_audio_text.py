"""Recompute reported counts from saved row-level audit evidence."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/cmose_audit/audio_text_v1"


def verify():
    report = json.loads((OUT / "report.json").read_text(encoding="utf-8"))
    with (OUT / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    checks = []

    def check(name, condition):
        checks.append({"check": name, "passed": bool(condition)})
        if not condition:
            raise AssertionError(name)

    check("unique manifest IDs", len({r["sample_id"] for r in rows}) == len(rows))
    check("row count equals reported total", len(rows) == report["sample_count"])
    check("current script matches recorded hash", hashlib.sha256((ROOT / "13_audit_cmose_audio_text.py").read_bytes()).hexdigest() == report["script_sha256"])
    for g in report["availability"]:
        subset = [r for r in rows if (g["split"] == "all" or r["split"] == g["split"]) and (g["label_id"] == "all" or r["label_id"] == g["label_id"])]
        check(f"{g['split']}/{g['label_id']} denominator", len(subset) == g["n"])
        for key in ("feature_record_present", "metadata_record_present", "bert_valid", "ac6_valid", "transcript_nonempty", "raw_acoustics_nonempty", "audio_observed_mask", "text_observed_mask", "joint_visual_available", "released_avt_observed_mask", "chatroom_nonempty"):
            observed = sum(int(r.get(key) or 0) for r in subset)
            check(f"{g['split']}/{g['label_id']}/{key}", observed == g[key])
            check(f"{g['split']}/{g['label_id']}/{key} rate", abs(observed / len(subset) - g[key + '_rate']) < 1e-12)
    for r in rows:
        audio = r["audio_label"] == "1" and r["audio_sequence_structurally_valid"] == "1"
        text = r["transcript_nonempty"] == "1" and r["bert_valid"] == "1"
        combined = audio and text and r["joint_visual_available"] == "1" and r["ac6_valid"] == "1"
        if (audio, text, combined) != tuple(r[k] == "1" for k in ("audio_observed_mask", "text_observed_mask", "released_avt_observed_mask")):
            raise AssertionError(f"mask disagreement: {r['sample_id']}")
    check("all row-level masks recomputed", True)
    empty = [r for r in rows if r["transcript_nonempty"] == "0"]
    check("empty transcript count", len(empty) == report["empty_text_features"]["empty_text_n"])
    for key in ("bert", "ac6"):
        check(f"empty transcript unique {key}", len({r[f"{key}_sha256"] for r in empty}) == report["empty_text_features"][f"empty_text_unique_{key}"])
    with (OUT / "issues.csv").open(encoding="utf-8-sig", newline="") as f:
        issues = list(csv.DictReader(f))
    check("issue total", len(issues) == sum(report["issue_counts"].values()))
    extra_path = OUT / "additional_findings.json"
    if extra_path.exists():
        from collections import Counter
        extra = json.loads(extra_path.read_text(encoding="utf-8"))
        with (OUT / "modality_status_and_alignment.csv").open(encoding="utf-8-sig", newline="") as f:
            flags = list(csv.DictReader(f))
        with (OUT / "shared_audio_same_clip_groups.csv").open(encoding="utf-8-sig", newline="") as f:
            groups = list(csv.DictReader(f))
        check("supplemental IDs preserve every sample", {r["sample_id"] for r in flags} == {r["sample_id"] for r in rows} and len(flags) == len(rows))
        check("explicit modality states", dict(Counter(r["modality_state"] for r in flags)) == extra["modality_states"])
        check("unknown state equals missing metadata", sum(r["modality_state"] == "metadata_unknown" for r in flags) == sum(r["metadata_record_present"] == "0" for r in rows))
        for col, expected in [("metadata_label_conflict", "metadata_label_conflicts"), ("frame_range_conflict", "frame_range_conflicts"), ("shared_audio_same_clip", "shared_audio_sample_rows"), ("shared_audio_cross_split", "shared_audio_cross_split_rows")]:
            check(col, sum(r[col] == "True" for r in flags) == extra[expected])
        check("shared acoustic group total", len(groups) == extra["shared_audio_same_clip_groups"])
        check("cross split acoustic groups", sum(int(g["split_count"]) > 1 for g in groups) == extra["shared_audio_cross_split_groups"])
        check("shared groups sample totals", sum(int(g["n"]) for g in groups) == extra["shared_audio_sample_rows"])
        check("unique IDs per shared group", all(len(set(g["sample_ids"].split("|"))) == int(g["n"]) for g in groups))
    result = {"status": "passed", "checks": len(checks), "sample_rows_checked": len(rows), "details": checks,
              "scope": "Independent aggregation/mask checks on saved evidence; not a second raw 9 GB parse or manual content validation."}
    (OUT / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "details"}, ensure_ascii=False))


if __name__ == "__main__":
    verify()
