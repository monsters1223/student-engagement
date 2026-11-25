"""Derive alignment, modality-state and shared-input diagnostics from audit evidence."""
import hashlib
import itertools
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/cmose_audit/audio_text_v1"


def main():
    df = pd.read_csv(OUT / "manifest.csv")
    issues = pd.read_csv(OUT / "issues.csv")
    quality_path = ROOT / "data/cmose_audit/full_csv_quality/csv_quality.csv"
    quality = pd.read_csv(quality_path, usecols=["sample_id", "row_count", "duration_seconds", "estimated_fps", "median_positive_time_step"])
    assert quality.sample_id.is_unique
    df = df.merge(quality, on="sample_id", how="left", validate="one_to_one")
    assert df.row_count.eq(df.frame_count).all()
    assert df.estimated_fps.sub(25).abs().lt(.001).all()
    df["modality_state"] = "metadata_unknown"
    df.loc[df.audio_label.eq(0), "modality_state"] = "no_speech_marked"
    df.loc[df.audio_label.eq(1) & df.transcript_nonempty.eq(1), "modality_state"] = "audio_and_text_observed"
    df.loc[df.audio_label.eq(1) & df.transcript_nonempty.eq(0), "modality_state"] = "audio_observed_text_empty"
    df["metadata_label_conflict"] = df.sample_id.isin(issues.loc[issues.kind.eq("metadata_label_mismatch"), "sample_id"])
    df["metadata_agreement_conflict"] = df.sample_id.isin(issues.loc[issues.kind.eq("agreement_mismatch_beyond_rounding"), "sample_id"])
    df["frame_range_conflict"] = df.metadata_record_present.eq(1) & ~df.frame_count_delta_inclusive.isin([0, 1])
    df["acoustic_metadata_duration_delta"] = df.acoustic_time_end_minus_clip_s
    df["acoustic_visual_duration_delta"] = df.raw_time_max - (df.duration_seconds + df.median_positive_time_step)
    # This is only a diagnostic threshold, never a model/sample filtering rule.
    df["acoustic_metadata_delta_gt_025s"] = df.acoustic_metadata_duration_delta.abs().gt(.25)
    audio = df[df.audio_observed_mask.eq(1)].copy()
    audio["joint_audio_hash"] = [hashlib.sha256((v + ":" + p).encode()).hexdigest() for v, p in zip(audio.raw_volume_sha256, audio.raw_pitch_sha256)]
    groups = []
    for key, g in audio.groupby(["session_id", "clip_index", "joint_audio_hash"]):
        if len(g) < 2:
            continue
        groups.append({"session_id": int(key[0]), "clip_index": int(key[1]), "joint_audio_hash": key[2],
                       "n": len(g), "person_count": int(g.person_id_within_session.nunique()),
                       "split_count": int(g.split.nunique()), "splits": "|".join(sorted(g.split.unique())),
                       "label_count": int(g.label_id.nunique()),
                       "normalized_text_count": int(g.normalized_transcript_sha256.nunique()),
                       "sample_ids": "|".join(g.sample_id), "person_ids": "|".join(map(str, sorted(g.person_id_within_session.unique())))})
    group_df = pd.DataFrame(groups)
    group_df.to_csv(OUT / "shared_audio_same_clip_groups.csv", index=False, encoding="utf-8-sig")
    shared_ids = {sid for g in groups for sid in g["sample_ids"].split("|")}
    cross_ids = {sid for g in groups if g["split_count"] > 1 for sid in g["sample_ids"].split("|")}
    df["shared_audio_same_clip"] = df.sample_id.isin(shared_ids)
    df["shared_audio_cross_split"] = df.sample_id.isin(cross_ids)
    selected = ["sample_id", "split", "label_id", "session_id", "clip_index", "person_id_within_session", "modality_state", "metadata_label_conflict", "metadata_agreement_conflict", "frame_range_conflict", "acoustic_metadata_duration_delta", "acoustic_visual_duration_delta", "acoustic_metadata_delta_gt_025s", "shared_audio_same_clip", "shared_audio_cross_split", "released_avt_observed_mask"]
    df[selected].to_csv(OUT / "modality_status_and_alignment.csv", index=False, encoding="utf-8-sig")
    # Missing metadata remains an explicit unknown state, not a negative speech label.
    pd.crosstab([df.split, df.label_id], df.modality_state).reset_index().to_csv(OUT / "modality_states_by_split_class.csv", index=False, encoding="utf-8-sig")
    nonempty = df[df.transcript_nonempty.eq(1)]
    pair_overlap = {}
    for s1, s2 in itertools.combinations(["train", "validation", "test"], 2):
        a1 = set(audio.loc[audio.split.eq(s1), "joint_audio_hash"])
        a2 = set(audio.loc[audio.split.eq(s2), "joint_audio_hash"])
        common = a1 & a2
        pair_overlap[f"{s1}__{s2}"] = {"unique_shared_audio": len(common),
            s1+"_sample_rows": int((audio.split.eq(s1) & audio.joint_audio_hash.isin(common)).sum()),
            s2+"_sample_rows": int((audio.split.eq(s2) & audio.joint_audio_hash.isin(common)).sum())}
    silent = df[df.audio_label.eq(0)]
    unknown = df[df.metadata_record_present.eq(0)]
    details = {
        "inputs": [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in [OUT/"manifest.csv", OUT/"issues.csv", quality_path]],
        "modality_states": {k:int(v) for k,v in df.modality_state.value_counts().items()},
        "missing_metadata_by_session": {str(k):int(v) for k,v in unknown.groupby("session_id").size().items()},
        "unknown_matching_known_no_speech_default_bert": int(unknown.bert_sha256.isin(silent.bert_sha256.unique()).sum()),
        "unknown_matching_known_no_speech_default_ac6": int(unknown.ac6_sha256.isin(silent.ac6_sha256.unique()).sum()),
        "metadata_label_conflicts": int(df.metadata_label_conflict.sum()),
        "metadata_label_conflicts_in_structural_avt": int((df.metadata_label_conflict & df.released_avt_observed_mask.eq(1)).sum()),
        "frame_range_conflicts": int(df.frame_range_conflict.sum()),
        "frame_range_conflicts_by_session": {str(k):int(v) for k,v in df[df.frame_range_conflict].groupby("session_id").size().items()},
        "acoustic_metadata_abs_delta_thresholds": {str(t):int(audio.acoustic_metadata_duration_delta.abs().gt(t).sum()) for t in [.1,.25,.5,1,5]},
        "acoustic_visual_duration_delta": {k:float(v) for k,v in audio.acoustic_visual_duration_delta.describe().items()},
        "nonempty_text_unique": int(nonempty.normalized_transcript_sha256.nunique()),
        "nonempty_text_unique_bert": int(nonempty.bert_sha256.nunique()),
        "one_bert_to_multiple_text_groups": int(nonempty.groupby("bert_sha256").normalized_transcript_sha256.nunique().gt(1).sum()),
        "one_text_to_multiple_bert_groups": int(nonempty.groupby("normalized_transcript_sha256").bert_sha256.nunique().gt(1).sum()),
        "shared_audio_same_clip_groups": len(groups), "shared_audio_sample_rows": len(shared_ids),
        "shared_audio_cross_split_groups": int(group_df.split_count.gt(1).sum()), "shared_audio_cross_split_rows": len(cross_ids),
        "max_persons_sharing_same_audio_in_clip": int(group_df.person_count.max()),
        "shared_audio_pair_overlap": pair_overlap,
        "pitch_minus1_values": int(audio.raw_pitch_minus1_count.sum()), "pitch_positive_values":int(audio.raw_pitch_positive_count.sum()),
        "pitch_other_nonpositive_values":int(audio.raw_pitch_other_nonpositive_count.sum()),
        "utterance_length_differs_from_whitespace_word_count": int(df.transcript_word_count_delta.fillna(0).ne(0).sum()),
        "limits": ["Acoustic duration comparison checks lengths, not lip synchronization or correct speaker identity.",
                   "Same-clip repeated features do not prove duplicate videos or erroneous speaking labels.",
                   "0.25 second threshold is diagnostic only; no samples have been removed."]}
    (OUT/"additional_findings.json").write_text(json.dumps(details, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k:v for k,v in details.items() if k != "inputs"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
