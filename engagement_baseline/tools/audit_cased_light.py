"""CASED directory/label audit and deterministic three-pair media probe."""
import argparse
import csv
import hashlib
import importlib
import io
import json
import re
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
audio_tracks = importlib.import_module("16_check_daisee_videos").audio_tracks
NAME = re.compile(r"(\d{8})(?:_(\d+))?_([^_]+)_(\d+)_([^_]+)_(\d+)\.mp4")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def table(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def probe(archive, member, temp):
    payload = archive.read(member)  # Read to EOF, which verifies this member's CRC.
    path = temp / "clip.mp4"
    path.write_bytes(payload)
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = []
        for idx in (0, count // 2, count - 1):
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, idx):
                raise ValueError(f"Cannot seek to frame {idx}")
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {idx}")
            frames.append({"index": idx, "size_wh": list(frame.shape[1::-1]),
                           "pixel_sd": round(float(frame.std()), 2)})
        return {"member": member, "sha256": sha(payload), "bytes": len(payload),
                "audio_track_headers": audio_tracks(payload, ".mp4"), "fps": fps,
                "declared_frames": count, "seconds_from_frames": count / fps, "frames": frames}
    finally:
        capture.release()


def inspect(root):
    groups = {}
    samples = []
    sources = {}
    splits = {}
    for name in ("README.pdf", "submission_template.csv", "metadata_optional.zip"):
        sources[name] = {"bytes": (root / name).stat().st_size, "sha256": sha((root / name).read_bytes())}
    with zipfile.ZipFile(root / "metadata_optional.zip") as archive:
        students = {r["student_name"].strip().casefold() for r in table(archive.read("metadata_optional/personality_train.csv"))}
        teachers = {r["Instructor Name"].strip().casefold() for r in table(archive.read("metadata_optional/Instructor_personality.csv"))}
    for split, prefix in (("train", "development_data"), ("test", "evaluation_data")):
        path = root / (prefix + ".zip")
        with zipfile.ZipFile(path) as archive:
            entries = sorted((i.filename, i.file_size, i.compress_size, i.CRC) for i in archive.infolist())
            sources[path.name] = {"bytes": path.stat().st_size, "directory_tuple_sha256": sha(json.dumps(entries, separators=(",", ":")).encode())}
            views = {}
            for view in ("student_only", "video_cascade"):
                titles = [PurePosixPath(n).name for n in archive.namelist()
                          if n.startswith(f"{prefix}/{view}/{split}/") and n.endswith(".mp4")]
                if len(titles) != len(set(titles)):
                    raise ValueError("Duplicate title within view")
                views[view] = set(titles)
            names = views["student_only"]
            if names != views["video_cascade"]:
                raise ValueError("View mismatch")
            rows = (table(archive.read(prefix + "/train.csv")) if split == "train"
                    else table((root / "submission_template.csv").read_bytes()))
            ids = [r["video_title"] for r in rows]
            csv_keys = ids if split == "train" else [PurePosixPath(n).stem for n in ids]
            video_keys = names if split == "train" else {PurePosixPath(n).stem for n in names}
            if len(csv_keys) != len(names) or set(csv_keys) != video_keys:
                raise ValueError(f"{split} CSV/MP4 key mismatch")
            parts = {}
            for title in names:
                match = NAME.fullmatch(title)
                if match is None:
                    raise ValueError(f"Unrecognized filename structure: {title}")
                parts[title] = match.groups()
            groups[split] = {
                "title": names, "student": {p[4].casefold() for p in parts.values()},
                "instructor": {p[2].casefold() for p in parts.values()},
                "session_proxy": {p[:3] for p in parts.values()},
                "session_numeric_proxy": {p[:4] for p in parts.values()},
                "session_index_proxy": {(*p[:3], p[-1]) for p in parts.values()},
            }
            summary = {"clips": len(names), "optional_numeric_prefix": sum(p[1] is not None for p in parts.values()),
                       "csv_suffix_counts": Counter(PurePosixPath(n).suffix for n in ids),
                       "exact_title_intersection": len(set(ids) & names), "matched_keys": len(set(csv_keys))}
            if split == "train":
                counts = Counter(r["label"] for r in rows)
                summary["labels"] = counts
                summary["score_min_max_by_label"] = {}
                for label in counts:
                    values = [float(r["value"]) for r in rows if r["label"] == label]
                    summary["score_min_max_by_label"][label] = [min(values), max(values)]
                summary["score_3_labels"] = Counter(r["label"] for r in rows if float(r["value"]) == 3.0)
                summary["student_metadata_symmetric_difference"] = sorted(groups[split]["student"] ^ students)
                summary["teacher_filename_only"] = sorted(groups[split]["instructor"] - teachers)
                summary["teacher_metadata_only"] = sorted(teachers - groups[split]["instructor"])
                picked = [min(r["video_title"] for r in rows if r["label"] == label) for label in sorted(counts)]
            else:
                if any(r["label"] or r["value"] for r in rows):
                    raise ValueError("Unexpected nonempty evaluation targets")
                picked = [min(n for n,p in parts.items() if p[1] is not None)]
            splits[split] = summary
            with tempfile.TemporaryDirectory() as temp:
                for title in picked:
                    for view in views:
                        samples.append(probe(archive, f"{prefix}/{view}/{split}/{title}", Path(temp)))
    overlap = {k: {"train": len(v), "test": len(groups["test"][k]), "intersection": len(v & groups["test"][k])}
               for k, v in groups["train"].items()}
    return {"source_dir": str(root.resolve()), "source_files": sources, "splits": splits,
            "group_counts": overlap, "sample_rule": "lexicographic first train title per label and first test title with numeric prefix; both views",
            "opencv": cv2.__version__, "sampled_members": samples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = inspect(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
