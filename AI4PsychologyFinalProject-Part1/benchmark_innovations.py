"""Ablate adaptive vision, multimodal hesitation endpointing, and Part 1 -> Part 2 information gain."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess

from align import Aligner, ROOT, ffmpeg_binary, write_json
from cues import FaceCues, head_motion
from handoff import verify_turn_handoff
from media import read_media
from validate import load_records


def extract_emodia_segments(target_dir: Path) -> dict[str, Path]:
    """Deterministically crop single-speaker EmoDialogCN segments from the public 60s stereo source."""
    source = ROOT / "data/emodialogcn_demo/source.mp4"
    target_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        "emodia_left_60s_drift": ("left", 0.0, 60.0),
        "emodia_right_gaze_28s": ("right", 26.0, 31.0),
        "emodia_right_gaze_40s": ("right", 38.5, 45.5),
        "emodia_right_gaze_52s": ("right", 50.0, 57.0),
    }
    paths = {}
    for name, (side, start_s, end_s) in specs.items():
        out = target_dir / f"{name}.mp4"
        if not out.is_file():
            crop = "crop=iw/2:ih:0:0" if side == "left" else "crop=iw/2:ih:iw/2:0"
            channel = "c0=c0" if side == "left" else "c0=c1"
            subprocess.run([
                ffmpeg_binary(), "-nostdin", "-y", "-loglevel", "error",
                "-ss", f"{start_s:.3f}", "-to", f"{end_s:.3f}", "-i", str(source),
                "-vf", crop, "-af", f"pan=mono|{channel}",
                "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "16000", str(out),
            ], check=True)
        paths[name] = out
    return paths


def run_vision_clip(video_path: Path, windows: list[tuple[int, int]], *, adaptive: bool) -> list[dict]:
    face = FaceCues(ROOT / "models/face_landmarker.task", adaptive=adaptive)
    poses = []
    try:
        for item in read_media(str(video_path), video=True):
            if hasattr(item, "rgb"):
                poses.append(face.detect(item.time_ms, item.rgb()))
        baseline = face.baseline
    finally:
        face.close()
    pose_tuple = tuple(poses)
    return [head_motion(s, e, pose_tuple, baseline, adaptive=adaptive) for s, e in windows]


def benchmark_vision(output: Path) -> None:
    """Compare legacy vs adaptive vision on curated diagnostic + posture-drift + gaze-down cases."""
    seg_dir = output / "media"
    emodia = extract_emodia_segments(seg_dir)

    cases = [
        # (case_id, media_path, category, window_ms, expected_state, note)
        ("chsims_0038_0015_neutral_1", ROOT / "data/chsims/media/video_0038_0015.mp4",
         "neutral", (160, 1180), "no_down_observed", "Initial neutral clause before downward shift"),
        ("chsims_0038_0015_subtle_down", ROOT / "data/chsims/media/video_0038_0015.mp4",
         "subtle_head_and_gaze_down", (2220, 2890), "down", "Subtle head+gaze down missed by legacy fixed baseline"),
        ("chsims_test7_deep_down", ROOT / "data/chsims/media/test7_00006.mp4",
         "clear_head_down", (58, 3040), "down", "Clear head down near clause end"),
        ("chsims_0011_0017_neutral", ROOT / "data/chsims/media/video_0011_0017.mp4",
         "neutral", (320, 2460), "no_down_observed", "Steady frontal speaking"),
        ("chsims_aqgy4_unknown", ROOT / "data/chsims/media/aqgy4_0010_00025.mp4",
         "unavailable_video", (78, 1170), "unknown", "No valid frontal face available"),
        ("emodia_two_faces_unknown", ROOT / "data/emodialogcn_demo/two_faces.mp4",
         "multi_face_ambiguity", (940, 5500), "unknown", "Two faces in frame must remain unknown"),
        ("emodia_left_60s_early", emodia["emodia_left_60s_drift"],
         "drift_resistance_neutral", (1000, 15000), "no_down_observed", "60s continuous speaker early neutral"),
        ("emodia_left_60s_mid", emodia["emodia_left_60s_drift"],
         "drift_resistance_neutral", (20000, 40000), "no_down_observed", "60s continuous speaker mid after 3.5 deg drift"),
        ("emodia_left_60s_late", emodia["emodia_left_60s_drift"],
         "drift_resistance_neutral", (40000, 58000), "no_down_observed", "60s continuous speaker late neutral"),
        ("emodia_right_gaze_28s", emodia["emodia_right_gaze_28s"],
         "sustained_gaze_down", (1800, 4000), "down", "Sustained downward gaze (28.2-29.3s) with level head"),
        ("emodia_right_gaze_40s", emodia["emodia_right_gaze_40s"],
         "sustained_gaze_down", (1500, 5500), "down", "Sustained downward gaze (40.5-41.1s, 42.4-43.2s)"),
        ("emodia_right_gaze_52s", emodia["emodia_right_gaze_52s"],
         "sustained_gaze_down", (1800, 6200), "down", "Sustained downward gaze (52.0-53.1s, 54.3-55.6s)"),
    ]

    # Group by media path to decode each video only once per mode
    by_media: dict[Path, list[tuple[int, tuple]]] = {}
    for idx, item in enumerate(cases):
        by_media.setdefault(item[1], []).append((idx, item))

    rows = []
    for mode, adaptive in (("legacy", False), ("adaptive", True)):
        results_by_idx = {}
        for media_path, items in by_media.items():
            windows = [it[3] for _, it in items]
            outs = run_vision_clip(media_path, windows, adaptive=adaptive)
            for (idx, _), res in zip(items, outs, strict=True):
                results_by_idx[idx] = res
        for idx, (cid, _mp, cat, (s, e), expected, note) in enumerate(cases):
            res = results_by_idx[idx]
            rows.append({
                "case_id": cid, "mode": mode, "category": cat,
                "window_ms": f"{s}-{e}", "expected_state": expected,
                "predicted_state": res["state"],
                "cue_kind": res.get("cue_kind"),
                "correct": res["state"] == expected,
                "peak_pitch_delta_deg": res.get("peak_pitch_delta_deg"),
                "peak_gaze_down_delta": res.get("peak_gaze_down_delta"),
                "down_duration_ms": res.get("down_duration_ms"),
                "reason": res.get("reason"),
                "note": note,
            })

    summary = {}
    for mode in ("legacy", "adaptive"):
        mrows = [r for r in rows if r["mode"] == mode]
        by_expected = {}
        for lab in ("down", "no_down_observed", "unknown"):
            sub = [r for r in mrows if r["expected_state"] == lab]
            by_expected[lab] = {"total": len(sub), "correct": sum(r["correct"] for r in sub)}
        summary[mode] = {
            "total": len(mrows),
            "correct": sum(r["correct"] for r in mrows),
            "accuracy": round(sum(r["correct"] for r in mrows) / len(mrows), 4),
            "by_expected_state": by_expected,
        }

    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "vision_ablation_metrics.json", {"summary": summary})
    with (output / "vision_ablation_cases.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def benchmark_holdout_gain(output: Path) -> None:
    """Evaluate 60 speaker-disjoint holdout videos: blind vision specificity + Part 1->2 information gain."""
    manifest = json.loads((ROOT / "data/chinese_lips/holdout/loudness_reference.json").read_text(encoding="utf-8"))
    aligner = Aligner(endpoint_policy="adaptive", acoustics="refined", vision="adaptive")
    output.mkdir(parents=True, exist_ok=True)

    rows = []
    contract_passed = 0
    total_turns = 0
    total_clauses = 0
    nv_clauses = 0
    total_cues = 0
    clusters = 0
    dim_counts = Counter()
    vision_down_clips = 0
    vision_down_clauses = 0
    vision_usable_clauses = 0

    for sample in manifest["samples"]:
        media = (ROOT / "data/chinese_lips/holdout" / sample["media"]).resolve()
        target = output / "records" / sample["id"]
        aligner.run(str(media), media, target, mode="offline", video=True)
        _, turns = load_records(target)
        clip_has_down = False
        clip_clauses = 0
        clip_nv = 0
        clip_cues = 0
        clip_valid = True
        for turn in turns:
            total_turns += 1
            chk = verify_turn_handoff(turn, record_dir=target)
            if chk["valid"]:
                contract_passed += 1
            else:
                clip_valid = False
            for c in turn["clauses"]:
                total_clauses += 1
                clip_clauses += 1
                if c["available"]["video"]:
                    vision_usable_clauses += 1
                if c["head"]["state"] == "down":
                    vision_down_clauses += 1
                    clip_has_down = True
                nv = c.get("nonverbal_summary") or {}
                ev = nv.get("evidence", [])
                if ev:
                    nv_clauses += 1
                    clip_nv += 1
                    total_cues += len(ev)
                    clip_cues += len(ev)
                    for item in ev:
                        dim_counts[item["dimension"]] += 1
                if nv.get("cooccurrence") in {"multimodal_withdrawal_cluster", "acoustic_emphasis_cluster"}:
                    clusters += 1
        if clip_has_down:
            vision_down_clips += 1
        rows.append({
            "sample": sample["id"], "turns": len(turns), "clauses": clip_clauses,
            "clauses_with_nonverbal_cues": clip_nv, "verifiable_cues": clip_cues,
            "vision_down_triggered": clip_has_down, "handoff_valid": clip_valid,
        })

    summary = {
        "dataset": "Chinese-LiPS speaker-disjoint blind holdout (15 unseen speakers, 60 real videos)",
        "videos": len(manifest["samples"]),
        "turns": total_turns,
        "handoff_contract_passed_turns": contract_passed,
        "handoff_contract_pass_rate": round(contract_passed / total_turns, 4) if total_turns else 0.0,
        "blind_vision_specificity": {
            "usable_video_clauses": vision_usable_clauses,
            "down_triggered_clauses": vision_down_clauses,
            "clause_specificity": round(1.0 - vision_down_clauses / vision_usable_clauses, 4) if vision_usable_clauses else 0.0,
            "down_triggered_videos": vision_down_clips,
            "video_specificity": round(1.0 - vision_down_clips / len(manifest["samples"]), 4),
        },
        "information_gain_over_text_only": {
            "total_clauses": total_clauses,
            "clauses_with_nonverbal_cues": nv_clauses,
            "nonverbal_coverage_ratio": round(nv_clauses / total_clauses, 4) if total_clauses else 0.0,
            "verifiable_cue_count": total_cues,
            "avg_cues_per_video": round(total_cues / len(manifest["samples"]), 2),
            "multimodal_clusters": clusters,
            "cues_by_dimension": dict(dim_counts),
        },
    }
    write_json(output / "holdout_metrics.json", summary)
    with (output / "holdout_per_video.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("vision")
    v.add_argument("--output", type=Path, required=True)
    h = sub.add_parser("holdout")
    h.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "vision":
        benchmark_vision(args.output)
    else:
        benchmark_holdout_gain(args.output)


if __name__ == "__main__":
    main()
