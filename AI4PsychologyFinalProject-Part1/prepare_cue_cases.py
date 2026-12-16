"""Prepare timestamp-preserving mono speaker crops of the published demo."""

import json
import subprocess

from align import ROOT, ffmpeg_binary, write_json


def main() -> None:
    reference_path = ROOT / "data" / "emodialogcn_reference.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    source = reference_path.parent / reference["source"]
    output = source.parent
    cases = []
    for sample in reference["samples"]:
        channel = sample["channel"]
        start = sample["source_start_ms"] / 1000
        duration = sample["source_end_ms"] / 1000 - start
        filename = sample["id"] + ".mp4"
        video = "scale=640:-2" if sample.get("keep_both_faces") else f"crop=iw/2:ih:{channel}*iw/2:0,scale=480:-2"
        subprocess.run([
            ffmpeg_binary(), "-nostdin", "-y", "-loglevel", "error",
            "-ss", str(start), "-t", str(duration), "-i", str(source), "-vf", video,
            "-af", f"pan=mono|c0=c{channel}", "-c:a", "aac", "-ar", "16000",
            "-c:v", "libx264", "-preset", "veryfast", "-threads:v", "2", "-movflags", "+faststart",
            str(output / filename),
        ], check=True)
        cases.append(dict(sample, media=filename, mode="replay", time_only=True))
    # A previously reviewed public positive head-down example, with the original media unchanged.
    cases.append({
        "id": "visible_head_down", "media": "../chsims/media/test7_00006.mp4", "mode": "replay",
        "score_latency": False,
        "clauses": [{"text": "我感觉我看到这个四位数的数字都已经好多天以前了",
                     "start_ms": 58, "end_ms": 3040, "head": "down",
                     "head_events": [{"start_ms": 2500, "end_ms": 3040}]}],
    })
    write_json(output / "evaluate.json", {"provenance": reference["provenance"], "samples": cases})


if __name__ == "__main__":
    main()
