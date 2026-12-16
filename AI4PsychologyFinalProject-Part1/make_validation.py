"""Build controlled replay cases from three public single-speaker excerpts."""

import json
from pathlib import Path
import subprocess

from align import ROOT, ffmpeg_binary, write_json


# Excerpt bounds are on the 25 fps edit grid. Reference speech may start later
# or end earlier according to the waveform-based annotation.
BASES = {
    "video_0011_0017": (280, 2520),
    "video_0038_0034": (280, 1360),
    "video_0054_0062": (120, 1960),
}
SCENARIOS = {
    "normal": (560, 1.0, False),
    "pause_1200": (1200, 1.0, False),
    "quieter": (560, 0.25, False),
    "no_face": (560, 1.0, True),
}
INTRO_MS = 720
TAIL_MS = 2280


def build_clip(source: Path, target: Path, start: int, end: int,
               gap: int, gain: float, cover: bool) -> None:
    video_trim = (
        f"fps=25,trim=start_frame={start // 40}:end_frame={end // 40},"
        "setpts=PTS-STARTPTS,scale=640:-2,setsar=1"
    )
    audio_trim = (
        f"aformat=sample_rates=16000:channel_layouts=mono,"
        f"atrim=start_sample={start * 16}:end_sample={end * 16},asetpts=PTS-STARTPTS"
    )
    filters = [
        f"[0:v]{video_trim},tpad=start_mode=clone:start_duration={INTRO_MS/1000}:"
        f"stop_mode=clone:stop_duration={gap/1000}[v0]",
        f"[0:a]{audio_trim},adelay={INTRO_MS},apad=pad_dur={gap/1000}[a0]",
        f"[0:v]{video_trim},tpad=stop_mode=clone:stop_duration={TAIL_MS/1000}"
        + (",drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill" if cover else "") + "[v1]",
        f"[0:a]{audio_trim},volume={gain},apad=pad_dur={TAIL_MS/1000}[a1]",
        "[v0][a0][v1][a1]concat=n=2:v=1:a=1[v][a]",
    ]
    temporary = target.with_name(f".{target.stem}.tmp.mp4")
    try:
        subprocess.run([
            ffmpeg_binary(), "-nostdin", "-y", "-loglevel", "error", "-i", str(source),
            "-filter_complex_threads", "1", "-filter_complex", ";".join(filters),
            "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-threads:v", "2",
            "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "23",
            "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(temporary)
        ], check=True)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    data = ROOT / "data"
    target = data / "acceptance"
    media = target / "media"
    media.mkdir(parents=True, exist_ok=True)
    reference = json.loads((data / "chsims_reference.json").read_text(encoding="utf-8"))
    refs = {sample["id"]: sample for sample in reference["samples"]}
    public = json.loads((data / "chsims" / "downloaded.json").read_text(encoding="utf-8"))
    write_json(data / "chsims" / "evaluate.json", {
        "provenance": reference["provenance"],
        "samples": [
            {"id": clip["id"], "media": clip["media"], "reference_text": clip["text"],
             "split": clip["split"], "clauses": refs.get(clip["id"], {}).get("clauses", [])}
            for clip in public["clips"]
        ],
    })
    controlled = []
    for index, (identifier, (trim_start, trim_end)) in enumerate(BASES.items(), start=1):
        sample = refs[identifier]
        clause = sample["clauses"][0]
        for scenario, (gap, gain, cover) in SCENARIOS.items():
            name = f"speaker{index}_{scenario}"
            filename = f"{name}.mp4"
            build_clip(data / sample["media"], media / filename, trim_start, trim_end, gap, gain, cover)
            first_start = INTRO_MS + clause["start_ms"] - trim_start
            first_end = INTRO_MS + clause["end_ms"] - trim_start
            second_offset = INTRO_MS + trim_end - trim_start + gap
            second_start = second_offset + clause["start_ms"] - trim_start
            second_end = second_offset + clause["end_ms"] - trim_start
            first = {"text": clause["text"], "start_ms": first_start, "end_ms": first_end}
            second = {
                "text": clause["text"], "start_ms": second_start, "end_ms": second_end,
                "pause_before_ms": second_start - first_end,
            }
            if gain != 1.0:
                second["loudness"] = "quieter"
            if cover:
                second["head"] = "unknown"
            controlled.append({
                "id": name, "media": f"media/{filename}", "mode": "replay", "expected_turns": 1,
                "base_clip": identifier, "gap_inserted_ms": gap,
                "protected_pauses_ms": [[first_end, second_start]], "clauses": [first, second],
            })
    write_json(target / "controlled.json", {
        "provenance": "CH-SIMS v2.0 edited repeats of three published speakers; known cue edits and waveform-derived speech anchors",
        "samples": controlled,
    })
    print(f"Built {len(controlled)} controlled replay cases")


if __name__ == "__main__":
    main()
