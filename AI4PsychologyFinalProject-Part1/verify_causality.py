"""Replay two real A/V files that differ only after the allowed input time."""

import argparse
from itertools import zip_longest
import json
from pathlib import Path
import subprocess

import numpy as np

from align import Aligner, ROOT, ffmpeg_binary, write_json
from endpoint import AudioBlock
from handoff import verify_turn_handoff
from media import InputClock, read_media


CUTOFF_MS = 8250
DEFAULT_SOURCE = ROOT / "data/acceptance/media/speaker1_pause_1200.mp4"


def make_pair(source: Path, output: Path, change_seconds: float) -> tuple[Path, Path]:
    pair = []
    for name, change_at in (("original_suffix", 1e12), ("changed_suffix", change_seconds)):
        target = output / f"{name}.mkv"
        subprocess.run([
            ffmpeg_binary(), "-nostdin", "-n", "-loglevel", "error", "-i", str(source),
            "-vf", f"drawbox=color=black:t=fill:enable='gte(t,{change_at})'",
            "-af", f"aeval='if(gte(t,{change_at}),0.15*sin(2*PI*440*t),val(0))'",
            "-c:v", "ffv1", "-threads:v", "2", "-c:a", "pcm_s16le", "-ar", "16000", str(target),
        ], check=True)
        pair.append(target)
    return pair[0], pair[1]


def prefix_events(path: Path, cutoff_ms: int):
    clock = InputClock(until_ms=cutoff_ms)
    for item in read_media(str(path)):
        if not clock.admit(item.available_us):
            break
        yield item


def compare_media(left: Path, right: Path, cutoff_ms: int, change_seconds: float) -> tuple[int, int]:
    audio = video = 0
    for a, b in zip_longest(prefix_events(left, cutoff_ms), prefix_events(right, cutoff_ms)):
        assert type(a) is type(b) and a is not None
        assert a.available_us == b.available_us <= cutoff_ms * 1000
        if isinstance(a, AudioBlock):
            assert a.start_sample == b.start_sample and np.array_equal(a.pcm, b.pcm)
            audio += 1
        else:
            assert a.time_ms == b.time_ms and np.array_equal(a.rgb(), b.rgb())
            video += 1
    audio_suffix_changed = video_suffix_changed = False
    for a, b in zip(read_media(str(left)), read_media(str(right)), strict=True):
        if a.available_us < change_seconds * 1e6 or type(a) is not type(b):
            continue
        if isinstance(a, AudioBlock):
            audio_suffix_changed |= not np.array_equal(a.pcm, b.pcm)
        else:
            video_suffix_changed |= not np.array_equal(a.rgb(), b.rgb())
    assert audio and video and audio_suffix_changed and video_suffix_changed
    return audio, video


def run(output: Path, source: Path = DEFAULT_SOURCE, cutoff_ms: int = CUTOFF_MS) -> None:
    output.mkdir(parents=True)
    change_seconds = (cutoff_ms + 50) / 1000
    pair = make_pair(source, output, change_seconds)
    audio_count, frame_count = compare_media(*pair, cutoff_ms, change_seconds)
    aligner = Aligner()
    results = []
    for path in pair:
        directory = output / path.stem
        session = aligner.run(str(path), path, directory, mode="replay", until_ms=cutoff_ms)
        assert session["stopped_at_cutoff"] and session["input_through_us"] <= cutoff_ms * 1000
        turns = []
        for timing in session["turns"]:
            record = json.loads((directory / (timing["turn_id"] + ".json")).read_text(encoding="utf-8"))
            record.pop("media")
            audit = record["causal"]
            through = audit["input_through_us"]
            assert audit["alignment_audio_through_us"] <= through <= cutoff_ms * 1000
            assert audit["vision_through_us"] is not None and audit["vision_through_us"] <= through
            acoustic = record["acoustic"]
            assert acoustic["input_through_us"] == audit["alignment_audio_through_us"]
            assert acoustic["level_basis"] == "k_weighted_dbfs"
            windows = acoustic["level_windows"]
            for previous, current in zip(windows, windows[1:]):
                assert current["compared_to_ms"] == [previous["start_ms"], previous["end_ms"]]
                assert current["change_db"] is not None
            assert timing["ready_ms"] >= through / 1000
            for check in record["endpoint"]["checks"]:
                assert check["audio_through_us"] <= check["input_through_us"] <= through
            handoff_check = verify_turn_handoff(record)
            assert handoff_check["valid"], f"Handoff contract failed: {handoff_check['errors']}"
            turns.append(record)
        results.append(turns)
    assert results[0] == results[1]
    comparisons = sum(max(0, len(turn["acoustic"]["level_windows"]) - 1) for turn in results[0])
    assert comparisons > 0
    if source == DEFAULT_SOURCE and cutoff_ms == CUTOFF_MS:
        assert len(results[0]) == 1 and results[0][0]["endpoint"]["state"] == "predicted_end"
        assert results[0][0]["endpoint"]["resumed_pauses"]
    write_json(output / "verification.json", {
        "source": str(source),
        "cutoff_ms": cutoff_ms, "changed_suffix_start_ms": round(change_seconds * 1000),
        "identical_prefix_audio_blocks": audio_count, "identical_prefix_video_frames": frame_count,
        "different_suffix_in_both_modalities": True,
        "identical_endpoint_checks_transcripts_and_cues": True,
        "identical_refined_pauses_and_level_windows": True,
        "identical_level_comparisons": comparisons,
        "endpoint_states": [turn["endpoint"]["state"] for turn in results[0]],
        "turn_input_audit": results[0][0]["causal"],
    })
    print(f"Verified prefix invariance and media timestamps. {output / 'verification.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--cutoff-ms", type=int, default=CUTOFF_MS)
    args = parser.parse_args()
    if args.cutoff_ms <= 0:
        parser.error("--cutoff-ms must be positive")
    run(args.output, args.source.resolve(), args.cutoff_ms)
