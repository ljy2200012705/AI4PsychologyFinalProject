"""Produce replayable Mandarin clause and cue records."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from tempfile import NamedTemporaryFile
from threading import Event, Thread
import time


ROOT = Path(__file__).resolve().parent

ACOUSTIC_MODES = ("refined", "rms", "legacy")
ENDPOINT_MODES = ("adaptive", "smart", "fixed")
VISION_MODES = ("adaptive", "legacy")


def ffmpeg_binary() -> str:
    bundled = Path(sys.prefix) / "bin" / "ffmpeg"
    program = str(bundled) if bundled.is_file() else shutil.which("ffmpeg")
    if program is None:
        raise RuntimeError("FFmpeg is required for capture and replay export")
    return program


def write_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


class Aligner:
    def __init__(self, models: Path = ROOT / "models", threads: int = 4,
                 endpoint_policy: str = "adaptive", acoustics: str = "refined",
                 vision: str = "adaptive") -> None:
        from cues import SpeechCues

        if endpoint_policy not in ENDPOINT_MODES:
            raise ValueError(f"Unknown endpoint policy {endpoint_policy!r}")
        self.completion_score = None
        if endpoint_policy in {"smart", "adaptive"}:
            from completion import SmartTurn

            self.completion_score = SmartTurn(models)
        self.endpoint_policy = endpoint_policy
        if acoustics not in ACOUSTIC_MODES:
            raise ValueError(f"Unknown acoustic mode {acoustics!r}")
        self.acoustics = acoustics
        if vision not in VISION_MODES:
            raise ValueError(f"Unknown vision mode {vision!r}")
        self.vision = vision
        self.refine_speech = None
        if acoustics != "legacy":
            from acoustics import SpeechRefiner

            self.refine_speech = SpeechRefiner(models / "silero-vad-v6.2.1.onnx")
        self.face_path = models / "face_landmarker.task"
        self.speech = SpeechCues(models, threads)

    def run(self, source, replay_file: Path, output: Path, *, mode: str,
            video: bool = True, manual_end: Event | None = None,
            until_ms: int | None = None) -> dict:
        import numpy as np

        from acoustics import intensity_windows, resumed_pauses, rms_intensity_windows
        from cues import FaceCues, clause_prosody, head_motion, relative_loudness, visual_hesitation_active
        from endpoint import AudioBlock, MIN_VOICE_DBFS, VoiceTurns
        from handoff import align_refined_loudness, build_turn_handoff, summarize_clause_nonverbal
        from media import InputClock, read_media

        if mode not in {"offline", "replay", "live"}:
            raise ValueError(f"Unknown input mode {mode!r}")
        output.mkdir(parents=True, exist_ok=mode == "live")
        replay_path = os.path.relpath(replay_file, output)
        adaptive_vision = self.vision == "adaptive"
        adaptive_endpoint = self.endpoint_policy == "adaptive"
        face = FaceCues(self.face_path, adaptive=adaptive_vision) if video else None
        voice = VoiceTurns(
            self.completion_score,
            energy_gate_dbfs=MIN_VOICE_DBFS if adaptive_endpoint else None,
            adaptive=adaptive_endpoint,
        )
        endpointer = voice.endpoint
        poses = deque()
        pending = deque()
        timings = []
        previous_loudness = None
        rate_history: list[float] = []
        sequence = 0
        stopped = False
        audio_frames = 0
        video_through_us = None
        input_clock = InputClock(paced=mode == "replay", until_ms=until_ms)
        clock = input_clock.started_ns / 1e9 if mode != "live" else None
        level_estimator = rms_intensity_windows if self.acoustics == "rms" else intensity_windows
        level_basis = "rms_dbfs" if self.acoustics == "rms" else "k_weighted_dbfs"

        def publish(turn_id, turn, images, baseline, face_through_us, decision_clock):
            nonlocal previous_loudness
            started = time.perf_counter()
            waveform = turn.pcm.astype(np.float32) / 32768
            refined_voice = self.refine_speech(turn) if self.refine_speech is not None else ()
            speech_ranges = refined_voice or turn.voice
            analysis_turn = replace(turn, voice=speech_ranges)
            phrases, status = self.speech.phrases(analysis_turn, waveform)
            times, values = self.speech.loudness(analysis_turn, waveform)
            detected_pauses = resumed_pauses(speech_ranges)
            levels = []
            acoustic = None
            if self.refine_speech is not None:
                levels = level_estimator(turn.pcm, turn.audio_start_ms, speech_ranges)
                acoustic = {
                    "speech_source": "silero_v6_2_1" if refined_voice else "webrtc_fallback",
                    "input_through_us": turn.audio_through_us,
                    "speech_intervals_ms": speech_ranges,
                    "level_basis": level_basis,
                    "level_windows": levels,
                }
            for index, phrase in enumerate(phrases, start=1):
                start, end = phrase["start_ms"], phrase["end_ms"]
                loudness, previous_loudness = relative_loudness(
                    start, end, times, values, previous_loudness
                )
                head = head_motion(start, end, images, baseline, adaptive=adaptive_vision)
                prosody = clause_prosody(phrase["text"], start, end, speech_ranges, rate_history)
                refined_loud = align_refined_loudness(phrase, levels, level_basis)
                phrase.update({
                    "segment_id": f"{turn_id}-s{index:02d}",
                    "loudness": loudness,
                    "refined_loudness": refined_loud,
                    "prosody": prosody,
                    "head": head,
                    "available": {"text": bool(phrase["text"]),
                                  "audio": loudness["voiced_frames"] > 0 or prosody["voiced_ratio"] > 0,
                                  "video": head["state"] != "unknown"},
                })
                phrase["nonverbal_summary"] = summarize_clause_nonverbal(phrase)
            if acoustic is not None:
                for window in levels:
                    window["segment_ids"] = [
                        phrase["segment_id"] for phrase in phrases
                        if min(phrase["end_ms"], window["end_ms"]) -
                        max(phrase["start_ms"], window["start_ms"]) >= 100
                    ]
            record = {
                "schema_version": 2, "turn_id": turn_id, "media": replay_path,
                "trigger": turn.trigger, "vad_intervals_ms": turn.voice,
                "decision_ms": turn.decision_ms, "speech_end_vad_ms": turn.speech_end_ms,
                "endpoint": {
                    "policy": self.endpoint_policy,
                    "state": {"silence": "predicted_end" if self.completion_score else "fixed_silence_end",
                              "timeout": "uncertain_timeout", "manual": "manual"}.get(turn.trigger, "partial"),
                    "checks": [asdict(check) for check in turn.checks],
                    "resumed_pauses": detected_pauses,
                },
                "acoustic": acoustic,
                "vision_mode": self.vision,
                "causal": {
                    "input_through_us": turn.input_through_us,
                    "alignment_audio_through_us": turn.audio_through_us,
                    "vision_through_us": face_through_us,
                },
                "transcript_status": status, "head_reference_pitch_deg": baseline,
                "clauses": phrases,
            }
            record["handoff"] = build_turn_handoff(record)
            write_json(output / f"{turn_id}.json", record)
            ready = time.perf_counter()
            elapsed = round((ready - clock) * 1000, 1) if mode != "offline" and clock is not None else None
            print(f"{turn_id} · {turn.trigger} · " + " ".join(p["text"] or "〔无转写〕" for p in phrases),
                  flush=True)
            return {
                "turn_id": turn_id, "ready_ms": elapsed,
                "endpoint_to_record_ms": round((ready - decision_clock) * 1000, 1),
                "processing_ms": round((ready - started) * 1000, 1),
            }

        def submit(turn, worker):
            nonlocal sequence
            sequence += 1
            images = tuple(p for p in poses if turn.audio_start_ms <= p.time_ms < turn.decision_ms)
            baseline = face.baseline if face else None
            if video_through_us is not None and video_through_us > turn.input_through_us:
                raise RuntimeError("Vision model used a frame beyond the turn's input clock")
            pending.append(worker.submit(
                publish, f"turn-{sequence:04d}", turn, images, baseline, video_through_us, time.perf_counter()
            ))

        try:
            with ThreadPoolExecutor(max_workers=1) as worker:
                try:
                    for item in read_media(source, video=video, live=mode == "live"):
                        if not input_clock.admit(item.available_us):
                            break
                        is_audio = isinstance(item, AudioBlock)
                        if is_audio:
                            if clock is None:
                                clock = time.perf_counter() - item.available_us / 1e6
                            audio_frames += 1
                            manual = manual_end is not None and manual_end.is_set()
                            if manual:
                                manual_end.clear()
                            hesitating = (
                                adaptive_endpoint and face is not None and bool(endpointer.blocks)
                                and visual_hesitation_active(poses, item.end_ms, face.baseline)
                            )
                            turn = voice.step(item, input_clock.through_us, manual,
                                              visual_hesitation=hesitating)
                            if turn is not None:
                                submit(turn, worker)
                            earliest = (endpointer.blocks[0].start_ms
                                        if endpointer.blocks else item.end_ms - 1000)
                            while poses and poses[0].time_ms < earliest:
                                poses.popleft()
                        elif face is not None:
                            poses.append(face.detect(item.time_ms, item.rgb()))
                            video_through_us = item.available_us
                        while pending and pending[0].done():
                            timings.append(pending.popleft().result())
                except KeyboardInterrupt:
                    stopped = True
                end_reason = "interrupted" if stopped else "cutoff" if input_clock.cutoff else "eof"
                final_turn = endpointer.flush(end_reason, input_through_us=input_clock.through_us)
                if final_turn is not None:
                    submit(final_turn, worker)
                while pending:
                    timings.append(pending.popleft().result())
        finally:
            if face is not None:
                face.close()

        summary = {
            "schema_version": 2, "media": replay_path, "mode": mode,
            "timing_origin": {"replay": "scheduled_media_pts_zero",
                              "live": "estimated_from_first_audio_delivery",
                              "offline": None}[mode],
            "turns": timings, "video_enabled": video, "audio_blocks": audio_frames,
            "interrupted": stopped,
            "input_through_us": input_clock.through_us,
            "stopped_at_cutoff": input_clock.cutoff,
            "endpoint_policy": self.endpoint_policy,
            "acoustics": self.acoustics,
            "vision_mode": self.vision,
        }
        write_json(output / "session.json", summary)
        return summary


def capture(args, aligner: Aligner) -> None:
    args.output.mkdir(parents=True)
    camera = args.camera if args.camera and Path(args.camera).exists() else None
    if args.camera and not camera:
        print(f"摄像头 {args.camera} 不可用，使用麦克风。", file=sys.stderr)
    timing = ["-thread_queue_size", "128", "-use_wallclock_as_timestamps", "1"]
    cmd = [ffmpeg_binary(), "-nostdin", "-hide_banner", "-loglevel", "warning"]
    if camera:
        cmd += timing + ["-f", "v4l2", "-framerate", "15", "-video_size", args.size, "-i", camera]
        cmd += ["-isync", "0"]
    cmd += timing + ["-f", args.audio_format, "-i", args.microphone,
                     "-copyts", "-start_at_zero", "-map", f"{int(bool(camera))}:a:0",
                     "-c:a", "pcm_s16le", "-ar", "16000", "-ac", "1"]
    if camera:
        cmd += ["-map", "0:v:0", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-preset", "ultrafast", "-tune", "zerolatency", "-fps_mode", "passthrough",
                "-flags:v", "+global_header"]
    cmd += ["-f", "tee", "[f=matroska]capture.mkv|[f=nut:flush_packets=1]pipe:1"]
    manual = Event()

    def read_enter() -> None:
        for _ in sys.stdin:
            manual.set()

    with subprocess.Popen(cmd, cwd=args.output, stdout=subprocess.PIPE,
                          bufsize=0, start_new_session=True) as process:
        Thread(target=read_enter, daemon=True).start()
        print("开始采集。说完自动分轮，回车手动提交，Ctrl+C 结束。", flush=True)
        try:
            summary = aligner.run(process.stdout, args.output / "capture.mkv", args.output,
                                  video=bool(camera), mode="live", manual_end=manual)
            status = process.poll()
            if not summary["interrupted"] and status:
                raise RuntimeError(f"FFmpeg exited with status {status}")
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
            process.stdout.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=5)


def export_clip(record_path: Path, segment_id: str, output: Path) -> None:
    record = json.loads(record_path.read_text(encoding="utf-8"))
    phrase = next((p for p in record["clauses"] if p["segment_id"] == segment_id), None)
    if phrase is None:
        raise ValueError(f"Segment {segment_id!r} is absent from {record_path}")
    media = record_path.parent / record["media"]
    start, end = phrase["start_ms"], phrase["end_ms"]
    output.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = [ffmpeg_binary(), "-n", "-hide_banner", "-loglevel", "error", "-i", str(media),
              "-ss", f"{start / 1000:.3f}", "-t", f"{(end - start) / 1000:.3f}"]
    if output.suffix.lower() == ".wav":
        ffmpeg += ["-vn"]
    elif output.suffix.lower() == ".mp4":
        ffmpeg += ["-c:v", "libx264", "-c:a", "aac", "-movflags", "+faststart"]
    else:
        raise ValueError("Use an .mp4 or .wav output path")
    subprocess.run(ffmpeg + [str(output)], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("run", help="Analyze a media file")
    run.add_argument("media", type=Path)
    run.add_argument("--realtime", action="store_true", help="Pace processing by the media clock")
    run.add_argument("--no-video", action="store_true")
    run.add_argument("--until-ms", type=int, help="Stop admitting source data beyond this media timestamp")
    live = actions.add_parser("live", help="Capture on Linux with FFmpeg")
    live.add_argument("--camera", default="/dev/video0", help="Use an empty string for audio-only")
    live.add_argument("--size", default="640x480")
    live.add_argument("--microphone", default="default")
    live.add_argument("--audio-format", choices=("pulse", "alsa"), default="pulse")
    for command in (run, live):
        command.add_argument("--endpoint", choices=ENDPOINT_MODES, default="adaptive")
        command.add_argument("--acoustics", choices=ACOUSTIC_MODES, default="refined")
        command.add_argument("--vision", choices=VISION_MODES, default="adaptive")
        command.add_argument("--threads", type=int, default=4)
        command.add_argument("--output", type=Path, required=True)
    clip = actions.add_parser("clip", help="Export a recorded clause for review")
    clip.add_argument("record", type=Path)
    clip.add_argument("segment")
    clip.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "clip":
        export_clip(args.record, args.segment, args.output)
    else:
        if args.threads < 1:
            parser.error("--threads must be positive")
        if args.action == "run" and args.until_ms is not None and args.until_ms <= 0:
            parser.error("--until-ms must be positive")
        aligner = Aligner(
            threads=args.threads, endpoint_policy=args.endpoint,
            acoustics=args.acoustics, vision=args.vision,
        )
        if args.action == "run":
            aligner.run(str(args.media), args.media, args.output,
                        mode="replay" if args.realtime else "offline", video=not args.no_video,
                        until_ms=args.until_ms)
        else:
            capture(args, aligner)


if __name__ == "__main__":
    main()
