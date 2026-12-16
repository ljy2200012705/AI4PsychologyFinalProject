"""Mandarin word timestamps, relative loudness, prosody, and visible head/gaze motion."""

from collections import deque
from dataclasses import dataclass
from math import atan2, ceil, degrees, hypot
from pathlib import Path

import numpy as np

from endpoint import RATE, REPORTED_PAUSE_MS, Turn


MIN_PAUSE_MS = 320
PHRASE_END = frozenset("，。！？；：,.!?;:")
FACE_PERIOD_MS = 100
VISION_MODES = ("adaptive", "legacy")

# Frozen adaptive head + gaze cue parameters (calibrated on dev set, evaluated on holdout)
NEUTRAL_WINDOW_FRAMES = 50
NEUTRAL_MAX_PITCH_DELTA_DEG = 6.0
NEUTRAL_MAX_GAZE_DELTA = 0.22
ADAPTIVE_HEAD_DOWN_DEG = 11.0
JOINT_HEAD_DOWN_DEG = 6.5
JOINT_GAZE_DOWN_DELTA = 0.25
PURE_GAZE_DOWN_DELTA = 0.35
PURE_GAZE_MIN_LEVEL = 0.45
PURE_GAZE_MIN_PITCH_DELTA_DEG = -1.5
PURE_GAZE_MIN_FRAMES = 5
LEGACY_HEAD_DOWN_DEG = 12.0


def join_words(words: list[str]) -> str:
    text = ""
    for word in words:
        if text and text[-1].isascii() and text[-1].isalnum() and word[0].isascii() and word[0].isalnum():
            text += " "
        text += word
    return text


def pause_grade(pause_ms: int | None) -> str | None:
    if pause_ms is None:
        return None
    if pause_ms < REPORTED_PAUSE_MS:
        return "none"
    if pause_ms < 500:
        return "brief_breath"
    if pause_ms < 1000:
        return "hesitation"
    return "long_hesitation"


def spoken_char_count(text: str | None) -> int:
    if not text:
        return 0
    return sum(1 for ch in text if ch.isalnum())


class SpeechCues:
    def __init__(self, models: Path, threads: int) -> None:
        from funasr_onnx import CT_Transformer, Paraformer
        import opensmile

        options = {"quantize": True, "intra_op_num_threads": threads, "device_id": "-1"}
        for subdir in ("paraformer", "punc"):
            if not (models / subdir / "model_quant.onnx").is_file():
                raise FileNotFoundError("Run python fetch_assets.py models to install the weights")
        self.asr = Paraformer(str(models / "paraformer"), **options)
        self.punc = CT_Transformer(str(models / "punc"), **options)
        self.smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.LowLevelDescriptors,
            num_workers=1,
        )

    def phrases(self, turn: Turn, waveform: np.ndarray) -> tuple[list[dict], str]:
        results = self.asr(waveform)
        prediction = results[0] if results else {}
        raw_text = prediction.get("preds", "")
        if isinstance(raw_text, tuple):
            raw_text = raw_text[0]
        words = raw_text.split() if isinstance(raw_text, str) else []
        stamps = prediction.get("timestamp", [])
        if not words or len(words) != len(stamps):
            status = "no_transcript" if not words else "word_timestamps_unavailable"
            return [{
                "text": join_words(words) if words else None,
                "start_ms": turn.voice[0][0], "end_ms": turn.speech_end_ms,
                "pause_before_ms": None, "pause_before": None,
                "pause_grade": None, "boundary_source": "vad",
            }], status

        _, ids = self.punc(raw_text)
        marks = [self.punc.punc_list[i] for i in ids] if len(ids) == len(words) else ["_"] * len(words)
        limit = turn.audio_start_ms + round(len(waveform) * 1000 / RATE)
        times = [
            (max(turn.audio_start_ms, min(limit, turn.audio_start_ms + int(start))),
             max(turn.audio_start_ms, min(limit, turn.audio_start_ms + int(end))))
            for start, end in stamps
        ]
        phrases = split_phrases(words, marks, times, turn.voice)
        status = "ok" if len(ids) == len(words) else "punctuation_unavailable"
        return phrases, status

    def loudness(self, turn: Turn, waveform: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        df = self.smile.process_signal(waveform, RATE)
        start = df.index.get_level_values("start").total_seconds().to_numpy()
        end = df.index.get_level_values("end").total_seconds().to_numpy()
        times = (start + end) * 500 + turn.audio_start_ms
        inside_voice = np.zeros(len(times), dtype=bool)
        for lo, hi in turn.voice:
            inside_voice |= (lo <= times) & (times < hi)
        values = df["Loudness_sma3"].to_numpy()
        useful = inside_voice & np.isfinite(values)
        return times[useful], values[useful]


def split_phrases(words, marks, times, voice) -> list[dict]:
    cuts = {index + 1 for index, mark in enumerate(marks) if mark in PHRASE_END}
    pauses = {}
    for (_, previous_end), (next_start, _) in zip(voice, voice[1:]):
        gap_ms = next_start - previous_end
        if gap_ms < REPORTED_PAUSE_MS or len(words) < 2:
            continue
        candidates = [
            i for i in range(1, len(words))
            if abs(times[i][0] - next_start) <= 300 and times[i - 1][0] < previous_end + 100
        ]
        if not candidates:
            continue
        if gap_ms >= MIN_PAUSE_MS:
            index = min(candidates, key=lambda i: (i not in cuts, abs(times[i][0] - next_start)))
            pauses[index] = (previous_end, next_start)
        else:
            # Attach 200-319 ms brief pauses to existing punctuation boundaries without over-splitting.
            punc_candidates = [i for i in candidates if i in cuts]
            if punc_candidates:
                index = min(punc_candidates, key=lambda i: abs(times[i][0] - next_start))
                pauses.setdefault(index, (previous_end, next_start))
    cuts.update(pauses)
    cuts.add(len(words))
    phrases = []
    first = 0
    for stop in sorted(cuts):
        start_ms, end_ms = times[first][0], times[stop - 1][1]
        gap = pauses.get(first)
        next_gap = pauses.get(stop)
        if gap and gap[1] < end_ms:
            start_ms = max(start_ms, gap[1])
        if next_gap and start_ms < next_gap[0]:
            end_ms = min(end_ms, next_gap[0])
        if end_ms > start_ms:
            tokens = [word if mark == "_" else word + mark for word, mark in
                      zip(words[first:stop], marks[first:stop])]
            pause_ms = gap[1] - gap[0] if gap else (0 if phrases else None)
            phrases.append({
                "text": join_words(tokens), "start_ms": start_ms, "end_ms": end_ms,
                "pause_before_ms": pause_ms,
                "pause_before": {"start_ms": gap[0], "end_ms": gap[1]} if gap else None,
                "pause_grade": pause_grade(pause_ms),
                "boundary_source": "paraformer",
            })
        else:
            raise ValueError(f"Invalid Paraformer interval for words {first}:{stop}")
        first = stop
    return phrases


def relative_loudness(
    start: int, end: int, times: np.ndarray, values: np.ndarray, previous: float | None
) -> tuple[dict, float | None]:
    within = values[(times >= start) & (times < end)]
    level = float(np.median(within)) if len(within) else None
    delta = (level / previous - 1) * 100 if level is not None and previous and previous > 0 else None
    trend = "unknown"
    if delta is not None:
        if delta <= -25:
            trend = "quieter"
        elif delta >= 25:
            trend = "louder"
        else:
            trend = "similar"
    return {
        "egemaps_loudness_median": round(level, 4) if level is not None else None,
        "change_pct": round(delta, 1) if delta is not None else None,
        "trend": trend, "voiced_frames": len(within),
    }, level


def clause_prosody(
    text: str | None, start_ms: int, end_ms: int, speech_ranges, rate_history: list[float]
) -> dict:
    duration_ms = max(1, end_ms - start_ms)
    chars = spoken_char_count(text)
    voiced_ms = sum(max(0, min(end_ms, right) - max(start_ms, left)) for left, right in speech_ranges)
    voiced_ratio = round(min(1.0, voiced_ms / duration_ms), 2)
    cps = round(chars / (duration_ms / 1000.0), 2) if chars > 0 else None
    baseline_cps = round(float(np.median(rate_history)), 2) if rate_history else None
    change_pct = None
    trend = "unknown"
    if cps is not None and chars >= 3 and baseline_cps is not None and baseline_cps > 0:
        change_pct = round((cps / baseline_cps - 1.0) * 100.0, 1)
        if change_pct <= -20.0:
            trend = "slower"
        elif change_pct >= 25.0:
            trend = "faster"
        else:
            trend = "normal"
    if cps is not None and chars >= 3 and duration_ms >= 400:
        rate_history.append(cps)
    return {
        "char_count": chars,
        "duration_ms": duration_ms,
        "chars_per_sec": cps,
        "baseline_chars_per_sec": baseline_cps,
        "rate_change_pct": change_pct,
        "rate_trend": trend,
        "voiced_ratio": voiced_ratio,
    }


@dataclass(frozen=True)
class Pose:
    time_ms: int
    pitch_deg: float | None
    ambiguous: bool = False
    look_down: float | None = None
    blink: float | None = None
    baseline_pitch_deg: float | None = None
    baseline_gaze_down: float | None = None


class FaceCues:
    def __init__(self, path: Path, *, adaptive: bool = True) -> None:
        import cv2
        import mediapipe as mp

        if not path.is_file():
            raise FileNotFoundError("Run python fetch_assets.py models to install Face Landmarker")
        self.adaptive = adaptive
        self.cv2 = cv2
        cv2.setNumThreads(1)
        self.face_probe = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")
        if self.face_probe.empty():
            raise RuntimeError("OpenCV frontal face detector could not be loaded")
        self.next_probe_ms = 0
        self.several_faces = False
        self.mp = mp
        self.model = mp.tasks.vision.FaceLandmarker.create_from_options(
            mp.tasks.vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_faces=2,
                output_facial_transformation_matrixes=True,
                output_face_blendshapes=adaptive,
            )
        )
        self.calibration = deque(maxlen=6)
        self.neutral_pitch = deque(maxlen=NEUTRAL_WINDOW_FRAMES)
        self.neutral_gaze = deque(maxlen=NEUTRAL_WINDOW_FRAMES)
        self.baseline: float | None = None
        self.gaze_baseline: float | None = None

    def _extract_gaze(self, result) -> tuple[float | None, float | None]:
        if not self.adaptive or not result.face_blendshapes:
            return None, None
        scores = {cat.category_name: float(cat.score) for cat in result.face_blendshapes[0]}
        look_down = (scores.get("eyeLookDownLeft", 0.0) + scores.get("eyeLookDownRight", 0.0)) / 2.0
        blink = (scores.get("eyeBlinkLeft", 0.0) + scores.get("eyeBlinkRight", 0.0)) / 2.0
        return round(look_down, 4), round(blink, 4)

    def _update_calibration(self, pitch: float, look_down: float | None) -> tuple[float | None, float | None]:
        """Causal baseline update: evaluate against past baseline, then admit only neutral frames."""
        if self.baseline is None:
            self.calibration.append((pitch, look_down if look_down is not None else 0.0))
            if len(self.calibration) == 6:
                pitches = [item[0] for item in self.calibration]
                if max(pitches) - min(pitches) <= 12.0:
                    self.baseline = float(np.median(pitches))
                    if self.adaptive:
                        gazes = [item[1] for item in self.calibration]
                        self.gaze_baseline = float(np.median(gazes))
                        for p_val, g_val in self.calibration:
                            self.neutral_pitch.append(p_val)
                            self.neutral_gaze.append(g_val)
            return self.baseline, self.gaze_baseline

        used_pitch_base = self.baseline
        used_gaze_base = self.gaze_baseline
        if self.adaptive:
            dp = pitch - used_pitch_base
            dg = (look_down - used_gaze_base) if (look_down is not None and used_gaze_base is not None) else 0.0
            # Anti-poisoning gate: admit neutral/upward-settling/slow-drift frames; reject active downward excursions.
            if dp < NEUTRAL_MAX_PITCH_DELTA_DEG and dg < NEUTRAL_MAX_GAZE_DELTA:
                self.neutral_pitch.append(pitch)
                if look_down is not None:
                    self.neutral_gaze.append(look_down)
                self.baseline = float(np.median(self.neutral_pitch))
                if self.neutral_gaze:
                    self.gaze_baseline = float(np.median(self.neutral_gaze))
        return used_pitch_base, used_gaze_base

    def detect(self, time_ms: int, rgb: np.ndarray) -> Pose:
        if time_ms >= self.next_probe_ms:
            self.next_probe_ms = time_ms + 200
            gray = self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2GRAY)
            scale = min(1.0, 400 / max(gray.shape))
            if scale < 1:
                gray = self.cv2.resize(gray, (round(gray.shape[1] * scale), round(gray.shape[0] * scale)))
            boxes = self.face_probe.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(24, 24))
            self.several_faces = len(boxes) > 1
        if self.several_faces:
            if self.baseline is None:
                self.calibration.clear()
            return Pose(time_ms, None, ambiguous=True)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        result = self.model.detect_for_video(image, time_ms)
        if len(result.face_landmarks) != 1 or not result.facial_transformation_matrixes:
            if self.baseline is None:
                self.calibration.clear()
            return Pose(time_ms, None, ambiguous=len(result.face_landmarks) > 1)
        points = result.face_landmarks[0]
        matrix = result.facial_transformation_matrixes[0]
        yaw = degrees(atan2(-matrix[2, 0], hypot(matrix[0, 0], matrix[1, 0])))
        if abs(yaw) > 45 or any(not 0.01 < p.x < 0.99 or not 0.01 < p.y < 0.99 for p in points):
            if self.baseline is None:
                self.calibration.clear()
            return Pose(time_ms, None)
        # The canonical face points towards the camera (+Z); positive X rotation pitches it down.
        pitch = degrees(atan2(matrix[2, 1], matrix[2, 2]))
        look_down, blink = self._extract_gaze(result)
        used_pitch_base, used_gaze_base = self._update_calibration(pitch, look_down)
        return Pose(
            time_ms, pitch, ambiguous=False, look_down=look_down, blink=blink,
            baseline_pitch_deg=used_pitch_base, baseline_gaze_down=used_gaze_base,
        )

    def close(self) -> None:
        self.model.close()


def _pose_deltas(pose: Pose, fallback_baseline: float | None) -> tuple[float | None, float | None]:
    if pose.pitch_deg is None:
        return None, None
    p_base = pose.baseline_pitch_deg if pose.baseline_pitch_deg is not None else fallback_baseline
    dp = (pose.pitch_deg - p_base) if p_base is not None else None
    dg = (pose.look_down - pose.baseline_gaze_down) if (
        pose.look_down is not None and pose.baseline_gaze_down is not None
    ) else None
    return dp, dg


def visual_hesitation_active(
    poses, now_ms: int, fallback_baseline: float | None = None, window_ms: int = 800
) -> bool:
    """Strictly causal check: is the speaker showing active downward head/gaze withdrawal right now?"""
    recent = [p for p in poses if now_ms - window_ms <= p.time_ms <= now_ms]
    if len(recent) < 2:
        return False
    hd_streak = jnt_streak = gz_streak = 0
    for pose in recent:
        dp, dg = _pose_deltas(pose, fallback_baseline)
        if dp is None:
            hd_streak = jnt_streak = gz_streak = 0
            continue
        hd_streak = hd_streak + 1 if dp >= ADAPTIVE_HEAD_DOWN_DEG else 0
        jnt_streak = jnt_streak + 1 if (
            dp >= JOINT_HEAD_DOWN_DEG and dg is not None and dg >= JOINT_GAZE_DOWN_DELTA
        ) else 0
        gz_streak = gz_streak + 1 if (
            dg is not None and dg >= PURE_GAZE_DOWN_DELTA
            and pose.look_down is not None and pose.look_down >= PURE_GAZE_MIN_LEVEL
            and dp >= PURE_GAZE_MIN_PITCH_DELTA_DEG
        ) else 0
        if hd_streak >= 2 or jnt_streak >= 2 or gz_streak >= PURE_GAZE_MIN_FRAMES:
            return True
    return False


def _collect_event_runs(window: list[Pose], end: int, fallback_baseline: float | None,
                        predicate, min_frames: int, label: str) -> list[dict]:
    groups = []
    group = []
    for pose in window:
        dp, dg = _pose_deltas(pose, fallback_baseline)
        hit = dp is not None and predicate(pose, dp, dg)
        if group and (not hit or pose.time_ms - group[-1][0].time_ms > 150):
            if len(group) >= min_frames:
                groups.append(group)
            group = []
        if hit:
            group.append((pose, dp, dg))
    if len(group) >= min_frames:
        groups.append(group)
    events = []
    for run in groups:
        dg_vals = [item[2] for item in run if item[2] is not None]
        events.append({
            "label": label,
            "start_ms": run[0][0].time_ms,
            "end_ms": min(end, run[-1][0].time_ms + FACE_PERIOD_MS),
            "peak_pitch_delta_deg": round(max(item[1] for item in run), 1),
            "peak_gaze_down_delta": round(max(dg_vals), 3) if dg_vals else None,
        })
    return events


def _merge_down_events(events: list[dict]) -> list[dict]:
    if not events:
        return []
    priority = {"head_down": 3, "head_and_gaze_down": 2, "gaze_down": 1}
    ordered = sorted(events, key=lambda e: (e["start_ms"], -priority.get(e["label"], 0)))
    merged = [dict(ordered[0])]
    for item in ordered[1:]:
        prev = merged[-1]
        if item["start_ms"] <= prev["end_ms"] + FACE_PERIOD_MS:
            prev["end_ms"] = max(prev["end_ms"], item["end_ms"])
            if priority.get(item["label"], 0) > priority.get(prev["label"], 0):
                prev["label"] = item["label"]
            prev["peak_pitch_delta_deg"] = max(prev["peak_pitch_delta_deg"], item["peak_pitch_delta_deg"])
            if item["peak_gaze_down_delta"] is not None:
                prev["peak_gaze_down_delta"] = (
                    item["peak_gaze_down_delta"] if prev["peak_gaze_down_delta"] is None
                    else max(prev["peak_gaze_down_delta"], item["peak_gaze_down_delta"])
                )
        else:
            merged.append(dict(item))
    return merged


def head_motion(start: int, end: int, poses: tuple[Pose, ...], baseline: float | None,
                *, adaptive: bool = True) -> dict:
    window = [pose for pose in poses if start <= pose.time_ms < end]
    valid = [pose for pose in window if pose.pitch_deg is not None]
    ambiguous = sum(pose.ambiguous for pose in window)
    coverage = min(1.0, len(valid) / ceil((end - start) / FACE_PERIOD_MS))
    pose_baselines = [pose.baseline_pitch_deg for pose in valid if pose.baseline_pitch_deg is not None]
    has_baseline = bool(pose_baselines) or baseline is not None
    effective_baseline = round(float(np.median(pose_baselines)), 2) if pose_baselines else (
        round(baseline, 2) if baseline is not None else None
    )
    result = {
        "state": "unknown", "cue_kind": "unknown",
        "frames": len(window), "usable_frames": len(valid),
        "ambiguous_frames": ambiguous, "coverage": round(coverage, 2),
        "baseline_pitch_deg": effective_baseline,
        "peak_pitch_delta_deg": None, "peak_gaze_down_delta": None,
        "down_duration_ms": 0, "events": [], "reason": None,
    }
    if len(valid) < 2 or coverage < 0.60 or not has_baseline:
        result["reason"] = ("no_video_frames" if not window else
                            "multiple_faces" if ambiguous else
                            "insufficient_visible_frames" if len(valid) < 2 or coverage < 0.60 else
                            "no_stable_reference")
        return result

    deltas = [_pose_deltas(pose, baseline) for pose in valid]
    pitch_deltas = [dp for dp, _ in deltas if dp is not None]
    gaze_deltas = [dg for _, dg in deltas if dg is not None]
    result["peak_pitch_delta_deg"] = round(max(pitch_deltas), 1) if pitch_deltas else None
    result["peak_gaze_down_delta"] = round(max(gaze_deltas), 3) if gaze_deltas else None

    if not adaptive:
        raw_events = _collect_event_runs(
            window, end, baseline,
            lambda _pose, dp, _dg: dp >= LEGACY_HEAD_DOWN_DEG,
            2, "head_down",
        )
        events = [{"label": e["label"], "start_ms": e["start_ms"], "end_ms": e["end_ms"]} for e in raw_events]
    else:
        hd = _collect_event_runs(
            window, end, baseline,
            lambda _pose, dp, _dg: dp >= ADAPTIVE_HEAD_DOWN_DEG,
            2, "head_down",
        )
        joint = _collect_event_runs(
            window, end, baseline,
            lambda _pose, dp, dg: dp >= JOINT_HEAD_DOWN_DEG and dg is not None and dg >= JOINT_GAZE_DOWN_DELTA,
            2, "head_and_gaze_down",
        )
        gaze = _collect_event_runs(
            window, end, baseline,
            lambda pose, dp, dg: (
                dg is not None and dg >= PURE_GAZE_DOWN_DELTA
                and pose.look_down is not None and pose.look_down >= PURE_GAZE_MIN_LEVEL
                and dp >= PURE_GAZE_MIN_PITCH_DELTA_DEG
            ),
            PURE_GAZE_MIN_FRAMES, "gaze_down",
        )
        events = _merge_down_events(hd + joint + gaze)

    if events:
        priority = {"head_down": 3, "head_and_gaze_down": 2, "gaze_down": 1}
        result["state"] = "down"
        result["cue_kind"] = max((e["label"] for e in events), key=lambda k: priority.get(k, 0))
        result["down_duration_ms"] = sum(e["end_ms"] - e["start_ms"] for e in events)
        result["events"] = events
    else:
        result["state"] = "no_down_observed"
        result["cue_kind"] = "none"
    return result
