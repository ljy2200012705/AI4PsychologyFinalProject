"""Speech and level cues in a completed, timestamp-checked audio prefix."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.signal import sosfilt

from endpoint import HOP, HOP_MS, RATE, REPORTED_PAUSE_MS


SILERO_BLOCK = 512
LEVEL_GAP_MS = 200
LEVEL_MIN_SPAN_MS = 500
LEVEL_MIN_ACTIVE_MS = 280
LEVEL_PEAK_MARGIN_DB = 27
LEVEL_CHANGE_DB = 2.5
# ITU-R BS.1770 K weighting, transformed to 16 kHz using De Man's
# pole and zero parameters. Forward filtering starts at the turn boundary.
K_WEIGHTING_16K = np.array([
    [1.443295223490984, -1.831575381259698, 0.681658757411582,
     1.0, -1.101533769106995, 0.394912368749864],
    [1.0, -2.0, 1.0, 1.0, -1.970289528004432, 0.970510490535844],
])


class SpeechRefiner:
    def __init__(self, model: Path) -> None:
        if not model.is_file():
            raise FileNotFoundError("Run python fetch_quality_assets.py model")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        self.sample_rate = np.array(RATE, dtype=np.int64)

    def probabilities(self, pcm: np.ndarray) -> np.ndarray:
        state = np.zeros((2, 1, 128), dtype=np.float32)
        window = np.zeros((1, 64 + SILERO_BLOCK), dtype=np.float32)
        wave = pcm.astype(np.float32) / 32768
        result = np.empty((len(wave) + SILERO_BLOCK - 1) // SILERO_BLOCK, dtype=np.float32)
        for k in range(len(result)):
            frame = wave[k * SILERO_BLOCK: (k + 1) * SILERO_BLOCK]
            window[:, 64:64 + len(frame)] = frame
            window[:, 64 + len(frame):] = 0
            score, state = self.model.run(None, {"input": window, "state": state, "sr": self.sample_rate})
            result[k] = score.item()
            window[:, :64] = window[:, -64:]
        return result

    def __call__(self, turn) -> tuple[tuple[int, int], ...]:
        if not 0 < turn.audio_through_us <= turn.input_through_us:
            raise ValueError("Refinement audio is beyond the turn's admitted input")
        return speech_intervals(self.probabilities(turn.pcm), turn.audio_start_ms, len(turn.pcm))


def speech_intervals(scores: np.ndarray, start_ms: int, samples: int, *,
                     onset: float = 0.50, offset: float = 0.35,
                     min_voice_ms: int = 96) -> tuple[tuple[int, int], ...]:
    edges = []
    active = None
    final = start_ms + round(samples * 1000 / RATE)
    for index, probability in enumerate(scores):
        now = start_ms + index * 32
        if active is None and probability >= onset:
            active = now
        elif active is not None and probability < offset:
            if now - active >= min_voice_ms:
                edges.append((active, now))
            active = None
    if active is not None and final - active >= min_voice_ms:
        edges.append((active, final))
    return tuple(edges)


def resumed_pauses(voice) -> list[dict]:
    return [
        {"start_ms": left[1], "end_ms": right[0], "duration_ms": right[0] - left[1]}
        for left, right in zip(voice, voice[1:])
        if right[0] - left[1] >= REPORTED_PAUSE_MS
    ]


def frame_dbfs(pcm: np.ndarray) -> np.ndarray:
    width = len(pcm) // HOP * HOP
    wave = pcm[:width].reshape(-1, HOP).astype(np.float32) / 32768
    rms = np.sqrt(np.mean(wave ** 2, axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-6))


def robust_level(levels: np.ndarray) -> float:
    return float(np.median(levels[levels >= np.median(levels)]))


def active_level_frames(dbfs: np.ndarray, start_ms: int, voice, peak_margin_db: int) -> np.ndarray:
    midpoints = start_ms + np.arange(len(dbfs)) * HOP_MS + HOP_MS / 2
    voiced = np.zeros(len(dbfs), dtype=bool)
    for left, right in voice:
        voiced |= (midpoints >= left - 64) & (midpoints < right + 64)
    if not np.any(voiced):
        return np.empty(0, dtype=int)
    floor = max(float(np.percentile(dbfs, 10)) + 10,
                float(np.percentile(dbfs[voiced], 95)) - peak_margin_db)
    return np.flatnonzero(voiced & (dbfs >= floor))


def rms_intensity_windows(pcm: np.ndarray, start_ms: int, voice) -> list[dict]:
    """Previous short-window RMS policy for comparisons."""
    dbfs = frame_dbfs(pcm)
    indices = active_level_frames(dbfs, start_ms, voice, peak_margin_db=22)
    runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    bounds = []
    for group in runs:
        if len(group) < 2:
            continue
        left, right = int(group[0]), int(group[-1]) + 1
        if bounds and (left - bounds[-1][1]) * HOP_MS < 100:
            bounds[-1] = (bounds[-1][0], right)
        else:
            bounds.append((left, right))
    merged = []
    for left, right in bounds:
        if merged:
            previous_start, previous_end = merged[-1]
            gap_ms = (left - previous_end) * HOP_MS
            short_ms = min(right - left, previous_end - previous_start) * HOP_MS
            if gap_ms <= 180 and short_ms < 360:
                merged[-1] = (previous_start, right)
                continue
        merged.append((left, right))
    usable = [(left, right) for left, right in merged if (right - left) * HOP_MS >= 240]
    return describe_levels(dbfs, start_ms, usable)


def intensity_windows(pcm: np.ndarray, start_ms: int, voice) -> list[dict]:
    """Compare adjacent speech groups on the frozen audio buffer."""
    dbfs = frame_dbfs(pcm)
    indices = active_level_frames(dbfs, start_ms, voice, LEVEL_PEAK_MARGIN_DB)
    splits = np.flatnonzero((np.diff(indices) - 1) * HOP_MS >= LEVEL_GAP_MS) + 1
    bounds = [
        (int(group[0]), int(group[-1]) + 1)
        for group in np.split(indices, splits)
        if len(group) * HOP_MS >= LEVEL_MIN_ACTIVE_MS
        and (group[-1] + 1 - group[0]) * HOP_MS >= LEVEL_MIN_SPAN_MS
    ]
    if not bounds:
        return []
    weighted = sosfilt(K_WEIGHTING_16K, pcm.astype(np.float64) / 32768)
    return describe_levels(dbfs, start_ms, bounds, weighted)


def describe_levels(dbfs, start_ms, bounds, weighted=None) -> list[dict]:
    windows = []
    previous = None
    for left, right in bounds:
        rms_dbfs = robust_level(dbfs[left:right])
        window = {"start_ms": start_ms + left * HOP_MS, "end_ms": start_ms + right * HOP_MS,
                  "rms_dbfs": round(rms_dbfs, 2)}
        level = rms_dbfs
        if weighted is not None:
            energy = np.mean(weighted[left * HOP:right * HOP] ** 2)
            level = float(10 * np.log10(max(energy, 1e-12)))
            window["k_weighted_dbfs"] = round(level, 2)
        delta = level - previous if previous is not None else None
        trend = "unknown"
        if delta is not None:
            trend = "louder" if delta >= LEVEL_CHANGE_DB else "quieter" if delta <= -LEVEL_CHANGE_DB else "similar"
        window.update({
            "compared_to_ms": [windows[-1]["start_ms"], windows[-1]["end_ms"]] if windows else None,
            "change_db": round(delta, 2) if delta is not None else None,
            "trend": trend,
        })
        windows.append(window)
        previous = level
    return windows
