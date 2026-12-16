"""Streaming VAD and hesitation-aware turn boundaries for 16 kHz mono PCM."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


RATE = 16_000
HOP_MS = 20
HOP = RATE * HOP_MS // 1000
SILENCE_MS = 1_500
TIMEOUT_MS = 2_400
HESITATION_TIMEOUT_MS = 2_700
SCORE_THRESHOLD = 0.5
HESITATION_SCORE_THRESHOLD = 0.85
MIN_VOICE_DBFS = -50.0
SCORE_AUDIO_SECONDS = 8
SCORE_TAIL_MS = 200
REPORTED_PAUSE_MS = 200
AUTOMATIC_TRIGGERS = {"silence", "timeout"}
ENDPOINT_POLICIES = ("adaptive", "smart", "fixed")


def sample_us(sample: int) -> int:
    return (sample * 1_000_000 + RATE - 1) // RATE


def block_dbfs(pcm: np.ndarray) -> float:
    wave = pcm.astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(wave ** 2)))
    return float(20.0 * np.log10(max(rms, 1e-6)))


@dataclass(frozen=True)
class AudioBlock:
    start_sample: int
    pcm: np.ndarray
    source_through_us: int = 0

    @property
    def end_sample(self) -> int:
        return self.start_sample + len(self.pcm)

    @property
    def available_us(self) -> int:
        return max(self.source_through_us, sample_us(self.end_sample))

    @property
    def start_ms(self) -> int:
        return round(self.start_sample * 1000 / RATE)

    @property
    def end_ms(self) -> int:
        return round(self.end_sample * 1000 / RATE)


@dataclass(frozen=True)
class PauseCheck:
    speech_end_ms: int
    input_through_us: int
    audio_through_us: int
    probability: float
    threshold: float = SCORE_THRESHOLD
    visual_hesitation: bool = False


@dataclass(frozen=True)
class Turn:
    audio_start_ms: int
    pcm: np.ndarray
    voice: tuple[tuple[int, int], ...]
    decision_ms: int
    trigger: str
    input_through_us: int = 0
    audio_through_us: int = 0
    checks: tuple[PauseCheck, ...] = ()

    @property
    def speech_end_ms(self) -> int:
        return self.voice[-1][1]


class Endpointer:
    def __init__(self, completion_score: Callable[[np.ndarray], float] | None = None,
                 *, adaptive: bool = False) -> None:
        self.completion_score = completion_score
        self.adaptive = adaptive
        self.history = deque(maxlen=8)
        self.blocks = []
        self.voice = []
        self.onset_frames = 0
        self.voice_end_sample = 0
        self.input_through_us = 0
        self.checks = []

    def step(self, block: AudioBlock, voiced: bool, manual: bool = False,
             *, input_through_us: int | None = None, visual_hesitation: bool = False) -> Turn | None:
        self.input_through_us = block.available_us if input_through_us is None else input_through_us
        if self.input_through_us < block.available_us:
            raise ValueError("Audio block has not reached the input clock")
        if not self.blocks:
            self.history.append(block)
            self.onset_frames = self.onset_frames + 1 if voiced else 0
            if self.onset_frames < 3:
                return None
            self.blocks = list(self.history)
            first = self.blocks[-self.onset_frames]
            self.voice.append((first.start_ms, block.end_ms))
        else:
            self.blocks.append(block)
            if voiced:
                if block.start_ms <= self.voice[-1][1]:
                    self.voice[-1] = (self.voice[-1][0], block.end_ms)
                else:
                    self.voice.append((block.start_ms, block.end_ms))
        if voiced:
            self.voice_end_sample = block.end_sample
        if manual:
            return self.flush("manual")
        silence_ms = (block.end_sample - self.voice_end_sample) * 1000 / RATE
        if silence_ms < SILENCE_MS:
            return None
        if self.completion_score is None:
            return self.flush("silence")
        speech_end_ms = self.voice[-1][1]
        hesitating = self.adaptive and visual_hesitation
        threshold = HESITATION_SCORE_THRESHOLD if hesitating else SCORE_THRESHOLD
        timeout_ms = HESITATION_TIMEOUT_MS if hesitating else TIMEOUT_MS
        if not self.checks or self.checks[-1].speech_end_ms != speech_end_ms:
            end_sample = self.voice_end_sample + SCORE_TAIL_MS * RATE // 1000
            start = max(self.blocks[0].start_sample, end_sample - SCORE_AUDIO_SECONDS * RATE)
            audio, through = self._audio_window(start, end_sample)
            score = float(self.completion_score(audio))
            if not 0 <= score <= 1:
                raise ValueError("Completion model returned an invalid probability")
            self.checks.append(PauseCheck(
                speech_end_ms, self.input_through_us, through, score,
                threshold=threshold, visual_hesitation=hesitating,
            ))
            if score >= threshold:
                return self.flush("silence")
        elif self.adaptive and self.checks[-1].probability >= threshold:
            # Visual hesitation cleared after the 1.5s check; commit promptly without waiting for timeout.
            return self.flush("silence")
        if silence_ms >= timeout_ms:
            return self.flush("timeout")
        return None

    def _audio_window(self, start: int, end: int) -> tuple[np.ndarray, int]:
        chunks = [b for b in self.blocks if b.start_sample < end and start < b.end_sample]
        through = max(b.available_us for b in chunks)
        if through > self.input_through_us:
            raise RuntimeError("A model input depends on audio beyond its decision clock")
        return np.concatenate([
            b.pcm[max(0, start - b.start_sample): min(len(b.pcm), end - b.start_sample)]
            for b in chunks
        ]), through

    def flush(self, trigger: str = "eof", *, input_through_us: int | None = None) -> Turn | None:
        if not self.blocks:
            return None
        if input_through_us is not None:
            self.input_through_us = input_through_us
        first, last = self.blocks[0], self.blocks[-1]
        end = min(last.end_sample, self.voice_end_sample + 160 * RATE // 1000)
        pcm, audio_through = self._audio_window(first.start_sample, end)
        turn = Turn(first.start_ms, pcm, tuple(self.voice), (self.input_through_us + 999) // 1000,
                    trigger, self.input_through_us, audio_through, tuple(self.checks))
        self.blocks.clear()
        self.voice.clear()
        self.checks.clear()
        self.history.clear()
        self.onset_frames = 0
        return turn


class VoiceTurns:
    def __init__(self, completion_score: Callable[[np.ndarray], float] | None = None,
                 *, energy_gate_dbfs: float | None = None, adaptive: bool = False) -> None:
        import webrtcvad

        self.detector = webrtcvad.Vad(2)
        self.energy_gate_dbfs = energy_gate_dbfs
        self.endpoint = Endpointer(completion_score, adaptive=adaptive)

    def step(self, block: AudioBlock, input_through_us: int, manual: bool = False,
             *, visual_hesitation: bool = False) -> Turn | None:
        if input_through_us < block.available_us:
            raise ValueError("Audio block has not reached the input clock")
        pcm = block.pcm
        if len(pcm) < HOP:
            pcm = np.pad(pcm, (0, HOP - len(pcm)))
        voiced = self.detector.is_speech(pcm.tobytes(), RATE)
        if voiced and self.energy_gate_dbfs is not None:
            voiced = block_dbfs(pcm) >= self.energy_gate_dbfs
        return self.endpoint.step(
            block, voiced, manual, input_through_us=input_through_us,
            visual_hesitation=visual_hesitation,
        )
