"""Demux audio and video against one media clock."""

from collections.abc import Iterator
from dataclasses import dataclass
from math import ceil
import time

import av
import numpy as np

from endpoint import AudioBlock, HOP, RATE


@dataclass(frozen=True)
class Picture:
    time_ms: int
    frame: av.VideoFrame
    available_us: int

    def rgb(self) -> np.ndarray:
        scale = min(1.0, 640 / max(self.frame.width, self.frame.height))
        pixels = self.frame.to_ndarray(
            width=max(1, round(self.frame.width * scale)),
            height=max(1, round(self.frame.height * scale)),
            format="rgb24",
        )
        rotation = getattr(self.frame, "rotation", 0)
        if rotation in (90, 180, 270, -90):
            pixels = np.ascontiguousarray(np.rot90(pixels, rotation // 90))
        return pixels


class InputClock:
    """A single monotone release barrier before any signal reaches a model."""

    def __init__(self, *, paced: bool = False, until_ms: int | None = None,
                 now_ns=time.perf_counter_ns, sleep=time.sleep) -> None:
        self.paced = paced
        self.limit_us = until_ms * 1000 if until_ms is not None else None
        self.now_ns = now_ns
        self.sleep = sleep
        self.started_ns = now_ns()
        self.through_us = 0
        self.cutoff = False

    def admit(self, available_us: int) -> bool:
        through = max(self.through_us, available_us)
        if self.limit_us is not None and through > self.limit_us:
            self.cutoff = True
            return False
        if self.paced:
            deadline_ns = self.started_ns + through * 1000
            while (remaining_ns := deadline_ns - self.now_ns()) > 0:
                self.sleep(remaining_ns / 1_000_000_000)
        self.through_us = through
        return True


class PCMBlocks:
    """Keep audio sample positions stable across decode frames and small PTS rounding."""

    def __init__(self) -> None:
        self.start = None
        self.pending = np.empty(0, dtype="<i2")
        self.source_through_us = 0

    def add(self, start: int, pcm: np.ndarray, source_through_us: int = 0) -> Iterator[AudioBlock]:
        self.source_through_us = max(self.source_through_us, source_through_us)
        if self.start is None:
            self.start = start
        expected = self.start + len(self.pending)
        gap = start - expected
        # Matroska commonly rounds audio PTS to milliseconds.
        if gap > RATE // 1000:
            silence = np.zeros(HOP, dtype="<i2")
            while gap:
                fill = min(gap, HOP)
                yield from self._append(silence[:fill])
                gap -= fill
        elif gap < -RATE // 1000:
            pcm = pcm[-gap:]
        yield from self._append(pcm)

    def _append(self, pcm: np.ndarray) -> Iterator[AudioBlock]:
        self.pending = np.concatenate((self.pending, pcm))
        complete = (len(self.pending) // HOP) * HOP
        for index in range(0, complete, HOP):
            yield AudioBlock(self.start + index, self.pending[index:index + HOP], self.source_through_us)
        self.start += complete
        self.pending = self.pending[complete:]

    def flush(self) -> Iterator[AudioBlock]:
        if len(self.pending):
            yield AudioBlock(self.start, self.pending, self.source_through_us)


def read_media(source, *, video: bool = True, live: bool = False) -> Iterator[AudioBlock | Picture]:
    options = {"probesize": "32768", "analyzeduration": "100000"} if live else None
    with av.open(source, mode="r", options=options, buffer_size=4096 if live else 32768) as container:
        if not container.streams.audio:
            raise ValueError("Input has no audio stream")
        audio = container.streams.audio[0]
        streams = [audio]
        if video and container.streams.video:
            streams.append(container.streams.video[0])
        origin = (container.start_time or 0) / av.time_base
        resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
        blocks = PCMBlocks()
        next_sample = 0
        video_bucket = -1
        audio_source_through_us = 0
        video_source_through_us = 0

        def resampled(frames):
            nonlocal next_sample
            for frame in frames:
                start = round((frame.time - origin) * RATE) if frame.time is not None else next_sample
                pcm = frame.to_ndarray().reshape(-1)
                next_sample = start + len(pcm)
                yield from blocks.add(start, pcm, audio_source_through_us)

        for packet in container.demux(streams):
            if packet.stream.type == "video" and packet.pts is not None and packet.time_base is not None:
                packet_us = ceil((float(packet.pts * packet.time_base) - origin) * 1e6)
                video_source_through_us = max(video_source_through_us, packet_us)
            for frame in packet.decode():
                if isinstance(frame, av.AudioFrame):
                    start = frame.time - origin if frame.time is not None else audio_source_through_us / 1e6
                    end = start + frame.samples / frame.sample_rate
                    audio_source_through_us = max(audio_source_through_us, ceil(end * 1e6))
                    yield from resampled(resampler.resample(frame))
                elif frame.time is not None:
                    time_ms = round((frame.time - origin) * 1000)
                    bucket = time_ms // 100
                    if bucket > video_bucket:
                        video_bucket = bucket
                        frame_us = ceil((frame.time - origin) * 1e6)
                        yield Picture(time_ms, frame, max(frame_us, video_source_through_us))
        yield from resampled(resampler.resample(None))
        yield from blocks.flush()
