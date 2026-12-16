"""CPU Smart Turn v3.2 on the already-delivered tail of the current turn."""

from pathlib import Path

import numpy as np
import onnxruntime as ort

from endpoint import RATE, SCORE_AUDIO_SECONDS


class SmartTurn:
    def __init__(self, directory: Path, threads: int = 1) -> None:
        model = directory / "smart-turn-v3.2-cpu.onnx"
        filters = directory / "whisper_mel_filters.npz"
        if not model.is_file() or not filters.is_file():
            raise FileNotFoundError("Run python fetch_streaming_assets.py model")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        with np.load(filters, allow_pickle=False) as banks:
            self.mel = banks["mel_80"]
        self.window = np.hanning(401)[:-1].astype(np.float32)

    def features(self, pcm: np.ndarray) -> np.ndarray:
        size = SCORE_AUDIO_SECONDS * RATE
        audio = pcm[-size:].astype(np.float32) / 32768
        audio = np.pad(audio, (size - len(audio), 0))
        audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
        padded = np.pad(audio, (200, 200), mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(padded, 400)[::160][:-1]
        spectrum = np.fft.rfft(frames * self.window, axis=1).astype(np.complex64)
        power = spectrum.real ** 2 + spectrum.imag ** 2
        energies = np.einsum("mf,tf->mt", self.mel, power)
        log_mel = np.log10(np.maximum(energies, 1e-10))
        log_mel = np.maximum(log_mel, log_mel.max() - 8)
        return ((log_mel + 4) / 4)[None].astype(np.float32)

    def __call__(self, pcm: np.ndarray) -> float:
        return float(self.session.run(None, {self.input_name: self.features(pcm)})[0].item())
