"""Build reference manifests from publisher time labels and original waveforms."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
from scipy.signal import sosfilt
import soundfile as sf

from align import write_json
from fetch_quality_assets import LIPS_ROOT, RAMC_ROOT
from endpoint import RATE


@dataclass(frozen=True)
class Annotation:
    start_ms: int
    end_ms: int
    speaker: str
    text: str


def read_annotations(path: Path) -> list[Annotation]:
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        match = re.match(r"^\[([\d.]+),([\d.]+)\]\t([^\t]+)\t[^\t]+\t(.*)$", line)
        if match:
            start, end, speaker, text = match.groups()
            rows.append(Annotation(round(float(start) * 1000), round(float(end) * 1000),
                                   speaker, text.strip()))
    return sorted(rows, key=lambda row: row.start_ms)


def hold_pairs(rows: list[Annotation]):
    previous_end = 0
    for i, (left, right) in enumerate(zip(rows, rows[1:])):
        gap = right.start_ms - left.end_ms
        if (left.speaker != right.speaker or left.speaker == "G00000000"
                or not 320 <= gap <= 3500 or left.start_ms < previous_end
                or right.end_ms - left.start_ms > 18_000
                or min(left.end_ms - left.start_ms, right.end_ms - right.start_ms) < 480
                or any("[" in a.text or len(re.findall(r"[\u4e00-\u9fff]", a.text)) < 2
                       for a in (left, right))):
            continue
        # Reject concurrent sound labels from any third annotation.
        if any(a.start_ms < right.end_ms and a.end_ms > left.start_ms
               for j, a in enumerate(rows) if j not in (i, i + 1)):
            continue
        begin = max(0, left.start_ms - 220, rows[i - 1].end_ms if i else 0)
        end = min(right.end_ms + 220, rows[i + 2].start_ms if i + 2 < len(rows) else right.end_ms + 220)
        yield left, right, begin, end
        previous_end = right.end_ms


def prepare_ramc() -> None:
    source = json.loads((RAMC_ROOT / "sources.json").read_text(encoding="utf-8"))
    media = RAMC_ROOT / "hold_media"
    media.mkdir(exist_ok=True)
    cases = []
    for index, name in enumerate(source["recordings"], start=1):
        voice = read_annotations(RAMC_ROOT / f"{name}.txt")
        pairs = list(hold_pairs(voice))
        audio, sr = sf.read(RAMC_ROOT / f"{name}.wav", dtype="int16")
        if sr != RATE or audio.ndim != 1:
            raise ValueError(f"Expected original 16 kHz mono RAMC file: {name}")
        count = min(30, len(pairs))
        for k in range(count):
            left, right, begin, end = pairs[k * len(pairs) // count]
            key = f"ramc_{index:02d}_{k + 1:02d}"
            name_wav = media / f"{key}.wav"
            sf.write(name_wav, audio[begin * 16:end * 16], RATE, subtype="PCM_16")
            cases.append({
                "id": key, "source": name, "speaker": left.speaker, "source_start_ms": begin,
                "media": str(name_wav.relative_to(RAMC_ROOT)),
                "hold_ms": [left.end_ms - begin, right.start_ms - begin],
                "reference_text": [left.text, right.text],
            })
    if not cases:
        raise ValueError("The recordings contain no eligible same-speaker pause pairs")
    write_json(RAMC_ROOT / "holds.json", {"provenance": "MagicData-RAMC author time labels", "samples": cases})
    print(f"Built {len(cases)} unmodified waveform excerpts with labeled pauses.")


# Annex 1, ITU-R BS.1770-5, 48 kHz filter. Reference levels are windowed
# K-weighted energy, not programme-integrated gated loudness.
K_WEIGHTING = np.array([
    [1.53512485958697, -2.69169618940638, 1.19839281085285, 1, -1.69065929318241, 0.73248077421585],
    [1, -2, 1, 1, -1.99004745483398, 0.99007225036621],
])


def source_windows(audio: np.ndarray, rate: int) -> list[tuple[int, int]]:
    """Find reference blocks bounded by conspicuous valleys in the original PCM."""
    step = rate // 100
    blocks = audio[:len(audio) // step * step].reshape(-1, step)
    levels = 10 * np.log10(np.maximum(np.mean(blocks ** 2, axis=1), 1e-12))
    threshold = max(float(np.percentile(levels, 10)) + 8, float(np.percentile(levels, 95)) - 30)
    indexes = np.flatnonzero(levels >= threshold)
    runs = np.split(indexes, np.flatnonzero(np.diff(indexes) > 21) + 1)
    return [(int(part[0]) * 10, (int(part[-1]) + 1) * 10)
            for part in runs if len(part) >= 28 and part[-1] - part[0] >= 55]


def prepare_lips(root: Path = LIPS_ROOT) -> None:
    source = json.loads((root / "sources.json").read_text(encoding="utf-8"))
    cases = []
    for item in source["samples"]:
        track, rate = sf.read(root / "originals" / Path(item["audio"]).name, always_2d=True)
        if rate != 48000:
            raise ValueError(f"Unexpected native sample rate for {item['id']}: {rate}")
        audio = np.mean(track, axis=1)
        weighted = sosfilt(K_WEIGHTING, audio)
        windows = []
        previous = None
        for left, right in source_windows(audio, rate):
            interval = weighted[left * 48: right * 48]
            level = float(10 * np.log10(max(np.mean(interval ** 2), 1e-12)))
            row = {"start_ms": left, "end_ms": right, "reference_level_db": round(level, 2)}
            if previous is not None:
                change = level - previous
                row["reference_change_db"] = round(change, 2)
                if change >= 3.0:
                    row["loudness"] = "louder"
                elif change <= -3.0:
                    row["loudness"] = "quieter"
                elif abs(change) <= 1.5:
                    row["loudness"] = "similar"
            windows.append(row)
            previous = level
        cases.append(dict(item, clauses=windows, time_only=True))
    write_json(root / "loudness_reference.json", {
        "provenance": "Chinese-LiPS original WAV quiet valleys and independent K-weighted energy",
        "samples": cases,
    })
    print(f"Frozen {len(cases)} original audiovisual clips with "
          f"{sum('loudness' in w for s in cases for w in s['clauses'])} reference comparisons.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("ramc", "lips", "lips-holdout"))
    args = parser.parse_args()
    if args.part == "ramc":
        prepare_ramc()
    else:
        prepare_lips(LIPS_ROOT / "holdout" if args.part == "lips-holdout" else LIPS_ROOT)
