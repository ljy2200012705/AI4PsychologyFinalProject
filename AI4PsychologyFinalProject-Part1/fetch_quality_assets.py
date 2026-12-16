"""Fetch selected genuine Mandarin recordings for cue verification."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from io import BytesIO
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

from align import ROOT, ffmpeg_binary, write_json
from dataset_ranges import RemoteZipFile
from fetch_assets import copy_atomic, download


SILERO_FILE = ROOT / "models" / "silero-vad-v6.2.1.onnx"
SILERO_URL = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/"
    "v6.2.1/src/silero_vad/data/silero_vad.onnx"
)
RAMC_ROOT = ROOT / "data" / "magicdata_ramc"
RAMC_URL = (
    "https://modelscope.cn/api/v1/datasets/MagicData/A_CHINESE_CONVERSATIONAL_SPEECH_CORPUS/repo"
    "?Revision=127cb02b3a23935e0aab5e8e9dec70c20cc329b9&FilePath=A_CHINESE_CONVERSATIONAL_SPEECH_CORPUS.zip"
)
RAMC_SIZE = 657724676
RAMC_SUFFIXES = ("1428", "1434", "1447", "1449", "1458", "1463")
LIPS_ROOT = ROOT / "data" / "chinese_lips"
LIPS_BASE = "https://huggingface.co/datasets/BAAI/Chinese-LiPS/resolve/db96948538811029011eee44602438a26710ecd9"
LIPS_URL = f"{LIPS_BASE}/test.zip?download=true"
LIPS_SIZE = 8445567915


def fetch_members(url: str, size: int, members: list[tuple[str, Path]]) -> None:
    def fetch(cases):
        with RemoteZipFile(url, size) as stream, ZipFile(stream) as archive:
            for name, target in cases:
                info = archive.getinfo(name)
                if target.is_file() and target.stat().st_size == info.file_size:
                    continue
                copy_atomic(BytesIO(archive.read(info)), target, info.file_size)
                print("Extracted", target.relative_to(ROOT), flush=True)

    workers = min(6, len(members))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(fetch, (members[i::workers] for i in range(workers))))


def fetch_ramc() -> None:
    stems = [f"CTS-CN-F2F-2019-11-15-{suffix}" for suffix in RAMC_SUFFIXES]
    members = [
        (f"A_CHINESE_CONVERSATIONAL_SPEECH_CORPUS/{stem}.{ext}", RAMC_ROOT / f"{stem}.{ext}")
        for stem in stems for ext in ("txt", "wav")
    ]
    fetch_members(RAMC_URL, RAMC_SIZE, members)
    write_json(RAMC_ROOT / "sources.json", {"archive": RAMC_URL, "recordings": stems})


def fetch_lips(holdout: bool = False) -> None:
    download(f"{LIPS_BASE}/meta_test.csv?download=true", LIPS_ROOT / "meta_test.csv", 1102537)
    excluded = set()
    root = LIPS_ROOT
    if holdout:
        development = json.loads((LIPS_ROOT / "sources.json").read_text(encoding="utf-8"))
        excluded = {sample["speaker"] for sample in development["samples"]}
        root = LIPS_ROOT / "holdout"
    with RemoteZipFile(LIPS_URL, LIPS_SIZE) as stream, ZipFile(stream) as archive:
        sizes = {info.filename: info.file_size for info in archive.infolist()}
    groups = defaultdict(list)
    with (LIPS_ROOT / "meta_test.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            audio = "test/" + row["WAV"].split("/", 1)[-1]
            frame = "test/" + row["FACE"].split("/", 1)[-1]
            if frame not in sizes or not 8 * 192000 <= sizes.get(audio, 0) <= 17 * 192000:
                continue
            speaker = row["ID"].split("_", 1)[0]
            if speaker in excluded:
                continue
            groups[speaker].append({
                "id": row["ID"], "speaker": speaker, "audio": audio, "face": frame,
                "reference_text": row["TEXT"],
            })
    groups = [sorted(group, key=lambda row: row["id"]) for _, group in
              sorted(groups.items()) if len(group) >= 4]
    if len(groups) < 6:
        raise ValueError("Expected at least six speakers in the Chinese-LiPS test archive")
    selected = groups if holdout else [groups[i * len(groups) // 6] for i in range(6)]
    cases = [group[len(group) * j // 4] for group in selected for j in range(4)]
    media = root / "media"
    for sample in cases:
        sample["media"] = f"media/{sample['id']}.mp4"
    manifest = {"archive": LIPS_URL, "samples": cases}
    if holdout:
        manifest["excluded_speakers"] = sorted(excluded)
        write_json(root / "sources.json", manifest)
    members = [(sample[field], root / "originals" / Path(sample[field]).name)
               for sample in cases for field in ("audio", "face")]
    fetch_members(LIPS_URL, LIPS_SIZE, members)
    media.mkdir(exist_ok=True)
    for sample in cases:
        target = root / sample["media"]
        audio = root / "originals" / Path(sample["audio"]).name
        frame = root / "originals" / Path(sample["face"]).name
        if not target.is_file():
            temporary = target.with_suffix(".partial.mp4")
            try:
                subprocess.run([
                    ffmpeg_binary(), "-nostdin", "-y", "-loglevel", "error",
                    "-i", str(frame), "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "aac", "-ar", "16000", "-ac", "1",
                    "-shortest", "-movflags", "+faststart", str(temporary),
                ], check=True)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
    write_json(root / "sources.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", choices=("model", "ramc", "lips", "lips-holdout"))
    args = parser.parse_args()
    if args.asset == "model":
        download(SILERO_URL, SILERO_FILE, 2327524)
    elif args.asset == "ramc":
        fetch_ramc()
    else:
        fetch_lips(holdout=args.asset == "lips-holdout")
