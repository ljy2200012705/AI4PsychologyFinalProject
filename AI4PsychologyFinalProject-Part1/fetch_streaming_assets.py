"""Download the public endpoint benchmark, demo media, and endpoint model."""

import argparse
from concurrent.futures import ThreadPoolExecutor

from fetch_assets import ROOT, download


EOT_REVISION = "ae834af9e9bddf73d1f550c190aaeb99bf31f523"
EOT_PARQUET = (
    "https://huggingface.co/datasets/livekit/eot-bench-data/resolve/"
    f"{EOT_REVISION}/data/zh/validation-00000-of-00001.parquet"
)
SMART_TURN_URL = (
    "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/"
    "f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-cpu.onnx"
)
WHISPER_MEL_URL = (
    "https://raw.githubusercontent.com/openai/whisper/"
    "c5d42560760a05584c1c79546a098287e5a771eb/whisper/assets/mel_filters.npz"
)
DEMO_URL = (
    "https://raw.githubusercontent.com/EmoDialogCN/EmoDialog/"
    "3419ab0bc154dbdd7863c839a2f2117cdbb214c7/data/videos/test.mp4"
)
ASSETS = {
    "model": [
        (SMART_TURN_URL, ROOT / "models" / "smart-turn-v3.2-cpu.onnx", 8679182),
        (WHISPER_MEL_URL, ROOT / "models" / "whisper_mel_filters.npz", 4271),
    ],
    "eot": [(EOT_PARQUET, ROOT / "data" / "eot_bench" / "zh-validation.parquet", 102795747)],
    "video": [(DEMO_URL, ROOT / "data" / "emodialogcn_demo" / "source.mp4", 88201541)],
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", nargs="+", choices=tuple(ASSETS))
    args = parser.parse_args()
    jobs = [job for group in args.asset for job in ASSETS[group]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda args: download(*args), jobs))
