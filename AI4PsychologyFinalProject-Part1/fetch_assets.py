"""Fetch the project's published model weights and CH-SIMS v2.0 preview."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import shutil
import tarfile
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
SIMS_REVISION = "ff135d32adaac2c3d5b0268e88a7ce6af200f544"
SIMS_URL = (
    "https://huggingface.co/datasets/THUIAR/MMLA-Datasets/resolve/"
    f"{SIMS_REVISION}/CH-SIMSv2.0"
)
MODELS = {
    "paraformer": (
        "iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx", "v2.0.5",
        {"config.yaml": 2899, "tokens.json": 93676, "am.mvn": 11203, "model_quant.onnx": 258356009},
    ),
    "punc": (
        "iic/punc_ct-transformer_zh-cn-common-vocab272727-onnx", "v2.0.4",
        {"config.yaml": 810, "tokens.json": 4207480, "model_quant.onnx": 282674773},
    ),
}
FACE_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def copy_atomic(source, destination: Path, size: int | None = None) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            shutil.copyfileobj(source, stream, length=1024 * 1024)
            stream.close()
            if size is not None and temporary.stat().st_size != size:
                raise OSError(f"Incomplete download of {destination.name}")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def download(url: str, destination: Path, size: int | None = None) -> None:
    if destination.is_file() and (size is None or destination.stat().st_size == size):
        return
    for attempt in range(3):
        try:
            with urlopen(url, timeout=35) as source:
                copy_atomic(source, destination, size)
            print(f"Downloaded {destination.relative_to(ROOT)}", flush=True)
            return
        except OSError:
            if attempt == 2:
                raise


def fetch_models() -> None:
    jobs = [(FACE_URL, ROOT / "models" / "face_landmarker.task", 3758596)]
    for alias, (model, revision, files) in MODELS.items():
        for name, size in files.items():
            url = f"https://modelscope.cn/models/{model}/resolve/{revision}/{name}"
            jobs.append((url, ROOT / "models" / alias / name, size))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda job: download(*job), jobs))


def fetch_chsims(limit: int, preview_mib: int) -> None:
    output = ROOT / "data" / "chsims"
    labels = {}
    for split, size in {"train": 241657, "dev": 56366, "test": 93872}.items():
        path = output / f"{split}.tsv"
        download(f"{SIMS_URL}/{path.name}", path, size)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                labels[row["id"]] = {"split": split, "text": row["text"]}

    size = preview_mib * 1024 * 1024
    archive_url = f"{SIMS_URL}/Ch-simsv2_video.tar.gz?download=true&preview={size}"
    headers = {"Range": f"bytes=0-{size - 1}"}
    records = {}
    manifest = output / "downloaded.json"
    if manifest.is_file():
        for entry in json.loads(manifest.read_text())["clips"]:
            path = output / entry["media"]
            if path.is_file() and path.stat().st_size == entry.get("size_bytes", path.stat().st_size):
                records[entry["id"]] = entry

    for base in (archive_url, archive_url.replace("huggingface.co", "hf-mirror.com")):
        if len(records) >= limit:
            break
        try:
            with urlopen(Request(base, headers=headers), timeout=35) as response:
                prefix = response.headers.get("Content-Range", "")
                if response.status != 206 or not prefix.startswith(f"bytes 0-{size - 1}/"):
                    raise OSError(f"Unexpected archive range {prefix!r}")
                with tarfile.open(fileobj=response, mode="r|gz") as archive:
                    for member in archive:
                        name = Path(member.name)
                        identifier = name.stem.removeprefix("Ch-sims_")
                        if not member.isfile() or name.suffix != ".mp4" or identifier not in labels:
                            continue
                        target = output / "media" / f"{identifier}.mp4"
                        if not target.is_file() or target.stat().st_size != member.size:
                            clip = archive.extractfile(member)
                            if clip is None:
                                raise OSError(f"Could not read {member.name}")
                            with clip:
                                copy_atomic(clip, target, member.size)
                            print(f"Extracted {identifier} ({labels[identifier]['split']})", flush=True)
                        records[identifier] = {
                            "id": identifier, "archive_member": member.name,
                            "media": str(target.relative_to(output)), "size_bytes": member.size,
                            **labels[identifier],
                        }
                        if len(records) >= limit:
                            break
        except (OSError, EOFError, tarfile.ReadError, URLError) as error:
            print(f"Archive preview {type(error).__name__}; complete clips are retained.", flush=True)

    from align import write_json

    write_json(manifest, {
        "source": SIMS_URL, "archive_prefix_limit_bytes": size, "requested_clips": limit,
        "clips": list(records.values()),
    })
    if len(records) < limit:
        raise SystemExit(f"Extracted {len(records)} of {limit} clips. Increase --preview-mib to continue.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_subparsers(dest="action", required=True)
    choices.add_parser("models")
    sims = choices.add_parser("chsims")
    sims.add_argument("--limit", type=int, default=18)
    sims.add_argument("--preview-mib", type=int, default=96)
    args = parser.parse_args()
    if args.action == "models":
        fetch_models()
    elif args.limit > 0 and args.preview_mib > 0:
        fetch_chsims(args.limit, args.preview_mib)
    else:
        parser.error("The preview size and clip count must be positive")


if __name__ == "__main__":
    main()
