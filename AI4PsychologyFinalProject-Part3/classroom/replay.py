"""Verify the classroom release offline, assemble a kit, or explicitly rerun Parts 2 and 3."""
import argparse
import base64
import json
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp
from threading import Event
from zipfile import ZipFile, ZIP_DEFLATED

from part3.timed.inference import infer, validate
from part3.timed.events import quote

ROOT = Path(__file__).resolve().parent
PRIVATE = ROOT.parent / "private"
CASES = ("maria", "simone", "peer_turn")
MODEL = "gpt-6.3-astra"


def checked_cases():
    page = (ROOT / "index.html").read_text(encoding="utf-8")
    payload = page.split('<script id="data" type="application/json">', 1)[1].split("</script>", 1)[0]
    embedded = json.loads(payload)
    cases = json.loads((ROOT / "presentation.json").read_text(encoding="utf-8"))
    if [c["key"] for c in cases] != list(CASES):
        raise ValueError("案例列表不完整")
    for item, card in zip(embedded, cases, strict=True):
        name = card["key"]
        video = base64.b64decode(item.pop("video"), validate=True)
        if item != card or sha256(video).hexdigest() != card["sha"]:
            raise ValueError(f"{name} 内嵌视频或展示数据不符")
        row = json.loads((ROOT / "records" / (name + ".json")).read_text(encoding="utf-8"))
        result = row["result"]
        validate(result, row["input"])
        decision = result["decision"]
        calls = [(c["kind"], c.get("served_model")) for c in row["calls"]]
        if calls != [("part2_compact", None), ("policy", MODEL), ("reply", MODEL)]:
            raise ValueError(f"{name} 调用记录不符")
        if (decision["reply_source"] != "model" or decision["reply"] != card["reply"]
                or decision["current_text"] != card["text"] or quote(row["raw"]) != card["raw"]
                or result["packet"]["focus"]["text"] != card["focus"]
                or decision["policy"]["proposal"] != card["proposal"]
                or decision["reason"] != card["reason"]
                or {"listen": "倾听与反映", "explore": "开放式澄清"}[decision["action"]] != card["action"]):
            raise ValueError(f"{name} 记录与页面不符")
        yield name, row


def pack():
    PRIVATE.mkdir(exist_ok=True)
    dest = PRIVATE / "classroom-kit.zip"
    files = ["index.html", "presentation.json", "guide.txt", "EmoDialogCN-LICENSE.txt",
             "classroom.mp4", "demo-1.mp4", "demo-2.mp4", "demo-3.mp4"]
    files += [f"records/{name}.json" for name in CASES]
    with ZipFile(dest, "x", compression=ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(ROOT / name, name)
    print(dest)


def rerun(cases, gpu):
    from part3.openai_backend import OpenAIWorker, Part3OpenAI
    from part3.timed.qwen import ReplayWorker

    PRIVATE.mkdir(exist_ok=True)
    folder = Path(mkdtemp(dir=PRIVATE, prefix="classroom-run-"))
    print(folder)
    api = OpenAIWorker(model=MODEL, persistent=True)
    try:
        qwen = ReplayWorker(gpu)
        try:
            worker = Part3OpenAI(qwen, api)
            for name, row in cases:
                calls = []
                result = infer(worker, row["input"], row["prior"], Event(), calls)
                validate(result, row["input"])
                updated = dict(row, result=result, calls=calls)
                (folder / (name + ".json")).write_text(
                    json.dumps(updated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                print(name, result["decision"]["reply"])
        finally:
            qwen.close()
    finally:
        api.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", action="store_true", help="制作离线演示包，已有同名文件时停止")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--allow-api", action="store_true", help="授权发送三段模拟对话并产生 API 费用")
    args = parser.parse_args()
    if (args.gpu is not None) != args.allow_api or (args.pack and args.allow_api):
        parser.error("重新推理需同时提供 --gpu 和 --allow-api，不能与 --pack 合用")
    cases = list(checked_cases())
    for name, row in cases:
        d = row["result"]["decision"]
        print(name, d["strategy"], d["reply"])
    if args.pack:
        pack()
    if args.allow_api:
        rerun(cases, args.gpu)


if __name__ == "__main__":
    main()
