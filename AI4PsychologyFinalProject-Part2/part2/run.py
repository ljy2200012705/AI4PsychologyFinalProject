"""从项目根目录执行 python3 -m part2.run --help。"""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .state import PROMPT, apply_update, for_part3, read_turn, turn_observations, upgrade_handoff


OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
OPENAI_KEY_FILE = Path(__file__).resolve().parent.parent / ".private" / "openai_api_key.txt"


def dump(data):
    return json.dumps(data, ensure_ascii=False, indent=2)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_history(session, number, source, previous_reply):
    """按发言顺序还原本轮之前的文字对话。助人者的回复随下一次求助者发言归档。"""
    history = []
    history_text = {}
    previous = {}
    for index in range(1, number):
        turn_id = f"turn-{index:04d}"
        path = session / f"{turn_id}.json"
        if not path.is_file():
            raise ValueError(f"缺少历史轮次 {turn_id}，请按顺序处理")
        saved = load(path)
        if saved.get("source") != source:
            raise ValueError(f"{turn_id} 来自不同录音，请按会话使用独立目录")
        turn = saved["current"]
        if turn["turn_id"] != turn_id or saved["handoff"]["turn_id"] != turn_id:
            raise ValueError(f"{turn_id} 的存档编号不匹配")
        if saved.get("previous_reply"):
            history.append({"role": "assistant", "content": saved["previous_reply"]})
        segments = {}
        for ref, item in turn["evidence"].items():
            if item["modality"] == "text":
                segments[ref] = item["detail"]
                history_text[ref] = item
        history.append({"role": "user", "turn_id": turn_id, "segments": segments})
        previous = saved["handoff"]
    if previous_reply:
        history.append({"role": "assistant", "content": previous_reply})
    return history, upgrade_handoff(previous), history_text


def model_input(context):
    """预览与在线请求共用一份输入。历史原话和助人者回复只在 history 中展开。"""
    previous = context["previous"].copy()
    previous.pop("previous_reply", None)
    if "evidence" in previous:
        previous["evidence"] = {
            ref: item for ref, item in previous["evidence"].items() if item["modality"] != "text"
        }
    return dump({"history": context["history"], "previous": previous, "current": context["current"]})


def call_model(context):
    """默认调用 OpenAI。项目私钥文件仅供官方接口使用。"""
    url = os.getenv("PART2_CHAT_URL") or OPENAI_CHAT_URL
    model = os.getenv("PART2_MODEL")
    key = os.getenv("PART2_API_KEY")
    if url == OPENAI_CHAT_URL:
        model = model or "gpt-5.4-mini"
        if not key and OPENAI_KEY_FILE.is_file():
            key = OPENAI_KEY_FILE.read_text(encoding="utf-8-sig").strip()
        if not key:
            raise ValueError(f"请将 OpenAI API Key 单独一行填入 {OPENAI_KEY_FILE}")
        if not key.isascii() or not key.isprintable() or " " in key:
            raise ValueError("密钥格式有误，请只粘贴单行 OpenAI API Key")
    elif not model:
        raise ValueError("自定义接口需要同时设置 PART2_MODEL")
    messages = [
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": model_input(context)},
    ]
    body = {"model": model, "messages": messages}
    if url == OPENAI_CHAT_URL:
        body["store"] = False
        if model in ("gpt-6.1-terra", "gpt-6-luna"):
            body["reasoning_effort"] = "low"
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = Request(url, data=dump(body).encode(), headers=headers)
    try:
        with urlopen(request, timeout=60) as response:
            result = json.load(response)
        return json.loads(result["choices"][0]["message"]["content"])
    except HTTPError as error:
        raise ValueError(f"模型接口返回 HTTP {error.code}") from error
    except (URLError, TimeoutError) as error:
        raise ValueError("模型接口连接失败或超时") from error
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise ValueError("模型接口未返回可解析的 JSON 内容") from error


def save_once(path, snapshot):
    """同一轮只发布一份完整记录，避免并发写入时覆盖其他结果。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent) as tmp:
        tmp.write(dump(snapshot) + "\n")
        tmp.flush()
        os.link(tmp.name, path)


def process(path: Path | dict, session: Path, previous_reply=None, *, model=call_model, prompt_only=False):
    record = path if isinstance(path, dict) else load(path)
    current = read_turn(record)
    turn_id = current["turn_id"]
    number = int(turn_id.removeprefix("turn-"))
    if number < 1:
        raise ValueError("轮次编号需要从 1 开始")
    directory = None if isinstance(path, dict) else str(path.resolve().parent)
    source = {"directory": directory, "media": record["media"]}
    history, previous, history_text = load_history(session, number, source, previous_reply)
    context = {
        "history": history, "previous": previous, "previous_reply": previous_reply, "current": current,
    }
    if prompt_only:
        return PROMPT + "\n\n本轮输入\n" + model_input(context)

    output = session / f"{turn_id}.json"
    inputs = {"source": source, "current": current, "previous_reply": previous_reply}

    def saved_result():
        saved = load(output)
        if any(saved.get(k) != v for k, v in inputs.items()):
            raise ValueError("该轮已有不同输入，请检查会话目录、轮次和上一句回复")
        return upgrade_handoff(saved["handoff"])

    if output.exists():
        return saved_result()
    if current["endpoint"] == "partial":
        return {"status": "wait", "turn_id": turn_id, "reason": "partial"}

    if any(item["modality"] == "text" for item in current["evidence"].values()):
        update = model(context)
        state = apply_update(previous, current, update, history_text=history_text)
    else:
        # 没有原话时只记录可用观察，不复用上一轮的回应方向。
        update = None
        state = {
            "turn_id": turn_id, "status": "wait", "reason": "no_transcript",
            "known": previous.get("known", []), "focus": previous.get("focus"),
            "observations": previous.get("observations", []) + turn_observations(current, []),
            "hypotheses": previous.get("hypotheses", []), "direction": None,
            "evidence": {**previous.get("evidence", {}), **current["evidence"]},
        }
    state["previous_reply"] = previous_reply
    try:
        save_once(output, {**inputs, "update": update, "handoff": state})
    except FileExistsError:
        return saved_result()
    return state


def update_turn(record: Path | dict, session: Path, previous_reply: str | None = None, *,
                model=call_model) -> dict | None:
    """输入第一部分的 JSON 对象或路径及上一句实际回复。返回五项状态，None 表示等待。"""
    return for_part3(process(record, session, previous_reply, model=model))


def main():
    parser = argparse.ArgumentParser(
        description="逐轮更新求助者状态，输出给第三部分的 JSON",
        epilog="""从课程目录运行。每个会话按编号顺序读取同一录音目录的轮次。
每轮按顺序传入双方完整文字历史、上一轮状态和当前记录。请用 --reply 提供助人者上次的实际回复。
默认使用 OpenAI gpt-5.4-mini，在项目根目录的 .private/openai_api_key.txt 中粘贴一行密钥即可。
自定义接口可设置 PART2_CHAT_URL、PART2_MODEL 和可选的 PART2_API_KEY。
手动调用时用 --prompt 生成模型输入，再用 --answer 读取该轮的 JSON 答案。
第三部分读取标准输出。发言未完或没有可用转写时输出 null，请等待，不生成回复。
known 已知信息，focus 本人关注点，observations 逐句观察，hypotheses 推测，direction 会谈方向。
按 refs 在 observations 的 segment_id 和 cues[].id 中查找原话、时间与视听线索。
相同输入会复用已存结果。换模型或重新实验时请指定新的 --session 目录。""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("record", type=Path, help="第一部分的 turn-XXXX.json")
    parser.add_argument("--session", required=True, type=Path, help="第二部分的状态目录，每段对话独立")
    parser.add_argument("--reply", help="第三部分上轮实际发给求助者的话，没有则省略")
    parser.add_argument("--full", action="store_true", help="使用旧版完整存档格式，含 status 和 evidence")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prompt", action="store_true", help="只显示发给模型的提示词和上下文")
    mode.add_argument("--answer", type=Path, help="读取已获得的模型 JSON 输出，代替联网请求")
    args = parser.parse_args()
    try:
        model = call_model if args.answer is None else lambda context: load(args.answer)
        result = process(args.record, args.session, args.reply, model=model, prompt_only=args.prompt)
        if not args.prompt and not args.full:
            result = for_part3(result)
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(str(error))
    print(result if args.prompt else dump(result))


if __name__ == "__main__":
    main()
