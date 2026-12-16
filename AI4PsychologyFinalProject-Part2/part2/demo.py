"""以“妈妈住院”为例，演示五项状态的逐轮更新。"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from .run import call_model, dump, process
from .state import for_part3


# 固定的求助者发言与助人者实际回复。后两轮是为测试纠正和转移话题补写的情境。
DIALOGUE = [
    (None, ["我妈住院两周了。", "我夜里总醒，想找个人说说。"]),
    ("我在听，你愿意接着说说吗？", ["她叫我好好上课，可我总觉得……", "我该在医院。"]),
    ("听起来，你很担心她现在的病情，是吗？", ["她好多了。", "我难受的是，她住院那天我没回去。"]),
    ("那天没能回去的事，你还想再说说吗？", ["我没有因为那天没回去而自责。", "我就是想她了。"]),
    ("嗯，你很想她。", ["先不聊这个了。", "能陪我想想这几天落下的课怎么补吗？"]),
]

# 离线演示用的人工增量，只交给状态更新程序。--live 仅向模型发送当时已发生的对话。
EXAMPLES = [
    {
        "known": [
            {"kind": "fact", "text": "妈妈住院两周了。", "refs": ["turn-0001-s01"]},
            {"kind": "fact", "text": "夜里总醒。", "refs": ["turn-0001-s02"]},
            {"kind": "need", "text": "想找个人说说。", "refs": ["turn-0001-s02"]},
        ],
        "focus": {"text": "妈妈住院以来的近况和夜里总醒的事", "refs": ["turn-0001-s01", "turn-0001-s02"]},
        "hypotheses": [{"text": "夜里总醒可能与妈妈住院有关。", "refs": ["turn-0001-s01", "turn-0001-s02"]}],
        "keep_active": [], "retract": [],
        "direction": {"mode": "support", "text": "给他时间讲最近的经历。", "refs": ["turn-0001-s02"]},
    },
    {
        "known": [
            {"kind": "fact", "text": "妈妈让他好好上课。", "refs": ["turn-0002-s01"]},
            {"kind": "thought", "text": "觉得自己应该在医院。", "refs": ["turn-0002-s02"]},
        ],
        "focus": {"text": "妈妈让他上课，自己却觉得应该在医院。", "refs": ["turn-0002-s01", "turn-0002-s02"]},
        "hypotheses": [
            {"text": "可能担心妈妈目前的病情。", "refs": ["turn-0001-s01", "turn-0002-s02"]},
            {"text": "可能为没能陪在妈妈身边而难受。", "refs": ["turn-0002-s01", "turn-0002-s02"]},
        ],
        "keep_active": [], "retract": [],
        "direction": {
            "mode": "verify", "target": "turn-0002/hypotheses/1",
            "text": "核对他说应该在医院时，最放不下的是否是妈妈的病情。",
            "refs": ["turn-0002-s02", "turn-0002-s02#pause", "turn-0002-s02#vision"],
        },
    },
    {
        "known": [
            {"kind": "fact", "text": "妈妈的病情已好转。", "refs": ["turn-0003-s01"]},
            {"kind": "fact", "text": "妈妈住院当天他没回去。", "refs": ["turn-0003-s02"]},
            {"kind": "feeling", "text": "为住院那天没能回去而难受。", "refs": ["turn-0003-s02"],
             "resolves": "turn-0002/hypotheses/2"},
        ],
        "focus": {"text": "妈妈住院当天没能回去", "refs": ["turn-0003-s02"]},
        "hypotheses": [
            {"text": "可能为当天没回去而自责。", "refs": ["turn-0002-s02", "turn-0003-s02"]},
        ],
        "keep_active": [], "retract": [],
        "direction": {"mode": "explore", "text": "了解那天没能回去对他的意义。", "refs": ["turn-0003-s02"]},
    },
    {
        "known": [
            {"kind": "denial", "text": "本人表示没有因为那天没回去而自责。", "refs": ["turn-0004-s01"],
             "resolves": "turn-0003/hypotheses/1"},
            {"kind": "feeling", "text": "很想念妈妈。", "refs": ["turn-0004-s02"]},
        ],
        "focus": {"text": "对妈妈的想念", "refs": ["turn-0004-s02"]},
        "hypotheses": [], "keep_active": [], "retract": [],
        "direction": {"mode": "support", "text": "给他空间表达想念，暂缓追问睡眠。", "refs": ["turn-0004-s02"]},
    },
    {
        "known": [{"kind": "need", "text": "想一起考虑如何补课。", "refs": ["turn-0005-s02"]}],
        "retract": [{"id": "turn-0001/known/3", "refs": ["turn-0005-s01", "turn-0005-s02"]}],
        "focus": {"text": "落下的课程", "refs": ["turn-0005-s02"]},
        "hypotheses": [], "keep_active": [],
        "direction": {"mode": "plan", "text": "明确目前最想补上的课程。", "refs": ["turn-0005-s02"]},
    },
]


def example_record(number):
    """模拟第一部分的 v2 JSON。时间以毫秒为单位，第二轮复现开题中的 1.2 秒停顿。"""
    turn_id = f"turn-{number:04d}"
    offset = (number - 1) * 12000
    clauses = []
    for index, text in enumerate(DIALOGUE[number - 1][1]):
        segment = f"{turn_id}-s{index + 1:02d}"
        has_cues = number == 2 and index == 1
        start = offset + (4400 if has_cues else index * 3200)
        end = offset + (6000 if has_cues else (index + 1) * 3200)
        cues = []
        if has_cues:
            for modality, dimension, begin, finish, detail in [
                ("audio", "pause", 3200, 4400, "句前停顿 1200 ms"),
                ("audio", "loudness", 4400, 6000, "声音变轻"),
                ("video", "vision", 4600, 5500, "头部短暂下移"),
            ]:
                cues.append({
                    "segment_id": segment, "modality": modality, "dimension": dimension,
                    "time_range_ms": [offset + begin, offset + finish], "detail": detail, "available": True,
                })
        clauses.append({
            "segment_id": segment, "text": text, "start_ms": start, "end_ms": end,
            "available": {"text": True, "audio": True, "video": has_cues},
            "head": {"state": "down" if has_cues else "unknown"},
            "nonverbal_summary": {"evidence": cues},
        })
    return {
        "schema_version": 2, "media": "simulated", "turn_id": turn_id,
        "endpoint": {"state": "manual"}, "clauses": clauses,
    }


def show_state(state):
    print("  已知信息　" + " ".join(item["text"] for item in state["known"]))
    print("  当前关注　" + (state["focus"]["text"] if state["focus"] else "尚不明确"))
    for row in state["observations"]:
        if row["turn_id"] == state["turn_id"]:
            details = [state["evidence"][ref]["detail"] for ref in row["cue_refs"]]
            quote = state["evidence"][row["segment_id"]]["detail"]
            print(f"  说到“{quote}”时　" + "、".join(details + row["reported_feelings"]))
    for item in state["hypotheses"]:
        label = "待核实" if item["status"] == "active" else "暂存"
        print(f"  {label}　{item['text']}")
    print("  会谈方向　" + state["direction"]["text"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="将模拟对话逐轮发给配置的模型")
    parser.add_argument("--output", type=Path, help="用新目录保留模拟输入、内部状态和给第三部分的五字段 JSON")
    args = parser.parse_args()
    print("模拟对话，使用" + ("模型接口" if args.live else "人工编写的状态更新样例"))
    with TemporaryDirectory() as directory:
        root = args.output or Path(directory)
        if args.output:
            root.mkdir(parents=True, exist_ok=False)
        source = root / "input"
        source.mkdir()
        target = root / "part3"
        target.mkdir()
        for number, (reply, utterance) in enumerate(DIALOGUE, 1):
            path = source / f"turn-{number:04d}.json"
            path.write_text(dump(example_record(number)), encoding="utf-8")
            if reply:
                print(f"\n助人者　{reply}")
            print(f"第 {number} 轮　" + "".join(utterance))
            model = call_model if args.live else lambda context: EXAMPLES[number - 1]
            state = process(path, root / "session", reply, model=model)
            (target / path.name).write_text(dump(for_part3(state)) + "\n", encoding="utf-8")
            show_state(state)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
