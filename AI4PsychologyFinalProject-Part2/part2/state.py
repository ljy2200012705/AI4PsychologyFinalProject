"""第一部分的单轮输入，以及第二部分交给第三部分的对话状态。"""

from importlib import import_module
from pathlib import Path
import re


verify_turn_handoff = import_module("AI4PsychologyFinalProject-Part1.handoff").verify_turn_handoff
KNOWN_KINDS = ("fact", "thought", "feeling", "need", "denial")
DIRECTIONS = ("explore", "verify", "support", "plan", "close")
CUE_MODALITY = {"vision": "video", "pause": "audio", "prosody": "audio", "loudness": "audio"}

PROMPT = Path(__file__).with_name("prompt.txt").read_text(encoding="utf-8").strip()


def read_turn(record: dict) -> dict:
    """只传递原话和有时间依据的观察，保留没有非言语线索的短句。"""
    if record["schema_version"] != 2 or not re.fullmatch(r"turn-\d{4,}", record["turn_id"]):
        raise ValueError("需要第一部分的 v2 轮次记录")
    check = verify_turn_handoff(record)
    if not check["valid"]:
        raise ValueError("第一部分记录校验失败：" + "，".join(check["errors"]))

    evidence = {}
    seen = set()
    for clause in record["clauses"]:
        segment = clause["segment_id"]
        if segment in seen or not re.fullmatch(record["turn_id"] + r"-s\d+", segment):
            raise ValueError(f"片段编号重复或不属于本轮：{segment}")
        seen.add(segment)
        if clause["available"]["text"] and (clause["text"] or "").strip():
            evidence[segment] = {
                "modality": "text",
                "time_ms": [clause["start_ms"], clause["end_ms"]],
                "detail": clause["text"],
            }
        for cue in (clause.get("nonverbal_summary") or {}).get("evidence", []):
            key = f"{segment}#{cue['dimension']}"
            if key in evidence or cue["modality"] != CUE_MODALITY.get(cue["dimension"]):
                raise ValueError(f"无效的线索：{key}")
            evidence[key] = {
                "modality": cue["modality"],
                "time_ms": cue["time_range_ms"],
                "detail": cue["detail"],
            }
    return {
        "turn_id": record["turn_id"],
        "endpoint": record["endpoint"]["state"],
        "evidence": evidence,
    }


def turn_observations(current: dict, additions: list[dict]) -> list[dict]:
    """同一个短句只记一次。原话和每条声画线索的时间都可从 evidence 查到。"""
    by_segment = {}
    for ref, evidence in current["evidence"].items():
        if evidence["modality"] != "text":
            segment = ref.split("#")[0]
            by_segment.setdefault(segment, []).append(ref)

    feelings = {}
    for item in additions:
        if item["kind"] == "feeling":
            for ref in item["refs"]:
                if ref in current["evidence"]:
                    feelings.setdefault(ref, []).append(item["text"])

    rows = []
    for segment in sorted(by_segment.keys() | feelings.keys(), key=lambda s: int(s.rsplit("-s", 1)[1])):
        rows.append({
            "turn_id": segment.rsplit("-s", 1)[0], "segment_id": segment,
            "cue_refs": by_segment.get(segment, []),
            "reported_feelings": feelings.get(segment, []),
        })
    return rows


def for_part3(state: dict) -> dict | None:
    """对外交接五项状态。把所有引用的原话和声画线索放回对应短句。"""
    if state["status"] == "wait":
        return None
    evidence = state["evidence"]
    recorded = {row["segment_id"]: row for row in state["observations"]}
    segments = set(recorded) | {ref.split("#")[0] for ref in evidence}
    observations = []
    for segment in sorted(segments, key=lambda s: tuple(map(int, s[5:].split("-s")))):
        quote = evidence.get(segment, {})
        row = recorded.get(segment, {})
        observations.append({
            "segment_id": segment, "current": segment.startswith(state["turn_id"] + "-"),
            "text": quote.get("detail"), "time_ms": quote.get("time_ms"),
            "cues": [{"id": ref, **evidence[ref]} for ref in row.get("cue_refs", [])],
            "reported_feelings": row.get("reported_feelings", []),
        })
    return {
        "known": state["known"], "focus": state["focus"], "observations": observations,
        "hypotheses": state["hypotheses"], "direction": state["direction"],
    }


def upgrade_handoff(state: dict) -> dict:
    """只在读取早期五字段原型的存档时转换，不改写历史文件。"""
    if not state or "focus" in state:
        return state
    known = [{"kind": "fact", **item} for item in state.get("known", [])]
    known.extend({"kind": "need", **item} for item in state.get("needs", []))
    hypotheses = [{"status": "active", **item} for item in state.get("hypotheses", [])]
    evidence = state.get("evidence", {})
    previous = {"turn_id": state["turn_id"], "evidence": evidence}
    topic = next((u for u in state.get("unknowns", []) if u["text"] == state.get("clarify")), None)
    return {
        **previous, "status": state.get("status", "ready"), "known": known,
        "focus": None, "hypotheses": hypotheses, "observations": turn_observations(previous, []),
        "direction": {"mode": "explore", **topic} if topic else None,
    }


def check_fields(item, required, optional=()):
    if not isinstance(item, dict) or not set(required) <= item.keys() <= set(required).union(optional):
        raise ValueError(f"字段不符合约定，必需字段为 {', '.join(required)}")
    for field in ("text", "id", "resolves", "target"):
        if field in item and (not isinstance(item[field], str) or not item[field].strip()):
            raise ValueError(f"{field} 必须是非空文字")


def apply_update(previous: dict, current: dict, update: dict, *, history_text: dict | None = None) -> dict:
    """核验模型提出的变更，再生成交给第三部分的五项状态。"""
    previous = upgrade_handoff(previous)
    lists = ("known", "retract", "hypotheses", "keep_active")
    check_fields(update, (*lists, "focus", "direction"))
    for key in lists:
        if not isinstance(update[key], list):
            raise ValueError(f"{key} 应为列表")

    turn_id = current["turn_id"]
    evidence = {**(history_text or {}), **previous.get("evidence", {}), **current["evidence"]}
    current_text = {k for k, v in current["evidence"].items() if v["modality"] == "text"}

    def check_refs(item, *, text_only=False):
        refs = item["refs"]
        if not isinstance(refs, list) or not all(isinstance(r, str) and r in evidence for r in refs):
            raise ValueError("引用了不存在的片段或线索")
        if current_text.isdisjoint(refs):
            raise ValueError("每项更新至少需要一条本轮原话")
        if text_only and any(evidence[r]["modality"] != "text" for r in refs):
            raise ValueError("已知信息与纠正只能引用原话")

    facts = {item["id"]: item for item in previous.get("known", [])}
    pending = {item["id"]: item for item in previous.get("hypotheses", [])}
    for correction in update["retract"]:
        check_fields(correction, ("id", "refs"))
        check_refs(correction, text_only=True)
        if facts.pop(correction["id"], None) is None:
            raise ValueError("只能撤回仍然有效的已知信息")

    additions = []
    for index, item in enumerate(update["known"], 1):
        check_fields(item, ("kind", "text", "refs"), ("resolves",))
        check_refs(item, text_only=True)
        if item["kind"] not in KNOWN_KINDS:
            raise ValueError(f"未知的已知信息类型：{item['kind']}")
        fact = {"id": f"{turn_id}/known/{index}", **item}
        if "resolves" in item:
            resolved = pending.pop(item["resolves"], None)
            if resolved is None:
                raise ValueError("推测不存在或已经解决")
            fact["resolved_text"] = resolved["text"]
            fact["resolution"] = "denied" if item["kind"] == "denial" else "confirmed"
        additions.append(fact)

    # 没有被本人确认或否认的推测仍然保留，转移话题只影响活跃状态。
    active = set()
    for entry in update["keep_active"]:
        if isinstance(entry, str):
            key = entry
        else:
            check_fields(entry, ("id", "refs"))
            check_refs(entry)
            key = entry["id"]
        if key not in pending or key in active:
            raise ValueError("keep_active 只能引用未解决的旧推测，每条一次")
        active.add(key)
        if isinstance(entry, dict):
            old = pending[key]
            refs = list(dict.fromkeys(old["refs"] + entry["refs"]))
            pending[key] = {**old, "refs": refs}
    hypotheses = [
        {**item, "status": "active" if key in active else "deferred"}
        for key, item in pending.items()
    ]
    known = list(facts.values()) + additions
    seen = {item["text"].strip() for item in hypotheses}
    seen.update(item["resolved_text"].strip() for item in known if "resolved_text" in item)
    if len(update["hypotheses"]) > 2:
        raise ValueError("每轮最多新增两条有依据的推测")
    for index, item in enumerate(update["hypotheses"], 1):
        check_fields(item, ("text", "refs"))
        check_refs(item)
        if item["text"].strip() in seen:
            raise ValueError("重复提出已记录或已解决的推测")
        seen.add(item["text"].strip())
        hypotheses.append({"id": f"{turn_id}/hypotheses/{index}", "status": "active", **item})

    focus = update["focus"]
    if focus is not None:
        check_fields(focus, ("text", "refs"))
        check_refs(focus)
    direction = update["direction"]
    check_fields(direction, ("mode", "text", "refs"), ("target",))
    check_refs(direction)
    if direction["mode"] not in DIRECTIONS:
        raise ValueError("未知的会谈方向")
    if direction["text"].rstrip().endswith(("？", "?")):
        raise ValueError("方向应写内部目标，不要生成问句")
    if direction["mode"] == "verify":
        available = {item["id"] for item in hypotheses if item["status"] == "active"}
        if direction.get("target") not in available:
            raise ValueError("核实时 target 必须指向尚未解决的活跃推测")
    elif "target" in direction:
        raise ValueError("只有 verify 可以指定推测编号")

    observations = previous.get("observations", []) + turn_observations(current, additions)
    # 交接包可独立解析。保留当前发言和仍被这五项引用的历史片段。
    used = set(current["evidence"])
    for item in [*known, *hypotheses, focus, direction]:
        if item:
            used.update(item["refs"])
    for row in observations:
        used.add(row["segment_id"])
        used.update(row["cue_refs"])
    return {
        "turn_id": turn_id, "status": "ready",
        "known": known, "focus": focus, "observations": observations,
        "hypotheses": hypotheses, "direction": direction,
        "evidence": {key: value for key, value in evidence.items() if key in used},
    }
