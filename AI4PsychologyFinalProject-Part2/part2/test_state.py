"""用固定答案验证逐轮状态、证据和交接行为。"""
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .demo import DIALOGUE, EXAMPLES, example_record
from .run import dump, load, process, update_turn
from .state import apply_update, for_part3, read_turn


class StateTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.session = self.root / "session"

    def step(self, number, *, record=None, update=None):
        path = self.root / f"turn-{number:04d}.json"
        path.write_text(dump(record or example_record(number)), encoding="utf-8")
        reply = DIALOGUE[number - 1][0]

        def model(context):
            self.assertEqual(context["previous_reply"], reply)
            if number > 1:
                self.assertEqual(context["previous"]["turn_id"], f"turn-{number - 1:04d}")
            return update if update is not None else EXAMPLES[number - 1]

        return process(path, self.session, reply, model=model)

    def test_full_history_and_old_quote_in_fifth_request(self):
        detail = "妈妈每天晚上九点都会给我打电话。"
        early_ref = "turn-0001-s03"
        history = []
        previous = {}
        for number, (reply, _) in enumerate(DIALOGUE, 1):
            record = example_record(number)
            if number == 1:
                record["clauses"].append({
                    **record["clauses"][-1], "segment_id": early_ref, "text": detail,
                    "start_ms": 6500, "end_ms": 9000,
                })
            if reply:
                history.append({"role": "assistant", "content": reply})
            path = self.root / f"turn-{number:04d}.json"
            update = deepcopy(EXAMPLES[number - 1])
            if number == 5:
                self.assertNotIn(early_ref, previous["evidence"])
                record["clauses"][1]["text"] = "又快九点了，我还在等电话。"
                refs = [early_ref, "turn-0005-s02"]
                update["known"] = []
                update["retract"] = []
                update["focus"] = {"text": "等妈妈平常九点打来的电话", "refs": refs}
                update["direction"] = {"mode": "explore", "text": "了解他此刻等电话的感受。", "refs": refs}
            path.write_text(dump(record), encoding="utf-8")
            preview = process(path, self.session, reply, prompt_only=True)
            response = {"choices": [{"message": {"content": dump(update)}}]}
            settings = {"PART2_CHAT_URL": "https://example.invalid/chat", "PART2_MODEL": "fixture"}
            with patch.dict("os.environ", settings, clear=True), patch("part2.run.urlopen") as send:
                send.return_value = BytesIO(dump(response).encode())
                state = process(path, self.session, reply)
                send.assert_called_once()
                messages = json.loads(send.call_args.args[0].data)["messages"]
            self.assertEqual(preview, messages[0]["content"] + "\n\n本轮输入\n" + messages[1]["content"])
            context = json.loads(messages[1]["content"])
            self.assertEqual(context["history"], history)
            self.assertEqual(context["current"], read_turn(record))
            for key in ("known", "focus", "observations", "hypotheses", "direction"):
                self.assertEqual(context["previous"].get(key), previous.get(key))
            segments = {c["segment_id"]: c["text"] for c in record["clauses"]}
            history.append({"role": "user", "turn_id": record["turn_id"], "segments": segments})
            previous = state
        self.assertEqual(state["evidence"][early_ref]["detail"], detail)
        self.assertEqual(state["evidence"][early_ref]["time_ms"], [6500, 9000])

    def test_history_never_skips_or_mixes_earlier_recordings(self):
        self.step(1)
        self.step(2)
        first = self.session / "turn-0001.json"
        saved = load(first)
        saved["source"]["media"] = "other"
        first.write_text(dump(saved), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "不同录音"):
            self.step(3)
        first.unlink()
        with self.assertRaisesRegex(ValueError, "缺少历史轮次"):
            self.step(3)
        self.assertFalse((self.session / "turn-0003.json").exists())

    def test_local_openai_key_is_only_sent_to_official_endpoint(self):
        key_file = self.root / "key.txt"
        key_file.write_text("test-key-only\n", encoding="utf-8")
        path = self.root / "turn-0001.json"
        path.write_text(dump(example_record(1)), encoding="utf-8")
        response = {"choices": [{"message": {"content": dump(EXAMPLES[0])}}]}
        with patch("part2.run.OPENAI_KEY_FILE", key_file), patch("part2.run.urlopen") as send:
            for name, env in [
                ("official", {}),
                ("custom", {"PART2_CHAT_URL": "https://example.invalid/chat", "PART2_MODEL": "fixture"}),
            ]:
                send.return_value = BytesIO(dump(response).encode())
                with patch.dict("os.environ", env, clear=True):
                    process(path, self.root / name)
                request = send.call_args.args[0]
                if name == "official":
                    self.assertEqual(request.full_url, "https://api.openai.com/v1/chat/completions")
                    self.assertEqual(json.loads(request.data)["model"], "gpt-5.4-mini")
                    self.assertEqual(request.get_header("Authorization"), "Bearer test-key-only")
                else:
                    self.assertIsNone(request.get_header("Authorization"))
                self.assertNotIn(b"test-key-only", request.data)
                self.assertNotIn(b"test-key-only", (self.root / name / path.name).read_bytes())

    def test_spontaneous_confirmation_denial_and_new_topic(self):
        self.step(1)
        second = self.step(2)
        self.assertEqual(second["direction"]["target"], "turn-0002/hypotheses/1")
        third = self.step(3)
        # 问的是病情，当事人主动说清了另一条推测。
        self.assertEqual(third["known"][-1]["resolves"], "turn-0002/hypotheses/2")
        self.assertEqual(third["known"][-1]["resolution"], "confirmed")
        self.assertEqual(third["hypotheses"][1]["status"], "deferred")
        self.assertEqual(third["direction"]["mode"], "explore")
        fourth = self.step(4)
        denial = next(item for item in fourth["known"] if item["kind"] == "denial")
        self.assertEqual(denial["resolution"], "denied")
        self.assertEqual(denial["refs"], ["turn-0004-s01"])
        self.assertEqual(fourth["direction"]["mode"], "support")
        self.assertNotIn(denial["resolves"], [h["id"] for h in fourth["hypotheses"]])
        fifth = self.step(5)
        self.assertIn("课程", fifth["focus"]["text"])
        self.assertIn(denial, fifth["known"])
        self.assertEqual([k["text"] for k in fifth["known"] if k["kind"] == "need"], ["想一起考虑如何补课。"])
        self.assertEqual(fifth["observations"][0], second["observations"][0])
        self.assertEqual(fifth["observations"][-1]["reported_feelings"], ["很想念妈妈。"])
        self.assertEqual(fifth["evidence"]["turn-0002-s02#pause"]["time_ms"], [15200, 16400])
        self.assertEqual(fifth, load(self.session / "turn-0005.json")["handoff"])
        self.assertEqual(fifth, self.step(5, update={}))

    def test_direct_confirmation_uses_the_actual_question(self):
        self.step(1)
        self.step(2)
        record = example_record(3)
        record["clauses"][0]["text"] = "嗯。"
        record["clauses"][1]["text"] = "半夜电话一响，我就怕是医院打来的。"
        update = {
            "known": [{"kind": "feeling", "text": "担心妈妈的病情。", "refs": ["turn-0003-s01"],
                       "resolves": "turn-0002/hypotheses/1"}],
            "retract": [], "keep_active": ["turn-0001/hypotheses/1"], "hypotheses": [],
            "focus": {"text": "夜里的电话铃声", "refs": ["turn-0003-s02"]},
            "direction": {"mode": "explore", "text": "了解夜里接电话的感受。", "refs": ["turn-0003-s02"]},
        }
        state = self.step(3, record=record, update=update)
        self.assertIn("病情", state["previous_reply"])
        self.assertEqual(state["known"][-1]["resolution"], "confirmed")
        self.assertEqual([h["status"] for h in state["hypotheses"]], ["active", "deferred"])

    def test_reject_bad_evidence_or_target_before_saving(self):
        self.step(1)
        bad = deepcopy(EXAMPLES[1])
        bad["known"][0]["refs"].append("turn-0002-s02#vision")
        invalid = [
            bad,
            {**EXAMPLES[1], "focus": {"text": "未知来源", "refs": ["turn-0002-s09"]}},
            {**EXAMPLES[1], "keep_active": ["turn-0001/hypotheses/8"]},
            {**EXAMPLES[1], "direction": {**EXAMPLES[1]["direction"], "target": "turn-0001/hypotheses/1"}},
            {**EXAMPLES[1], "retract": [{"id": "turn-0001/hypotheses/1", "refs": ["turn-0002-s01"]}]},
        ]
        for update in invalid:
            with self.assertRaises(ValueError):
                self.step(2, update=update)
            self.assertFalse((self.session / "turn-0002.json").exists())
        record = example_record(2)
        record["clauses"][1]["available"]["video"] = False
        record["clauses"][1]["head"]["state"] = "unknown"
        with self.assertRaises(ValueError):
            self.step(2, record=record)
        self.assertEqual(self.step(2)["status"], "ready")

    def test_no_reopening_resolved_hypothesis_or_negating_twice(self):
        for i in range(1, 5):
            state = self.step(i)
        current = read_turn(example_record(5))
        repeated = {"text": EXAMPLES[2]["hypotheses"][0]["text"], "refs": ["turn-0005-s01"]}
        with self.assertRaises(ValueError):
            apply_update(state, current, {**EXAMPLES[4], "hypotheses": [repeated]})
        denial = {**EXAMPLES[3]["known"][0], "refs": ["turn-0005-s01"]}
        with self.assertRaises(ValueError):
            apply_update(state, current, {**EXAMPLES[4], "known": [denial]})

    def test_wait_without_reusing_stale_direction(self):
        first = self.step(1)
        record = example_record(2)
        record["endpoint"]["state"] = "partial"
        self.assertEqual(self.step(2, record=record, update={})["status"], "wait")
        self.assertFalse((self.session / "turn-0002.json").exists())
        record["endpoint"]["state"] = "manual"
        for clause in record["clauses"]:
            clause["text"] = None
            clause["available"]["text"] = False
        silent = self.step(2, record=record, update={})
        self.assertEqual(silent["status"], "wait")
        self.assertIsNone(silent["direction"])
        self.assertEqual(first["known"], silent["known"])
        self.assertEqual(len(silent["observations"][0]["cue_refs"]), 3)

    def test_previous_prototype_keeps_explicit_needs(self):
        previous = {
            "turn_id": "turn-0001", "known": [], "hypotheses": [], "unknowns": [], "clarify": None,
            "needs": [{"id": "turn-0001/needs/1", "text": "想倾诉。", "refs": ["turn-0001-s02"]}],
            "evidence": read_turn(example_record(1))["evidence"],
        }
        state = apply_update(previous, read_turn(example_record(2)), EXAMPLES[1])
        self.assertEqual(state["known"][0]["kind"], "need")
        self.assertIn("turn-0001-s02", state["evidence"])

    def test_add_evidence_defer_and_reactivate_without_changing_old_state(self):
        first = self.step(1)
        hypothesis = first["hypotheses"][0]
        key = hypothesis["id"]
        more = {"id": key, "refs": ["turn-0002-s02", "turn-0002-s02#pause"]}
        second = apply_update(first, read_turn(example_record(2)),
                              {**EXAMPLES[1], "keep_active": [more]})
        self.assertEqual(second["hypotheses"][0]["refs"], hypothesis["refs"] + more["refs"])
        self.assertNotIn("turn-0002-s02", hypothesis["refs"])
        third = apply_update(second, read_turn(example_record(3)), EXAMPLES[2])
        self.assertEqual(third["hypotheses"][0]["status"], "deferred")
        fourth = apply_update(third, read_turn(example_record(4)),
                              {**EXAMPLES[3], "keep_active": [key]})
        self.assertEqual(fourth["hypotheses"][0], second["hypotheses"][0])
        for active in ([more, key], [{"id": key, "refs": ["turn-0001-s01"]}],
                       [{"id": key, "refs": ["turn-0002-s88"]}]):
            with self.assertRaises(ValueError):
                apply_update(first, read_turn(example_record(2)),
                             {**EXAMPLES[1], "keep_active": active})

    def test_third_party_receives_only_five_fields_with_resolvable_evidence(self):
        for i, (reply, _) in enumerate(DIALOGUE, 1):
            packet = update_turn(example_record(i), self.session, reply, model=lambda _: EXAMPLES[i-1])
            self.assertEqual(set(packet), {"known", "focus", "observations", "hypotheses", "direction"})
            rows = packet["observations"]
            self.assertEqual([r["text"] for r in rows if r["current"]], DIALOGUE[i-1][1])
            lookup = {row["segment_id"] for row in rows}
            lookup.update(c["id"] for row in rows for c in row["cues"])
            for item in packet["known"] + packet["hypotheses"] + [packet["focus"], packet["direction"]]:
                self.assertTrue(set(item["refs"]) <= lookup)
        self.assertEqual(packet["direction"]["mode"], "plan")
        observed = next(r for r in rows if r["segment_id"] == "turn-0002-s02")
        self.assertFalse(observed["current"])
        self.assertEqual(observed["time_ms"], [16400, 18000])
        self.assertEqual(observed["cues"][0]["time_ms"], [15200, 16400])
        self.assertEqual(observed["cues"][-1]["time_ms"], [16600, 17500])

    def test_wait_and_close_do_not_generate_utterances(self):
        record = example_record(1)
        record["endpoint"]["state"] = "partial"
        self.assertIsNone(update_turn(record, self.session, model=lambda _: self.fail()))
        self.assertFalse(self.session.exists())
        record["endpoint"]["state"] = "manual"
        record["clauses"][-1]["text"] = "今天就到这儿吧。"
        update = {**EXAMPLES[0], "known": [], "focus": None, "hypotheses": [],
                  "direction": {"mode": "close", "text": "结束本次交流。", "refs": ["turn-0001-s02"]}}
        for bad in ({**update, "reply": "好的。"},
                    {**update, "direction": {**update["direction"], "text": "你还想再聊聊吗？"}},
                    {**update, "direction": {**update["direction"], "technique": "倾听"}}):
            with self.assertRaises(ValueError):
                update_turn(record, self.session, model=lambda _: bad)
        packet = update_turn(record, self.session, model=lambda _: update)
        self.assertEqual(packet["direction"]["mode"], "close")
        self.assertIsNone(for_part3({"status": "wait", "reason": "no_transcript"}))

    def test_part1_recordings_keep_exact_times_and_never_call_model_on_partial(self):
        base = Path(__file__).resolve().parent.parent / "AI4PsychologyFinalProject-Part1/results/final_v3"
        paths = sorted(base.rglob("turn-*.json"))
        self.assertTrue(paths)
        for path in paths:
            record = load(path)
            def fixed(ctx):
                self.assertNotEqual(ctx["current"]["endpoint"], "partial")
                ref = next(k for k, v in ctx["current"]["evidence"].items() if v["modality"] == "text")
                return {"known": [], "hypotheses": [], "keep_active": [], "focus": None, "retract": [],
                        "direction": {"mode": "support", "text": "保留表达空间。", "refs": [ref]}}
            packet = update_turn(path, self.session / path.parent.relative_to(base), model=fixed)
            if record["endpoint"]["state"] == "partial":
                self.assertIsNone(packet)
                continue
            by_id = {r["segment_id"]: r for r in packet["observations"] if r["current"]}
            for clause in record["clauses"]:
                row = by_id[clause["segment_id"]]
                self.assertEqual(row["text"], clause["text"])
                self.assertEqual(row["time_ms"], [clause["start_ms"], clause["end_ms"]])
                self.assertEqual([(c["id"], c["detail"], c["time_ms"]) for c in row["cues"]],
                                 [(clause["segment_id"] + "#" + c["dimension"], c["detail"], c["time_range_ms"])
                                  for c in clause["nonverbal_summary"]["evidence"]])
