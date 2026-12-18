"""Benchmark Baseline (F1_43 + verbose JSON Part2 + greedy) vs Optimized (D_state + constrained slot Part2 + IntentHybrid + batched Best-of-4 + streaming TTFT) on the 11-turn live check_chain suite."""
import pickle, re, statistics, threading, time
import numpy as np
import torch
from transformers import TextIteratorStreamer
from peft import PeftModel
from safetensors.torch import load_file
from .common import Path, read, save, dumps
from .model import load, batch, score, input_device, sync_peft_devices
from .rl_env import ACTIONS, prompt as four
from .gen_base import tokenize
from .pipeline import upstream, run_turn, P1, text_record
from .official import inspect_packet, STOP, DECLINE, ASK, CORRECTION
from .loop import ACTIONS as ACT_MAP, fallback, usable, YES, NO, REJECT
from .bridge import safety, finish
from .opt_selector import state_selector_prompt, encode_512
from .opt_intent import IntentHybrid
from .opt_rerank import jaccard

COMPACT_P2_SYS = (
    "你负责中文助人对话的状态增量提取。阅读历史、上轮状态、本轮原话与视听线索。"
    "动作或停顿不能单独证明情绪；本人明确说明优先。"
    "只输出单行，严格用 | 分隔 6 项（每项不超过22字，禁止换行、禁止代码块、禁止问句）："
    "第1项：本轮已知信息类型（fact / feeling / thought / need / denial / none）；"
    "第2项：本人明确说出的核心内容摘要（若第1项为none填无）；"
    "第3项：当前关注焦点（无则填无）；"
    "第4项：一条有依据但待核实的推测（无或本人只想倾诉/商量做法时填无）；"
    "第5项：方向模式（support / explore / verify / plan / close）；"
    "第6项：下一步内部目标（简明陈述句）。"
    "规则：若本人明确说只想倾诉/拒绝建议、刚刚纠正了助人者的猜测、或仅在寒暄致谢，选 support；"
    "若本人主动请求办法或已同意商量，选 plan；若希望结束对话，选 close；"
    "若本人提到具体困扰或矛盾（如觉得自己该在某处、担心某事）但最放不下的具体卡点尚未讲清，优先选 explore（或有待核实推测时选 verify）。"
)

class InProcessBaselineWorker:
    """In-process equivalent of relay_gpu.py (F1_43 + verbose Part2 + greedy reply) on already-loaded model."""
    def __init__(self, tok, net):
        self.tok = tok
        self.net = net
        self.dev = input_device(net)
        self.digits = torch.tensor([tok.encode(n, add_special_tokens=False)[0] for n in '1234'], device=self.dev)

    @torch.inference_mode()
    def request(self, mode, **job):
        t0 = time.monotonic()
        self.net.set_adapter('F1_43')
        if mode == 'policy':
            seq = tokenize(self.tok, four(job['data']))[-224:]
            inp = batch(self.tok, [seq], self.dev)
            p = score(self.net, inp, self.digits).softmax(-1)[0].cpu().tolist()
            return {'proposal': ACTIONS[p.index(max(p))], 'probabilities': dict(zip(ACTIONS, p)),
                    'adapter': 'F1_43', 'seconds': round(time.monotonic() - t0, 3)}
        ids = tokenize(self.tok, job['messages'])
        inp = batch(self.tok, [ids], self.dev)
        with self.net.disable_adapter():
            out = self.net.generate(**inp, max_new_tokens=900 if mode == 'part2' else 110,
                                    do_sample=False, use_cache=True, pad_token_id=self.tok.pad_token_id,
                                    temperature=None, top_k=None, top_p=None)
        gen_seq = out[0, inp.input_ids.shape[1]:]
        return {'text': self.tok.decode(gen_seq, skip_special_tokens=True).strip(),
                'tokens': int(len(gen_seq)), 'seconds': round(time.monotonic() - t0, 3)}


class OptimizedPipelineEngine:
    """Fused low-latency engine: constrained 6-slot Part2 compiler + D_state(512-tok) + IntentHybrid + batched Best-of-4 + streaming TTFT."""
    def __init__(self, tok, net, intent_pipe, bias_joint=None):
        self.tok = tok
        self.net = net
        self.dev = input_device(net)
        self.digits = torch.tensor([tok.encode(n, add_special_tokens=False)[0] for n in '1234'], device=self.dev)
        self.intent = IntentHybrid(intent_pipe, threshold=0.28)
        self.bias = np.array(bias_joint if bias_joint is not None else [0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    @torch.inference_mode()
    def fast_part2_delta(self, ctx, stats):
        run = upstream()
        t0 = time.monotonic()
        refs = [k for k, v in ctx['current']['evidence'].items() if v['modality'] == 'text']
        cues = [v['detail'] for v in ctx['current']['evidence'].values() if v['modality'] != 'text']
        prev_hyps = [h for h in ctx['previous'].get('hypotheses', []) if h.get('status') == 'active']
        payload = {
            '最近对话': [m for m in ctx['history'][-4:]],
            '上轮回复': ctx.get('previous_reply'),
            '上轮焦点': (ctx['previous'].get('focus') or {}).get('text'),
            '上轮待核实推测': [h['text'] for h in prev_hyps],
            '本轮原话': ''.join(ctx['current']['evidence'][r]['detail'] for r in refs),
            '本轮视听线索': cues,
        }
        msgs = [{'role': 'system', 'content': COMPACT_P2_SYS}, {'role': 'user', 'content': dumps(payload)}]
        inp = batch(self.tok, [tokenize(self.tok, msgs)], self.dev)
        with self.net.disable_adapter():
            out = self.net.generate(**inp, max_new_tokens=84, do_sample=False, use_cache=True,
                                    pad_token_id=self.tok.pad_token_id, temperature=None, top_k=None, top_p=None)
        gen_ids = out[0, inp.input_ids.shape[1]:]
        raw_line = self.tok.decode(gen_ids, skip_special_tokens=True).strip().split('\n')[0]
        parts = [p.strip(' \t。，？?!*`"\'') for p in raw_line.replace('｜', '|').split('|')]

        # Deterministic schema-guaranteed compilation into upstream Part 2 six-field delta
        null_tokens = {'', '无', 'none', 'null', '暂无', '-'}
        kind = parts[0].lower() if len(parts) > 0 else 'none'
        if kind not in ('fact', 'feeling', 'thought', 'need', 'denial'):
            kind = 'fact'
        k_text = parts[1] if len(parts) > 1 and parts[1].lower() not in null_tokens else ''.join(ctx['current']['evidence'][r]['detail'] for r in refs)[:36]
        f_text = parts[2] if len(parts) > 2 and parts[2].lower() not in null_tokens else ''
        h_text = parts[3] if len(parts) > 3 and parts[3].lower() not in null_tokens else ''
        mode = parts[4].lower() if len(parts) > 4 else 'explore'
        if mode not in ('support', 'explore', 'verify', 'plan', 'close'):
            mode = 'explore'
        g_text = parts[5] if len(parts) > 5 and parts[5].lower() not in null_tokens else '围绕本人本轮表达继续理解具体情况'

        known = [{'kind': kind, 'text': k_text[:48], 'refs': [refs[-1]]}] if k_text else []
        focus = {'text': f_text[:42], 'refs': [refs[-1]]} if f_text else None
        hyps = []
        keep_active = []
        target = None
        if mode == 'verify':
            if h_text:
                hyps = [{'text': h_text[:48], 'refs': [refs[-1]]}]
                target = f"{ctx['current']['turn_id']}/hypotheses/1"
            elif prev_hyps:
                keep_active = [prev_hyps[0]['id']]
                target = prev_hyps[0]['id']
            else:
                mode = 'explore'
        direction = {'mode': mode, 'text': g_text[:48], 'refs': [refs[-1]]}
        if target:
            direction['target'] = target

        delta = {'known': known, 'retract': [], 'focus': focus,
                 'hypotheses': hyps, 'keep_active': keep_active, 'direction': direction}
        histories = {r: {'modality': 'text', 'detail': s} for m in ctx['history'] for r, s in m.get('segments', {}).items()}
        # Validate against exact upstream apply_update
        run.apply_update(ctx['previous'], ctx['current'], delta, history_text=histories)
        stats.append({'tokens': int(len(gen_ids)), 'seconds': round(time.monotonic() - t0, 3), 'compact_slot': True})
        return delta

    @torch.inference_mode()
    def propose_state_action(self, packet, text, rows_obs, state):
        t0 = time.monotonic()
        self.net.set_adapter('D_state')
        hist_str = [('用户：' if m['role'] == 'user' else '我：') + m['content'] for m in state.get('history', [])[-4:]]
        cues_str = '、'.join(c['detail'] for o in rows_obs for c in o['cues'])
        view = {
            'known': [[k['kind'], k['text']] for k in packet['known'][-3:]],
            'focus': (packet['focus'] or {}).get('text', ''),
            'observations': cues_str,
            'hypotheses': [h['text'] for h in packet['hypotheses'] if h['status'] == 'active'][:2],
            'direction': [packet['direction']['mode'], packet['direction']['text']],
        }
        asked_perm = state.get('action') == 'permission' or any(
            m['role'] == 'assistant' and '愿意' in m['content'] and ('商量' in m['content'] or '想想' in m['content'])
            for m in state.get('history', [])
        )
        meta = {
            'prev_action': state.get('action', 'none'),
            'asked_permission': asked_perm,
            'question_count': len(state.get('questions', [])),
        }
        ids = encode_512(self.tok, state_selector_prompt({'history': hist_str, 'text': text, 'cue': cues_str}, view, meta))
        inp = batch(self.tok, [ids], self.dev)
        lg = score(self.net, inp, self.digits).cpu().numpy()[0] + self.bias
        exp_lg = np.exp(lg - np.max(lg))
        probs = (exp_lg / np.sum(exp_lg)).tolist()
        best = int(np.argmax(probs))
        return {'proposal': ACTIONS[best], 'probabilities': dict(zip(ACTIONS, [round(x, 4) for x in probs])),
                'adapter': 'D_state', 'seconds': round(time.monotonic() - t0, 3)}

    def decide_opt(self, text, d, state, proposal, need_quotes):
        mode = d['mode']
        intent_cls, intent_p, _ = self.intent.predict_one(text)
        last = text.rstrip('。？！!？ ').split('。')[-1]
        if mode == 'close' or intent_cls == 'close' or re.search(STOP, text):
            return 'stop', '尊重本轮结束意愿。', ''
        if state.get('action') == 'permission' and (re.fullmatch(YES, text) or intent_cls == 'ask_plan'):
            return 'suggest', '本人同意一起商量，提供一个可调整的小步骤。', ''
        if intent_cls == 'greeting':
            return 'listen', '寒暄或自我介绍，先自然回应本人。', ''
        if intent_cls == 'decline_advice' or re.fullmatch(NO, text):
            return 'listen', '本人希望暂缓讨论办法或追问。', ''
        if intent_cls == 'correction' and not re.search(ASK, last):
            return 'listen', '优先回应本人刚澄清的感受或倾诉意愿。', ''
        if state.get('action') == 'suggest' and (intent_cls == 'reject_step' or re.search(REJECT, text)):
            return 'explore', '本人反馈上一步不适合，先了解原因。', '上一步哪里不适合'
        if mode == 'support' and intent_cls != 'ask_plan':
            return 'listen', '本轮以倾听为主，留出表达空间。', ''
        if mode == 'plan' or intent_cls == 'ask_plan':
            agreed = (intent_cls == 'ask_plan') or any(not re.search(DECLINE, s) and re.search(ASK, s) for s in [text, *need_quotes])
            followup = (state.get('action') == 'suggest' and intent_cls != 'decline_advice')
            if agreed or followup or proposal == 'suggest':
                return 'suggest', '已有商量意愿，结合本轮目标提出一个可修改的小步骤。', ''
            if state.get('action') == 'permission':
                return 'listen', '本人尚未同意，暂停重复征询。', ''
            return 'permission', '目标清楚，先确认是否愿意讨论做法。', '是否愿意一起商量'
        gap = d['text']
        if len(state.get('questions', [])) >= 2 or gap in state.get('questions', []):
            return 'listen', '连续追问后先停下来听，避免反复核实。', ''
        if proposal in ('listen', 'explore'):
            return (proposal, '状态感知策略与控制器一致。', '' if proposal == 'listen' else gap)
        return ('explore', '邀请本人补充具体情况。', gap)

    @torch.inference_mode()
    def generate_reply_best_of_4_and_ttft(self, action, history, text, memory, needs, focus, d, lookup, state):
        instruction = {
            'listen': '倾听。用一句自然的话回应刚刚说出的具体经历或感受，不提问，不给建议。',
            'explore': '探索。贴着对方的原话只问一个含什么、哪或怎么的开放问题。不要暗示可能答案，不提建议。',
            'suggest': '一起商量。贴合本人的请求，用“可以”或“要不要”提出一个最小的具体做法。如果请你帮写开头，直接给一个简短示例。',
        }[action]
        context = {
            '对话': history[-4:], '当前原话': text, '已知事实': memory['known_facts'],
            '本人意愿原话': needs[-2:], '当前关注': focus, '内部目标': d['text'],
            '本轮引用原话': [lookup[k]['text'] for k in d['refs'] if '#' not in k],
        }
        messages = [
            {'role': 'system', 'content': '中文课堂支持对话。' + instruction +
             '用平实、自然、像身边同学交流一样的日常口语，只输出一两句话（不超过55字）。'
             '严禁使用文学化比喻、抒情修辞或空泛意象（如“像一阵风”“拂过心上”“心里空了一块”“阴霾”“港湾”“涟漪”“心弦”等），'
             '只贴着对方实际说出的具体事情和感受回应。未确认的解释绝不能当成事实，不要揣测心理、诊断或说教。'},
            {'role': 'user', 'content': dumps(context)},
        ]
        ids = tokenize(self.tok, messages)

        # Measure real streaming Time-To-First-Token (TTFT) on greedy anti-rep stream
        inp1 = batch(self.tok, [ids], self.dev)
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        t_start = time.monotonic()
        first_tok_t = [None]
        chunks = []

        def run_gen():
            with self.net.disable_adapter():
                self.net.generate(**inp1, max_new_tokens=76, do_sample=False,
                                  repetition_penalty=1.12, no_repeat_ngram_size=4,
                                  use_cache=True, pad_token_id=self.tok.pad_token_id,
                                  streamer=streamer, temperature=None, top_k=None, top_p=None)

        th = threading.Thread(target=run_gen)
        th.start()
        for piece in streamer:
            if piece and first_tok_t[0] is None:
                first_tok_t[0] = time.monotonic() - t_start
            chunks.append(piece)
        th.join()
        greedy_cand = ''.join(chunks).strip().strip('“”"')

        # Fast parallel 3-sample batch for Best-of-4 anti-repetition reranking
        inp3 = batch(self.tok, [ids, ids, ids], self.dev)
        with self.net.disable_adapter():
            s_out = self.net.generate(**inp3, max_new_tokens=76, do_sample=True,
                                      temperature=0.72, top_p=0.92,
                                      repetition_penalty=1.15, no_repeat_ngram_size=4,
                                      use_cache=True, pad_token_id=self.tok.pad_token_id)
        sampled_cands = [s.strip().strip('“”"') for s in self.tok.batch_decode(s_out[:, inp3.input_ids.shape[1]:], skip_special_tokens=True)]
        all_cands = [greedy_cand] + sampled_cands

        prev_asst = [m['content'] for m in history if m['role'] == 'assistant']
        bad_re = re.compile(r'你(?:是因为|其实|之所以)|你在自责|你很自责|抑郁症|不用为|不必为|别难过|像一阵|拂过|心弦|港湾|阴霾|涟漪|空了一块|伤口上|阳光总会|乌云|吹散|泛起|化作|像.{1,8}一样轻')
        valid = []
        for idx, c in enumerate(all_cands):
            if usable(c, action, state) and not bad_re.search(c):
                overlap = max((jaccard(c, pa, 3) for pa in prev_asst), default=0.0)
                score_c = -2.5 * overlap + (0.05 if idx == 0 else 0.0)
                valid.append((score_c, c))
        valid.sort(key=lambda x: x[0], reverse=True)
        ttft_s = round(first_tok_t[0] or (time.monotonic() - t_start), 3)
        total_s = round(time.monotonic() - t_start, 3)
        if valid:
            return valid[0][1], 'model', ttft_s, total_s
        return None, 'template', ttft_s, total_s

    def run_turn_opt(self, record, root):
        run = upstream()
        if not isinstance(record, dict):
            record = read(record)
        raw = run.read_turn(record)
        tid = raw['turn_id']
        number = int(tid[5:])
        text = ''.join(item['detail'] for item in raw['evidence'].values() if item['modality'] == 'text')
        statefile = root / 'state.json'
        state = read(statefile) if statefile.exists() else {}
        last = root / 'turns' / f'turn-{number - 1:04d}.json'
        previous = (read(last)['part3']['reply'] or None) if number > 1 and last.exists() else None
        history = list(state.get('history', []))
        if previous:
            history.append({'role': 'assistant', 'content': previous})
        state['history'] = history

        calls = []
        if safety(text):
            out = {'action': 'safety', 'reply': finish({'current_text': text}, False)['reply'],
                   'next': 'end', 'current_text': text, 'reply_source': 'safety', 'ttft_s': 0.0}
            packet = None
        else:
            packet = run.update_turn(record, root / 'part2', previous_reply=previous,
                                     model=lambda ctx: self.fast_part2_delta(ctx, calls))
            t_txt, rows_obs, lookup, target = inspect_packet(packet, tid, raw)
            d = packet['direction']
            needs = list(dict.fromkeys(lookup[r]['text'] for fact in packet['known'] if fact['kind'] == 'need' for r in fact['refs']))
            scores = self.propose_state_action(packet, t_txt, rows_obs, state) if d['mode'] != 'close' else {}
            action, reason, gap = self.decide_opt(t_txt, d, state, scores.get('proposal'), needs)
            focus = (packet['focus'] or {}).get('text', '')
            memory = {'intent': d['mode'], 'goal': focus if d['mode'] == 'plan' else '', 'focus': focus,
                      'missing': [gap] if gap else [],
                      'known_facts': [x['text'] for x in packet['known'] if x['kind'] == 'fact'][-4:],
                      'confirmed_needs': needs, 'rejected': gap == '上一步哪里不适合',
                      'verify_id': target['id'] if target else None}
            reply = '好，我们今天先聊到这里。' if action == 'stop' else fallback(action, memory, t_txt, gap)
            source_kind = 'template'
            ttft_s = 0.0
            if action in ('listen', 'explore', 'suggest'):
                cand, src, ttft_s, _ = self.generate_reply_best_of_4_and_ttft(
                    action, history, t_txt, memory, needs, focus, d, lookup, state
                )
                if cand is not None:
                    reply, source_kind = cand, src
            out = {'session_id': root.name, 'turn_id': tid, 'current_text': t_txt, 'mode': d['mode'],
                   'action': action, 'strategy': ACT_MAP.get(action), 'policy': scores, 'reason': reason,
                   'reply': reply, 'reply_source': source_kind, 'question_target': gap,
                   'ttft_s': ttft_s, 'next': 'end' if action == 'stop' else 'part1'}

        if text:
            history.append({'role': 'user', 'content': text})
        gap = out.get('question_target')
        after = {'number': number, 'engine': 'qwen_opt', 'gpu_mode': True, 'media': record['media'],
                 'history': history, 'closed': out['next'] == 'end', 'action': out['action'],
                 'questions': state.get('questions', []) + [gap] if gap else []}
        trace = {'turn_id': tid, 'previous_reply': previous, 'part1': raw, 'part2': packet,
                 'part2_calls': calls, 'part3': out, 'state_after': after}
        save(root / 'turns' / f'{tid}.json', trace)
        save(statefile, after)
        return trace

def build_cases():
    upstream()
    from part2.demo import example_record
    base = P1 / 'results/final_v3'
    cases = {
        'quieter': [base / 'replay/speaker1_quieter/turn-0001.json'],
        'hospital': [example_record(i) for i in range(1, 6)],
        'pause': [base / 'replay/speaker1_pause_1200/turn-0001.json'],
        'no_face': [base / 'replay/speaker1_no_face/turn-0001.json'],
        'neutral': sorted((base / 'av_hesitation/exact_control_neutral_adaptive').glob('turn-*.json')),
        'stop': [text_record(1, '谢谢，我今天想先聊到这里。')],
    }
    return cases

def main():
    t_load0 = time.monotonic()
    tok, base_net = load()
    net = PeftModel.from_pretrained(base_net, '../credit_20261215a/experiment/F1_43/best', adapter_name='F1_43')
    net.load_adapter('D_state', adapter_name='D_state', is_trainable=False)
    for aname, apath in [('F1_43', Path('../credit_20261215a/experiment/F1_43/best/adapter_model.safetensors')),
                         ('D_state', Path('D_state/adapter_model.safetensors'))]:
        w = load_file(str(apath))
        with torch.no_grad():
            for k, p in net.named_parameters():
                if 'lora_' in k and ('.' + aname + '.') in k:
                    p.copy_(w[k.replace('.' + aname + '.', '.')])
    sync_peft_devices(net)
    net.eval()
    cold_load_s = round(time.monotonic() - t_load0, 3)

    with open('opt_eval/intent_model.pkl', 'rb') as f:
        intent_pipe = pickle.load(f)
    state_sel_info = read('opt_eval/state_selector.json')
    opt_engine = OptimizedPipelineEngine(tok, net, intent_pipe, bias_joint=state_sel_info.get('bias_joint_val'))
    base_worker = InProcessBaselineWorker(tok, net)

    # Warmup 1 dummy token
    _ = base_worker.request('policy', data={'history': [], 'text': '你好', 'cue': ''})

    cases = build_cases()
    import shutil
    base_dir = Path('opt_eval/chain_baseline_run')
    opt_dir = Path('opt_eval/chain_optimized_run')
    for d in (base_dir, opt_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    # 1. Run Baseline 11-turn check_chain
    base_rows = []
    for name, records in cases.items():
        for r in records:
            t0 = time.monotonic()
            tr = run_turn(r, base_dir / name, worker=base_worker)
            dt = round(time.monotonic() - t0, 3)
            out = tr['part3']
            base_rows.append({
                'case': name, 'turn': tr['turn_id'], 'mode': out.get('mode'),
                'proposal': (out.get('policy') or {}).get('proposal'),
                'action': out['action'], 'source': out['reply_source'],
                'p2_attempts': len(tr['part2_calls']),
                'p2_tokens': sum(c['tokens'] for c in tr['part2_calls']),
                'seconds': dt, 'reply': out['reply'],
            })

    # 2. Run Optimized 11-turn check_chain
    opt_rows = []
    for name, records in cases.items():
        for r in records:
            t0 = time.monotonic()
            tr = opt_engine.run_turn_opt(r, opt_dir / name)
            dt = round(time.monotonic() - t0, 3)
            out = tr['part3']
            # Verify hospital turn 4 & turn 5 & stop invariants just like check_chain.py!
            if name == 'hospital' and tr['turn_id'] == 'turn-0004':
                assert out['action'] == 'listen', f"Hospital turn 4 expected listen, got {out['action']}"
            if name == 'hospital' and tr['turn_id'] == 'turn-0005':
                assert out['action'] == 'suggest', f"Hospital turn 5 expected suggest, got {out['action']}"
            if name == 'stop':
                assert out['action'] == 'stop'
            opt_rows.append({
                'case': name, 'turn': tr['turn_id'], 'mode': out.get('mode'),
                'proposal': (out.get('policy') or {}).get('proposal'),
                'action': out['action'], 'source': out['reply_source'],
                'p2_attempts': len(tr['part2_calls']),
                'p2_tokens': sum(c['tokens'] for c in tr['part2_calls']),
                'ttft_s': out.get('ttft_s', 0.0),
                'seconds': dt, 'reply': out['reply'],
            })

    def agg(rows_list, has_ttft=False):
        secs = [r['seconds'] for r in rows_list]
        non_stop = [r for r in rows_list if r['action'] != 'stop']
        agree = [r['proposal'] == r['action'] for r in non_stop if r['proposal']]
        d = {
            'turns': len(rows_list),
            'median_turn_s': round(statistics.median(secs), 3),
            'mean_turn_s': round(statistics.mean(secs), 3),
            'p90_turn_s': round(float(np.percentile(secs, 90)), 3),
            'min_max_s': [round(min(secs), 3), round(max(secs), 3)],
            'total_p2_retries': sum(max(0, r['p2_attempts'] - 1) for r in rows_list),
            'mean_p2_tokens': round(statistics.mean(r['p2_tokens'] for r in non_stop), 1),
            'selector_controller_agreement': f"{sum(agree)}/{len(agree)} ({round(100*sum(agree)/max(1,len(agree)), 1)}%)",
            'model_reply_rate': f"{sum(r['source']=='model' for r in non_stop)}/{len(non_stop)}",
        }
        if has_ttft:
            ttfts = [r['ttft_s'] for r in non_stop if r['ttft_s'] > 0]
            d['median_streaming_ttft_s'] = round(statistics.median(ttfts), 3) if ttfts else 0.0
        return d

    report = {
        'cold_model_load_s': cold_load_s,
        'historical_ssh_per_call_median_s': 29.27,
        'persistent_worker_baseline_same_gpu': agg(base_rows, False),
        'persistent_worker_optimized_same_gpu': agg(opt_rows, True),
        'speedup_vs_historical_ssh': round(29.27 / agg(opt_rows, True)['median_turn_s'], 2),
        'speedup_vs_same_gpu_baseline': round(agg(base_rows, False)['median_turn_s'] / agg(opt_rows, True)['median_turn_s'], 2),
        'baseline_turns': base_rows,
        'optimized_turns': opt_rows,
    }
    save('opt_eval/latency_chain_benchmark.json', report)
    print('LATENCY_BENCH_DONE', dumps({
        'historical_median_s': 29.27,
        'same_gpu_baseline_median_s': report['persistent_worker_baseline_same_gpu']['median_turn_s'],
        'optimized_median_s': report['persistent_worker_optimized_same_gpu']['median_turn_s'],
        'optimized_ttft_s': report['persistent_worker_optimized_same_gpu'].get('median_streaming_ttft_s'),
        'baseline_retries': report['persistent_worker_baseline_same_gpu']['total_p2_retries'],
        'optimized_retries': report['persistent_worker_optimized_same_gpu']['total_p2_retries'],
        'baseline_agree': report['persistent_worker_baseline_same_gpu']['selector_controller_agreement'],
        'optimized_agree': report['persistent_worker_optimized_same_gpu']['selector_controller_agreement'],
    }), flush=True)

if __name__ == '__main__':
    main()
