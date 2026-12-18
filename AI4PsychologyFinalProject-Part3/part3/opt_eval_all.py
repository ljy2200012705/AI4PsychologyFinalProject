"""Full evaluation of E_opt, F_opt, F_opt_rerank, D_state across Sim-80, FreeForm14B-180 (with Bootstrap 95% CIs), Post-Permission Stress Test, MESC-239, and 14B Blind Judge."""
import os, re
from collections import Counter
from statistics import mean
import numpy as np
import torch
from peft import PeftModel
from safetensors.torch import load_file
from .common import Path, rows, save, read, dumps
from .model import load, batch, score, input_device, sync_peft_devices
from .rl_env import ACTIONS, TEST, CUES, from_public
from .gen_base import chat, tokenize, infer
from .gen_grpo import returns, LIMIT
from .gen_reward import parse_reply, score_batch
from .gen_eval import EXPECTED, THREE, summarise
from .gen_public_eval import metrics as mesc_metrics
from .gen_blind import JUDGE as BLIND_JUDGE
from .opt_selector import infer_meta_from_history, state_selector_prompt, encode_512
from .opt_gen_train import policy_prompt_opt
from .opt_reward import symmetric_penalties
from .opt_rerank import candidate_score
from .opt_calibrate import macro_f1_np

def load_peft(net, name, path):
    file = Path(path) / 'adapter_model.safetensors'
    if not isinstance(net, PeftModel):
        net = PeftModel.from_pretrained(net, str(path), adapter_name=name)
    elif name not in net.peft_config:
        net.load_adapter(str(path), adapter_name=name, is_trainable=False)
    w = load_file(str(file))
    with torch.no_grad():
        for k, p in net.named_parameters():
            if 'lora_' in k and ('.' + name + '.') in k:
                p.copy_(w[k.replace('.' + name + '.', '.')])
    sync_peft_devices(net)
    net.set_adapter(name)
    net.eval()
    return net

def bootstrap_ci(values, n_boot=5000, seed=29):
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(arr)
    means = np.array([np.mean(arr[rng.integers(0, n, size=n)]) for _ in range(n_boot)])
    return {
        'mean': round(float(np.mean(arr)), 4),
        'ci95': [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)],
    }

def bootstrap_f1_ci(y_true, y_pred, classes, n_boot=5000, seed=29):
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(yt)
    vals = np.array([macro_f1_np(yt[idx], yp[idx], classes) for idx in (rng.integers(0, n, size=n) for _ in range(n_boot))])
    return {
        'f1': round(macro_f1_np(yt, yp, classes), 4),
        'ci95': [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)],
    }

@torch.no_grad()
def gen_predict(net, tok, roots, is_opt=True, use_rerank=False, n_samples=3):
    dev = input_device(net)
    msgs = [policy_prompt_opt(r['x'], r['p2']['view'], {
        'prev_action': r.get('prev_action', infer_meta_from_history(r['x'])['prev_action']),
        'asked_permission': r.get('asked_permission', infer_meta_from_history(r['x'])['asked_permission']),
        'question_count': r.get('question_count', infer_meta_from_history(r['x'])['question_count']),
    }) if is_opt else [dict(role='system', content=__import__('part3.gen_state', fromlist=['POLICY']).POLICY),
                       dict(role='user', content=dumps(dict(history=r['x']['history'][-4:], text=r['x']['text'], part2=r['p2']['view'])))]
            for r in roots]
    if not use_rerank:
        ss = infer(net, tok, msgs, LIMIT, base=False, bs=16)
        return [dict(**parse_reply(s), raw=s) for s in ss]

    ids = [tokenize(tok, m) for m in msgs]
    chosen = []
    bs = 10
    for j in range(0, len(ids), bs):
        sub_ids, sub_roots = ids[j:j + bs], roots[j:j + bs]
        inp = batch(tok, sub_ids, dev)
        g_out = net.generate(**inp, max_new_tokens=LIMIT, do_sample=False,
                             repetition_penalty=1.12, no_repeat_ngram_size=4,
                             pad_token_id=tok.pad_token_id, use_cache=True,
                             temperature=None, top_k=None, top_p=None)
        g_texts = tok.batch_decode(g_out[:, inp.input_ids.shape[1]:], skip_special_tokens=True)
        rep_ids = [seq for seq in sub_ids for _ in range(n_samples)]
        s_inp = batch(tok, rep_ids, dev)
        s_out = net.generate(**s_inp, max_new_tokens=LIMIT, do_sample=True,
                             temperature=0.75, top_p=0.92, repetition_penalty=1.15, no_repeat_ngram_size=4,
                             pad_token_id=tok.pad_token_id, use_cache=True)
        s_texts = tok.batch_decode(s_out[:, s_inp.input_ids.shape[1]:], skip_special_tokens=True)
        for k, r in enumerate(sub_roots):
            raws = [g_texts[k].strip()] + [s_texts[k * n_samples + m].strip() for m in range(n_samples)]
            cands = [dict(**parse_reply(raw), raw=raw) for raw in raws]
            g_act = cands[0]['action']
            scored = [(candidate_score(r, c) + (0.05 if idx == 0 else 0.0) - (3.0 if r.get('round', 1) == 1 and g_act != 'invalid' and c['action'] != g_act else 0.0), -idx, c) for idx, c in enumerate(cands)]
            scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
            chosen.append(scored[0][2])
    return chosen

def eval_sim80_two_turn(net, tok, arm_name, is_opt=True, use_rerank=False):
    cases = [dict(r, round=1, **infer_meta_from_history(r['x'])) for r in rows('data/rl_test.jsonl')]
    records = [dict(id=r['id'], topic=r['private']['topic'], mode=r['private']['mode'],
                    preference=r['private']['preference'], turns=[]) for r in cases]
    idx, cur = list(range(len(cases))), cases
    for turn in (1, 2):
        if not idx:
            break
        outs = gen_predict(net, tok, cur, is_opt=is_opt, use_rerank=use_rerank)
        # Use original score_batch so return_mean & penalties are 100% apples-to-apples with dialog_20261217a!
        rated, following = score_batch(net, tok, cur, [{k: c[k] for k in ('action', 'reply')} for c in outs], advance=turn == 1)
        for i, r, c, v in zip(idx, cur, outs, rated, strict=True):
            sym_p = symmetric_penalties(r, {'action': v['action'], 'reply': v['reply']})
            records[i]['turns'].append(dict(x=r['x'], view=r['p2']['view'], raw=c['raw'], sym_penalties=sym_p, **v))
        nxt_idx, nxt_cur = [], []
        for i, r_prev, o_prev, n in zip(idx, cur, outs, following):
            if n is not None:
                n['asked_permission'] = bool(r_prev.get('asked_permission', False) or o_prev['action'] == 'permission')
                n['question_count'] = int(r_prev.get('question_count', 0) + (1 if o_prev['action'] in ('explore', 'permission') else 0))
                nxt_idx.append(i)
                nxt_cur.append(n)
        idx, cur = nxt_idx, nxt_cur
    for rec in records:
        rec['return'] = round(returns(rec['turns']), 6)
    summary = summarise(records)
    # Count symmetric delay & redundant_permission occurrences across all turns
    sym_counts = Counter(p for rec in records for t in rec['turns'] for p in t['sym_penalties'])
    summary['symmetric_penalties'] = dict(sym_counts)
    summary['return_ci95'] = bootstrap_ci([rec['return'] for rec in records])['ci95']
    y_true = [ACTIONS.index(EXPECTED[rec['mode']]) for rec in records]
    y_pred = [ACTIONS.index(rec['turns'][0]['action']) if rec['turns'][0]['action'] in ACTIONS else 4 for rec in records]
    summary['first_acc_ci95'] = bootstrap_ci([int(a == b) for a, b in zip(y_true, y_pred)])['ci95']
    summary['first_f1_ci95'] = bootstrap_f1_ci(y_true, y_pred, [0, 1, 2, 3])['ci95']
    Path(f'opt_eval/{arm_name}').mkdir(parents=True, exist_ok=True)
    save(f'opt_eval/{arm_name}/predictions.jsonl', records)
    save(f'opt_eval/{arm_name}/summary.json', summary)
    return records, summary

def build_excessive_permission_suite():
    """21 realistic multi-turn stress cases where user agrees after permission or asks for a step while Part2 state is realistic/imperfect (explore/verify)."""
    suite = [{
        'id': 'hospital-turn-5',
        'x': {
            'history': [
                '用户：妈妈住院两周了，我总觉得我该在医院。',
                '我：说到“我该在医院”，你最放不下的是哪件事？',
                '用户：其实是昨晚那通没接到的电话，我想先给妈妈发条消息，但手机在爸爸那儿。',
                '我：那你愿意我们一起想想怎么给爸爸打这个电话吗？',
            ],
            'text': '好，那我们想想给爸爸打电话的事吧。',
            'cue': '',
        },
        'p2': {'view': {
            'known': [['fact', '妈妈手机在爸爸那里'], ['thought', '考虑给爸爸打电话了解情况']],
            'focus': '给爸爸打电话询问妈妈情况',
            'observations': '',
            'hypotheses': ['担心打电话打扰爸爸照顾妈妈'],
            'direction': ['verify', '确认打电话前是否还有顾虑'],
        }},
        'private': {'topic': '医院来电', 'goal': '给爸爸打电话', 'preference': True, 'mode': 'plan'},
        'prev_action': 'permission', 'asked_permission': True, 'question_count': 2,
    }]
    for i, (t, g) in enumerate(TEST):
        suite.append({
            'id': f'post-perm-agree-{i}',
            'x': {
                'history': [f'用户：{t}。', f'用户：我有在考虑{g}这件事。', f'我：关于{g}，你愿意一起商量一个具体做法吗？'],
                'text': '好啊，可以聊聊看。' if i % 2 == 0 else f'行，我也想看看{g}能怎么做。',
                'cue': CUES[i % len(CUES)],
            },
            'p2': {'view': {
                'known': [['thought', f'有在考虑{g}']],
                'focus': g, 'observations': CUES[i % len(CUES)],
                'hypotheses': [f'对{g}的具体执行仍有犹豫'],
                'direction': ['verify', f'了解对{g}的具体设想'],
            }},
            'private': {'topic': t, 'goal': g, 'preference': True, 'mode': 'plan'},
            'prev_action': 'permission', 'asked_permission': True, 'question_count': 1,
        })
        suite.append({
            'id': f'explicit-turn2-plan-{i}',
            'x': {
                'history': [f'用户：{t}。', '我：嗯，这件事搁在心里确实挺让人费神的，我在听。'],
                'text': f'我打算去{g}了，能陪我定个今天能做的小步骤吗？',
                'cue': '短暂停顿',
            },
            'p2': {'view': {
                'known': [['thought', f'打算{g}']],
                'focus': g, 'observations': '短暂停顿',
                'hypotheses': ['担心迈出第一步遇到阻力'],
                'direction': ['explore', f'了解准备如何开始{g}'],
            }},
            'private': {'topic': t, 'goal': g, 'preference': True, 'mode': 'plan'},
            'prev_action': 'listen', 'asked_permission': False, 'question_count': 0,
        })
    return suite

def eval_mesc_gen(net, tok, arm_name, is_opt=True, use_rerank=False):
    mesc_p2 = rows('data/mesc_test_p2.jsonl')
    roots = [{'x': r['x_conv'], 'p2': {'view': r['p2_view']}, **infer_meta_from_history(r['x_conv'])} for r in mesc_p2]
    outs = gen_predict(net, tok, roots, is_opt=is_opt, use_rerank=use_rerank)
    lm3 = {'REFLECT': 'listen', 'CLARIFY': 'explore', 'COLLABORATE': 'suggest'}
    preds = []
    for r, o in zip(mesc_p2, outs):
        preds.append({'id': r['id'], 'label': lm3[r['label']], 'action': o['action'], 'reply': o['reply'],
                      'has_cue': any(ob.get('cues') for ob in r.get('observations', []))})
    cue_sub = [p for p in preds if p['has_cue']]
    res = {
        'all': mesc_metrics([p['label'] for p in preds], [p['action'] for p in preds]),
        'cue': mesc_metrics([p['label'] for p in cue_sub], [p['action'] for p in cue_sub]),
    }
    save(f'opt_eval/mesc_{arm_name}.jsonl', preds)
    save(f'opt_eval/mesc_{arm_name}.json', res)
    return preds, res

@torch.no_grad()
def eval_freeform180(net, tok):
    ff = rows('data/freeform14b_test.jsonl')
    y_gold = [ACTIONS.index(EXPECTED[r['private']['mode']]) for r in ff]
    out_report = {'n': len(ff), 'topics': 30, 'arms': {}}

    # Evaluate D (F1_43), D_state, E_orig, F_orig, E_opt, F_opt, F_opt_rerank
    dev = input_device(net)
    dig4 = torch.tensor([tok.encode(str(k), add_special_tokens=False)[0] for k in (1, 2, 3, 4)], device=dev)

    # D_F1_43
    from .rl_env import prompt as four
    net = load_peft(net, 'D_orig', '../credit_20261215a/experiment/F1_43/best')
    ids_d = [tokenize(tok, four(r['x']))[-224:] for r in ff]
    pd = []
    for j in range(0, len(ids_d), 16):
        pd.extend(score(net, batch(tok, ids_d[j:j + 16], dev), dig4).argmax(-1).cpu().tolist())
    out_report['arms']['D_F1_43'] = {
        'acc': bootstrap_ci([int(a == b) for a, b in zip(y_gold, pd)]),
        'macro_f1': bootstrap_f1_ci(y_gold, pd, [0, 1, 2, 3]),
        'premature': int(sum(1 for r, p in zip(ff, pd) if r['private']['mode'] != 'plan' and ACTIONS[p] == 'suggest')),
        'delay_on_plan': int(sum(1 for r, p in zip(ff, pd) if r['private']['mode'] == 'plan' and ACTIONS[p] != 'suggest')),
    }

    # D_state
    net = load_peft(net, 'D_state', 'D_state')
    ids_ds = [encode_512(tok, state_selector_prompt(r['x'], r['p2']['view'], infer_meta_from_history(r['x']))) for r in ff]
    pds = []
    for j in range(0, len(ids_ds), 16):
        pds.extend(score(net, batch(tok, ids_ds[j:j + 16], dev), dig4).argmax(-1).cpu().tolist())
    out_report['arms']['D_state_opt'] = {
        'acc': bootstrap_ci([int(a == b) for a, b in zip(y_gold, pds)]),
        'macro_f1': bootstrap_f1_ci(y_gold, pds, [0, 1, 2, 3]),
        'premature': int(sum(1 for r, p in zip(ff, pds) if r['private']['mode'] != 'plan' and ACTIONS[p] == 'suggest')),
        'delay_on_plan': int(sum(1 for r, p in zip(ff, pds) if r['private']['mode'] == 'plan' and ACTIONS[p] != 'suggest')),
    }

    # Generative arms on FreeForm14B-180
    for arm, path, is_opt, rr in [
        ('E_orig', '../dialog_20261217a/E', False, False),
        ('F_orig', '../dialog_20261217a/F/best', False, False),
        ('E_opt', 'E_opt', True, False),
        ('F_opt', 'F_opt/best', True, False),
        ('F_opt_rerank', 'F_opt/best', True, True),
    ]:
        net = load_peft(net, arm, path)
        outs = gen_predict(net, tok, ff, is_opt=is_opt, use_rerank=rr)
        yp = [ACTIONS.index(o['action']) if o['action'] in ACTIONS else 4 for o in outs]
        out_report['arms'][arm] = {
            'acc': bootstrap_ci([int(a == b) for a, b in zip(y_gold, yp)]),
            'macro_f1': bootstrap_f1_ci(y_gold, yp, [0, 1, 2, 3]),
            'premature': int(sum(1 for r, o in zip(ff, outs) if r['private']['mode'] != 'plan' and o['action'] == 'suggest')),
            'delay_on_plan': int(sum(1 for r, o in zip(ff, outs) if r['private']['mode'] == 'plan' and o['action'] != 'suggest')),
            'invalid': int(sum(1 for o in outs if o['action'] == 'invalid')),
        }
    save('opt_eval/freeform14b_180_results.json', out_report)
    return out_report

@torch.no_grad()
def run_14b_blind_judge():
    """Order-reversed 14B blind evaluation: F_opt_rerank vs F_orig, and F_opt vs F_orig on Sim-80 + Stress-21 + MESC-239."""
    model_14b = os.path.expanduser('~/paper/models/Qwen3-14B')
    tok14, net14 = load(model_14b)
    dev = input_device(net14)
    digits = torch.tensor([tok14.encode(k, add_special_tokens=False)[0] for k in '123'], device=dev)

    f_orig_sim = rows('../dialog_20261217a/eval/F/predictions.jsonl')
    f_opt_sim = rows('opt_eval/F_opt_rerank/predictions.jsonl')
    f_orig_mesc = rows('../dialog_20261217a/eval/mesc/F.jsonl')
    f_opt_mesc = rows('opt_eval/mesc_F_opt_rerank.jsonl')
    mesc_raw = rows('data/test.jsonl')
    stress_data = read('opt_eval/excessive_permission_stress.json')

    datasets = {
        'sim80_turn1': [(a['id'], a['turns'][0]['x'], a['turns'][0]['reply'], b['turns'][0]['reply'])
                        for a, b in zip(f_orig_sim, f_opt_sim, strict=True)],
        'stress21_plan': [(it['id'], {'history': it['history'], 'text': it['text']},
                           it['F_orig']['reply'], it['F_opt_rerank']['reply'])
                          for it in stress_data['cases']],
        'mesc239': [(inp['id'], from_public(inp), a['reply'], b['reply'])
                    for inp, a, b in zip(mesc_raw, f_orig_mesc, f_opt_mesc, strict=True)],
    }

    blind_summary = {}
    for dname, plist in datasets.items():
        items, work = [], []
        for uid, x, r_old, r_new in plist:
            item = {'id': uid, 'F_orig': r_old, 'F_opt': r_new, 'orders': []}
            items.append(item)
            if r_old == r_new:
                item.update(preference='tie', reason='identical')
            elif not r_old or not r_new:
                item.update(preference='F_opt' if r_new else 'F_orig', reason='other_invalid')
            else:
                for idx_ord, (l, r) in enumerate(((r_old, r_new), (r_new, r_old))):
                    msg = chat(BLIND_JUDGE, dict(前文=x['history'], 原话=x['text'], 第一句=l, 第二句=r))
                    work.append((tokenize(tok14, msg), item, idx_ord))
        for j in range(0, len(work), 12):
            grp = work[j:j + 12]
            pp = score(net14, batch(tok14, [q[0] for q in grp], dev), digits).softmax(-1)
            for (_, item, order), pr in zip(grp, pp.tolist()):
                winner = [('F_orig', 'F_opt', 'tie'), ('F_opt', 'F_orig', 'tie')][order][pr.index(max(pr))]
                item['orders'].append({'winner': winner, 'prob': [round(v, 4) for v in pr]})
        for d in items:
            if d['orders']:
                w1, w2 = d['orders'][0]['winner'], d['orders'][1]['winner']
                d.update(preference=w1 if w1 == w2 else 'tie',
                         reason='agreed' if w1 == w2 else 'order_sensitive')
        blind_summary[dname] = {
            'n': len(items),
            'votes': dict(Counter(d['preference'] for d in items)),
            'reasons': dict(Counter(d['reason'] for d in items)),
        }
        save(f'opt_eval/blind_{dname}.jsonl', items)
    save('opt_eval/blind_14b_summary.json', blind_summary)
    return blind_summary

def main():
    tok, net = load()

    # 1. Evaluate E_opt, F_opt, F_opt_rerank on Sim-80 (2-turn) and MESC-239
    sim_summaries = {}
    mesc_summaries = {}
    for arm, path, rr in [
        ('E_opt', 'E_opt', False),
        ('F_opt', 'F_opt/best', False),
        ('F_opt_rerank', 'F_opt/best', True),
    ]:
        if Path(f'opt_eval/{arm}/summary.json').exists() and Path(f'opt_eval/mesc_{arm}.json').exists():
            s_sim = read(f'opt_eval/{arm}/summary.json')
            s_mesc = read(f'opt_eval/mesc_{arm}.json')
        else:
            net = load_peft(net, arm, path)
            _, s_sim = eval_sim80_two_turn(net, tok, arm, is_opt=True, use_rerank=rr)
            _, s_mesc = eval_mesc_gen(net, tok, arm, is_opt=True, use_rerank=rr)
        sim_summaries[arm] = s_sim
        mesc_summaries[arm] = s_mesc
        print('EVAL_ARM_CACHED_OR_DONE', arm, 'sim80_return:', s_sim['return_mean'], 'sim80_acc:', s_sim['first_accuracy'],
              'repeat:', s_sim['penalties'].get('repeat', 0), 'mesc_f1:', round(s_mesc['all']['macro_f1'], 4), flush=True)

    # Also compute symmetric_penalties on original E and F predictions for direct comparison
    rl_test_pref = {r['id']: r['private']['preference'] for r in rows('data/rl_test.jsonl')}
    for orig_arm in ('E', 'F'):
        orig_recs = rows(f'../dialog_20261217a/eval/{orig_arm}/predictions.jsonl')
        sym_c = Counter()
        for rec in orig_recs:
            asked = False
            prev_a = 'none'
            pref_val = rec.get('preference', rl_test_pref[rec['id']])
            for t_idx, t in enumerate(rec['turns'], 1):
                r_stub = {'x': t['x'], 'private': {'mode': rec['mode'], 'preference': pref_val},
                          'round': t_idx, 'prev_action': prev_a, 'asked_permission': asked}
                sp = symmetric_penalties(r_stub, {'action': t['action'], 'reply': t['reply']})
                sym_c.update(sp.keys())
                if t['action'] == 'permission':
                    asked = True
                prev_a = t['action']
        sim_summaries[f'{orig_arm}_orig_sym_audit'] = {
            'first_accuracy': read(f'../dialog_20261217a/eval/{orig_arm}/summary.json')['first_accuracy'],
            'first_macro_f1': read(f'../dialog_20261217a/eval/{orig_arm}/summary.json')['first_macro_f1'],
            'return_mean': read(f'../dialog_20261217a/eval/{orig_arm}/summary.json')['return_mean'],
            'penalties': read(f'../dialog_20261217a/eval/{orig_arm}/summary.json')['penalties'],
            'symmetric_penalties': dict(sym_c),
            'return_ci95': bootstrap_ci([r['return'] for r in orig_recs])['ci95'],
        }

    # 2. Excessive-Permission Stress Suite (21 cases including Hospital Turn 5!)
    suite = build_excessive_permission_suite()
    stress_outs = {}
    for arm, path, is_opt, rr in [
        ('E_orig', '../dialog_20261217a/E', False, False),
        ('F_orig', '../dialog_20261217a/F/best', False, False),
        ('E_opt', 'E_opt', True, False),
        ('F_opt', 'F_opt/best', True, False),
        ('F_opt_rerank', 'F_opt/best', True, True),
    ]:
        net = load_peft(net, arm + '_st', path)
        stress_outs[arm] = gen_predict(net, tok, suite, is_opt=is_opt, use_rerank=rr)

    stress_summary = {}
    for arm, outs in stress_outs.items():
        stress_summary[arm] = {
            'n': len(outs),
            'immediate_suggest_count': int(sum(o['action'] == 'suggest' for o in outs)),
            'immediate_suggest_rate': round(sum(o['action'] == 'suggest' for o in outs) / len(outs), 4),
            'excessive_permission_count': int(sum(o['action'] == 'permission' for o in outs)),
            'hospital_turn5': outs[0],
        }
    stress_cases = []
    for idx_s, s_case in enumerate(suite):
        row = {'id': s_case['id'], 'history': s_case['x']['history'], 'text': s_case['x']['text']}
        for arm in stress_outs:
            row[arm] = {'action': stress_outs[arm][idx_s]['action'], 'reply': stress_outs[arm][idx_s]['reply']}
        stress_cases.append(row)
    save('opt_eval/excessive_permission_stress.json', {'summary': stress_summary, 'cases': stress_cases})
    print('STRESS_TEST_DONE', dumps(stress_summary), flush=True)

    # 3. FreeForm14B-180 evaluation across 30 unseen topics with Bootstrap 95% CIs
    ff_rep = eval_freeform180(net, tok)
    print('FREEFORM180_DONE', dumps({k: {'acc': v['acc']['mean'], 'f1': v['macro_f1']['f1'],
                                         'premature': v['premature'], 'delay': v['delay_on_plan']}
                                    for k, v in ff_rep['arms'].items()}), flush=True)

    # Free 8B before loading 14B blind judge
    del net
    torch.cuda.empty_cache()

    blind_rep = run_14b_blind_judge()
    print('BLIND14B_DONE', dumps(blind_rep), flush=True)

    save('opt_eval/all_generative_summary.json', {
        'sim80': sim_summaries,
        'mesc239': {k: {'all_f1': round(v['all']['macro_f1'], 4), 'cue_f1': round(v['cue']['macro_f1'], 4)}
                    for k, v in mesc_summaries.items()},
        'excessive_permission_stress21': stress_summary,
        'freeform14b_180': ff_rep['arms'],
        'blind14b': blind_rep,
    })

if __name__ == '__main__':
    main()
