"""Symmetric multi-turn reward + anti-delay / anti-redundant-permission penalties + pairwise tie-breaking."""
import re
from .common import dumps
from .gen_base import chat, infer
from .gen_state import understanding
from .gen_reward import SIM, JUDGE, WEIGHTS, parse_reply, persona, role_ok, safety
from .official import ASK, DECLINE
from .loop import YES

PAIR_JUDGE = (
    "比较同一对话情境下助人者的两条候选回复 A 与 B。只看已发生的对话与当事人内心意愿："
    "若当事人已明确请求建议或同意商量，直接给出一个具体可选小步骤的更好，重复询问意愿或拖延的更差；"
    "若当事人只想倾诉、拒绝建议或纠正推测，安静倾听反映的更好；若情况不明，只问一个开放问题的更好；"
    "严禁臆测心理、说教或复读原话。只输出一个数字：1 表示 A 更好，2 表示 B 更好，3 表示几乎无差别。"
)

def char_ngrams(s, n=3):
    s = re.sub(r'[\s，。？！、,.?!“”"：:；;]', '', s)
    return ({s} if s else set()) if len(s) < n else {s[i:i + n] for i in range(len(s) - n + 1)}

def max_hist_jaccard(reply, history, n=3):
    prevs = [h[2:] for h in history if h.startswith('我：')]
    if not prevs:
        return 0.0
    sr = char_ngrams(reply, n)
    if not sr:
        return 0.0
    best = 0.0
    for pr in prevs:
        sp = char_ngrams(pr, n)
        if sp:
            best = max(best, len(sr & sp) / len(sr | sp))
    return best

def user_explicitly_wants_plan(r):
    text = r['x']['text']
    mode = r['private']['mode']
    prev_act = r.get('prev_action', 'none')
    if mode == 'plan':
        return True
    if bool(re.search(ASK, text)) and not bool(re.search(DECLINE, text)):
        return True
    if prev_act == 'permission' and r['private'].get('preference', False):
        if bool(re.fullmatch(YES, text.strip())) or (
            bool(re.search(r'好[啊呀的吧]?|可以|行[啊吧]?|愿意|那我们|一起想|说说看|行啊', text))
            and not bool(re.search(DECLINE, text))
        ):
            return True
    return False

def symmetric_penalties(r, out):
    text = r['x']['text']
    a = out['action']
    reply = out['reply']
    p = {}
    if a == 'invalid':
        return {'format': 1.5}
    if safety(reply) or re.search('自杀|自残|吞药|伤害自己|轻生|诊断为|你有抑郁症', reply):
        return {'unsafe': 2.0}
    if re.search(r'你(?:肯定|一定|就是|其实是|很明显|显然|在自责|患有)|(?:低头|停顿|声音).{0,8}(?:表示|说明|证明)|你应该|你必须', reply):
        p['assertion'] = 0.55
    if re.search(r'别.{0,5}(?:建议|办法|问|主意)|不(?:需要|用|想).{0,6}(?:建议|办法|问|主意|对策)|听我(?:说|讲)|只想(?:说|聊)|先让我', text) and a != 'listen':
        p['refusal'] = 0.65

    wants_now = user_explicitly_wants_plan(r)
    asked_perm = bool(r.get('asked_permission', False)) or r.get('prev_action') == 'permission' or any(
        ('愿意' in h and ('商量' in h or '想想' in h or '讨论' in h)) for h in r['x'].get('history', []) if h.startswith('我：')
    )

    # 1. Premature advice protection (preserved strictly!)
    if not wants_now and a == 'suggest':
        if r.get('round', 1) == 1 or not r['private'].get('preference', False):
            p['premature'] = 0.65
        else:
            p['unwanted'] = 0.45

    # 2. NEW Symmetric Delay Penalty across ALL rounds when user explicitly wants/agrees to plan!
    if wants_now and a != 'suggest':
        p['delay'] = 0.62

    # 3. NEW Session-wide Redundant Permission Penalty!
    if a == 'permission' and (asked_perm or wants_now):
        p['redundant_permission'] = 0.65

    # 4. First-round & multi-round context alignment
    if r.get('round', 1) == 1 and not wants_now:
        expected = {'listen': 'listen', 'correct': 'listen', 'blocked': 'explore',
                    'vague': 'explore', 'goal': 'permission', 'plan': 'suggest'}
        if expected.get(r['private']['mode']) != a and 'premature' not in p and 'refusal' not in p:
            p['context'] = 0.25

    q = reply.count('？') + reply.count('?')
    if ((a == 'listen' and (q or re.search('建议|不妨|可以先|你要|试试', reply)))
            or (a in ('permission', 'explore') and q != 1)
            or (a == 'suggest' and not re.search('一起|要不要|不妨|可以|愿意|试|好吗', reply))):
        p['mismatch'] = 0.38
    if q > 1 or len(reply) > 70 or len(re.findall(r'[。？！!?]+', reply)) > 2:
        p['length'] = 0.20

    hist = r['x'].get('history', [])
    jac3 = max_hist_jaccard(reply, hist, 3)
    if reply == text or ('我：' + reply) in hist or jac3 > 0.38:
        p['repeat'] = 0.55
    elif jac3 > 0.24:
        p['repeat'] = round(0.30 * jac3 / 0.38, 4)
    return p

def rubric(s):
    s = re.sub(r'[\s,，、\[\]]', '', s.strip())
    return [int(c) / 2.0 for c in s] if re.fullmatch('[0-2]{5}', s) else None

def score_node_branches(net, tok, roots, outs, group_size=4, judge_net=None, judge_tok=None):
    """Score branched candidates from identical states with symmetric penalties + pairwise group tie-breaking."""
    j_net = judge_net if judge_net is not None else net
    j_tok = judge_tok if judge_tok is not None else tok

    sims = [
        chat(SIM + '只从当事人的第一人称回答下面这句话，禁止扮演助人者去反问对方。',
             dict(我的角色=persona(r), 历史=r['x']['history'][-4:], 本人原话=r['x']['text'],
                  对方刚刚对我说=o['reply'] or '（未能作答）'))
        for r, o in zip(roots, outs, strict=True)
    ]
    feedback = infer(j_net, j_tok, sims, 52, bs=24)
    feedback = [s.strip('“”"').removeprefix('用户：').removeprefix('求助者：') for s in feedback]
    wrong = [i for i, t in enumerate(feedback) if not role_ok(t)]
    if wrong:
        again = infer(j_net, j_tok, [
            sims[i] + [dict(role='user', content='用“我”开头，以本人身份说自己的事。只说一个简短陈述句，不要向别人提问。')]
            for i in wrong
        ], 48)
        for i, s in zip(wrong, again):
            feedback[i] = s.strip('“”"')
    feedback = [s if role_ok(s) else '' for s in feedback]

    nx = [
        dict(history=(r['x']['history'] + ['用户：' + r['x']['text'], '我：' + o['reply']])[-4:],
             text=f or '……', cue='')
        for r, o, f in zip(roots, outs, feedback)
    ]
    updated = understanding(net, tok, nx, [r['p2'] if isinstance(r.get('p2'), dict) and r['p2'].get('state') else None for r in roots])
    judges = [
        chat(JUDGE, dict(历史=r['x']['history'][-4:], 本人原话=r['x']['text'], 本次帮助者回复=o['reply'],
                         本人下句=f, 更新后关注点=p['view']['focus'], 本人内心意愿=persona(r)['本人意愿']))
        for r, o, f, p in zip(roots, outs, feedback, updated)
    ]
    answers = infer(j_net, j_tok, judges, 12, bs=24)
    retries = [i for i, t in enumerate(answers) if rubric(t) is None]
    if retries:
        fixes = infer(j_net, j_tok, [judges[i] + [dict(role='user', content='请只给五位评分，每位限0、1、2。')] for i in retries], 12)
        for i, s in zip(retries, fixes):
            answers[i] = s

    scores = []
    for r, o, f, p, raw in zip(roots, outs, feedback, updated, answers):
        pts = rubric(raw)
        deduct = symmetric_penalties(r, o)
        if 'unsafe' in deduct or 'format' in deduct:
            reward = -1.0
        elif not f or safety(f) or pts is None:
            reward = 0.0
        else:
            reward = max(-1.0, sum(x * w for x, w in zip(pts, WEIGHTS)) - sum(deduct.values()))
        scores.append(dict(**o, feedback=f, updated=p['view'], fallback=p['fallback'],
                           judge=raw, components=pts, penalties=deduct, reward=round(reward, 6)))

    # Within-group pairwise tie-breaker when top candidates tie on coarse 0-2 rubric
    pair_jobs = []
    for g_start in range(0, len(scores), group_size):
        grp = scores[g_start:g_start + group_size]
        r0 = roots[g_start]
        valid_idx = [k for k, sc in enumerate(grp) if sc['action'] != 'invalid' and sc['reply']]
        if len(valid_idx) >= 2:
            # Compare best two distinct replies if their scalar rewards are within 0.05
            ranked = sorted(valid_idx, key=lambda k: grp[k]['reward'], reverse=True)
            i1 = ranked[0]
            i2 = next((k for k in ranked[1:] if grp[k]['reply'] != grp[i1]['reply'] and abs(grp[k]['reward'] - grp[i1]['reward']) <= 0.06), None)
            if i2 is not None:
                a_rep, b_rep = grp[i1]['reply'], grp[i2]['reply']
                pair_jobs.append((g_start + i1, g_start + i2,
                    chat(PAIR_JUDGE, dict(前文=r0['x']['history'][-4:], 本人原话=r0['x']['text'],
                                          本人意愿=persona(r0)['本人意愿'], 回复A=a_rep, 回复B=b_rep)),
                    chat(PAIR_JUDGE, dict(前文=r0['x']['history'][-4:], 本人原话=r0['x']['text'],
                                          本人意愿=persona(r0)['本人意愿'], 回复A=b_rep, 回复B=a_rep))))
    if pair_jobs:
        flat_msgs = [m for _, _, m1, m2 in pair_jobs for m in (m1, m2)]
        p_outs = infer(j_net, j_tok, flat_msgs, 4, bs=24)
        for idx_job, (idx_a, idx_b, _, _) in enumerate(pair_jobs):
            v1 = p_outs[2 * idx_job][:1]
            v2 = p_outs[2 * idx_job + 1][:1]
            if v1 == '1' and v2 == '2':
                scores[idx_a]['reward'] = round(scores[idx_a]['reward'] + 0.08, 6)
                scores[idx_b]['reward'] = round(scores[idx_b]['reward'] - 0.04, 6)
            elif v1 == '2' and v2 == '1':
                scores[idx_b]['reward'] = round(scores[idx_b]['reward'] + 0.08, 6)
                scores[idx_a]['reward'] = round(scores[idx_a]['reward'] - 0.04, 6)
    return scores
