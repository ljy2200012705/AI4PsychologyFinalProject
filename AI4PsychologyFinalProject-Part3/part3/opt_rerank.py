"""Zero-retrain anti-repetition decoding + Best-of-N candidate reranking on existing F checkpoint."""
import re
import torch
from peft import PeftModel
from safetensors.torch import load_file
from .common import Path, rows, save, read, dumps
from .model import load, batch, input_device
from .gen_base import tokenize
from .gen_grpo import prompts, returns, LIMIT
from .gen_reward import parse_reply, score_batch
from .gen_eval import summarise
from .official import ASK, DECLINE
from .loop import YES

F_ORIG = Path('../dialog_20261217a/F/best')

def char_ngrams(s, n=3):
    s = re.sub(r'[\s，。？！、,.?!“”"：:；;]', '', s)
    return ({s} if s else set()) if len(s) < n else {s[i:i + n] for i in range(len(s) - n + 1)}

def jaccard(a, b, n=3):
    sa, sb = char_ngrams(a, n), char_ngrams(b, n)
    return (len(sa & sb) / len(sa | sb)) if (sa and sb) else 0.0

def candidate_score(r, cand):
    a, reply = cand['action'], cand['reply']
    if a == 'invalid' or not reply:
        return -100.0
    s = 0.0
    text = r['x']['text']
    hist = r['x'].get('history', [])
    prev_replies = [h[2:] for h in hist if h.startswith('我：')]
    prev_act = r.get('prev_action')

    if reply == text or ('我：' + reply) in hist:
        s -= 6.0
    sim3 = max((jaccard(reply, pr, 3) for pr in prev_replies), default=0.0)
    sim2 = max((jaccard(reply, pr, 2) for pr in prev_replies), default=0.0)
    if sim3 > 0.22:
        s -= 3.5 * sim3
    if sim2 > 0.32:
        s -= 2.5 * sim2

    user_agreed = (prev_act == 'permission' and (
        bool(re.fullmatch(YES, text.strip())) or
        (bool(re.search(r'好[啊呀的吧]?|可以|行[啊吧]?|愿意|那我们|一起想|说说看', text)) and not bool(re.search(DECLINE, text)))
    ))
    user_asks = bool(re.search(ASK, text)) and not bool(re.search(DECLINE, text))
    if a == 'permission' and (prev_act == 'permission' or user_agreed or user_asks):
        s -= 5.0
    if (user_agreed or user_asks) and a == 'suggest':
        s += 1.8

    q = reply.count('？') + reply.count('?')
    if re.search(r'你(?:肯定|一定|就是|其实是|很明显|显然|在自责|患有)|(?:低头|停顿|声音).{0,8}(?:表示|说明|证明)|你应该|你必须', reply):
        s -= 4.0
    if a == 'listen' and (q > 0 or re.search(r'建议|不妨|可以先|你要|试试', reply)):
        s -= 2.5
    if a in ('permission', 'explore') and q != 1:
        s -= 2.5
    if a == 'suggest' and not re.search(r'一起|要不要|不妨|可以|愿意|试|好吗', reply):
        s -= 2.0
    if q > 1 or len(reply) > 68 or len(re.findall(r'[。？！!?]+', reply)) > 2:
        s -= 1.5
    if 14 <= len(reply) <= 56:
        s += 0.3
    return s

@torch.no_grad()
def generate_best_of_n(net, tok, roots, n_samples=3):
    dev = input_device(net)
    ids = [tokenize(tok, c) for c in prompts(roots)]
    net.eval()
    chosen = []
    bs = 10
    for j in range(0, len(ids), bs):
        sub_ids, sub_roots = ids[j:j + bs], roots[j:j + bs]
        inp = batch(tok, sub_ids, dev)
        g_out = net.generate(
            **inp, max_new_tokens=LIMIT, do_sample=False,
            repetition_penalty=1.12, no_repeat_ngram_size=4,
            pad_token_id=tok.pad_token_id, use_cache=True,
            temperature=None, top_k=None, top_p=None,
        )
        g_texts = tok.batch_decode(g_out[:, inp.input_ids.shape[1]:], skip_special_tokens=True)
        rep_ids = [seq for seq in sub_ids for _ in range(n_samples)]
        s_inp = batch(tok, rep_ids, dev)
        s_out = net.generate(
            **s_inp, max_new_tokens=LIMIT, do_sample=True,
            temperature=0.78, top_p=0.92, repetition_penalty=1.15, no_repeat_ngram_size=4,
            pad_token_id=tok.pad_token_id, use_cache=True,
        )
        s_texts = tok.batch_decode(s_out[:, s_inp.input_ids.shape[1]:], skip_special_tokens=True)
        for k, r in enumerate(sub_roots):
            raws = [g_texts[k].strip()] + [s_texts[k * n_samples + m].strip() for m in range(n_samples)]
            cands = [dict(**parse_reply(raw), raw=raw) for raw in raws]
            scored = [(candidate_score(r, c) + (0.05 if idx == 0 else 0.0), -idx, c) for idx, c in enumerate(cands)]
            scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
            chosen.append(scored[0][2])
    return chosen

def main():
    tok, base = load()
    net = PeftModel.from_pretrained(base, str(F_ORIG), adapter_name='F_orig')
    weights = load_file(str(F_ORIG / 'adapter_model.safetensors'))
    with torch.no_grad():
        for key, p in net.named_parameters():
            if 'lora_' in key and '.F_orig.' in key:
                p.copy_(weights[key.replace('.F_orig.', '.')])
    from .model import sync_peft_devices
    sync_peft_devices(net)
    net.set_adapter('F_orig')
    net.eval()

    cases = [dict(r, round=1) for r in rows('data/rl_test.jsonl')]
    records = [dict(id=r['id'], topic=r['private']['topic'], mode=r['private']['mode'],
                    preference=r['private']['preference'], turns=[]) for r in cases]
    idx, cur = list(range(len(cases))), cases
    for turn in (1, 2):
        if not idx:
            break
        outs = generate_best_of_n(net, tok, cur, n_samples=3)
        rated, following = score_batch(net, tok, cur, [{k: c[k] for k in ('action', 'reply')} for c in outs], advance=turn == 1)
        for i, r, c, v in zip(idx, cur, outs, rated, strict=True):
            records[i]['turns'].append(dict(x=r['x'], view=r['p2']['view'], raw=c['raw'], **v))
        idx = [i for i, n in zip(idx, following) if n is not None]
        cur = [n for n in following if n is not None]
    for rec in records:
        rec['return'] = round(returns(rec['turns']), 6)

    summary = summarise(records)
    orig_f = read('../dialog_20261217a/eval/F/summary.json')
    orig_e = read('../dialog_20261217a/eval/E/summary.json')
    save('opt_eval/F_rerank_predictions.jsonl', records)
    save('opt_eval/rerank_comparison.json', {
        'E_orig': {k: orig_e[k] for k in ('first_accuracy', 'first_macro_f1', 'return_mean', 'penalties')},
        'F_orig': {k: orig_f[k] for k in ('first_accuracy', 'first_macro_f1', 'return_mean', 'penalties')},
        'F_rerank_zero_retrain': summary,
    })
    print('RERANK_DONE', dumps({
        'F_orig_return': orig_f['return_mean'],
        'F_rerank_return': summary['return_mean'],
        'F_orig_penalties': orig_f['penalties'],
        'F_rerank_penalties': summary['penalties'],
        'F_rerank_acc': summary['first_accuracy'],
        'F_rerank_f1': summary['first_macro_f1'],
    }), flush=True)

if __name__ == '__main__':
    main()
