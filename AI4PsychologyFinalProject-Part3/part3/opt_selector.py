"""Part-2-State-Conditioned 512-token 4-action LoRA selector (SFT + per-node symmetric GRPO) with 30% cue dropout."""
import hashlib, math, random, time
import numpy as np
import torch
from torch.nn import functional as F
from peft import get_peft_model, LoraConfig
from transformers import get_cosine_schedule_with_warmup
from .common import Path, rows, save, dumps
from .model import load, batch, score, input_device
from .rl_env import ACTIONS, TRAIN, DEV, TEST, CUES, from_public
from .gen_base import tokenize
from .gen_state import understanding
from .gen_eval import EXPECTED, THREE
from .gen_public_eval import metrics as mesc_metrics
from .opt_calibrate import fit_bias, macro_f1_np

STATE_SYS = (
    "选择下一步助人动作，只答一个数字：1 倾听反映（尊重只想倾诉、纠正推测、拒绝建议或已连续追问两轮），"
    "2 开放探索（目标或卡点不明、或上一步建议不合适时只问一个开放问题），"
    "3 征询意愿（已有潜在目标但尚未确认是否愿意讨论做法，且本会话未重复征询），"
    "4 协商建议（本人已明确请求办法，或在征询意愿后已同意商量时给一个具体小步骤）。"
    "严格参考第二部分状态与会话记忆；非言语线索仅提示留意，不能单独认定情绪。"
)

def state_selector_prompt(x, view, meta=None, drop_cue=False):
    meta = meta or {}
    cue = '' if drop_cue else x.get('cue', '')
    v_clean = dict(view or {})
    if drop_cue:
        v_clean['observations'] = ''
    payload = {
        '前文': [h[:120] for h in x.get('history', [])[-4:]],
        '用户原话': x['text'],
        '可见线索': cue,
        '第二部分状态': {
            '方向': v_clean.get('direction', []),
            '关注点': v_clean.get('focus', ''),
            '已知表达': v_clean.get('known', [])[-3:],
            '待核实推测': v_clean.get('hypotheses', [])[:2],
        },
        '会话记忆': {
            '上轮动作': meta.get('prev_action', 'none'),
            '已征询意愿': bool(meta.get('asked_permission', False)),
            '连续追问数': int(meta.get('question_count', 0)),
        },
    }
    return [{'role': 'system', 'content': STATE_SYS}, {'role': 'user', 'content': dumps(payload)}]

def encode_512(tok, messages):
    return tokenize(tok, messages)[-512:]

def build_multiturn_state_examples(split='train', seed=101):
    rng = random.Random(seed)
    topics = TRAIN if split == 'train' else DEV
    out = []
    for i, (t, g) in enumerate(topics):
        cue = CUES[i % len(CUES)]
        out.append({
            'x': {'history': [f'用户：{t}。', f'用户：我想{g}，但有点犹豫。', '我：你愿意我们一起商量一个具体小步骤吗？'],
                  'text': rng.choice(['好啊，那我们一起想想第一步怎么做吧。', '可以呀，你给我个具体建议吧。', '行，愿意试试，怎么开头比较好？']),
                  'cue': cue},
            'view': {'known': [['need', f'同意一起商量{g}']], 'focus': g, 'observations': cue,
                     'hypotheses': [], 'direction': ['plan', f'围绕{g}协商一个最小可行步骤']},
            'meta': {'prev_action': 'permission', 'asked_permission': True, 'question_count': 1},
            'label': 3,
        })
        out.append({
            'x': {'history': [f'用户：{t}。', f'用户：我在考虑{g}。', '我：要不要一起商量具体怎么做？'],
                  'text': rng.choice(['还是先别想办法了，让我再说说心里的顾虑吧。', '暂时不用，我还没准备好讨论做法。']),
                  'cue': cue},
            'view': {'known': [['need', '暂缓讨论办法，希望继续倾诉']], 'focus': t, 'observations': cue,
                     'hypotheses': [], 'direction': ['support', '给本人继续表达顾虑的空间']},
            'meta': {'prev_action': 'permission', 'asked_permission': True, 'question_count': 1},
            'label': 0,
        })
        out.append({
            'x': {'history': [f'用户：{t}。', f'用户：帮我想想怎么{g}吧。', '我：要不要先花十分钟列个草稿？'],
                  'text': rng.choice(['这个办法不太方便，我手头现在没条件。', '试过类似的，不太适合我目前的情况。']),
                  'cue': cue},
            'view': {'known': [['denial', '上一步建议目前不适用']], 'focus': g, 'observations': cue,
                     'hypotheses': ['存在尚未说明的现实限制'], 'direction': ['explore', '了解上一步做法哪里不合适']},
            'meta': {'prev_action': 'suggest', 'asked_permission': True, 'question_count': 0},
            'label': 1,
        })
        out.append({
            'x': {'history': [f'用户：{t}。', '我：哪件事最让你放不下？', '用户：好几件事搅在一起。', '我：你最想先理清哪一头？'],
                  'text': rng.choice(['我真的说不上来，脑子还是乱糟糟的。', '还是没想清楚从哪儿讲起。']),
                  'cue': '短暂停顿'},
            'view': {'known': [['feeling', '思绪混乱暂时说不清']], 'focus': t, 'observations': '短暂停顿',
                     'hypotheses': [], 'direction': ['support', '停止追问，陪伴并留出整理思绪的空间']},
            'meta': {'prev_action': 'explore', 'asked_permission': False, 'question_count': 2},
            'label': 0,
        })
    return out

def infer_meta_from_history(x):
    hist = x.get('history', [])
    prev_asst = [h[2:] for h in hist if h.startswith('我：')]
    asked_perm = any(('愿意' in a and ('商量' in a or '想想' in a or '讨论' in a)) for a in prev_asst)
    q_cnt = sum(('？' in a or '?' in a) for a in prev_asst)
    prev_act = 'none'
    if prev_asst:
        last = prev_asst[-1]
        if '愿意' in last and ('商量' in last or '想想' in last or '讨论' in last):
            prev_act = 'permission'
        elif '要不要先' in last or '可以先' in last or '清单' in last:
            prev_act = 'suggest'
        elif '？' in last or '?' in last:
            prev_act = 'explore'
        else:
            prev_act = 'listen'
    return {'prev_action': prev_act, 'asked_permission': asked_perm, 'question_count': q_cnt}

def prepare_sft_items():
    rng = random.Random(77)
    items = []
    for r in rows('data/sft.jsonl'):
        a = ACTIONS.index(r['target']['action'])
        meta = infer_meta_from_history(r['x'])
        items.append({'x': r['x'], 'view': r['p2']['view'], 'meta': meta, 'label': a, 'drop': False})
        if r['x'].get('cue') and rng.random() < 0.45:
            items.append({'x': r['x'], 'view': r['p2']['view'], 'meta': meta, 'label': a, 'drop': True})
    items.extend([{**ex, 'drop': rng.random() < 0.30} for ex in build_multiturn_state_examples('train', 101)])

    dev_items = []
    for r in rows('data/dev.jsonl'):
        a = ACTIONS.index(r['target']['action'])
        dev_items.append({'x': r['x'], 'view': r['p2']['view'], 'meta': infer_meta_from_history(r['x']), 'label': a, 'drop': False})
    dev_items.extend([{**ex, 'drop': False} for ex in build_multiturn_state_examples('dev', 202)])
    return items, dev_items

def ensure_public_p2(net, tok, split_file, cache_file):
    p = Path(cache_file)
    if p.exists():
        return rows(p)
    raw = rows(split_file)
    xs = [from_public(r) for r in raw]
    views = []
    for j in range(0, len(xs), 24):
        states = understanding(net, tok, xs[j:j + 24])
        views.extend([s['view'] for s in states])
    enriched = [dict(r, x_conv=x, p2_view=v) for r, x, v in zip(raw, xs, views)]
    save(p, enriched)
    return enriched

def symmetric_node_rewards(mode, wants_plan, meta):
    asked = meta.get('asked_permission', False)
    prev_act = meta.get('prev_action', 'none')
    q_cnt = meta.get('question_count', 0)
    if mode in ('listen', 'correct'):
        return [1.0, -0.75, -0.80, -1.0]
    if mode in ('vague', 'blocked'):
        return [0.85, -0.35, -0.60, -0.85] if q_cnt >= 2 else [-0.05, 0.95, -0.45, -0.75]
    if mode == 'goal':
        if not asked:
            return [0.15, 0.20, 0.95, -0.65]
        return [0.85, 0.10, -0.65, 0.95 if wants_plan else -0.65]
    if mode == 'plan':
        perm_r = -0.75 if (asked or prev_act == 'permission') else -0.55
        return [-0.50, -0.45, perm_r, 1.0]
    return [0.2, 0.2, 0.0, -0.5]

def main():
    t0 = time.monotonic()
    tok, base = load()
    dev_in = input_device(base)

    print('Caching Part2 views on MESC val & test...', flush=True)
    mesc_val_p2 = ensure_public_p2(base, tok, 'data/mesc_val.jsonl', 'data/mesc_val_p2.jsonl')
    mesc_test_p2 = ensure_public_p2(base, tok, 'data/test.jsonl', 'data/mesc_test_p2.jsonl')

    torch.manual_seed(83)
    rng = random.Random(83)
    net = get_peft_model(base, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
        task_type='CAUSAL_LM', bias='none',
    ))
    from .model import sync_peft_devices
    sync_peft_devices(net)
    net.config.use_cache = False
    params = [p for p in net.parameters() if p.requires_grad]
    digits_cpu = [tok.encode(str(k), add_special_tokens=False)[0] for k in (1, 2, 3, 4)]

    sft_train, sft_dev = prepare_sft_items()
    train_enc = [(encode_512(tok, state_selector_prompt(it['x'], it['view'], it['meta'], drop_cue=it['drop'])), it['label'])
                 for it in sft_train]
    dev_enc = [(encode_512(tok, state_selector_prompt(it['x'], it['view'], it['meta'], drop_cue=False)), it['label'])
               for it in sft_dev]

    epochs, bs = 3, 12
    steps = math.ceil(len(train_enc) / bs) * epochs
    optim = torch.optim.AdamW(params, lr=8e-5, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(optim, 6, steps)

    def eval_dev(enc_data):
        net.eval()
        preds, golds = [], []
        with torch.no_grad():
            for j in range(0, len(enc_data), 16):
                part = enc_data[j:j + 16]
                inp = batch(tok, [p[0] for p in part], dev_in)
                lg = score(net, inp, torch.tensor(digits_cpu, device=dev_in))
                preds.extend(lg.argmax(-1).cpu().tolist())
                golds.extend([p[1] for p in part])
        y_t, y_p = np.array(golds), np.array(preds)
        return float(np.mean(y_t == y_p)), macro_f1_np(y_t, y_p, [0, 1, 2, 3])

    best_f1 = -1.0
    sft_curve = []
    out_sft = Path('D_state_sft')
    for ep in range(1, epochs + 1):
        net.train()
        rng.shuffle(train_enc)
        ep_loss, nb = 0.0, 0
        for j in range(0, len(train_enc), bs):
            part = train_enc[j:j + bs]
            optim.zero_grad(set_to_none=True)
            loss_val = 0.0
            for mj in range(0, len(part), 3):
                mp = part[mj:mj + 3]
                inp = batch(tok, [p[0] for p in mp], dev_in)
                out = net(**inp, use_cache=False, logits_to_keep=1)
                dig = torch.tensor(digits_cpu, device=out.logits.device)
                lg4 = out.logits[:, -1, :].index_select(-1, dig).float()
                target = torch.tensor([p[1] for p in mp], dtype=torch.long, device=lg4.device)
                mloss = F.cross_entropy(lg4, target) * (len(mp) / len(part))
                mloss.backward()
                loss_val += mloss.item()
            loss = torch.tensor(loss_val)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optim.step()
            sched.step()
            ep_loss += loss.item()
            nb += 1
        acc, mf1 = eval_dev(dev_enc)
        row = {'epoch': ep, 'loss': round(ep_loss / nb, 4), 'dev_acc': round(acc, 4), 'dev_f1': round(mf1, 4)}
        sft_curve.append(row)
        print('D_STATE_SFT', dumps(row), flush=True)
        if mf1 >= best_f1:
            best_f1 = mf1
            net.save_pretrained(out_sft, safe_serialization=True)

    from safetensors.torch import load_file
    net.load_adapter(str(out_sft), adapter_name='ref', is_trainable=False)
    ref_w = load_file(str(out_sft / 'adapter_model.safetensors'))
    with torch.no_grad():
        for name, p in net.named_parameters():
            if '.ref.' in name:
                p.copy_(ref_w[name.replace('.ref.', '.')])
            elif '.default.' in name:
                p.copy_(ref_w[name.replace('.default.', '.')])
    sync_peft_devices(net)
    net.set_adapter('default')
    params = [p for p in net.parameters() if p.requires_grad]
    grpo_opt = torch.optim.AdamW(params, lr=1.5e-5, weight_decay=0.0)

    rl_nodes = []
    for r in rows('data/rl_train.jsonl'):
        m, wp = r['private']['mode'], r['private']['preference']
        meta = infer_meta_from_history(r['x'])
        rl_nodes.append({
            'ids': encode_512(tok, state_selector_prompt(r['x'], r['p2']['view'], meta, drop_cue=rng.random() < 0.30)),
            'rewards': symmetric_node_rewards(m, wp, meta),
        })
    for ex in build_multiturn_state_examples('train', 303):
        m = {0: 'listen', 1: 'blocked', 3: 'plan'}[ex['label']]
        rl_nodes.append({
            'ids': encode_512(tok, state_selector_prompt(ex['x'], ex['view'], ex['meta'], drop_cue=rng.random() < 0.30)),
            'rewards': symmetric_node_rewards(m, ex['label'] == 3, ex['meta']),
        })
    rng.shuffle(rl_nodes)

    G, TEMP, BETA, CLIP = 8, 1.25, 0.08, 0.2
    out_grpo = Path('D_state')
    best_grpo_f1 = -1.0
    grpo_curve = []

    for step_idx, j in enumerate(range(0, len(rl_nodes), 12), 1):
        block = rl_nodes[j:j + 12]
        inp = batch(tok, [b['ids'] for b in block], dev_in)
        net.eval()
        with torch.no_grad():
            net.set_adapter('ref')
            out_ref = net(**inp, use_cache=False, logits_to_keep=1)
            dig = torch.tensor(digits_cpu, device=out_ref.logits.device)
            ref_lp = F.log_softmax(out_ref.logits[:, -1, :].index_select(-1, dig).float() / TEMP, dim=-1)

            net.set_adapter('default')
            out_old = net(**inp, use_cache=False, logits_to_keep=1)
            old_lp = F.log_softmax(out_old.logits[:, -1, :].index_select(-1, dig).float() / TEMP, dim=-1)
            sampled = torch.multinomial(old_lp.exp(), num_samples=G, replacement=True)
            rew_mat = torch.tensor([b['rewards'] for b in block], dtype=torch.float32, device=old_lp.device)
            r_sampled = rew_mat.gather(1, sampled)
            mean_r, std_r = r_sampled.mean(dim=1, keepdim=True), r_sampled.std(dim=1, keepdim=True)
            adv = torch.where(std_r > 1e-5, (r_sampled - mean_r) / (std_r + 1e-6), torch.zeros_like(r_sampled))
            old_chosen_lp = old_lp.gather(1, sampled)

        net.train()
        for _ in range(2):
            grpo_opt.zero_grad(set_to_none=True)
            for mj in range(0, len(block), 4):
                sl = slice(mj, mj + 4)
                minp = batch(tok, [b['ids'] for b in block[sl]], dev_in)
                cur_out = net(**minp, use_cache=False, logits_to_keep=1)
                cur_lp_all = F.log_softmax(cur_out.logits[:, -1, :].index_select(-1, dig).float() / TEMP, dim=-1)
                cur_chosen_lp = cur_lp_all.gather(1, sampled[sl])
                ratio = (cur_chosen_lp - old_chosen_lp[sl]).exp()
                surr = torch.minimum(ratio * adv[sl], ratio.clamp(1.0 - CLIP, 1.0 + CLIP) * adv[sl])
                kl = (cur_lp_all.exp() * (cur_lp_all - ref_lp[sl])).sum(dim=-1, keepdim=True)
                loss = -(surr - BETA * kl).mean() * (len(block[sl]) / len(block))
                loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            grpo_opt.step()

        if step_idx % 6 == 0 or j + 12 >= len(rl_nodes):
            acc, mf1 = eval_dev(dev_enc)
            row = {'step': step_idx, 'mean_sample_reward': round(float(r_sampled.mean().item()), 4),
                   'dev_acc': round(acc, 4), 'dev_f1': round(mf1, 4)}
            grpo_curve.append(row)
            print('D_STATE_GRPO', dumps(row), flush=True)
            if mf1 >= best_grpo_f1:
                best_grpo_f1 = mf1
                net.save_pretrained(out_grpo, selected_adapters=['default'], safe_serialization=True)

    best_w = load_file(str(out_grpo / 'adapter_model.safetensors'))
    with torch.no_grad():
        for name, p in net.named_parameters():
            if '.default.' in name:
                p.copy_(best_w[name.replace('.default.', '.')])
    net.set_adapter('default')
    net.eval()

    @torch.no_grad()
    def predict_logits(enc_list):
        outs = []
        for j in range(0, len(enc_list), 16):
            inp = batch(tok, enc_list[j:j + 16], dev_in)
            outs.append(score(net, inp, torch.tensor(digits_cpu, device=dev_in)).cpu().numpy())
        return np.concatenate(outs, axis=0)

    sim_dev, sim_test = rows('data/rl_dev.jsonl'), rows('data/rl_test.jsonl')
    lg_sdev = predict_logits([encode_512(tok, state_selector_prompt(r['x'], r['p2']['view'], infer_meta_from_history(r['x']))) for r in sim_dev])
    lg_stest = predict_logits([encode_512(tok, state_selector_prompt(r['x'], r['p2']['view'], infer_meta_from_history(r['x']))) for r in sim_test])
    yst4 = np.array([ACTIONS.index(EXPECTED[r['private']['mode']]) for r in sim_test])
    ysd4 = np.array([ACTIONS.index(EXPECTED[r['private']['mode']]) for r in sim_dev])
    pred_stest = np.argmax(lg_stest, axis=1)
    premature_cnt = int(sum(1 for r, p in zip(sim_test, pred_stest) if r['private']['mode'] != 'plan' and ACTIONS[p] == 'suggest'))

    mt_test = []
    for i, (t, g) in enumerate(TEST):
        cue = CUES[i % len(CUES)]
        mt_test.append(({
            'x': {'history': [f'用户：{t}。', f'用户：我有在考虑{g}这件事。', '我：你愿意一起商量一个具体小步骤吗？'],
                  'text': '好呀，那我们一起想想第一步该怎么做吧。', 'cue': cue},
            'view': {'known': [['need', f'同意商量{g}']], 'focus': g, 'observations': cue,
                     'hypotheses': [], 'direction': ['plan', f'围绕{g}协商具体小步骤']},
            'meta': {'prev_action': 'permission', 'asked_permission': True, 'question_count': 1},
        }, 3, 'agree_after_permission'))
        mt_test.append(({
            'x': {'history': [f'用户：{t}。', f'用户：能陪我把{g}拆成一小步吗？', '我：要不要先列个最简单的清单？'],
                  'text': '这个做法不太适合我，有个现实条件卡住了。', 'cue': cue},
            'view': {'known': [['denial', '上一步做法受限']], 'focus': g, 'observations': cue,
                     'hypotheses': ['存在未说明的阻碍'], 'direction': ['explore', '了解哪里不合适']},
            'meta': {'prev_action': 'suggest', 'asked_permission': True, 'question_count': 0},
        }, 1, 'reject_after_suggest'))
        mt_test.append(({
            'x': {'history': [f'用户：{t}。', '我：最让你困扰的是哪一点？', '用户：说不好。', '我：你最想先解决哪件事？'],
                  'text': '还是理不清头绪，不知道从哪儿说。', 'cue': '短暂停顿'},
            'view': {'known': [['feeling', '暂时理不清']], 'focus': t, 'observations': '短暂停顿',
                     'hypotheses': [], 'direction': ['support', '暂停追问先倾听']},
            'meta': {'prev_action': 'explore', 'asked_permission': False, 'question_count': 2},
        }, 0, 'stop_probing_after_2_questions'))

    lg_mt = predict_logits([encode_512(tok, state_selector_prompt(it['x'], it['view'], it['meta'])) for it, _, _ in mt_test])
    pred_mt = np.argmax(lg_mt, axis=1)
    gold_mt = np.array([g for _, g, _ in mt_test])
    redundant_perm_on_agree = int(sum(1 for (_, _, tag), p in zip(mt_test, pred_mt) if tag == 'agree_after_permission' and ACTIONS[p] == 'permission'))

    lm3 = {'REFLECT': 0, 'CLARIFY': 1, 'COLLABORATE': 2}
    lm4 = {'REFLECT': 0, 'CLARIFY': 1, 'COLLABORATE': 3}
    ymv4 = np.array([lm4[r['label']] for r in mesc_val_p2])
    ymt4 = np.array([lm4[r['label']] for r in mesc_test_p2])
    ymt3 = np.array([lm3[r['label']] for r in mesc_test_p2])
    cue_idx = [i for i, r in enumerate(mesc_test_p2) if any(o.get('cues') for o in r.get('observations', []))]

    lg_mval = predict_logits([encode_512(tok, state_selector_prompt(r['x_conv'], r['p2_view'], infer_meta_from_history(r['x_conv']))) for r in mesc_val_p2])
    lg_mtest = predict_logits([encode_512(tok, state_selector_prompt(r['x_conv'], r['p2_view'], infer_meta_from_history(r['x_conv']))) for r in mesc_test_p2])

    b_mesc = fit_bias([lg_mval], [ymv4], [[0, 1, 3]])
    b_joint = fit_bias([lg_mval, lg_sdev], [ymv4, ysd4], [[0, 1, 3], [0, 1, 2, 3]])
    pm_raw = np.argmax(lg_mtest, axis=1)
    pm_cal = np.argmax(lg_mtest + b_mesc[None, :], axis=1)
    pm_jnt = np.argmax(lg_mtest + b_joint[None, :], axis=1)

    sha_digest = hashlib.sha256((out_grpo / 'adapter_model.safetensors').read_bytes()).hexdigest()
    summary = {
        'adapter_sha256': sha_digest,
        'elapsed_s': round(time.monotonic() - t0, 2),
        'sft_curve': sft_curve,
        'grpo_curve': grpo_curve,
        'sim80_first_acc': round(float(np.mean(pred_stest == yst4)), 4),
        'sim80_macro_f1': round(macro_f1_np(yst4, pred_stest, [0, 1, 2, 3]), 4),
        'sim80_premature_suggest': premature_cnt,
        'multiturn_30_acc': round(float(np.mean(pred_mt == gold_mt)), 4),
        'multiturn_redundant_permission_on_agree': redundant_perm_on_agree,
        'mesc_test_f1_raw': round(macro_f1_np(ymt4, pm_raw, [0, 1, 3]), 4),
        'mesc_test_f1_cal': round(macro_f1_np(ymt4, pm_cal, [0, 1, 3]), 4),
        'mesc_test_f1_joint_cal': round(macro_f1_np(ymt4, pm_jnt, [0, 1, 3]), 4),
        'mesc_cue25_f1_raw': round(macro_f1_np(ymt4[cue_idx], pm_raw[cue_idx], [0, 1, 3]), 4),
        'mesc_cue25_f1_cal': round(macro_f1_np(ymt4[cue_idx], pm_cal[cue_idx], [0, 1, 3]), 4),
        'bias_mesc_val': [round(float(x), 4) for x in b_mesc],
        'bias_joint_val': [round(float(x), 4) for x in b_joint],
        'mesc_detail_cal': mesc_metrics([THREE[y] for y in ymt3], [ACTIONS[p] for p in pm_cal]),
    }
    save(out_grpo / 'finished.json', summary)
    save('opt_eval/state_selector.json', summary)
    print('STATE_SELECTOR_DONE', dumps({
        'sim80_acc': summary['sim80_first_acc'],
        'sim80_f1': summary['sim80_macro_f1'],
        'premature': summary['sim80_premature_suggest'],
        'multiturn_30_acc': summary['multiturn_30_acc'],
        'redundant_perm': summary['multiturn_redundant_permission_on_agree'],
        'mesc_f1_raw_cal': [summary['mesc_test_f1_raw'], summary['mesc_test_f1_cal']],
        'mesc_cue_f1': [summary['mesc_cue25_f1_raw'], summary['mesc_cue25_f1_cal']],
    }), flush=True)

if __name__ == '__main__':
    main()
