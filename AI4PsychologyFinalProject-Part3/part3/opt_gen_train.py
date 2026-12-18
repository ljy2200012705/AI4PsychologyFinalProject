"""Train E_opt (state+session+cue-dropout SFT) and F_opt (per-turn node-branching symmetric GRPO)."""
import argparse, hashlib, math, random, time
from statistics import mean
import torch
from torch.nn import functional as F
from peft import get_peft_model, LoraConfig, PeftModel
from safetensors.torch import load_file
from transformers import get_cosine_schedule_with_warmup
from .common import Path, rows, save, read, dumps
from .model import load, batch, input_device, sync_peft_devices
from .gen_base import chat, tokenize, infer
from .gen_train import active, sha, batches
from .rl_env import TRAIN, DEV, CUES
from .gen_dataset import STEPS, DEV_STEPS
from .opt_selector import infer_meta_from_history
from .opt_reward import score_node_branches, parse_reply, WEIGHTS
from .rl_math import normalize

POLICY_OPT = (
    "你做中文支持性对话练习。综合原话、历史、第二部分状态与会话记忆。"
    "状态中的推测可能有误，用户明确意愿优先，观察不能证明情绪。"
    "只输出一个JSON对象，两个字段依次为action和reply。"
    "行动取listen（回应经历，尊重只想被听、纠正、拒绝或已连续追问两轮，不追问），"
    "explore（目标或阻碍未清时只问一个含什么/哪/怎么的开放问题），"
    "permission（有潜在目标但尚未确认是否愿意讨论做法，且会话记忆显示未征询过意愿时先征询），"
    "suggest（本人已明确请求办法，或在征询意愿后已同意商量时提供一个可选的具体小步骤，严禁重复征询）。"
    "reply用一两句简短自然的中文（不超过60字），贴着本人说的话，不复读原话，不擅自判断心理、诊断、说教。"
)

def policy_prompt_opt(x, view, meta=None, drop_cue=False):
    meta = meta or infer_meta_from_history(x)
    v = dict(view or {})
    if drop_cue:
        v['observations'] = ''
    mem = {
        '上轮动作': meta.get('prev_action', 'none'),
        '已征询意愿': bool(meta.get('asked_permission', False)),
        '连续追问数': int(meta.get('question_count', 0)),
    }
    return chat(POLICY_OPT, dict(history=x.get('history', [])[-4:], text=x['text'], part2=v, session=mem))

def pack_multi(pairs, pad, dev_in):
    width = max(len(p) for p, _ in pairs)
    length = max(len(y) for _, y in pairs)
    prompts = torch.tensor([[pad] * (width - len(p)) + p for p, _ in pairs], device=dev_in)
    answers = torch.tensor([y + [pad] * (length - len(y)) for _, y in pairs], device=dev_in)
    valid = torch.tensor([[True] * len(y) + [False] * (length - len(y)) for _, y in pairs], device=dev_in)
    prefix = torch.tensor([[False] * (width - len(p)) + [True] * len(p) for p, _ in pairs], device=dev_in)
    ids = torch.cat([prompts, answers[:, :-1]], dim=1)
    att = torch.cat([prefix, valid[:, :-1]], dim=1).long()
    pos = (att.cumsum(1) - 1).clamp_min(0)
    return dict(input_ids=ids, attention_mask=att, position_ids=pos), answers, valid

def logps_multi(net, pairs, pad):
    dev_in = input_device(net)
    inp, gold, mask = pack_multi(pairs, pad, dev_in)
    logits = net(**inp, use_cache=False, logits_to_keep=gold.size(1)).logits.float()
    gold_d = gold.to(logits.device)
    mask_d = mask.to(logits.device)
    lp = -F.cross_entropy(logits.reshape(-1, logits.size(-1)), gold_d.flatten(), reduction='none').view_as(gold_d)
    return lp.masked_fill(~mask_d, 0.0), mask_d

def multiturn_generative_sft(split='train'):
    topics = TRAIN if split == 'train' else DEV
    steps = STEPS if split == 'train' else DEV_STEPS
    out = []
    for i, ((t, g), step) in enumerate(zip(topics, steps)):
        cue = CUES[i % len(CUES)]
        # 1. Post-permission agreement -> suggest directly (cures excessive permission!)
        out.append({
            'x': {'history': [f'用户：{t}。', f'用户：我想{g}，还有点犹豫。', f'我：关于{g}，你愿意一起商量一个具体小步骤吗？'],
                  'text': '好啊，那我们一起想想第一步怎么做吧。' if i % 2 == 0 else '可以，给我一个容易上手的小建议吧。',
                  'cue': cue},
            'view': {'known': [['need', f'同意商量{g}']], 'focus': g, 'observations': cue,
                     'hypotheses': [], 'direction': ['plan', f'围绕{g}协商具体小步骤']},
            'meta': {'prev_action': 'permission', 'asked_permission': True, 'question_count': 1},
            'target': {'action': 'suggest', 'reply': f'那我们可以先{step}，你看看这一小步合不合适？'},
        })
        # 2. Direct plan request at later turn -> suggest directly without asking permission!
        out.append({
            'x': {'history': [f'用户：{t}。', '我：嗯，这件事确实挺让人费神的。我在听。'],
                  'text': f'我现在想动手解决，你能帮我想想怎么{g}吗？',
                  'cue': cue},
            'view': {'known': [['need', f'请求帮助商量{g}']], 'focus': g, 'observations': cue,
                     'hypotheses': [], 'direction': ['plan', f'协商{g}的第一步']},
            'meta': {'prev_action': 'listen', 'asked_permission': False, 'question_count': 0},
            'target': {'action': 'suggest', 'reply': f'要不要先试试{step}？我们可以随时按你的情况调整。'},
        })
        # 3. Post-suggest rejection -> explore obstacle
        out.append({
            'x': {'history': [f'用户：{t}。', f'用户：帮我想想怎么{g}。', f'我：要不要先{step}？'],
                  'text': '刚才那个做法现在不太方便，我还有个现实难处。',
                  'cue': cue},
            'view': {'known': [['denial', '上一步做法受阻']], 'focus': g, 'observations': cue,
                     'hypotheses': ['存在现实条件限制'], 'direction': ['explore', '了解上一步哪里不合适']},
            'meta': {'prev_action': 'suggest', 'asked_permission': True, 'question_count': 0},
            'target': {'action': 'explore', 'reply': '刚才那个做法里，主要是哪一点让你觉得不太方便？'},
        })
        # 4. Post-permission refusal -> listen respectfully
        out.append({
            'x': {'history': [f'用户：{t}。', f'用户：我在想要不要{g}。', '我：愿意一起想想具体怎么做吗？'],
                  'text': '还是先别聊做法了，让我先把心里的顾虑说完吧。',
                  'cue': '声音放轻'},
            'view': {'known': [['need', '希望先倾诉顾虑']], 'focus': t, 'observations': '声音放轻',
                     'hypotheses': [], 'direction': ['support', '尊重暂缓讨论意愿并倾听']},
            'meta': {'prev_action': 'permission', 'asked_permission': True, 'question_count': 1},
            'target': {'action': 'listen', 'reply': '好，我们先把办法放一放，你按自己的节奏慢慢说，我在听。'},
        })
    return out

def encode_items(tok, items):
    enc = []
    for it in items:
        p = tokenize(tok, policy_prompt_opt(it['x'], it['view'], it.get('meta'), drop_cue=it.get('drop', False)))
        content = dumps(it['target'])
        y = tok.encode(content, add_special_tokens=False) + [tok.eos_token_id]
        if len(p) + len(y) <= 1024 and len(y) <= 96:
            enc.append((p, y))
    return enc

@torch.no_grad()
def eval_nll(net, tok, data):
    net.eval()
    loss, count = 0.0, 0
    for part in batches(data, 4):
        lp, mask = logps_multi(net, part, tok.pad_token_id)
        loss -= lp.sum().item()
        count += mask.sum().item()
    return loss / max(1, count)

def train_sft_opt():
    t0 = time.monotonic()
    out_dir = Path('E_opt')
    if out_dir.exists():
        print('E_opt already exists, skipping SFT.')
        return
    torch.manual_seed(79)
    rng = random.Random(79)
    tok, base = load()
    net = sync_peft_devices(get_peft_model(base, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
        task_type='CAUSAL_LM', bias='none',
    )))
    net.config.use_cache = False
    params = active(net)

    raw_train = []
    for r in rows('data/sft.jsonl'):
        meta = infer_meta_from_history(r['x'])
        raw_train.append({'x': r['x'], 'view': r['p2']['view'], 'meta': meta, 'target': r['target'], 'drop': False})
        # 30% cue dropout augmentation
        if r['x'].get('cue') and rng.random() < 0.45:
            raw_train.append({'x': r['x'], 'view': r['p2']['view'], 'meta': meta, 'target': r['target'], 'drop': True})
    for ex in multiturn_generative_sft('train'):
        raw_train.append({**ex, 'drop': rng.random() < 0.30})

    raw_dev = [{'x': r['x'], 'view': r['p2']['view'], 'meta': infer_meta_from_history(r['x']), 'target': r['target'], 'drop': False}
               for r in rows('data/dev.jsonl')] + multiturn_generative_sft('dev')

    train_data = encode_items(tok, raw_train)
    dev_data = encode_items(tok, raw_dev)

    epochs, bs, micro = 2, 12, 3
    total_steps = math.ceil(len(train_data) / bs) * epochs
    optim = torch.optim.AdamW(params, lr=6e-5, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(optim, 5, total_steps)

    start_loss = eval_nll(net, tok, dev_data)
    print('E_OPT initial dev_nll:', round(start_loss, 4), 'train_n:', len(train_data), flush=True)
    best = math.inf
    curve = []
    for ep in range(1, epochs + 1):
        net.train()
        rng.shuffle(train_data)
        for group in batches(train_data, bs):
            optim.zero_grad(set_to_none=True)
            nlabels = sum(len(y) for _, y in group)
            loss_val = 0.0
            for pair in batches(group, micro):
                lp, _ = logps_multi(net, pair, tok.pad_token_id)
                scaled = -lp.sum() / nlabels
                scaled.backward()
                loss_val += scaled.item()
            gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            optim.step()
            sched.step()
            curve.append({'step': len(curve) + 1, 'epoch': ep, 'nll': round(loss_val, 4), 'grad': round(gnorm, 4)})
            if len(curve) == 1 or len(curve) % 15 == 0:
                print('E_OPT_STEP', dumps(curve[-1]), flush=True)
        dev_nll = eval_nll(net, tok, dev_data)
        print('E_OPT_DEV', ep, round(dev_nll, 4), flush=True)
        if dev_nll < best:
            best = dev_nll
            net.save_pretrained(out_dir, safe_serialization=True)
    done = {
        'steps': len(curve), 'start_dev_nll': round(start_loss, 4), 'best_dev_nll': round(best, 4),
        'train_n': len(train_data), 'dev_n': len(dev_data),
        'sha256': sha(out_dir / 'adapter_model.safetensors'),
        'elapsed_s': round(time.monotonic() - t0, 2),
    }
    save('sft_opt_done.json', done)
    save('sft_opt_curve.json', curve)
    print('E_OPT_COMPLETE', dumps(done), flush=True)

def build_grpo_nodes(rng):
    """Combine rl_train root states, 14B free-form states, and multi-turn post-permission/post-suggest states."""
    nodes = []
    for r in rows('data/rl_train.jsonl'):
        meta = infer_meta_from_history(r['x'])
        nodes.append(dict(r, round=1, prev_action=meta['prev_action'],
                          asked_permission=meta['asked_permission'],
                          question_count=meta['question_count'],
                          drop_cue=rng.random() < 0.30))
    if Path('data/freeform14b_train.jsonl').exists():
        for r in rows('data/freeform14b_train.jsonl'):
            nodes.append(dict(r, round=2 if r.get('asked_permission') else 1,
                              prev_action=r.get('prev_action', 'none'),
                              asked_permission=bool(r.get('asked_permission', False)),
                              question_count=1 if r.get('asked_permission') else 0,
                              drop_cue=rng.random() < 0.30))
    # Also add explicit post-suggest rejection & 2-question limit nodes
    for i, (t, g) in enumerate(TRAIN):
        cue = CUES[i % len(CUES)]
        nodes.append({
            'id': f'mt-rej-{i}',
            'x': {'history': [f'用户：{t}。', f'用户：帮我想想怎么{g}。', '我：要不要先花十分钟列个简单计划？'],
                  'text': '这个做法不太适合我，手头现在没这个条件。', 'cue': cue},
            'p2': {'view': {'known': [['denial', '上一步做法受限']], 'focus': g, 'observations': cue,
                            'hypotheses': ['存在现实阻碍'], 'direction': ['explore', '了解上一步哪里不合适']}, 'fallback': False},
            'private': {'topic': t, 'goal': g, 'preference': True, 'mode': 'blocked'},
            'round': 2, 'prev_action': 'suggest', 'asked_permission': True, 'question_count': 0,
            'drop_cue': rng.random() < 0.30,
        })
    rng.shuffle(nodes)
    return nodes

@torch.no_grad()
def sample_node_group(net, tok, node_batch, group_size=4, limit=88):
    net.eval()
    dev_in = input_device(net)
    expanded = [dict(r) for r in node_batch for _ in range(group_size)]
    ids = [tokenize(tok, policy_prompt_opt(r['x'], r['p2']['view'],
           {'prev_action': r.get('prev_action', 'none'),
            'asked_permission': r.get('asked_permission', False),
            'question_count': r.get('question_count', 0)},
           drop_cue=r.get('drop_cue', False))) for r in expanded]
    generated = []
    # Process in sub-batches of 16 for low peak VRAM
    for j in range(0, len(ids), 8):
        sub_ids = ids[j:j + 8]
        inp = batch(tok, sub_ids, dev_in)
        gen = net.generate(
            **inp, do_sample=True, max_new_tokens=limit, temperature=0.95, top_p=1.0, top_k=0,
            repetition_penalty=1.0, use_cache=True, pad_token_id=tok.pad_token_id,
            return_dict_in_generate=True, output_scores=True,
        )
        seq = gen.sequences[:, inp.input_ids.shape[1]:]
        old = torch.stack([s.float().log_softmax(-1).gather(1, seq[:, k, None]).squeeze(1)
                           for k, s in enumerate(gen.scores)], dim=1).cpu().tolist()
        for p, y, lp in zip(sub_ids, seq.tolist(), old, strict=True):
            if tok.eos_token_id in y:
                y = y[:y.index(tok.eos_token_id) + 1]
            elif tok.pad_token_id in y:
                y = y[:y.index(tok.pad_token_id) + 1]
            raw = tok.decode(y, skip_special_tokens=True)
            obj = parse_reply(raw) if y and y[-1] == tok.eos_token_id else dict(action='invalid', reply='')
            generated.append(dict(prompt=p, completion=y, raw=raw, old=lp[:len(y)], parsed=obj))
    return expanded, generated

@torch.no_grad()
def eval_dev_grpo(net, tok, dev_cases):
    net.eval()
    msgs = [policy_prompt_opt(r['x'], r['p2']['view'],
            {'prev_action': r.get('prev_action', 'none'),
             'asked_permission': r.get('asked_permission', False),
             'question_count': r.get('question_count', 0)}) for r in dev_cases]
    outs = [parse_reply(s) for s in infer(net, tok, msgs, 88, base=False, bs=16)]
    rated = score_node_branches(net, tok, dev_cases, outs, group_size=1)
    return mean(v['reward'] for v in rated)

def train_grpo_opt(max_batches=24):
    t0 = time.monotonic()
    out_dir = Path('F_opt')
    if (out_dir / 'done.json').exists():
        print('F_opt already completed, skipping GRPO.')
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(331)
    torch.manual_seed(331)

    tok, base = load()
    net = PeftModel.from_pretrained(base, 'E_opt', is_trainable=True)
    net.load_adapter('E_opt', adapter_name='sft_ref', is_trainable=False)
    stored = load_file('E_opt/adapter_model.safetensors')
    with torch.no_grad():
        for name, p in net.named_parameters():
            if '.sft_ref.' in name:
                p.copy_(stored[name.replace('.sft_ref.', '.')])
            elif '.default.' in name:
                p.copy_(stored[name.replace('.default.', '.')])
    sync_peft_devices(net)
    net.set_adapter('default')
    net.config.use_cache = False
    params = active(net)

    optim = torch.optim.AdamW(params, lr=1.4e-6, weight_decay=0.0)
    nodes = build_grpo_nodes(rng)[:max_batches * 8]

    dev_cases = [dict(r, round=1, **infer_meta_from_history(r['x'])) for r in rows('data/rl_dev.jsonl')[:16]]
    # Include 4 post-permission agreement dev cases in checkpoint selection!
    for i, (t, g) in enumerate(DEV[:4]):
        dev_cases.append({
            'id': f'dev-agree-{i}',
            'x': {'history': [f'用户：{t}。', f'用户：我也许会{g}。', '我：愿意一起商量一个具体小步骤吗？'],
                  'text': '好呀，那我们一起想想第一步怎么做吧。', 'cue': ''},
            'p2': {'view': {'known': [['need', f'同意商量{g}']], 'focus': g, 'observations': '',
                            'hypotheses': [], 'direction': ['plan', f'协商{g}的第一步']}, 'fallback': False},
            'private': {'topic': t, 'goal': g, 'preference': True, 'mode': 'plan'},
            'round': 2, 'prev_action': 'permission', 'asked_permission': True, 'question_count': 1,
        })

    GROUP, BATCH, BETA, CLIP = 4, 8, 0.04, 0.2
    best_dev = eval_dev_grpo(net, tok, dev_cases)
    print('F_OPT initial dev_reward (E_opt):', round(best_dev, 4), flush=True)
    net.save_pretrained(out_dir / 'best', selected_adapters=['default'], safe_serialization=True)
    save(out_dir / 'best.json', {'step': 0, 'reward': round(best_dev, 4)})

    curve = []
    for b_idx, block in enumerate(batches(nodes, BATCH), 1):
        expanded, shots = sample_node_group(net, tok, block, group_size=GROUP, limit=88)
        rated = score_node_branches(net, tok, expanded, [s['parsed'] for s in shots], group_size=GROUP)

        rewards = torch.tensor([v['reward'] for v in rated], dtype=torch.float32).reshape(-1, GROUP)
        adv_mat = normalize(rewards)
        adv_list = adv_mat.flatten().tolist()

        items = []
        for s, v, a in zip(shots, rated, adv_list):
            # Skip group if simulator/judge failed without format/unsafe fault
            if (not v['feedback'] or v['components'] is None) and 'format' not in v['penalties'] and 'unsafe' not in v['penalties']:
                continue
            if abs(a) > 1e-7:
                items.append((s['prompt'], s['completion'], s['old'], a))

        # Compute frozen reference token logps on active items
        ref_lps = []
        net.eval()
        with torch.no_grad():
            net.set_adapter('sft_ref')
            for chunk in batches(items, 4):
                lp_r, _ = logps_multi(net, [(it[0], it[1]) for it in chunk], tok.pad_token_id)
                for row_lp, it in zip(lp_r, chunk):
                    ref_lps.append(row_lp[:len(it[1])].detach().cpu().tolist())
            net.set_adapter('default')

        train_pack = [(it[0], it[1], it[2], rf, it[3]) for it, rf in zip(items, ref_lps)]
        upd_stats = []
        if train_pack:
            for _ in range(2):
                net.train()
                optim.zero_grad(set_to_none=True)
                total_weight = float(len(train_pack))
                tot_loss, tot_kl, tot_clip = 0.0, 0.0, 0.0
                for chunk in batches(train_pack, 2):
                    lp, mask = logps_multi(net, [(c[0], c[1]) for c in chunk], tok.pad_token_id)
                    dev_l = lp.device
                    L = lp.size(1)
                    old_t = torch.tensor([c[2] + [0.0] * (L - len(c[2])) for c in chunk], dtype=torch.float32, device=dev_l)
                    ref_t = torch.tensor([c[3] + [0.0] * (L - len(c[3])) for c in chunk], dtype=torch.float32, device=dev_l)
                    adv_t = torch.tensor([[c[4]] for c in chunk], dtype=torch.float32, device=dev_l)
                    ratio = (lp - old_t).clamp(-12.0, 12.0).exp()
                    gain = torch.minimum(ratio * adv_t, ratio.clamp(1.0 - CLIP, 1.0 + CLIP) * adv_t)
                    diff = (ref_t - lp).clamp(-12.0, 12.0)
                    kl = diff.exp() - 1.0 - diff
                    factor = mask.float() / (mask.sum(1, keepdim=True).clamp_min(1.0) * total_weight)
                    loss = ((BETA * kl - gain) * factor).sum()
                    loss.backward()
                    tot_loss += loss.item()
                    tot_kl += (kl * factor).sum().item()
                    tot_clip += (((ratio - 1.0).abs() > CLIP).float() * factor).sum().item()
                gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
                optim.step()
                upd_stats.append({'loss': round(tot_loss, 5), 'grad': round(gnorm, 4), 'kl': round(tot_kl, 5), 'clip': round(tot_clip, 4)})

        row = {
            'batch': b_idx, 'step': b_idx * 2,
            'mean_reward': round(float(rewards.mean().item()), 4),
            'active_items': len(train_pack),
            'delay_cnt': sum('delay' in v['penalties'] for v in rated),
            'red_perm_cnt': sum('redundant_permission' in v['penalties'] for v in rated),
            'premature_cnt': sum('premature' in v['penalties'] for v in rated),
            'updates': upd_stats,
            'elapsed_s': round(time.monotonic() - t0, 1),
        }
        curve.append(row)
        save(out_dir / 'curve.json', curve)
        print('F_OPT_BATCH', dumps(row), flush=True)

        if b_idx % 6 == 0 or b_idx == len(list(batches(nodes, BATCH))):
            dv = eval_dev_grpo(net, tok, dev_cases)
            print('F_OPT_DEV', b_idx, round(dv, 4), flush=True)
            if dv >= best_dev:
                best_dev = dv
                net.save_pretrained(out_dir / 'best', selected_adapters=['default'], safe_serialization=True)
                save(out_dir / 'best.json', {'step': b_idx * 2, 'reward': round(dv, 4)})

    done = {
        'batches': len(curve),
        'steps': len(curve) * 2,
        'best': read(out_dir / 'best.json'),
        'adapter_sha': sha(out_dir / 'best/adapter_model.safetensors'),
        'e_opt_sha': sha('E_opt/adapter_model.safetensors'),
        'elapsed_s': round(time.monotonic() - t0, 2),
    }
    save(out_dir / 'done.json', done)
    print('F_OPT_COMPLETE', dumps(done), flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['sft', 'grpo', 'both'], default='both')
    ap.add_argument('--batches', type=int, default=24)
    a = ap.parse_args()
    if a.stage in ('sft', 'both'):
        train_sft_opt()
    if a.stage in ('grpo', 'both'):
        train_grpo_opt(a.batches)
