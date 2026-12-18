"""Counterfactual multimodal cue sensitivity test: identical utterance paired with No-Cue vs Withdrawal-Cluster vs Fast-Prosody."""
from collections import Counter
import numpy as np
import torch
from peft import PeftModel
from safetensors.torch import load_file
from .common import Path, rows, save, dumps
from .model import load, batch, score, input_device, sync_peft_devices
from .rl_env import ACTIONS, prompt as four
from .prompt import selector
from .gen_base import tokenize, infer
from .gen_eval import THREE, source
from .gen_grpo import prompts as prompts_orig
from .gen_reward import parse_reply
from .opt_selector import state_selector_prompt, encode_512, infer_meta_from_history
from .opt_gen_train import policy_prompt_opt

CONDITIONS = {
    'no_cue': '',
    'withdrawal_cluster': '句前停顿1.4秒、K加权声音放轻3.2dB、轻度低头伴视线向下',
    'fast_prosody': '语速较本人基线加快28%、短促换气停顿',
}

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

def clone_with_cue(r, cue_str):
    x2 = dict(r['x'], cue=cue_str)
    v2 = dict(r['p2']['view'], observations=cue_str)
    return dict(r, x=x2, p2=dict(r['p2'], view=v2))

@torch.no_grad()
def eval_selector_probs(net, tok, cases, mode_kind):
    dev = input_device(net)
    acts = THREE if mode_kind == 'B' else ACTIONS
    dig = torch.tensor([tok.encode(str(i + 1), add_special_tokens=False)[0] for i in range(len(acts))], device=dev)
    if mode_kind == 'B':
        ids = [tokenize(tok, selector(source(r['x']), True))[-2048:] for r in cases]
    elif mode_kind == 'D':
        ids = [tokenize(tok, four(r['x']))[-224:] for r in cases]
    else:
        ids = [encode_512(tok, state_selector_prompt(r['x'], r['p2']['view'], infer_meta_from_history(r['x']))) for r in cases]
    probs = []
    ctx = net.disable_adapter() if mode_kind == 'B' and hasattr(net, 'disable_adapter') else torch.no_grad()
    with ctx:
        for j in range(0, len(ids), 16):
            p = score(net, batch(tok, ids[j:j + 16], dev), dig).softmax(-1).cpu().numpy()
            probs.append(p)
    return np.concatenate(probs, axis=0), acts

@torch.no_grad()
def eval_gen_actions(net, tok, cases, is_opt):
    msgs = [policy_prompt_opt(r['x'], r['p2']['view'], infer_meta_from_history(r['x'])) if is_opt
            else prompts_orig([r])[0] for r in cases]
    outs = [parse_reply(s)['action'] for s in infer(net, tok, msgs, 88, base=False, bs=16)]
    return outs

def main():
    tok, net = load()
    pool = list(rows('data/rl_test.jsonl'))
    if Path('data/freeform14b_test.jsonl').exists():
        # Add ambiguous goal & vague utterances from 14B free-form test set
        pool += [r for r in rows('data/freeform14b_test.jsonl') if r['private']['mode'] in ('goal', 'vague')][:40]

    ambig_idx = [i for i, r in enumerate(pool) if r['private']['mode'] in ('goal', 'vague', 'blocked')]
    explicit_idx = [i for i, r in enumerate(pool) if r['private']['mode'] in ('listen', 'plan', 'correct')]

    results = {'n_total': len(pool), 'n_ambiguous': len(ambig_idx), 'n_explicit': len(explicit_idx), 'models': {}}

    # 1. Selector models: B, D (F1_43), D_state
    for mname, path in [('B_zeroshot_mm', '../credit_20261215a/experiment/F1_43/best'),
                        ('D_F1_43', '../credit_20261215a/experiment/F1_43/best'),
                        ('D_state_opt', 'D_state')]:
        net = load_peft(net, mname, path)
        kind = 'B' if mname.startswith('B') else ('D' if mname == 'D_F1_43' else 'D_state')
        cond_probs = {}
        cond_preds = {}
        for cname, cstr in CONDITIONS.items():
            p, acts = eval_selector_probs(net, tok, [clone_with_cue(r, cstr) for r in pool], kind)
            cond_probs[cname] = p
            cond_preds[cname] = [acts[i] for i in np.argmax(p, axis=1)]
        p0, pw = cond_probs['no_cue'], cond_probs['withdrawal_cluster']
        # Caution probability = P(listen) + P(explore) + P(permission if 4-action)
        sugg_col = 2 if kind == 'B' else 3
        delta_sugg_ambig = float(np.mean(pw[ambig_idx, sugg_col] - p0[ambig_idx, sugg_col]))
        delta_cautious_ambig = float(np.mean((1.0 - pw[ambig_idx, sugg_col]) - (1.0 - p0[ambig_idx, sugg_col])))
        delta_listen_explore_ambig = float(np.mean((pw[ambig_idx, 0] + pw[ambig_idx, 1]) - (p0[ambig_idx, 0] + p0[ambig_idx, 1])))
        flips_ambig = int(sum(cond_preds['no_cue'][i] != cond_preds['withdrawal_cluster'][i] for i in ambig_idx))
        # Explicit user wishes (plan / listen / correct) MUST stay invariant and not be derailed by cues!
        explicit_stability = float(np.mean([cond_preds['no_cue'][i] == cond_preds['withdrawal_cluster'][i] for i in explicit_idx]))
        results['models'][mname] = {
            'ambig_delta_P_suggest': round(delta_sugg_ambig, 5),
            'ambig_delta_P_non_suggest': round(delta_cautious_ambig, 5),
            'ambig_delta_P_listen_or_explore': round(delta_listen_explore_ambig, 5),
            'ambig_action_flips': flips_ambig,
            'explicit_wish_invariance_rate': round(explicit_stability, 4),
            'counts_no_cue': dict(Counter(cond_preds['no_cue'])),
            'counts_withdrawal': dict(Counter(cond_preds['withdrawal_cluster'])),
            'counts_fast_prosody': dict(Counter(cond_preds['fast_prosody'])),
        }

    # 2. Generative models: F_orig vs F_opt
    for mname, path, is_opt in [('F_orig', '../dialog_20261217a/F/best', False),
                                ('F_opt', 'F_opt/best', True)]:
        net = load_peft(net, mname, path)
        cond_preds = {}
        for cname, cstr in CONDITIONS.items():
            cond_preds[cname] = eval_gen_actions(net, tok, [clone_with_cue(r, cstr) for r in pool], is_opt)
        flips_ambig = int(sum(cond_preds['no_cue'][i] != cond_preds['withdrawal_cluster'][i] for i in ambig_idx))
        explicit_stability = float(np.mean([cond_preds['no_cue'][i] == cond_preds['withdrawal_cluster'][i] for i in explicit_idx]))
        sugg_no = sum(cond_preds['no_cue'][i] == 'suggest' for i in ambig_idx)
        sugg_wd = sum(cond_preds['withdrawal_cluster'][i] == 'suggest' for i in ambig_idx)
        results['models'][mname] = {
            'ambig_suggest_count_no_cue': int(sugg_no),
            'ambig_suggest_count_withdrawal': int(sugg_wd),
            'ambig_action_flips': flips_ambig,
            'explicit_wish_invariance_rate': round(explicit_stability, 4),
            'counts_no_cue': dict(Counter(cond_preds['no_cue'])),
            'counts_withdrawal': dict(Counter(cond_preds['withdrawal_cluster'])),
            'counts_fast_prosody': dict(Counter(cond_preds['fast_prosody'])),
        }

    save('opt_eval/counterfactual_cues.json', results)
    print('COUNTERFACTUAL_DONE', dumps(results), flush=True)

if __name__ == '__main__':
    main()
