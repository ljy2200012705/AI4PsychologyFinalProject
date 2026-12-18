"""Zero-retrain logit bias & temperature calibration learned strictly on validation splits."""
import numpy as np
from scipy.optimize import minimize
import torch
from peft import PeftModel
from safetensors.torch import load_file
from .common import Path, rows, save, dumps
from .model import load, batch, score, input_device
from .prompt import selector
from .rl_env import ACTIONS, prompt as four, from_public
from .gen_base import tokenize
from .gen_eval import EXPECTED, THREE, source
from .gen_public_eval import metrics as mesc_metrics

PATHS = {
    'C': '../train/best',
    'D': '../credit_20261215a/experiment/F1_43/best',
}

def load_adapter(net, name, path):
    file = Path(path) / 'adapter_model.safetensors'
    if not isinstance(net, PeftModel):
        net = PeftModel.from_pretrained(net, path, adapter_name=name)
    elif name not in net.peft_config:
        net.load_adapter(path, adapter_name=name, is_trainable=False)
    weights = load_file(str(file))
    with torch.no_grad():
        for key, p in net.named_parameters():
            if 'lora_' in key and ('.' + name + '.') in key:
                p.copy_(weights[key.replace('.' + name + '.', '.')])
    from .model import sync_peft_devices
    sync_peft_devices(net)
    net.set_adapter(name)
    net.eval()
    return net

@torch.no_grad()
def get_logits(net, tok, items, arm, is_public):
    dev = input_device(net)
    actions = ACTIONS if arm == 'D' else THREE
    digits = torch.tensor([tok.encode(str(n + 1), add_special_tokens=False)[0] for n in range(len(actions))], device=dev)
    chats = []
    for r in items:
        x = (from_public(r) if arm == 'D' else r) if is_public else (r['x'] if arm == 'D' else source(r['x']))
        chats.append(four(x) if arm == 'D' else selector(x, arm != 'A'))
    ids = [tokenize(tok, c)[-224 if arm == 'D' else -2048:] for c in chats]
    out_logits = []
    ctx = net.disable_adapter() if arm in ('A', 'B') and hasattr(net, 'disable_adapter') else torch.no_grad()
    with ctx:
        for j in range(0, len(ids), 16):
            out_logits.append(score(net, batch(tok, ids[j:j + 16], dev), digits).cpu().numpy())
    return np.concatenate(out_logits, axis=0)

def macro_f1_np(y_true, y_pred, classes):
    f1s = []
    for c in classes:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))

def fit_bias(val_logits_list, val_labels_list, classes_list, l2=0.003, seed=42):
    K = val_logits_list[0].shape[1]
    rng = np.random.default_rng(seed)
    def eval_bias(b_free):
        b = np.zeros(K, dtype=np.float64)
        b[1:] = b_free
        scores = [macro_f1_np(y, np.argmax(lg + b[None, :], axis=1), cls)
                  for lg, y, cls in zip(val_logits_list, val_labels_list, classes_list)]
        return float(np.mean(scores)) - l2 * float(np.sum(b * b))
    best_b = np.zeros(K - 1, dtype=np.float64)
    best_val = eval_bias(best_b)
    for scale in (0.5, 1.0, 1.5, 2.5):
        for _ in range(50):
            st = rng.normal(0.0, scale, size=K - 1)
            v = eval_bias(st)
            if v > best_val:
                best_val, best_b = v, st.copy()
    for step in (1.0, 0.5, 0.25, 0.1, 0.05, 0.02):
        improved = True
        while improved:
            improved = False
            for k in range(K - 1):
                for delta in (-step, step):
                    cand = best_b.copy()
                    cand[k] += delta
                    v = eval_bias(cand)
                    if v > best_val + 1e-9:
                        best_val, best_b, improved = v, cand, True
    res = minimize(lambda z: -eval_bias(z), best_b, method='Nelder-Mead', options={'maxiter': 400})
    if -res.fun > best_val:
        best_b = res.x
    full_b = np.zeros(K, dtype=np.float64)
    full_b[1:] = best_b
    return full_b

def bootstrap_f1_diff(y_true, pred_base, pred_cal, classes, n_boot=5000, seed=17):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.array([
        macro_f1_np(y_true[idx], pred_cal[idx], classes) - macro_f1_np(y_true[idx], pred_base[idx], classes)
        for idx in (rng.integers(0, n, size=n) for _ in range(n_boot))
    ])
    return {
        'mean_diff': round(float(np.mean(diffs)), 4),
        'ci95': [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
        'p_gain_gt_0': round(float(np.mean(diffs > 0)), 4),
    }

def main():
    tok, net = load()
    mesc_val, mesc_test = rows('data/mesc_val.jsonl'), rows('data/test.jsonl')
    sim_dev, sim_test = rows('data/rl_dev.jsonl'), rows('data/rl_test.jsonl')
    lm3 = {'REFLECT': 0, 'CLARIFY': 1, 'COLLABORATE': 2}
    lm4 = {'REFLECT': 0, 'CLARIFY': 1, 'COLLABORATE': 3}
    ymv3, ymt3 = np.array([lm3[r['label']] for r in mesc_val]), np.array([lm3[r['label']] for r in mesc_test])
    ymv4, ymt4 = np.array([lm4[r['label']] for r in mesc_val]), np.array([lm4[r['label']] for r in mesc_test])
    ysd4 = np.array([ACTIONS.index(EXPECTED[r['private']['mode']]) for r in sim_dev])
    yst4 = np.array([ACTIONS.index(EXPECTED[r['private']['mode']]) for r in sim_test])
    cue_idx = [i for i, r in enumerate(mesc_test) if any(o.get('cues') for o in r.get('observations', []))]

    report = {}
    net = load_adapter(net, 'C', PATHS['C'])
    lg_cv, lg_ct = get_logits(net, tok, mesc_val, 'C', True), get_logits(net, tok, mesc_test, 'C', True)
    bc = fit_bias([lg_cv], [ymv3], [[0, 1, 2]])
    pc0, pc1 = np.argmax(lg_ct, axis=1), np.argmax(lg_ct + bc[None, :], axis=1)
    report['C_3action_SFT'] = {
        'bias': [round(float(x), 4) for x in bc],
        'val_f1': [round(macro_f1_np(ymv3, np.argmax(lg_cv, 1), [0, 1, 2]), 4),
                   round(macro_f1_np(ymv3, np.argmax(lg_cv + bc[None, :], 1), [0, 1, 2]), 4)],
        'mesc_test_before': mesc_metrics([THREE[y] for y in ymt3], [THREE[p] for p in pc0]),
        'mesc_test_after': mesc_metrics([THREE[y] for y in ymt3], [THREE[p] for p in pc1]),
        'mesc_cue_f1': [round(macro_f1_np(ymt3[cue_idx], pc0[cue_idx], [0, 1, 2]), 4),
                        round(macro_f1_np(ymt3[cue_idx], pc1[cue_idx], [0, 1, 2]), 4)],
        'bootstrap': bootstrap_f1_diff(ymt3, pc0, pc1, [0, 1, 2]),
    }

    net = load_adapter(net, 'D', PATHS['D'])
    lg_dmv, lg_dmt = get_logits(net, tok, mesc_val, 'D', True), get_logits(net, tok, mesc_test, 'D', True)
    lg_dsd, lg_dst = get_logits(net, tok, sim_dev, 'D', False), get_logits(net, tok, sim_test, 'D', False)
    bd_mesc = fit_bias([lg_dmv], [ymv4], [[0, 1, 3]])
    bd_joint = fit_bias([lg_dmv, lg_dsd], [ymv4, ysd4], [[0, 1, 3], [0, 1, 2, 3]])
    pdm0 = np.argmax(lg_dmt, 1)
    pdm1 = np.argmax(lg_dmt + bd_mesc[None, :], 1)
    pdmj = np.argmax(lg_dmt + bd_joint[None, :], 1)
    pds0, pdsj = np.argmax(lg_dst, 1), np.argmax(lg_dst + bd_joint[None, :], 1)
    report['D_F1_43_4action'] = {
        'bias_mesc_val': [round(float(x), 4) for x in bd_mesc],
        'bias_joint_val': [round(float(x), 4) for x in bd_joint],
        'mesc_test_f1': [round(macro_f1_np(ymt4, pdm0, [0, 1, 3]), 4),
                         round(macro_f1_np(ymt4, pdm1, [0, 1, 3]), 4),
                         round(macro_f1_np(ymt4, pdmj, [0, 1, 3]), 4)],
        'mesc_cue_f1': [round(macro_f1_np(ymt4[cue_idx], pdm0[cue_idx], [0, 1, 3]), 4),
                        round(macro_f1_np(ymt4[cue_idx], pdm1[cue_idx], [0, 1, 3]), 4),
                        round(macro_f1_np(ymt4[cue_idx], pdmj[cue_idx], [0, 1, 3]), 4)],
        'mesc_detail_after': mesc_metrics([THREE[y] for y in ymt3], [ACTIONS[p] for p in pdm1]),
        'sim80_acc': [round(float(np.mean(pds0 == yst4)), 4), round(float(np.mean(pdsj == yst4)), 4)],
        'sim80_f1': [round(macro_f1_np(yst4, pds0, [0, 1, 2, 3]), 4), round(macro_f1_np(yst4, pdsj, [0, 1, 2, 3]), 4)],
        'bootstrap_mesc': bootstrap_f1_diff(ymt4, pdm0, pdm1, [0, 1, 3]),
        'bootstrap_joint': bootstrap_f1_diff(ymt4, pdm0, pdmj, [0, 1, 3]),
    }

    lg_bv, lg_bt = get_logits(net, tok, mesc_val, 'B', True), get_logits(net, tok, mesc_test, 'B', True)
    bb = fit_bias([lg_bv], [ymv3], [[0, 1, 2]])
    pb0, pb1 = np.argmax(lg_bt, 1), np.argmax(lg_bt + bb[None, :], 1)
    report['B_multimodal_prompt'] = {
        'bias': [round(float(x), 4) for x in bb],
        'mesc_test_f1': [round(macro_f1_np(ymt3, pb0, [0, 1, 2]), 4), round(macro_f1_np(ymt3, pb1, [0, 1, 2]), 4)],
        'mesc_cue_f1': [round(macro_f1_np(ymt3[cue_idx], pb0[cue_idx], [0, 1, 2]), 4),
                        round(macro_f1_np(ymt3[cue_idx], pb1[cue_idx], [0, 1, 2]), 4)],
        'bootstrap': bootstrap_f1_diff(ymt3, pb0, pb1, [0, 1, 2]),
    }
    save('opt_eval/calibration.json', report)
    print('CALIBRATION_DONE', dumps({
        'C_mesc': [report['C_3action_SFT']['mesc_test_before']['macro_f1'], report['C_3action_SFT']['mesc_test_after']['macro_f1']],
        'D_mesc': report['D_F1_43_4action']['mesc_test_f1'],
        'D_sim80': report['D_F1_43_4action']['sim80_f1'],
        'B_mesc': report['B_multimodal_prompt']['mesc_test_f1'],
    }), flush=True)

if __name__ == '__main__':
    main()
