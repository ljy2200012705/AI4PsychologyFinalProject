"""Private stdin/stdout worker on lyg. One Qwen3-8B base, D_state (or F1_43 fallback) selector + compact Part2 + Best-of-4 plain-spoken reply."""
import json, re, sys, time
from contextlib import redirect_stdout
import numpy as np
import torch
from peft import PeftModel
from safetensors.torch import load_file
from .model import load, batch, score, input_device, sync_peft_devices
from .rl_env import prompt as four, ACTIONS
from .common import dumps, Path, read
from .rl_check import digest
from .gen_base import tokenize
from .opt_selector import state_selector_prompt, encode_512
from .opt_rerank import jaccard

D_STATE_DIR = Path('results/dialog_20261218_opt/D_state')
F1_43_RUN = Path('results/credit_20261215a/experiment/F1_43')
POETIC_RE = re.compile(r'像一阵|拂过|心弦|港湾|阴霾|涟漪|空了一块|伤口上|阳光总会|乌云|吹散|泛起|化作|像.{1,8}一样轻')

class Relay:
    def __init__(self):
        self.tok, base = load()
        self.dev = input_device(base)
        if (D_STATE_DIR / 'adapter_model.safetensors').is_file() and (D_STATE_DIR / 'finished.json').is_file():
            adapter = D_STATE_DIR
            info = read(D_STATE_DIR / 'finished.json')
            self.sha = digest(adapter / 'adapter_model.safetensors')
            if self.sha != info['adapter_sha256']:
                raise ValueError('D_state checkpoint checksum mismatch')
            self.adapter_name = 'D_state'
            self.bias = np.array(info.get('bias_joint_val', [0.0, 0.0, 0.0, 0.0]), dtype=np.float64)
        else:
            adapter = F1_43_RUN / 'best'
            self.sha = digest(adapter / 'adapter_model.safetensors')
            if self.sha != read(F1_43_RUN / 'finished.json')['adapter_sha256']:
                raise ValueError('F1_43 checkpoint checksum mismatch')
            self.adapter_name = 'F1_43'
            self.bias = np.zeros(4, dtype=np.float64)

        self.model = PeftModel.from_pretrained(base, str(adapter), adapter_name=self.adapter_name)
        w = load_file(str(adapter / 'adapter_model.safetensors'))
        with torch.no_grad():
            for k, p in self.model.named_parameters():
                if 'lora_' in k and ('.' + self.adapter_name + '.') in k:
                    p.copy_(w[k.replace('.' + self.adapter_name + '.', '.')])
        sync_peft_devices(self.model)
        self.model.set_adapter(self.adapter_name)
        self.model.eval()
        self.digits = torch.tensor([self.tok.encode(n, add_special_tokens=False)[0] for n in '1234'], device=self.dev)

    @torch.inference_mode()
    def call(self, job):
        mode = job['mode']
        if mode == 'policy':
            x = job['data']
            if self.adapter_name == 'D_state' and 'view' in x:
                ids = encode_512(self.tok, state_selector_prompt(x, x['view'], x.get('meta')))
            else:
                ids = tokenize(self.tok, four(x))[-224:]
            inp = batch(self.tok, [ids], self.dev)
            lg = score(self.model, inp, self.digits).cpu().numpy()[0]
            if self.adapter_name == 'D_state' and 'view' in x:
                lg = lg + self.bias
            ex = np.exp(lg - np.max(lg))
            p = (ex / np.sum(ex)).tolist()
            return dict(proposal=ACTIONS[int(np.argmax(p))], probabilities=dict(zip(ACTIONS, p)),
                        adapter=self.adapter_name, sha256=self.sha)

        if mode not in ('part2', 'part2_compact', 'reply'):
            raise ValueError('Unknown generation task')

        ids = tokenize(self.tok, job['messages'])
        if len(ids) > 18000:
            raise ValueError('对话上下文过长，请开始新会话')

        if mode in ('part2', 'part2_compact'):
            inp = batch(self.tok, [ids], self.dev)
            max_tok = 84 if mode == 'part2_compact' else 900
            with self.model.disable_adapter():
                output = self.model.generate(**inp, max_new_tokens=max_tok, do_sample=False,
                                             use_cache=True, pad_token_id=self.tok.pad_token_id,
                                             temperature=None, top_k=None, top_p=None)
            seq = output[0, inp.input_ids.shape[1]:]
            return dict(text=self.tok.decode(seq, skip_special_tokens=True).strip(), tokens=int(len(seq)))

        # mode == 'reply': Batched Best-of-4 anti-repetition + anti-poetic plain-spoken generation
        inp1 = batch(self.tok, [ids], self.dev)
        inp3 = batch(self.tok, [ids, ids, ids], self.dev)
        with self.model.disable_adapter():
            g_out = self.model.generate(**inp1, max_new_tokens=84, do_sample=False,
                                        repetition_penalty=1.12, no_repeat_ngram_size=4,
                                        use_cache=True, pad_token_id=self.tok.pad_token_id,
                                        temperature=None, top_k=None, top_p=None)
            s_out = self.model.generate(**inp3, max_new_tokens=84, do_sample=True,
                                        temperature=0.72, top_p=0.92,
                                        repetition_penalty=1.15, no_repeat_ngram_size=4,
                                        use_cache=True, pad_token_id=self.tok.pad_token_id)
        g_txt = self.tok.decode(g_out[0, inp1.input_ids.shape[1]:], skip_special_tokens=True).strip()
        s_txts = [s.strip() for s in self.tok.batch_decode(s_out[:, inp3.input_ids.shape[1]:], skip_special_tokens=True)]
        cands = [g_txt] + s_txts
        prev_asst = job.get('prev_replies', [])
        best_txt, best_sc = g_txt, -1e9
        for idx, c in enumerate(cands):
            if not c:
                continue
            ov = max((jaccard(c, pa, 3) for pa in prev_asst), default=0.0)
            poetic_pen = 5.0 if POETIC_RE.search(c) else 0.0
            sc = -2.5 * ov - poetic_pen + (0.05 if idx == 0 else 0.0)
            if sc > best_sc:
                best_sc, best_txt = sc, c
        return dict(text=best_txt, candidates=cands, tokens=int(g_out.shape[1] - inp1.input_ids.shape[1]))

def main():
    with redirect_stdout(sys.stderr):
        worker = Relay()
    for line in sys.stdin:
        start = time.monotonic()
        try:
            with redirect_stdout(sys.stderr):
                out = worker.call(json.loads(line))
            out['seconds'] = round(time.monotonic() - start, 3)
        except Exception as exc:
            out = {'error': str(exc)}
        print(dumps(out), flush=True)

if __name__ == '__main__':
    main()
