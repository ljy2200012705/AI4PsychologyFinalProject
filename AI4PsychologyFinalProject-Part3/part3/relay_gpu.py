"""Private stdin/stdout worker on psych-gpu. One Qwen base, adapter only for the four-action selector."""
import json
import sys
import time
from contextlib import redirect_stdout
import torch
from peft import PeftModel
from .model import load
from .rl_env import prompt, ACTIONS
from .common import dumps, Path, read
from .rl_check import digest

RUN = Path('results/credit_20261215a/experiment/F1_43')

class Relay:
    def __init__(self):
        adapter = RUN / 'best'
        self.sha = digest(adapter/'adapter_model.safetensors')
        if self.sha != read(RUN/'finished.json')['adapter_sha256']:
            raise ValueError('F1_43 checkpoint checksum mismatch')
        self.tok, base = load()
        self.model = PeftModel.from_pretrained(base,str(adapter)).to('cuda').eval()
        self.digits = torch.tensor([self.tok.encode(n,add_special_tokens=False)[0] for n in '1234'], device='cuda')

    def encode(self, messages):
        return self.tok.apply_chat_template(messages,add_generation_prompt=True,
                 enable_thinking=False,tokenize=True,return_tensors='pt').to('cuda')

    @torch.inference_mode()
    def call(self, job):
        mode=job['mode']
        if mode=='policy':
            x=job['data']
            seq=self.encode(prompt(x))[:,-224:]
            pos=seq.shape[-1]-1
            ids=torch.nn.functional.pad(seq,(0,223-pos),value=self.tok.pad_token_id)
            base=self.model.get_base_model()
            h=base.model(input_ids=ids,use_cache=False).last_hidden_state[:,pos]
            scores=torch.nn.functional.linear(h,base.lm_head.weight.index_select(0,self.digits))
            p=scores.float().softmax(-1)[0].tolist()
            return dict(proposal=ACTIONS[p.index(max(p))],probabilities=dict(zip(ACTIONS,p)),
                        adapter='F1_43',sha256=self.sha)
        if mode not in ('part2','reply'):
            raise ValueError('Unknown generation task')
        ids=self.encode(job['messages'])
        if ids.shape[1]>18000:
            raise ValueError('对话上下文过长，请开始新会话')
        with self.model.disable_adapter():
            output=self.model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),
                 max_new_tokens=900 if mode=='part2' else 110,do_sample=False,
                 use_cache=True,pad_token_id=self.tok.pad_token_id)
        seq=output[0,ids.shape[1]:]
        return dict(text=self.tok.decode(seq,skip_special_tokens=True).strip(),tokens=len(seq))

def main():
    with redirect_stdout(sys.stderr):
        worker=Relay()
    for line in sys.stdin:
        start=time.monotonic()
        try:
            with redirect_stdout(sys.stderr):
                out=worker.call(json.loads(line))
            out['seconds']=round(time.monotonic()-start,3)
        except Exception as exc:
            out={'error':str(exc)}
        print(dumps(out),flush=True)

if __name__=='__main__':
    main()
