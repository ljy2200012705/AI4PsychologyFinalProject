"""Offline four-action policy inference. No controller and no live Part2 connection."""
import argparse
from .common import Path,read,dumps,save
from .rl_env import ACTIONS,NAMES,prompt

def run(adapter,inputs):
    import torch
    from peft import PeftModel
    from .model import load,encode
    from torch.nn.functional import linear
    from .rl_sft import digits
    tok,base=load()
    model=PeftModel.from_pretrained(base,str(adapter)).to('cuda').eval()
    tokens=digits(tok)
    output=[]
    with torch.no_grad():
        head=model.get_base_model().lm_head.weight.index_select(0,tokens)
        for i in range(0,len(inputs),4):
            xs=inputs[i:i+4]
            seq=[encode(tok,prompt(x))[-224:] for x in xs]
            seq+=[[tok.pad_token_id]]*(4-len(xs))
            ids=torch.tensor([s+[tok.pad_token_id]*(224-len(s)) for s in seq],device='cuda')
            pos=torch.tensor([len(s)-1 for s in seq],device='cuda')
            h=model.get_base_model().model(input_ids=ids,use_cache=False).last_hidden_state
            probabilities=linear(h[torch.arange(4,device='cuda'),pos],head).float().softmax(-1)
            for x,p in zip(xs,probabilities.tolist()):
                j=p.index(max(p))
                output.append(dict(action=ACTIONS[j],name=NAMES[j],probabilities=dict(zip(ACTIONS,p))))
    return output

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('input',help='JSON array of fictional observations')
    ap.add_argument('--adapter',help='LoRA folder. By default use the GRPO model selected on development data.')
    ap.add_argument('--output')
    args=ap.parse_args()
    inputs=read(args.input)
    if not isinstance(inputs,list) or not all(isinstance(x.get('text'),str) and isinstance(x.get('history',[]),list) for x in inputs):
        raise ValueError('期待一个 JSON 数组，每项包含 text，可选 history 列表和 cue')
    adapter=args.adapter or read('results/rl_selection.json')['grpo_path']
    answer=run(adapter,inputs)
    if args.output:
        save(args.output,answer)
    print(dumps(answer))
