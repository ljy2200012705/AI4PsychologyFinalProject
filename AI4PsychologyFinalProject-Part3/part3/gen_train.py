"""Teacher-forced action and reply SFT, plus token log probabilities shared by GRPO."""
import hashlib,json,math,random,time
from collections import Counter
import torch
from torch.nn import functional as F
from transformers import get_cosine_schedule_with_warmup
from peft import get_peft_model,LoraConfig
from .common import Path,read,rows,save,dumps,MODEL
from .model import load
from .gen_base import tokenize,infer
from .gen_state import policy_prompt

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def active(net):
    return [p for p in net.parameters() if p.requires_grad]

def pack(pairs,pad,device='cuda'):
    """Left-pad prompts and right-pad completions. Predict completion t from position prefix+t-1."""
    width=max(len(p) for p,y in pairs)
    length=max(len(y) for p,y in pairs)
    if not all(p and y for p,y in pairs):
        raise ValueError('empty input')
    prompts=torch.tensor([[pad]*(width-len(p))+p for p,y in pairs],device=device)
    answers=torch.tensor([y+[pad]*(length-len(y)) for p,y in pairs],device=device)
    valid=torch.tensor([[True]*len(y)+[False]*(length-len(y)) for p,y in pairs],device=device)
    prefix=torch.tensor([[False]*(width-len(p))+[True]*len(p) for p,y in pairs],device=device)
    ids=torch.cat([prompts,answers[:,:-1]],dim=1)
    att=torch.cat([prefix,valid[:,:-1]],dim=1).long()
    pos=(att.cumsum(1)-1).clamp_min(0)
    return dict(input_ids=ids,attention_mask=att,position_ids=pos),answers,valid

def logps(net,pairs,pad,device='cuda'):
    inp,gold,mask=pack(pairs,pad,device)
    logits=net(**inp,use_cache=False,logits_to_keep=gold.size(1)).logits.float()
    logp=-F.cross_entropy(logits.reshape(-1,logits.size(-1)),gold.flatten(),reduction='none').view_as(gold)
    return logp.masked_fill(~mask,0),mask

def encode_sft(tok,records):
    data=[]
    for r in records:
        p=tokenize(tok,policy_prompt(r['x'],r['p2']['view']))
        content=dumps(r['target'])
        y=tok.encode(content,add_special_tokens=False)+[tok.eos_token_id]
        assert tok.decode(y[:-1])==content and len(p)+len(y)<=1024 and len(y)<=96
        data.append((p,y))
    return data

def batches(data,n):
    for i in range(0,len(data),n):
        yield data[i:i+n]

@torch.no_grad()
def evaluate(net,tok,data):
    net.eval()
    loss=0
    count=0
    for part in batches(data,4):
        lp,mask=logps(net,part,tok.pad_token_id)
        loss-=lp.sum().item()
        count+=mask.sum().item()
    return loss/count

def train():
    t0=time.monotonic()
    if Path('E').exists():
        raise FileExistsError('E already exists. Use an isolated run directory.')
    torch.manual_seed(73)
    stats=read('data/prepared.json')
    tok,base=load()
    net=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.0,
             target_modules=['q_proj','k_proj','v_proj','o_proj'],task_type='CAUSAL_LM',bias='none'))
    net.config.use_cache=False
    params=active(net)
    assert all('lora_' in k for k,p in net.named_parameters() if p.requires_grad)
    train=encode_sft(tok,rows('data/sft.jsonl'))
    dev=encode_sft(tok,rows('data/dev.jsonl'))
    cfg=dict(model=MODEL,seed=73,epochs=2,lr=6e-5,batch=12,micro=3,train=len(train),dev=len(dev),
            trainable=sum(p.numel() for p in params),target='JSON action + reply + eos',train_sha=sha('data/sft.jsonl'),
            completion_tokens_per_epoch=sum(len(y) for p,y in train),device=torch.cuda.get_device_name())
    print('SFT',dumps(cfg),flush=True)
    save('sft_config.json',cfg)
    n=math.ceil(len(train)/cfg['batch'])*cfg['epochs']
    optim=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=.01,fused=True)
    sched=get_cosine_schedule_with_warmup(optim,5,n)
    rng=random.Random(cfg['seed'])
    start_loss=evaluate(net,tok,dev)
    history=[dict(step=0,dev_nll=start_loss)]
    curve=[]
    best=math.inf
    print('initial dev',start_loss,flush=True)
    for epoch in range(1,cfg['epochs']+1):
        net.train()
        rng.shuffle(train)
        for group in batches(train,cfg['batch']):
            optim.zero_grad(set_to_none=True)
            nlabels=sum(len(y) for p,y in group)
            loss=0.
            for pair in batches(group,cfg['micro']):
                lp,_=logps(net,pair,tok.pad_token_id)
                scaled=-lp.sum()/nlabels
                scaled.backward()
                loss+=scaled.item()
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
            assert norm>0 and math.isfinite(loss)
            optim.step()
            sched.step()
            row=dict(step=len(curve)+1,epoch=epoch,nll=loss,grad=norm,tokens=nlabels,seconds=round(time.monotonic()-t0,2))
            curve.append(row)
            save('sft_curve.json',curve)
            if len(curve)==1 or len(curve)%5==0:
                print(dumps(row),flush=True)
        nll=evaluate(net,tok,dev)
        point=dict(epoch=epoch,step=len(curve),dev_nll=nll)
        history.append(point)
        print('dev',dumps(point),flush=True)
        save('sft_dev.json',history)
        if nll<best:
            best=nll
            net.save_pretrained('E',safe_serialization=True)
            save('sft_best.json',point)
    assert len(curve)==n and best<start_loss
    record=dict(steps=n,best=read('sft_best.json'),sha256=sha('E/adapter_model.safetensors'),
                tokens=sum(r['tokens'] for r in curve),elapsed=round(time.monotonic()-t0,2),
                peak_gb=round(torch.cuda.max_memory_allocated()/1e9,3))
    save('sft_done.json',record)
    print('SFT complete',dumps(record))

if __name__=='__main__':
    train()
