"""Train a new balanced LoRA. Keep the earlier A/B/C baseline intact."""
import torch, time, random, argparse, math, os, hashlib, gc
import transformers, peft
from collections import Counter
from .common import MODEL, Path, save, dumps, read
from .model import load, encode, score, batch
from .graph import GraphSteps
from .rl_env import examples, prompt, ACTIONS

def digits(tok):
    ids=[tok.encode(s,add_special_tokens=False) for s in '1234']
    assert all(len(a)==1 for a in ids)
    return torch.tensor([a[0] for a in ids],device='cuda')

def metrics(labels,preds):
    m=[[0]*4 for _ in range(4)]
    for a,b in zip(labels,preds):
        m[a][b]+=1
    f1=[2*m[k][k]/max(1,sum(m[k])+sum(row[k] for row in m)) for k in range(4)]
    return dict(n=len(labels),accuracy=sum(m[k][k] for k in range(4))/len(labels),macro_f1=sum(f1)/4,
                f1=dict(zip(ACTIONS,f1)),matrix=m)

@torch.no_grad()
def validation(net,tok,dev):
    net.eval()
    labels=digits(tok)
    preds=[]
    for i in range(0,len(dev),16):
        pred=score(net,batch(tok,[a for a,b in dev[i:i+16]]),labels).argmax(-1)
        preds.extend(pred.tolist())
    return metrics([v for _,v in dev],preds)

def sft(out):
    if (out/'D'/'adapter_model.safetensors').exists():
        raise ValueError('Provide a fresh output folder for SFT')
    t0=time.monotonic()
    torch.manual_seed(42)
    tok,base=load()
    net=peft.get_peft_model(base,peft.LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,
         target_modules=['q_proj','k_proj','v_proj','o_proj'],task_type='CAUSAL_LM',bias='none'))
    train=examples('train')
    counts=Counter(a for x,a,_ in train)
    assert list(sorted(counts.values()))==[192]*4
    def pack(values):
        return sorted([(encode(tok,prompt(x))[-224:],y) for x,y,_ in values],key=lambda x:len(x[0]))
    dev=pack(examples('dev'))
    data=pack(train)
    params=[p for p in net.parameters() if p.requires_grad]
    epochs=2
    cfg=dict(seed=42,model=MODEL,lr=3e-5,epochs=epochs,r=16,alpha=32,dropout=.05,
        train_n=len(train),sources=Counter(v for _,_,v in train),classes={ACTIONS[i]:counts[i] for i in range(4)},
        micro_batch=4,accum=4,training_sha256=hashlib.sha256(dumps(train).encode()).hexdigest(),
        max_length=224,device=torch.cuda.get_device_name(),versions=[str(torch.__version__),transformers.__version__,peft.__version__])
    save(out/'sft_config.json',cfg)
    print(cfg,flush=True)
    opt=torch.optim.AdamW(params,lr=cfg['lr'],fused=True)
    schedule=transformers.get_linear_schedule_with_warmup(opt,6,epochs*len(data)//16)
    net.train()
    graphs=GraphSteps(net,params,digits(tok),4,tok.pad_token_id,data)
    best=-1
    rng=random.Random(42)
    history=[];curve=[]
    for ep in range(epochs):
        net.train()
        # Mix lengths and classes rather than optimize homogeneous, sorted batches.
        rng.shuffle(data)
        for i in range(0,len(data),16):
            opt.zero_grad(set_to_none=False)
            loss=graphs.update(data[i:i+16]).item()
            if not math.isfinite(loss):
                raise ValueError('nonfinite loss')
            torch.nn.utils.clip_grad_norm_(params,1.)
            opt.step()
            schedule.step()
            curve.append(dict(step=len(curve)+1,loss=loss,elapsed_s=round(time.monotonic()-t0,2)))
            if i%160==0:
                print(curve[-1],flush=True)
        m=validation(net,tok,dev)
        history.append(dict(epoch=ep+1,**m))
        print('SFT_DEV',history[-1],flush=True)
        if m['macro_f1']>best:
            best=m['macro_f1']
            net.save_pretrained(out/'D',save_embedding_layers=False)
            save(out/'sft_best.json',history[-1])
        save(out/'sft_history.json',history)
        save(out/'sft_curve.json',curve)
    print('SFT_COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='results/rl_v1')
    sft(Path(p.parse_args().out))
