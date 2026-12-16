"""Choice-constrained next-token SFT. Only digit logits participate in loss."""
import random, time, os, math, argparse, hashlib
import torch, peft, transformers
from torch.nn import functional as F
from peft import LoraConfig, get_peft_model
from .model import load, encode, batch, label_tokens, score
from .prompt import selector, SYSTEM
from .common import LABELS, MODEL, save, rows, Path, read
from .metrics import classify

def train():
    ap=argparse.ArgumentParser()
    ap.add_argument('--batch',type=int,default=2)
    ap.add_argument('--accum',type=int,default=8)
    ap.add_argument('--out',default='results/train')
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--checkpointing',action='store_true')
    ap.add_argument('--graph',action='store_true')
    args=ap.parse_args()
    out=Path(args.out)
    if args.smoke:
        out=out/'smoke'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'history.json').exists():
        raise FileExistsError('已有结果，请换 --out 目录')
    rng=random.Random(42)
    torch.manual_seed(42)
    tok,base=load()
    net=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=['q_proj','k_proj','v_proj','o_proj'],bias='none',task_type='CAUSAL_LM'))
    if args.checkpointing:
        net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    net.print_trainable_parameters()
    digits=label_tokens(tok)
    trainrows=rows('data/train.jsonl')
    import re
    zh=[x for x in rows('data/zh.jsonl') if not re.search(r'[a-zA-Z]{4,}',x['current_text'])]
    val=rows('data/val.jsonl')
    assert {x['source_id'] for x in zh}<={x['id'] for x in trainrows}
    assert not {x['id'] for x in val} & {x['id'] for x in trainrows}
    trainrows+=zh
    if args.smoke:
        trainrows=trainrows[:32]
        val=val[:12]
    def pack(xs):
        return sorted([(encode(tok,selector(x,True)),LABELS.index(x['label'])) for x in xs],key=lambda p:len(p[0]))
    trainset=pack(trainrows)
    dev=pack(val)
    epochs=1 if args.smoke else 3
    params=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=.01,fused=True)
    size=args.batch*args.accum
    steps=math.ceil(len(trainset)/size)
    schedule=transformers.get_linear_schedule_with_warmup(opt,max(1,int(.03*steps*epochs)),steps*epochs)
    config=dict(vars(args),seed=42,model=MODEL,epochs=epochs,lr=1e-4,warmup=.03,rank=16,alpha=32,dropout=.05,
                train_n=len(trainset),train_zh=len(zh),val_n=len(dev),prompt=SYSTEM,
                max_length=2048,max_used=len(trainset[-1][0]),bf16=True,versions=[str(torch.__version__),transformers.__version__,peft.__version__],
                hw=torch.cuda.get_device_name(),trainable=sum(p.numel() for p in params),
                hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['data/train.jsonl','data/zh.jsonl','data/val.jsonl']})
    save(out/'config.json',config)
    print(config,flush=True)
    best=-1
    start=time.monotonic()
    if args.graph:
        from .graph import GraphSteps
        net.train()
        graphs=GraphSteps(net,params,digits,args.batch,tok.pad_token_id,trainset)
    hist=[]
    curve=[]
    for epoch in range(1,epochs+1):
        net.train()
        groups=[trainset[i:i+size] for i in range(0,len(trainset),size)]
        # First update includes the maximum length to expose any capacity issue early.
        longest=groups.pop()
        rng.shuffle(groups)
        groups.insert(0,longest)
        for step,group in enumerate(groups,1):
            opt.zero_grad(set_to_none=not args.graph)
            value=graphs.update(group) if args.graph else 0
            for i in ([] if args.graph else range(0,len(group),args.batch)):
                part=group[i:i+args.batch]
                ids=batch(tok,[a for a,b in part])
                target=torch.tensor([b for a,b in part],device='cuda')
                loss=F.cross_entropy(score(net,ids,digits),target,reduction='sum')/len(group)
                loss.backward()
                value=value+loss.detach()
            torch.nn.utils.clip_grad_norm_(params,1.)
            opt.step()
            schedule.step()
            val_loss=value.item()
            if not math.isfinite(val_loss):
                raise RuntimeError('loss 非有限值')
            curve.append(dict(epoch=epoch,step=len(curve)+1,loss=val_loss,lr=schedule.get_last_lr()[0],elapsed=round(time.monotonic()-start,2)))
            if step<=2 or step%20==0 or step==steps:
                print(curve[-1], 'peakGB',round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
                save(out/'curve.json',curve)
        net.eval()
        predictions=[]
        with torch.no_grad():
            for i in range(0,len(dev),8):
                ids=batch(tok,[a for a,b in dev[i:i+8]])
                predictions.extend(LABELS[k] for k in score(net,ids,digits).argmax(-1).tolist())
        result=classify([LABELS[b] for a,b in dev],predictions)
        hist.append(dict(epoch=epoch,**result))
        if result['macro_f1']>best:
            best=result['macro_f1']
            net.save_pretrained(out/'best',save_embedding_layers=False)
            save(out/'best_epoch.json',hist[-1])
        print('epoch',epoch,result,flush=True)
        save(out/'history.json',hist)
    print('TRAIN_COMPLETE',flush=True)
if __name__=='__main__':
    train()
