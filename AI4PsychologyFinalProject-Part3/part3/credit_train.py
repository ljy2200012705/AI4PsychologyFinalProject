"""Run the fixed E/F comparison on one GPU, starting each trial from the same D snapshot."""
import argparse, math, random, hashlib, time, os, sys, traceback
from datetime import datetime, timezone
from pathlib import Path
import torch
from torch.nn import functional as F
from peft import PeftModel
from .common import save, read, dumps, MODEL
from .model import load
from .rl_math import GraphPolicy, normalize
from .rl_sft import digits
from .grpo import Runner
from .simulator import starts, observe
from .credit import (BATCH, GROUP, VARIANTS, SEEDS, LR, TEMPERATURE, CLIP, BETA, GAMMA,
                     sample, audit_batch, fresh_cases, process_metrics)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def status(root, state, **values):
    data=dict(time=stamp(),pid=os.getpid(),state=state,**values)
    save(root/'status.json',data)
    print(dumps(data),flush=True)

def evaluate(sim,out):
    result={}
    for split in ('test','fresh'):
        dest=out/(split+'_trajectories.json')
        metrics=sim.evaluate(split,dest,cases=fresh_cases() if split=='fresh' else None)
        paths=read(dest)
        assert len(paths)==(96 if split=='fresh' else 80)
        result[split]=dict(**metrics,**process_metrics(paths))
    save(out/'evaluation.json',result)
    return result

@torch.no_grad()
def restore(policy,values):
    torch._foreach_copy_(policy.params,values)

@torch.no_grad()
def difference(policy):
    return max((a-b).abs().max().item() for a,b in zip(policy.params,policy.ref))

def train_one(root,model,sim,variant,seed,trial):
    policy=sim.policy
    out=root/f'{variant}_{seed}'
    out.mkdir()
    restore(policy,policy.ref)
    policy.reference.clear()
    assert difference(policy)==0
    users=list(starts('train'))
    random.Random(seed).shuffle(users)
    assert len(users)==192 and len(users)%BATCH==0
    torch.manual_seed(seed)
    opt=torch.optim.AdamW(policy.params,lr=LR,weight_decay=0.,fused=True)
    curve,history=[],[]
    best,selected=None,None
    ident=dict(trial=trial,variant=variant,seed=seed)
    status(root,'SAMPLING',**ident)
    begin=time.monotonic()
    for start in range(0,len(users),BATCH):
        step=start//BATCH+1
        block=users[start:start+BATCH]
        keys,meta,stats,records=sample(sim,block,variant)
        audit_batch(block,variant,records)
        if step==1:
            torch.testing.assert_close(meta[:,:4],meta[:,4:8],atol=.001,rtol=.0001)
        torch.testing.assert_close(F.log_softmax(policy.logits(keys)/TEMPERATURE,-1),meta[:,:4],atol=.003,rtol=.0001)
        first=policy.update(keys,meta,opt)
        last=policy.update(keys,meta,opt)
        if not all(math.isfinite(x) for x in first+last):
            raise ArithmeticError('Nonfinite gradients')
        entry=dict(step=step,updates=step*2,loss=last[0],kl_before=first[1],kl=last[1],grad_norm=first[2],
                   elapsed_s=round(time.monotonic()-begin,1),**stats)
        if step==1 or step%6==0:
            entry['max_abs_delta']=difference(policy)
            if not entry['max_abs_delta']>0:
                raise ArithmeticError('LoRA parameters unchanged')
        curve.append(entry)
        save(out/'curve.json',curve)
        save(out/'branches'/f'{step:02}.json',dict(step=step,initial=[observe(u) for u in block],groups=records))
        status(root,'TRAINING',**ident,**entry)
        if step%6==0:
            score=dict(step=step,**sim.evaluate('dev'))
            history.append(score)
            save(out/'dev.json',history)
            print('DEVELOPMENT',dumps(score),flush=True)
            if best is None or score['reward']>best['reward']:
                selected=[p.detach().clone() for p in policy.params]
                best=score
                model.save_pretrained(out/'best',save_embedding_layers=False)
                save(out/'best_dev.json',best)
    restore(policy,selected)
    weight_hash=digest(out/'best'/'adapter_model.safetensors')
    assert best==max(history,key=lambda s:s['reward'])
    assert weight_hash!=read(root/'config.json')['reference_sha256']
    score=evaluate(sim,out)
    stats={k:sum(c[k] for c in curve) for k in ('groups','active','actor_turns','env_steps','sampling_states','optimization_states','branches')}
    summary=dict(**ident,**stats,updates=len(curve)*2,selected_step=best['step'],best_dev=best['reward'],
                 seconds=round(time.monotonic()-begin,1),adapter_sha256=weight_hash,eval=score)
    save(out/'finished.json',summary)
    status(root,'TRIAL_COMPLETE',**ident,selected_step=best['step'],elapsed_s=summary['seconds'])
    return summary

REFERENCE_SHA256='22386e50c52d8b90b9c6bc0865b1c096fcd9c1aca0b14f86680d59181fa1a432'

def run(root,ref,reference_sha256=REFERENCE_SHA256):
    status(root,'LOADING',gpu=os.getenv('CUDA_VISIBLE_DEVICES'),device=torch.cuda.get_device_name())
    fingerprint=digest(ref/'adapter_model.safetensors')
    if fingerprint != reference_sha256:
        raise ValueError('Reference adapter SHA-256 mismatch')
    assert normalize(torch.full((8,8),1.95)).count_nonzero().item()==0
    cfg=dict(start=stamp(),reference_sha256=fingerprint,reference_path=str(ref),model=MODEL,
             variant_order=VARIANTS,seeds=SEEDS,batch=BATCH,group_size=GROUP,temperature=TEMPERATURE,
             beta=BETA,lr=LR,gamma=GAMMA,clip=CLIP,updates_per_batch=2,batches=24,validation_every=6,
             selection='maximum mean discounted dev return, first in ties',torch_version=str(torch.__version__),
             source_sha256={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')})
    save(root/'config.json',cfg)
    torch.manual_seed(42)
    tok,base=load()
    model=PeftModel.from_pretrained(base,str(ref),is_trainable=True).to('cuda').eval()
    params=[p for p in model.parameters() if p.requires_grad]
    count=sum(p.numel() for p in params)
    assert count==15335424
    status(root,'CUDA_GRAPH',trainable=count)
    policy=GraphPolicy(model,params,digits(tok),tok.pad_token_id,TEMPERATURE,CLIP,BETA)
    sim=Runner(policy,tok,temperature=TEMPERATURE)
    status(root,'BASELINE',trainable=count)
    save(root/'D'/'dev.json',sim.evaluate('dev'))
    baseline=evaluate(sim,root/'D')
    result=[]
    for seed in SEEDS:
        for variant in VARIANTS:
            result.append(train_one(root,model,sim,variant,seed,len(result)+1))
            save(root/'all_trials.json',dict(baseline=baseline,trials=result))
    status(root,'TRAINING_COMPLETE',trials=len(result),updates=sum(m['updates'] for m in result))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('output',type=Path)
    ap.add_argument('reference',type=Path)
    ap.add_argument('--reference-sha256', default=REFERENCE_SHA256,
                    help='Expected hash when reproducing with a newly trained reference')
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    try:
        run(args.output,args.reference,args.reference_sha256)
    except BaseException as exc:
        status(args.output,'FAILED',error=repr(exc))
        raise
