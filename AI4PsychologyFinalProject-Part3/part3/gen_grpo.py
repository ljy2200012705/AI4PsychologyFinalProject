"""Two-turn sequence GRPO on a real Qwen3 LoRA. No response templates in policy sampling."""
import argparse,hashlib,math,random,time
from statistics import mean
import torch
from peft import PeftModel
from .common import Path,rows,save,read,dumps
from .model import load,batch
from .gen_base import tokenize,infer
from .gen_train import active,logps,sha,batches
from .gen_state import policy_prompt
from .gen_reward import score_batch,parse_reply,WEIGHTS
from .rl_math import normalize

GROUP=4
BATCH=8
LIMIT=88
GAMMA=.9
CLIP=.2
BETA=.04
LR=1.2e-6
SEED=317

def prompts(records):
    return [policy_prompt(r['x'],r['p2']['view']) for r in records]

@torch.no_grad()
def sample(net,tok,roots):
    net.eval()
    ids=[tokenize(tok,c) for c in prompts(roots)]
    inputs=batch(tok,ids)
    # No top-p / top-k truncation: importance ratios and KL use the same full vocabulary.
    gen=net.generate(**inputs,do_sample=True,max_new_tokens=LIMIT,temperature=1.0,top_p=1.,top_k=0,
        repetition_penalty=1.,use_cache=True,pad_token_id=tok.pad_token_id,
        return_dict_in_generate=True,output_scores=True)
    seq=gen.sequences[:,inputs.input_ids.shape[1]:]
    old=torch.stack([s.float().log_softmax(-1).gather(1,seq[:,j,None]).squeeze(1)
                     for j,s in enumerate(gen.scores)],dim=1).cpu().tolist()
    generated=[]
    for p,y,lp in zip(ids,seq.tolist(),old,strict=True):
        if tok.eos_token_id in y:
            y=y[:y.index(tok.eos_token_id)+1]
        elif tok.pad_token_id in y:
            y=y[:y.index(tok.pad_token_id)+1]
        raw=tok.decode(y,skip_special_tokens=True)
        obj=parse_reply(raw) if y[-1]==tok.eos_token_id else dict(action='invalid',reply='')
        generated.append(dict(prompt=p,completion=y,raw=raw,old=lp[:len(y)],parsed=obj))
    return generated

def returns(steps):
    if len(steps)==1:
        return steps[0]['reward']
    return (steps[0]['reward']+GAMMA*steps[1]['reward'])/(1+GAMMA)

def rollout(net,tok,group):
    roots=[dict(r,round=1) for r in group for _ in range(GROUP)]
    traces=[dict(id=r['id'],branch=i%GROUP,turns=[]) for i,r in enumerate(roots)]
    idx=list(range(len(roots)))
    for turn in (1,2):
        if not idx:
            break
        shots=sample(net,tok,roots)
        rated,following=score_batch(net,tok,roots,[s.pop('parsed') for s in shots],advance=turn==1)
        for j,r,s,v in zip(idx,roots,shots,rated,strict=True):
            traces[j]['turns'].append(dict(x=r['x'],view=r['p2']['view'],**s,**v))
        idx=[j for j,n in zip(idx,following) if n is not None]
        roots=[n for n in following if n is not None]
    scores=torch.tensor([returns(t['turns']) for t in traces],dtype=torch.float32).reshape(-1,GROUP)
    adv=normalize(scores).flatten().tolist()
    for tr,a,s in zip(traces,adv,scores.flatten().tolist()):
        tr.update(advantage=a,score=s)
    return traces

def fingerprint(net,adapter):
    h=hashlib.sha256()
    for k,p in net.named_parameters():
        if 'lora_' in k and ('.'+adapter+'.') in k:
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
    assert h.digest()!=hashlib.sha256().digest()
    return h.hexdigest()

def grpo_loss(lp,old,ref,mask,adv,w):
    ratio=(lp-old).clamp(-12,12).exp()
    gain=torch.minimum(ratio*adv,ratio.clamp(1.-CLIP,1.+CLIP)*adv)
    diff=(ref-lp).clamp(-12,12)
    kl=diff.exp()-1.-diff
    factor=mask*w/mask.sum(1,keepdim=True)
    loss=((BETA*kl-gain)*factor).sum()
    return loss,(kl*factor).sum().item(),(((ratio-1.).abs()>CLIP)*factor).sum().item()

def optimize(net,tok,traces,optim,params,micro=3):
    flat=[dict(row=t,adv=tr['advantage'],weight=1./(len(traces)*len(tr['turns'])))
          for tr in traces for t in tr['turns']]
    flat.sort(key=lambda v:len(v['row']['prompt']))
    chunks=[]
    net.eval()  # LoRA dropout is zero. Gradients remain enabled for the current adapter.
    net.set_adapter('sft_ref')
    with torch.no_grad():
        for group in batches(flat,micro):
            pairs=[(v['row']['prompt'],v['row']['completion']) for v in group]
            ref,_=logps(net,pairs,tok.pad_token_id)
            old=torch.tensor([v['row']['old']+[0.]*(ref.size(1)-len(v['row']['old'])) for v in group],device='cuda')
            a=torch.tensor([v['adv'] for v in group],device='cuda')[:,None]
            w=torch.tensor([v['weight'] for v in group],device='cuda')[:,None]
            chunks.append((pairs,ref.detach(),old,a,w))
            for v,z in zip(group,ref.tolist()):
                t=v['row']
                t['ref']=z[:len(t['old'])]
    net.set_adapter('default')
    assert all('lora_' in k and '.default.' in k for k,p in net.named_parameters() if p.requires_grad)
    stat=[]
    for iteration in range(2):
        optim.zero_grad(set_to_none=True)
        total=div=clip=0.
        for pairs,ref,old,a,w in chunks:
            lp,mask=logps(net,pairs,tok.pad_token_id)
            loss,kl,frac=grpo_loss(lp,old,ref,mask,a,w)
            loss.backward()
            total+=loss.item()
            div+=kl
            clip+=frac
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
        if not (math.isfinite(total) and norm>0 and math.isfinite(div)):
            raise ArithmeticError('No effective policy gradient or nonfinite loss')
        optim.step()
        stat.append(dict(loss=total,grad=norm,kl=div,clipped=clip))
    return stat

def dev_reward(net,tok,validation):
    raw=infer(net,tok,prompts(validation),LIMIT,base=False)
    scores,_=score_batch(net,tok,[dict(r,round=1) for r in validation],[parse_reply(x) for x in raw],False)
    return mean(s['reward'] for s in scores),scores

def run(out,smoke=False):
    t0=time.monotonic()
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    start=read('sft_done.json')
    assert sha('E/adapter_model.safetensors')==start['sha256']
    torch.manual_seed(SEED)
    rng=random.Random(SEED)
    tok,base=load()
    net=PeftModel.from_pretrained(base,'E',is_trainable=True).to('cuda')
    net.load_adapter('E',adapter_name='sft_ref',is_trainable=False)
    # Secondary adapters may be temporarily cast to the BF16 base dtype by PEFT.
    # Restore the saved FP32 tensors directly before asserting bit-identical policies.
    from safetensors.torch import load_file
    stored=load_file('E/adapter_model.safetensors')
    with torch.no_grad():
        for name,p in net.named_parameters():
            if '.sft_ref.' in name:
                p.copy_(stored[name.replace('.sft_ref.','.')])
    del stored
    net.set_adapter('default')
    net.config.use_cache=False
    params=active(net)
    assert sum(p.numel() for p in params)==read('sft_config.json')['trainable']
    frozen=fingerprint(net,'sft_ref')
    assert fingerprint(net,'default')==frozen
    optim=torch.optim.AdamW(params,lr=LR,weight_decay=0.,fused=True)
    roots=rows('data/rl_train.jsonl')
    dev=rows('data/rl_dev.jsonl')[:16]
    rng.shuffle(roots)
    if smoke:
        roots=roots[:BATCH]
    cfg=dict(seed=SEED,lr=LR,group=GROUP,batch=BATCH,inner=2,turns=2,beta=BETA,clip=CLIP,gamma=GAMMA,
             weights=WEIGHTS,roots=len(roots),max_tokens=LIMIT,training_sha=sha('data/rl_train.jsonl'),
             reference_sha=start['sha256'],reference_tensor_sha=frozen,smoke=smoke,
             selection='best mean greedy one-turn reward on first 16 dev cases every 8 batches; earliest tie')
    save(out/'config.json',cfg)
    print('GRPO',dumps(cfg),flush=True)
    best=-math.inf
    curve=[]
    for i,group in enumerate(batches(roots,BATCH),1):
        traces=rollout(net,tok,group)
        # Unusable simulator or judge outputs are missing data, not negative feedback.
        for g in batches(traces,GROUP):
            if any((not t['feedback'] or t['components'] is None)
                   and 'format' not in t['penalties'] and 'unsafe' not in t['penalties']
                   for tr in g for t in tr['turns']):
                for tr in g:
                    tr['excluded']=True
                    tr['advantage']=0.
        flat=[t for tr in traces for t in tr['turns']]
        active_groups=sum(any(t['advantage'] for t in g) for g in batches(traces,GROUP))
        if not active_groups:
            raise ValueError('all groups flat, check judge')
        judge_ok=sum(t['components'] is not None for t in flat)
        if judge_ok<len(flat)*.90:
            save(out/'judge_failure.json',traces)
            raise ValueError('judge parse rate below threshold')
        before=fingerprint(net,'default') if i==1 else None
        updates=optimize(net,tok,[t for t in traces if not t.get('excluded')],optim,params)
        save(out/'branches'/f'{i:03}.jsonl',traces)
        summary=dict(batch=i,step=i*2,trajectories=len(traces),valid_groups=active_groups,
                     mean_return=mean(t['score'] for t in traces),turns=len(flat),judge_ok=judge_ok,
                     invalid=sum(t['action']=='invalid' for t in flat),tokens=sum(len(t['completion']) for t in flat),
                     p2_fallback=sum(t['fallback'] for t in flat),updates=updates,
                     trained_tokens=sum(len(t['completion']) for tr in traces if not tr.get('excluded') for t in tr['turns']),
                     excluded=sum(bool(t.get('excluded')) for t in traces),
                     seconds=round(time.monotonic()-t0,2),peak_gb=round(torch.cuda.max_memory_allocated()/1e9,2))
        if i==1:
            after=fingerprint(net,'default')
            assert before!=after and fingerprint(net,'sft_ref')==frozen
            save(out/'proof.json',dict(before=before,after=after,ref_after=frozen,**summary))
        curve.append(summary)
        print(dumps(summary),flush=True)
        save(out/'curve.json',curve)
        if smoke or i%8==0 or i*BATCH>=len(roots):
            if not smoke:
                reward,examples=dev_reward(net,tok,dev)
                save(out/'dev'/f'{i:03}.json',dict(reward=reward,items=examples))
                print('dev',i,reward,flush=True)
            else:
                reward=summary['mean_return']
            if reward>best:
                best=reward
                net.save_pretrained(out/'best',selected_adapters=['default'],safe_serialization=True)
                save(out/'best.json',dict(step=i*2,reward=reward))
    assert fingerprint(net,'sft_ref')==frozen and sha('E/adapter_model.safetensors')==start['sha256']
    final=dict(steps=len(curve)*2,best=read(out/'best.json'),adapter_sha=sha(out/'best/adapter_model.safetensors'),
               reference_sha=start['sha256'],reference_equal=True,elapsed=round(time.monotonic()-t0,2))
    for k in ('trajectories','turns','tokens','trained_tokens','excluded','valid_groups','invalid','judge_ok','p2_fallback'):
        final[k]=sum(c[k] for c in curve)
    assert final['adapter_sha']!=final['reference_sha']
    save(out/'done.json',final)
    print('finished',dumps(final))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True)
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    run(args.out,args.smoke)
