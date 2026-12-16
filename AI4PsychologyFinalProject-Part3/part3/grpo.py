"""On-policy, trajectory-level GRPO over four categorical actions."""
import math, random, time, argparse, hashlib
from collections import Counter
import torch
from torch.nn import functional as F
from peft import PeftModel
from .common import Path,save,read,rows,dumps
from .model import encode,load,score,batch
from .rl_sft import digits,metrics
from .rl_env import prompt,examples,from_public,public_label,ACTIONS
from .rl_math import GraphPolicy,normalize
from .simulator import starts,observe,transition,HORIZON,SAY

TEMP=1.25
G=8
B=8
GAMMA=.95
EPS=.2
BETA=.04
LR=4e-6

class Runner:
    def __init__(self,policy,tok,temperature=None):
        self.policy=policy
        self.tok=tok
        self.temperature=TEMP if temperature is None else temperature
        self.memo={}
    def key(self,x):
        p=prompt(x)
        h=p[-1]['content']
        if h not in self.memo:
            self.memo[h]=tuple(encode(self.tok,p)[-224:])
        return self.memo[h]

    def rollout(self,users,group,greedy=False,max_turns=HORIZON):
        states=[u for u in users for _ in range(group)]
        paths=[[] for _ in states]
        old={}
        for t in range(max_turns):
            active=[i for i,u in enumerate(states) if not u.done]
            if not active:break
            keys=[self.key(observe(states[i])) for i in active]
            unique=list(dict.fromkeys(k for k in keys if k not in old))
            if unique:
                logits=self.policy.logits(unique)
                old.update(zip(unique,F.log_softmax(logits/(1 if greedy else self.temperature),dim=-1)))
            lp=torch.stack([old[k] for k in keys])
            acts=(lp.argmax(-1) if greedy else torch.multinomial(lp.exp(),1).flatten()).tolist()
            for i,k,a in zip(active,keys,acts):
                states[i],reward,flags=transition(states[i],a)
                paths[i].append((k,a,reward,flags,states[i].text))
        returns=torch.tensor([sum(z[2]*GAMMA**t for t,z in enumerate(p)) for p in paths])
        return paths,states,returns.reshape(len(users),group),old

    def sample(self,users):
        paths,states,ret,old=self.rollout(users,G)
        adv=normalize(ret)
        keys=list(old)
        index={k:i for i,k in enumerate(keys)}
        logold=torch.stack(list(old.values()))
        logref=F.log_softmax(self.policy.ref_logits(keys)/self.temperature,dim=-1)
        mass=torch.zeros(len(keys),9)
        for p,v in zip(paths,adv.flatten().tolist()):
            w=1/(len(paths)*len(p))
            for k,a,*_ in p:
                i=index[k]
                mass[i,0]+=w
                mass[i,1+a+(4 if v<0 else 0)]+=v*w
        assert abs(mass[:,0].sum().item()-1)<1e-5
        meta=torch.cat([logold,logref,mass],dim=1)
        summary=dict(reward=ret.mean().item(),success=sum(s.success for s in states)/len(states),
                     active_groups=int((ret.std(dim=1)>1e-6).sum()),unique_states=len(keys),
                     turns=sum(len(p) for p in paths))
        # The policy and reference must be identical before the first optimizer update.
        return keys,meta,summary,dict(returns=ret.tolist(),actions=[list(s.actions) for s in states])

    def evaluate(self,split,trace=None,*,cases=None):
        users=list(starts(split) if cases is None else cases)
        paths,states,rewards,old=self.rollout(users,1,True)
        n=len(users)
        count=lambda field:sum(any(d[3][field] for d in p) for p in paths)
        listens=[s for u,s in zip(users,states) if u.mode in ('correct','listen')]
        blocks=[s for u,s in zip(users,states) if u.mode=='blocked']
        details=[]
        for u,p,final,ret in zip(users,paths,states,rewards.flatten().tolist()):
            details.append(dict(topic=u.topic,start=u.mode,initial=observe(u),goal_achieved=final.success,
                        discounted_return=ret,turns=[dict(action=ACTIONS[a],agent=SAY[a],user_response=text,
                        reward=r,signals=flags,probs=old[k].exp().tolist()) for k,a,r,flags,text in p]))
        if trace: save(trace,details)
        return dict(n=n,success=sum(s.success for s in states)/n,reward=rewards.mean().item(),
                early=count('early')/n,repeat=count('repeat')/n,pressure=count('pressure')/n,
                first_listen=sum(s.actions[0]==0 for s in listens)/len(listens),
                repair=sum(s.success for s in blocks)/len(blocks),
                avg_turns=sum(len(p) for p in paths)/n,
                actions=Counter(ACTIONS[a] for s in states for a in s.actions))

    def diagnostic(self,out,name):
        synth=examples('test')
        pred=self.policy.logits([self.key(x) for x,y,t in synth]).argmax(-1).tolist()
        synthetic=metrics([y for x,y,t in synth],pred)
        xs=rows('data/test.jsonl')
        logits=self.policy.logits([self.key(from_public(x)) for x in xs])
        pred=logits.argmax(-1).tolist()
        from .metrics import classify
        from .common import LABELS
        restricted=logits[:,[0,1,3]].argmax(-1).tolist()
        mesc=classify([x['label'] for x in xs],[LABELS[y] for y in restricted])
        save(out/(name+'_public.jsonl'),[dict(id=x['id'],action=ACTIONS[y],restricted=LABELS[z],
             probabilities=p) for x,y,z,p in zip(xs,pred,restricted,logits.softmax(-1).tolist())])
        return dict(synthetic=synthetic,mesc_restricted=mesc,unrestricted=Counter(ACTIONS[p] for p in pred))

def train(out):
    if (out/'E'/'adapter_model.safetensors').exists():
        raise FileExistsError('A GRPO checkpoint already exists. Use a new directory with its own D.')
    start=time.monotonic()
    torch.manual_seed(42)
    rng=random.Random(42)
    cfg=dict(seed=42,reference='D',actions=ACTIONS,group=G,prompts=B,temperature=TEMP,
             lr=LR,clip=EPS,kl_beta=BETA,gamma=GAMMA,epochs_per_rollout=2,horizon=HORIZON,
             reference_sha256=hashlib.sha256((out/'D/adapter_model.safetensors').read_bytes()).hexdigest())
    save(out/'grpo_config.json',cfg)
    tok,base=load()
    model=PeftModel.from_pretrained(base,str(out/'D'),is_trainable=True).to('cuda').eval()
    params=[p for p in model.parameters() if p.requires_grad]
    assert params
    print('trainable',sum(p.numel() for p in params),'config',cfg,flush=True)
    policy=GraphPolicy(model,params,digits(tok),tok.pad_token_id,TEMP,EPS,BETA)
    sim=Runner(policy,tok)
    # Catch a broken adapter path, bad masks, or mode mismatch before training.
    probe=[sim.key(observe(x)) for x in list(starts('train'))[:4]]
    with torch.no_grad():
        packed=policy.pack(probe)[0]
        right=packed[:,:-1].contiguous()
        pos=packed[:,-1]
        h=model.get_base_model().model(input_ids=right,use_cache=False).last_hidden_state
        live=F.linear(h[policy.index,pos],policy.head).float().cpu()
        graph=policy.logits(probe)
        left=score(model,batch(tok,[list(x) for x in probe]),digits(tok)).cpu()
        check=dict(same_layout_max_error=(live-graph).abs().max().item(),
                   left_pad_max_error=(left-graph).abs().max().item(),
                   right_predictions=graph.argmax(-1).tolist(),left_predictions=left.argmax(-1).tolist())
        print('graph verification',check,flush=True)
        save(out/'forward_check.json',check)
        torch.testing.assert_close(live,graph,rtol=.0001,atol=.001)
    init=sim.evaluate('dev')
    print('D_DEV',init,flush=True)
    save(out/'D_dev.json',init)
    training=list(starts('train'))
    rng.shuffle(training)
    opt=torch.optim.AdamW(params,lr=LR,weight_decay=0.,fused=True)
    best=None
    hist=[];curve=[];samples=[]
    for i in range(0,len(training),B):
        step=i//B+1
        users=training[i:i+B]
        keys,meta,summary,trace=sim.sample(users)
        if step==1:
            assert torch.allclose(meta[:,:4],meta[:,4:8],atol=.001)
        assert torch.allclose(F.log_softmax(policy.logits(keys)/TEMP,dim=-1),meta[:,:4],atol=.003)
        first=policy.update(keys,meta,opt)
        last=policy.update(keys,meta,opt)
        if not all(math.isfinite(z) for z in first+last):
            raise ValueError('nonfinite update')
        entry=dict(step=step,**summary,loss=last[0],kl_before=first[1],kl=last[1],
                   grad_norm=first[2],elapsed=round(time.monotonic()-start,1))
        curve.append(entry)
        samples.append(dict(step=step,initial=[observe(u) for u in users],**trace))
        save(out/'grpo_curve.json',curve)
        print(entry,flush=True)
        if step%6==0:
            result=dict(step=step,**sim.evaluate('dev'))
            hist.append(result)
            save(out/'grpo_history.json',hist)
            save(out/'rollouts.jsonl',samples)
            print('E_DEV',result,flush=True)
            if best is None or result['reward']>best['reward']:
                best=result
                model.save_pretrained(out/'E',save_embedding_layers=False)
                save(out/'grpo_best.json',result)
                selected=[p.detach().clone() for p in params]
    assert any((p!=r).any().item() for p,r in zip(selected,policy.ref))
    summary={}
    # Test feedback is never used for training, calibration or checkpoint selection.
    for name,snapshot in [('D',policy.ref),('E',selected)]:
        with torch.no_grad():
            torch._foreach_copy_(params,snapshot)
        m=sim.evaluate('test',out/(name+'_trajectories.json'))
        summary[name]=dict(interactive=m,**sim.diagnostic(out,name))
        print(name,'TEST',m,flush=True)
        save(out/'comparison.json',summary)
    print('GRPO_COMPLETE',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',default='results/rl_v1')
    ap.add_argument('--conservative',action='store_true',help='lower LR, larger KL penalty and wider sampling')
    args=ap.parse_args()
    if args.conservative:
        LR,BETA,TEMP=1e-6,.25,1.75
    train(Path(args.out))
