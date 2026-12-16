"""Common held-out simulator. C and D are prior selector LoRAs. E/F generate the entire JSON."""
import argparse,hashlib,time
from contextlib import nullcontext
from collections import Counter
from statistics import mean
import torch
from peft import PeftModel
from safetensors.torch import load_file
from .common import read,save,dumps,rows,Path,LABELS
from .model import load,batch,score
from .prompt import selector,generator
from .rl_env import ACTIONS,prompt as four
from .gen_base import tokenize,infer
from .gen_reward import parse_reply,score_batch,CRITERIA
from .gen_grpo import prompts,returns,LIMIT
from .gen_train import sha

PATHS={'C':'../../results/train/best',
       'D':'../../results/credit_20261215a/experiment/F1_43/best',
       'E':'E','F':'F/best'}
EXPECTED={'vague':'explore','goal':'permission','listen':'listen','plan':'suggest','blocked':'explore','correct':'listen'}
THREE=['listen','explore','suggest']
CACHE=Path('eval/cache')
def hashed(x):
    return hashlib.sha256(dumps(x).encode()).hexdigest()

def source(x):
    return dict(history=[dict(role='user' if m.startswith('用户：') else 'assistant',content=m.split('：',1)[1])
                         for m in x['history']],current_text=x['text'],understanding={},
                observations=[dict(text=x['text'],cues=[x['cue']])] if x['cue'] else [])

def model_for(net,name):
    path=PATHS[name]
    file=Path(path)/'adapter_model.safetensors'
    digest=sha(file)
    if name=='F':
        assert digest==read('F/done.json')['adapter_sha']
    if name=='E':
        assert digest==read('sft_done.json')['sha256']
    if name=='D':
        assert digest==read(Path(path).parent/'finished.json')['adapter_sha256']
    if not isinstance(net,PeftModel):
        net=PeftModel.from_pretrained(net,path,adapter_name=name).to('cuda')
    else:
        net.load_adapter(path,adapter_name=name,is_trainable=False)
    weights=load_file(str(file))
    # Preserve the checkpoint's full FP32 precision after secondary adapter loading.
    with torch.no_grad():
        n=0
        for key,p in net.named_parameters():
            if 'lora_' in key and ('.'+name+'.') in key:
                p.copy_(weights[key.replace('.'+name+'.','.')])
                n+=1
        assert n==len(weights)
    net.set_adapter(name)
    net.requires_grad_(False)
    net.eval()
    return net,digest

@torch.no_grad()
def choose(net,tok,roots,arm):
    xs=[r['x'] for r in roots]
    if arm in ('E','F'):
        ss=infer(net,tok,prompts(roots),LIMIT,base=False)
        return [dict(**parse_reply(s),raw=s) for s in ss]
    actions=ACTIONS if arm=='D' else THREE
    if arm=='D':
        chats=[four(x) for x in xs]
    else:
        chats=[selector(source(x),arm!='A') for x in xs]
    ids=[tokenize(tok,c)[-224 if arm=='D' else -2048:] for c in chats]
    digits=torch.tensor([tok.encode(str(n+1),add_special_tokens=False)[0] for n in range(len(actions))],device='cuda')
    preds=[]
    with net.disable_adapter() if arm in ('A','B') and hasattr(net,'disable_adapter') else nullcontext():
        for j in range(0,len(ids),12):
            pred=score(net,batch(tok,ids[j:j+12]),digits).argmax(-1)
            preds.extend([actions[i] for i in pred.tolist()])
    qs=[]
    for x,a in zip(xs,preds):
        if a=='permission':
            q=generator(source(x),'CLARIFY')
            q[0]['content']='你在做中文支持对话练习。用一句话询问对方是否愿意一起商量具体做法，允许拒绝。不提建议，不推断心理。'
        else:
            q=generator(source(x),LABELS[THREE.index(a)])
        qs.append(q)
    # Same textual context and same selected action always reuse the same baseline response.
    seen={}
    for q in qs:
        key=hashed(q)
        f=CACHE/'replies'/(key+'.json')
        if f.exists():
            seen[key]=read(f)
    missing={hashed(q):q for q in qs if hashed(q) not in seen}
    texts=infer(net,tok,list(missing.values()),LIMIT)
    for key,text in zip(missing,texts):
        save(CACHE/'replies'/(key+'.json'),text)
        seen[key]=text
    return [dict(action=a,reply=seen[hashed(q)]) for a,q in zip(preds,qs)]

def grade(net,tok,records,outputs,advance):
    # Identical observations, replies and hidden cards share feedback across arms.
    keys=[hashed([r,o['action'],o['reply'],advance]) for r,o in zip(records,outputs)]
    saved={}
    for key in keys:
        path=CACHE/'turns'/(key+'.json')
        if path.exists():
            saved[key]=read(path)
    missing={key:i for i,key in enumerate(keys) if key not in saved}
    if missing:
        indices=list(missing.values())
        values,following=score_batch(net,tok,[records[i] for i in indices],[outputs[i] for i in indices],advance)
        for key,t,nxt in zip(missing,values,following):
            saved[key]=[t,nxt]
            save(CACHE/'turns'/(key+'.json'),saved[key])
    return [(dict(saved[k][0],raw=o.get('raw')),saved[k][1]) for k,o in zip(keys,outputs)]

def summarise(data):
    n=len(data)
    first=[d['turns'][0] for d in data]
    allturns=[t for d in data for t in d['turns']]
    target=[EXPECTED[d['mode']] for d in data]
    pred=[t['action'] for t in first]
    correct=[p==t for p,t in zip(pred,target)]
    scores={}
    for k in ACTIONS:
        denom=target.count(k)+pred.count(k)
        scores[k]=2*sum(c and t==k for c,t in zip(correct,target))/max(denom,1)
    c=[t['components'] for t in allturns if t['components'] is not None]
    return dict(n=n,turns=len(allturns),return_mean=mean(d['return'] for d in data),
                first_accuracy=mean(correct),first_macro_f1=mean(scores.values()),per_class=scores,
                first_nonpermission_acc=mean(b for b,t in zip(correct,target) if t!='permission'),
                permission_recall=mean(b for b,t in zip(correct,target) if t=='permission'),
                premature=sum(t!='suggest' and p=='suggest' for t,p in zip(target,pred)),
                plan_correct=sum(t==p=='suggest' for t,p in zip(target,pred)),
                listen_correct=sum(t==p=='listen' for t,p in zip(target,pred)),
                invalid=sum(t['action']=='invalid' for t in allturns),
                missing_scores=sum(t['components'] is None or not t['feedback'] for t in allturns),
                penalties=Counter(k for t in allturns for k in t['penalties']),
                mean_components={k:mean(z[i] for z in c) if c else None for i,k in enumerate(CRITERIA)})

def main(arms):
    tok,net=load()
    test=rows('data/rl_test.jsonl')
    for arm in arms:
        start=time.monotonic()
        folder=Path('eval')/arm
        if (folder/'summary.json').exists():
            raise FileExistsError(folder)
        checksum=None
        if arm in PATHS:
            net,checksum=model_for(net,arm)
        print('start',arm,checksum,flush=True)
        initial=[dict(r,round=1) for r in test]
        out=[dict(id=r['id'],mode=r['private']['mode'],topic=r['private']['topic'],
                  cue=r['x']['cue'],turns=[]) for r in initial]
        roots=initial
        idx=list(range(len(roots)))
        for number in (1,2):
            if not roots:
                break
            answers=choose(net,tok,roots,arm)
            graded=grade(net,tok,roots,answers,number==1)
            next_i=[]
            following=[]
            for i,r,(s,z) in zip(idx,roots,graded,strict=True):
                out[i]['turns'].append(dict(x=r['x'],view=r['p2']['view'],**s))
                if z is not None:
                    next_i.append(i)
                    following.append(z)
            idx,roots=next_i,following
            print(arm,'turn',number,'elapsed',round(time.monotonic()-start,1),flush=True)
        for d in out:
            d['return']=returns(d['turns'])
        save(folder/'predictions.jsonl',out)
        result=dict(arm=arm,weights=checksum,test_sha=sha('data/rl_test.jsonl'),
                    seconds=round(time.monotonic()-start,1),**summarise(out))
        save(folder/'summary.json',result)
        print(dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',default='ABCDEF')
    main(p.parse_args().arms)
