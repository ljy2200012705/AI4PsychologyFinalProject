"""MESC out-of-domain check. No test labels or response references enter the prompt."""
import argparse
from collections import Counter
from .common import rows,save,read,Path,LABELS
from .gen_train import sha
from .gen_eval import model_for,choose,THREE,load
from .gen_state import understanding
from .model import score,batch
from .gen_base import tokenize
from .prompt import selector
from .rl_env import from_public,prompt,ACTIONS
from .metrics import ratio
import torch

def metrics(expected,pred):
    categories=THREE+['permission','invalid']
    matrix=[[0 for k in categories] for label in THREE]
    for y,p in zip(expected,pred,strict=True):
        matrix[THREE.index(y)][categories.index(p)]+=1
    classes={}
    for i,k in enumerate(THREE):
        tp=matrix[i][i]
        n=sum(matrix[i])
        m=sum(row[i] for row in matrix)
        classes[k]=dict(n=n,precision=ratio(tp,m),recall=ratio(tp,n),f1=ratio(2*tp,n+m))
    return dict(n=len(pred),accuracy=ratio(sum(matrix[i][i] for i in range(3)),len(pred)),
                macro_f1=sum(v['f1'] for v in classes.values())/3,classes=classes,matrix=matrix,
                columns=categories,predicted=Counter(pred))

@torch.no_grad()
def main(arms):
    import shutil
    root=Path('eval/mesc')
    root.mkdir(exist_ok=True,parents=True)
    dataset=Path('data/test.jsonl')
    if not dataset.exists():
        shutil.copyfile('../../data/test.jsonl',dataset)
    test=rows(dataset)
    assert len(test)==239
    assert not ({x['id'].rsplit('-',1)[0] for x in test}&{x['id'].rsplit('-',1)[0] for x in rows('data/sft.jsonl')})
    tok,net=load()
    targets=[THREE[LABELS.index(x['label'])] for x in test]
    visible=[{k:x[k] for k in ('history','current_text','observations')} for x in test]
    xs=[from_public(x) for x in visible]
    pfile=root/'state.jsonl'
    if pfile.exists():
        states=rows(pfile)
        assert read(root/'input.json')['hash']==sha(dataset)
    else:
        states=understanding(net,tok,xs)
        save(pfile,states)
        save(root/'input.json',dict(hash=sha(dataset),fallback=sum(s['fallback'] for s in states)))
    for arm in arms:
        weight=None
        if arm in 'CDEF':
            net,weight=model_for(net,arm)
        if arm in 'EF':
            resp=choose(net,tok,[dict(x=x,p2=p) for x,p in zip(xs,states)],arm)
        else:
            choices=ACTIONS if arm=='D' else THREE
            head=torch.tensor([tok.encode(str(i+1),add_special_tokens=False)[0] for i in range(len(choices))],device='cuda')
            chats=([prompt(x) for x in xs] if arm=='D' else [selector(v,arm!='A') for v in visible])
            seq=[tokenize(tok,c)[-(224 if arm=='D' else 2048):] for c in chats]
            resp=[]
            for j in range(0,len(seq),12):
                y=score(net,batch(tok,seq[j:j+12]),head).argmax(-1)
                resp.extend(dict(action=choices[i]) for i in y.tolist())
        predictions=[dict(id=x['id'],cue=bool(x['observations']),label=k,**p)
                     for x,k,p in zip(test,targets,resp,strict=True)]
        cue=[r for r in predictions if r['cue']]
        summary={name:metrics([r['label'] for r in group],[r['action'] for r in group])
                 for name,group in [('all',predictions),('cue',cue)]}
        save(root/(arm+'.jsonl'),predictions)
        save(root/(arm+'.json'),dict(weights=weight,**summary))
        print(arm,summary['all']['macro_f1'],summary['all']['predicted'],flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--arms',default='ABCDEF')
    main(parser.parse_args().arms)
