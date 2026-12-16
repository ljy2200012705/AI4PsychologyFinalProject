"""Run controlled paired A/B/C evaluations; never pass reference labels to models."""
import argparse, time, hashlib
from .common import LABELS, Path, rows, read, save, dumps
from .metrics import classify, latency
from .prompt import selector
from .bridge import from_part1
REASONS={
 'REFLECT':'回应当事人已经说出的经历或感受，先留出倾诉空间。',
 'CLARIFY':'邀请当事人补充仍未说清的部分，避免代替对方下结论。',
 'COLLABORATE':'尝试与当事人商量一个可选择的小步骤，先征求对方意愿。'}

def decision(x,group,probs):
    label=LABELS[max(range(3),key=probs.__getitem__)]
    obs=x.get('observations',[]) if group!='A' else []
    return dict(strategy=label,probabilities=dict(zip(LABELS,probs)),
                evidence_ids=[o['segment_id'] for o in obs],reason=REASONS[label],
                prompt_sha256=hashlib.sha256(dumps(selector(x,group!='A')).encode()).hexdigest())

def infer(engine,items,batch=1,on_scores=None):
    if not items or any(x.get('status','ready')!='ready' for x in items):
        raise ValueError('只接收已完成且通过普通对话前置检查的样本')
    if len({x['id'] for x in items})!=len(items):
        raise ValueError('样本编号必须唯一')
    results=[dict(id=x['id'],has_cue=bool(x['observations']),groups={}) for x in items]
    for group in 'ABC':
        needed=[]
        for i,x in enumerate(items):
            if group=='B' and not x['observations']:
                results[i]['groups'][group]=dict(results[i]['groups']['A'],select_ms=None,select_reuse='A')
            else:
                needed.append(i)
        for j in range(0,len(needed),batch):
            idx=needed[j:j+batch]
            start=time.perf_counter()
            preds=engine.predict([items[k] for k in idx],group)
            elapsed=(time.perf_counter()-start)*1000
            for k,p in zip(idx,preds):
                results[k]['groups'][group]=dict(decision(items[k],group,p),select_ms=elapsed/len(idx))
    if on_scores:
        on_scores(results)
    jobs=list(dict.fromkeys((i,d['strategy']) for i,r in enumerate(results) for d in r['groups'].values()))
    for j in range(0,len(jobs),batch):
        sub=jobs[j:j+batch]
        start=time.perf_counter()
        replies=engine.replies([(items[k],l) for k,l in sub])
        elapsed=(time.perf_counter()-start)*1000
        for (k,label),reply in zip(sub,replies):
            if not reply:
                raise ValueError('空回复')
            used=None
            for g,v in results[k]['groups'].items():
                if v['strategy']==label:
                    v.update(reply=reply,reply_ms=None if used else elapsed/len(sub),reply_reuse=used)
                    used=used or g
        if j%32==0:
            print('responses',j+len(sub),'/',len(jobs),flush=True)
    return results

def summarize(xs,rs,batch):
    if [x['id'] for x in xs]!=[r['id'] for r in rs]:
        raise ValueError('样本顺序错误')
    result={'batch':batch,'n':len(xs),'timing':'single' if batch==1 else 'amortized'}
    for name,ids in [('all',list(range(len(xs)))),('with_cue',[i for i,x in enumerate(xs) if x['observations']])]:
        data={'n':len(ids)}
        for g in 'ABC':
            pred=[rs[i]['groups'][g]['strategy'] for i in ids]
            if ids and all('label' in xs[i] for i in ids):
                data[g]=classify([xs[i]['label'] for i in ids],pred)
                if all('acceptable' in xs[i] for i in ids):
                    data[g]['acceptable_rate']=sum(y in xs[i]['acceptable'] for y,i in zip(pred,ids))/len(ids)
        for a,b in ('AB','BC'):
            pairs=[(rs[i]['groups'][a]['strategy'],rs[i]['groups'][b]['strategy']) for i in ids]
            data[a+b+'_changes']=sum(l!=r for l,r in pairs)
        result[name]=data
    result['latency_ms']={g:latency([r['groups'][g]['select_ms'] for r in rs]) for g in 'ABC'}
    result['latency_ms']['generate']=latency([p.get('reply_ms') for r in rs for p in r['groups'].values()])
    return result

def run(engine,path,out,batch):
    out=Path(out)
    xs=rows(path)
    engine.predict(xs[:1],'A')
    engine.predict(xs[:1],'C')
    def checkpoint(rs):
        save(out/'selections.jsonl',rs)
        save(out/'selection_metrics.json',summarize(xs,rs,batch))
    rs=infer(engine,xs,batch,checkpoint)
    save(out/'predictions.jsonl',rs)
    for g in 'ABC':
        save(out/f'{g}.jsonl',[dict(id=r['id'],**r['groups'][g]) for r in rs])
    save(out/'metrics.json',summarize(xs,rs,batch))
    print('finished',path,len(xs),flush=True)

if __name__=='__main__':
    from .model import Engine
    ap=argparse.ArgumentParser()
    ap.add_argument('--adapter',default='results/train/best')
    ap.add_argument('--input')
    ap.add_argument('--out',default='results/custom')
    ap.add_argument('--batch',type=int,default=1)
    a=ap.parse_args()
    engine=Engine(a.adapter)
    if a.input:
        run(engine,a.input,a.out,a.batch)
    else:
        run(engine,'examples/part1-demo.jsonl','results/part1-demo',1)
        run(engine,'examples/rehearsal.jsonl','results/rehearsal',1)
        from .replay import simulate
        save('results/feedback_model.json',simulate(engine))
        run(engine,'data/test.jsonl','results/mesc',16)
        from .audit import audit
        audit(engine,'examples/rehearsal.jsonl','results/rehearsal')
        audit(engine,'data/test.jsonl','results/mesc')
        print('EVAL_COMPLETE',flush=True)
