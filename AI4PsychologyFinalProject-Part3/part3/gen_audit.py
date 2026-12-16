"""Verify rollouts, reference integrity, causal contexts and paired held-out outputs."""
from collections import Counter
import itertools,math
from pathlib import Path
from statistics import mean
import torch
from .common import read,save,dumps,rows,MODEL
from .gen_train import sha
from .gen_grpo import returns,prompts
from .gen_base import tokenize
from .rl_math import normalize

def verify_training(root=Path('F'),full=True):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL)
    config=read(root/'config.json')
    proof=read(root/'proof.json')
    assert proof['before']==proof['ref_after']==config['reference_tensor_sha'] and proof['before']!=proof['after']
    assert config['reference_sha']==sha('E/adapter_model.safetensors')
    inputs={r['id']:r for r in rows('data/rl_train.jsonl')}
    spent=set()
    candidates=Counter()
    tally=Counter()
    for curve in read(root/'curve.json'):
        assert all(math.isfinite(t['loss']) and t['grad']>0 for t in curve['updates'])
        branches=rows(root/'branches'/f"{curve['batch']:03d}.jsonl")
        assert len(branches)==curve['trajectories']
        for key,items in itertools.groupby(branches,key=lambda r:r['id']):
            assert key in inputs and key not in spent
            spent.add(key)
            g=list(items)
            assert [t['branch'] for t in g]==list(range(config['group']))
            expected=normalize(torch.tensor([[returns(b['turns']) for b in g]]))[0]
            assert len(set(tuple(b['turns'][0]['prompt']) for b in g))==1
            for tr,a in zip(g,expected.tolist()):
                assert len(tr['turns']) in (1,2)
                assert tr['turns'][0]['x']==inputs[key]['x']
                assert tr['turns'][0]['view']==inputs[key]['p2']['view']
                assert abs(tr['score']-returns(tr['turns']))<1e-5
                excluded=tr.get('excluded',False)
                assert abs(tr['advantage']-(0 if excluded else a))<1e-5
                for i,t in enumerate(tr['turns']):
                    runtime=dict(x=t['x'],p2=dict(view=t['view']))
                    assert tokenize(tok,prompts([runtime])[0])==t['prompt']
                    assert tok.decode(t['completion'],skip_special_tokens=True)==t['raw']
                    assert len(t['old'])==len(t['completion'])
                    if not excluded:
                        assert len(t['ref'])==len(t['completion'])
                        assert all(math.isfinite(x) for x in t['old']+t['ref'])
                        tally['trained_tokens']+=len(t['completion'])
                    if i==1:
                        last=tr['turns'][0]
                        assert last['feedback']==t['x']['text'] and last['updated']==t['view']
                        assert t['x']['history'][-1]=='我：'+last['reply'] and not last['terminal']
                    candidates[t['action']]+=1
                    tally['turns']+=1
                    tally['tokens']+=len(t['completion'])
                tally['trajectories']+=1
                tally['excluded']+=int(excluded)
    info=dict(roots=len(spent),**tally,actions=candidates)
    if full:
        done=read(root/'done.json')
        assert done['adapter_sha']==sha(root/'best/adapter_model.safetensors')!=config['reference_sha']
        assert len(spent)==config['roots'] and all(done[k]==v for k,v in tally.items())
        assert done['reference_equal'] and done['steps']==config['inner']*len(read(root/'curve.json'))
    return info

def compare():
    from .gen_eval import summarise
    from .gen_public_eval import metrics
    all_data={}
    for k in 'ABCDEF':
        evaluation=rows('eval/'+k+'/predictions.jsonl')
        all_data[k]=evaluation
        agg=read('eval/'+k+'/summary.json')
        assert len(evaluation)==80 and all(agg[f]==v for f,v in summarise(evaluation).items())
        public=rows('eval/mesc/'+k+'.jsonl')
        assert len(public)==239
        assert metrics([t['label'] for t in public],[t['action'] for t in public])==read('eval/mesc/'+k+'.json')['all']
    for trials in zip(*all_data.values(),strict=True):
        assert len({v['id'] for v in trials})==1
        assert len({dumps(v['turns'][0]['x']) for v in trials})==1
        assert len({dumps(v['turns'][0]['view']) for v in trials})==1
        for a,b in itertools.combinations(trials[:3],2):
            s,t=a['turns'][0],b['turns'][0]
            if s['action']==t['action']:
                assert s['reply']==t['reply']
    delta=[f['return']-e['return'] for e,f in zip(all_data['E'],all_data['F'])]
    topics={}
    for d,v in zip(all_data['E'],delta):
        topics.setdefault(d['topic'],[]).append(v)
    for ds in ('sim','mesc'):
        examples=rows('eval/blind/'+ds+'.jsonl')
        assert len(examples)==(80 if ds=='sim' else 239)
        assert all((r['E']==r['F'] or not r['E'] or not r['F']) or len(r['orders'])==2 for r in examples)
    return dict(mean_delta=mean(delta),higher=sum(x>0 for x in delta),lower=sum(x<0 for x in delta),
                equal=sum(x==0 for x in delta),topic_deltas={k:mean(v) for k,v in topics.items()})

if __name__=='__main__':
    result=dict(training=verify_training(),evaluation=compare())
    save('verified.json',result)
    print('verified',dumps(result))
