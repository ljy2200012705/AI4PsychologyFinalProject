"""Audit trajectory rewards, sample accounting, and checksums without using the GPU."""
from .common import read,save,rows,Path
from .simulator import starts,observe,transition,SAY
from .rl_env import ACTIONS
import math,hashlib
from collections import Counter

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify(out):
    config=read(out/'grpo_config.json')
    compare=read(out/'comparison.json')
    weights={k:digest(out/k/'adapter_model.safetensors') for k in 'DE'}
    assert config['reference_sha256']==weights['D'] and weights['D']!=weights['E']
    assert all((out/k/'adapter_model.safetensors').stat().st_size>1e6 for k in 'DE')
    assert read(out/'grpo_best.json')==max(read(out/'grpo_history.json'),key=lambda m:m['reward'])
    assert read(out/'sft_best.json')==max(read(out/'sft_history.json'),key=lambda m:m['macro_f1'])
    assert len(read(out/'sft_curve.json'))==96
    curve=read(out/'grpo_curve.json')
    logs=rows(out/'rollouts.jsonl')
    assert len(curve)==len(logs)==24 and all(math.isfinite(x['loss']) for x in curve)
    assert abs(curve[0]['kl_before'])<.0001 and any(x['grad_norm']>0 for x in curve)
    # Repeat the exact shuffle without reading training labels.
    import random
    training=list(starts('train'))
    random.Random(config['seed']).shuffle(training)
    total=0
    b,g=config['prompts'],config['group']
    for i,(s,c) in enumerate(zip(logs,curve)):
        assert s['step']==c['step']==i+1 and len(s['actions'])==b*g
        for j,u in enumerate(training[i*b:(i+1)*b]):
            assert observe(u)==s['initial'][j]
            for k in range(g):
                sim=u; ret=0.
                for t,a in enumerate(s['actions'][j*g+k]):
                    sim,r,flags=transition(sim,a)
                    ret+=config['gamma']**t*r
                    total+=1
                assert sim.done and abs(ret-s['returns'][j][k])<1e-5
    assert total==sum(q['turns'] for q in curve)
    paired={}
    for name in ('D','E'):
        paths=read(out/(name+'_trajectories.json'))
        assert len(paths)==80
        for u,path in zip(starts('test'),paths,strict=True):
            assert observe(u)==path['initial']
            ret=0.
            for i,d in enumerate(path['turns']):
                a=ACTIONS.index(d['action'])
                assert d['agent']==SAY[a] and abs(sum(d['probs'])-1)<1e-5
                assert d['probs'][a]==max(d['probs'])
                u,r,flags=transition(u,a)
                ret+=config['gamma']**i*r
                assert r==d['reward'] and flags==d['signals'] and u.text==d['user_response']
            assert abs(ret-path['discounted_return'])<1e-5 and u.done and u.success==path['goal_achieved']
        m=compare[name]['interactive']
        assert sum(t['goal_achieved'] for t in paths)==round(m['success']*len(paths))
        assert abs(sum(t['discounted_return'] for t in paths)/len(paths)-m['reward'])<1e-5
        paired[name]=paths
    pair_counts=Counter()
    for d_case,e_case in zip(paired['D'],paired['E']):
        pair_counts[('both_fail','improved','regressed','both_pass')[int(d_case['goal_achieved'])*2+int(e_case['goal_achieved'])]]+=1
    report=dict(checksums=weights,train_prompts=len(training),sampled_paths=b*g*len(logs),
          train_turns=total,updates=len(curve)*config['epochs_per_rollout'],
          active_groups=sum(c['active_groups'] for c in curve),paired=dict(pair_counts),
          test_turns={k:sum(len(t['turns']) for t in v) for k,v in paired.items()})
    save(out/'verified.json',report)
    return report

if __name__=='__main__':
    print(verify(Path('results/rl_v1')))
