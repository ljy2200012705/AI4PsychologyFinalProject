"""Load a saved adapter and independently score every state in its held-out transcript."""
import argparse
from .common import read,save,Path
from .rl_predict import run
from .simulator import starts,observe,transition
from .rl_env import ACTIONS
from .rl_check import digest

def check(root,name):
    states=[]
    recorded=[]
    for user,path in zip(starts('test'),read(root/(name+'_trajectories.json')),strict=True):
        for turn in path['turns']:
            states.append(observe(user))
            recorded.append(turn)
            user,_,_=transition(user,ACTIONS.index(turn['action']))
        assert user.done
    probes=read('examples/rl_probe.json')
    predictions=run(root/name,states+probes)
    assert len(predictions)==len(states)+len(probes)
    matches=sum(p['action']==t['action'] for p,t in zip(predictions,recorded))
    error=max(abs(p['probabilities'][a]-v) for p,t in zip(predictions,recorded)
              for a,v in zip(ACTIONS,t['probs'],strict=True))
    status=dict(sha256=digest(root/name/'adapter_model.safetensors'),states=len(states),
                matches=matches,max_probability_difference=error)
    print(status)
    assert matches==len(states) and error<.001
    save(root/(name+'_reload.json'),status)
    save(root/(name+'_probe.json'),predictions[len(states):])

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('--name',choices=['D','E'],default='E')
    args=ap.parse_args()
    check(args.folder,args.name)
