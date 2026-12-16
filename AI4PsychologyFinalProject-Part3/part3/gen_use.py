"""Replay actual three-part handoffs with E/F, without replacing the existing controller."""
import argparse,sys,subprocess,json
from .common import dumps,read,save,Path
from .gen_state import project
from .bridge import safety
from .official import inspect_packet

def inputs(paths):
    out=[]
    for f in paths:
        tr=read(f)
        if tr.get('part2') is None or tr['part2']['direction']['mode']=='close':
            continue
        text,segments,_,_=inspect_packet(tr['part2'],tr['turn_id'],tr['part1'])
        if safety(text):
            continue
        history=tr['state_after']['history']
        if not history or history[-1]!=dict(role='user',content=text):
            raise ValueError('当前转写与历史不一致')
        cue='、'.join(c['detail'] for o in segments for c in o['cues'])
        x=dict(history=[('用户：' if h['role']=='user' else '我：')+h['content'] for h in history[:-1][-4:]],
               text=text,cue=cue)
        out.append(dict(id=f.parent.parent.name+'/'+tr['turn_id'],x=x,p2=dict(view=project(tr['part2'],cue))))
    return out

def process(records):
    from .gen_eval import load,model_for,choose
    tok,net=load()
    results=[dict(id=r['id'],x=r['x'],view=r['p2']['view']) for r in records]
    for arm in 'EF':
        net,digest=model_for(net,arm)
        for result,answer in zip(results,choose(net,tok,records,arm),strict=True):
            result[arm]=dict(**answer,sha256=digest)
    return results

def remote(records,gpu):
    if not records:
        return []
    if not 0<=gpu<8:
        raise ValueError('invalid GPU index')
    command=(f'cd ~/AI4PsychologyFinalProject-Part3/results/dialog_20261217a && '
             f'test "$(nvidia-smi -i {gpu} --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 30000 && '
             f'exec env CUDA_VISIBLE_DEVICES={gpu} OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false '
             '.venv/bin/python -m part3.gen_use --worker')
    response=subprocess.run(['ssh','-T','-o','BatchMode=yes','psych-gpu',command],
                            input=dumps(records).encode(),stdout=subprocess.PIPE,check=True)
    return json.loads(response.stdout)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description='使用固定三部分历史比较 E/F 的原始生成结果。会将已选对话和状态通过 SSH 发送给 psych-gpu。')
    ap.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    ap.add_argument('--input',nargs='+',type=Path)
    ap.add_argument('--gpu',type=int)
    ap.add_argument('--output',type=Path)
    args=ap.parse_args()
    if args.worker:
        print(dumps(process(json.load(sys.stdin))))
    else:
        if args.gpu is None or not args.input or not args.output or args.output.suffix!='.jsonl':
            ap.error('需要 --gpu、--input 及 --output <结果.jsonl>')
        paths=[f for p in args.input for f in (sorted(p.glob('turn-*.json')) if p.is_dir() else [p])]
        results=remote(inputs(paths),args.gpu)
        if not results:
            raise ValueError('没有可以回放的正常轮次')
        save(args.output,results)
        print('已保存',len(results),'轮对照，供离线检查。未发出回复。')
