"""Anonymous pairwise ballots. Keep keys and returned forms local."""
import argparse, random, hashlib, json
from collections import Counter
from .common import read, save, rows, Path, dumps

def make(xs,rs,out,practice=False):
    if len(xs)!=12 or [x['id'] for x in xs]!=[r['id'] for r in rs]:
        raise ValueError('需 12 组一一匹配的输入和结果')
    if any(bool(x.get('simulated'))!=practice for x in xs):
        raise ValueError('演练与正式数据不可混用')
    root=Path(out)
    root.mkdir(parents=True,exist_ok=True)
    rng=random.Random(42)
    key={}
    for actor in range(1,4):
        ballot=[]
        for x,r in list(zip(xs,rs))[4*(actor-1):4*actor]:
            for pair in ['AB','BC']:
                order=list(pair)
                rng.shuffle(order)
                left,right=[r['groups'][g]['reply'] for g in order]
                code=hashlib.sha256(dumps([x['id'],pair,left,right,practice]).encode()).hexdigest()[:12]
                key[code]=dict(id=x['id'],actor=actor,pair=pair,order=order)
                ballot.append(dict(code=code,history=' / '.join(t['content'] for t in x['history']),
                                   text=x['current_text'],left=left,right=right))
        rng.shuffle(ballot)
        title=('演练用 · 不计入正式结果' if practice else '正式匿名评审')+f'　{actor:02}'
        page=Path('scripts/ballot.html').read_text(encoding='utf8').replace('TITLE_HERE',title).replace('ACTOR_ID',str(actor))
        (root/f'actor-{actor}.html').write_text(page.replace('QUESTIONS_HERE',dumps(ballot).replace('<',r'\u003c')),encoding='utf8')
    save(root/'key.json',{'practice':practice,'key':key})

def tally(folder,forms):
    root=Path(folder)
    obj=read(root/'key.json')
    answers={}
    for p in forms:
        for a in read(p):
            code=a['code']
            if code not in obj['key'] or code in answers:
                raise ValueError('未知或重复题号')
            if any(a[k] not in ('left','right','tie') for k in ('fit','heard')) or a['error'] not in ('left','right','both','neither'):
                raise ValueError('无效答案')
            answers[code]=a
    if answers.keys()!=obj['key'].keys():
        raise ValueError(f'已收 {len(answers)}/24，请补齐评审后再汇总')
    out={'practice':obj['practice'],'n':len(answers)}
    for pair in ['AB','BC']:
        stats={k:Counter({g:0 for g in [*pair,'tie']}) for k in ('fit','heard')}
        stats['error']=Counter({k:0 for k in [*pair,'both','neither']})
        for code,desc in obj['key'].items():
            if desc['pair']!=pair:
                continue
            for k,counter in stats.items():
                vote=answers[code][k]
                counter[dict(zip(['left','right'],desc['order'])).get(vote,vote)]+=1
        out[pair]=stats
    save(root/'tally.json',out)
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--practice',action='store_true')
    ap.add_argument('--returns',nargs='+')
    a=ap.parse_args()
    root=Path('results/practice-ballot' if a.practice else 'private/ballot')
    if a.returns:
        print(tally(root,a.returns))
    else:
        xs=rows('examples/rehearsal.jsonl' if a.practice else 'private/heldout.jsonl')
        rs=rows('results/rehearsal/predictions.jsonl' if a.practice else 'private/eval/predictions.jsonl')
        make(xs,rs,root,a.practice)
