"""Build a held-out set only from real Part1 outputs plus separate, human annotations."""
import argparse, csv
from .common import LABELS, read, save, Path
from .bridge import from_part1

def build(root,init=False):
    root=Path(root)
    tasks=read('examples/roles.json')
    forms=['actor','reviewer']
    if init:
        for form in forms:
            p=root/(form+'.csv')
            root.mkdir(parents=True,exist_ok=True)
            if not p.exists():
                with p.open('x',encoding='utf-8-sig',newline='') as f:
                    w=csv.writer(f)
                    w.writerow(['id','strategy','consent_local','need'] if form=='actor' else ['id','strategy'])
                    for t in tasks:
                        w.writerow([t['id']]+['']*(3 if form=='actor' else 1))
        return
    data=[]
    def readcsv(name):
        with (root/(name+'.csv')).open(encoding='utf-8-sig') as f:
            entries=list(csv.DictReader(f))
        if len(entries)!=12 or {t['id'] for t in entries}!={t['id'] for t in tasks}:
            raise ValueError('请核对 12 个编号')
        return {r['id']:r for r in entries}
    a,b=map(readcsv,forms)
    for t in tasks:
        key=t['id']
        labels=[r[key]['strategy'].strip().upper() for r in (a,b)]
        if a[key]['consent_local'].strip().lower()!='yes' or not a[key]['need'].strip() or not all(l in LABELS for l in labels):
            raise ValueError(f'{key} 未确认同意或标注未完成')
        d=root/'recordings'/key
        paths=list(d.glob('turn-*.json'))
        if len(paths)!=1:
            raise ValueError(f'{key} 应有且只有一轮发言')
        record=read(paths[0])
        meta=read(d/'part2.json') if (d/'part2.json').exists() else dict(history=t['history'])
        x=from_part1(record,meta,session=key,offline=True)
        if x['status']!='ready' or not x['verification']['valid']:
            raise ValueError(f'{key} 请复核该轮，不能直接计分')
        x.update(label=labels[0],acceptable=sorted(set(labels)))
        data.append(x)
    if len({x['current_text'] for x in data})!=len(data):
        raise ValueError('存在重复原话，请检查录制目录')
    save(root/'heldout.jsonl',data)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--init',action='store_true')
    a=ap.parse_args()
    build('private',a.init)
