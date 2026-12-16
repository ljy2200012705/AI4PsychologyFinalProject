"""Construct decision points without exposing future replies to the selector."""
import csv, re, random, hashlib, argparse
from collections import defaultdict, Counter
from .common import LABELS, Path, read, save

MAP = {'reflection of feelings':0,'restatement or paraphrasing':0,'restatement':0,
       'open question':1,'question':1,'providing suggestions':2,'advisement':2}
CUES = {
    '视线向下': r'\b(?:look(?:s|ing|ed)? (?:\w+ )?down(?:ward)?|(?:eyes|gaze) (?:are |is )?(?:lowered|directed down|downcast))\b',
    '短暂停顿': r'\b(?:pauses|pausing|paused|a pause)\b',
    '低头': r'\bhead (?:is )?(?:bowed|down|lowered)\b',
    '语速偏慢': r'\b(?:speaking|speaks|talking) (?:very )?slowly\b',
    '轻声': r'\b(?:speaking|speaks|talking) (?:very )?(?:quietly|softly)|\b(?:quiet|soft|low) voice\b',
    '点头': r'\b(?:nodding|nods)\b',
    '微笑': r'\b(?:smiling|smiles|a (?:slight )?smile)\b',
    '皱眉': r'\b(?:frowning|frowns|a frown)\b',
    '摇头': r'\bshak(?:ing|es) (?:his|her|their) head\b',
    '哭泣': r'\b(?:crying|sobbing)\b',
}
def cues(s):
    phrases = re.split(r'[.!?;]|\b(?:because|as evidenced by the fact that)\b',s.lower())
    return [key for key,regex in CUES.items() if any(re.search(regex,ph) and not re.search(
        r"\b(?:not|never|without|no|isn.t|maybe|could|may|might|if|possibly|perhaps)\b",ph) for ph in phrases)]

def build(raw=Path('raw'),out=Path('data'),seed=42):
    rng=random.Random(seed)
    dialogs=defaultdict(list)
    with (raw/'MESC.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            dialogs[r['Dialogue_ID']].append(r)
    index=defaultdict(list)
    for key,v in dialogs.items():
        v.sort(key=lambda r:int(r['Utterance_ID']))
        index[len(v)].append((key,v))
    split_ids=set()
    report={'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(raw.glob('*')) if p.name in ('MESC.csv','train.json','val.json','test.json','ESConv.json')}}
    for split in ('train','val','test'):
        dataset=[]
        refs={}
        matched=0
        sources=read(raw/(split+'.json'))
        for d in sources:
            turns=d['dialog']
            matches=[(k,v) for k,v in index[len(turns)] if all(
                (r['Speaker']=='Client')==(t['speaker']=='user') and t['text'].strip().startswith(r['Utterance'].strip())
                for r,t in zip(v,turns))]
            if len(matches)!=1:
                continue
            k,clean=matches[0]
            if k in split_ids:
                raise ValueError(f'重复对话 {k}')
            split_ids.add(k)
            matched+=1
            history=[]
            for j,(u,r) in enumerate(zip(turns,clean)):
                current=r['Utterance'].strip()
                label=MAP.get(u.get('strategy','').strip().lower())
                if label is not None and u['speaker']=='sys' and history and history[-1]['role']=='user':
                    uid=f'mesc-{k}-{j-1}'
                    obs=cues(turns[j-1]['text'].strip()[len(history[-1]['content']):])
                    x=dict(id=uid,history=history[-4:-1],current_text=history[-1]['content'],
                           observations=[dict(segment_id=uid,cues=obs)] if obs else [],label=LABELS[label])
                    dataset.append(x)
                    refs[uid]=current
                history.append(dict(role='user' if u['speaker']=='user' else 'assistant',content=current))
        report[split]={'matched':matched,'dialogs':len(sources),'n':len(dataset),'with_cue':sum(bool(x['observations']) for x in dataset),
                       'labels':Counter(x['label'] for x in dataset)}
        if split=='train':
            pools=defaultdict(list)
            for i,d in enumerate(read(raw/'ESConv.json')):
                history=[]
                for j,u in enumerate(d['dialog']):
                    t=u['content'].strip()
                    label=MAP.get(u.get('annotation',{}).get('strategy','').strip().lower())
                    if u['speaker']=='supporter' and label is not None and history and history[-1]['role']=='user':
                        uid=f'es-{i}-{j-1}'
                        # Weak-label screening. Exclude greeting-only, closed questions and links.
                        if (len(history[-1]['content'].split())>=4 and len(t.split())>=4
                            and 'http' not in t and (label!=1 or re.search(r'\b(?:what|how|when|where|who|which|why)\b',t,re.I))
                            and (label!=0 or '?' not in t)):
                            pools[label].append(dict(id=uid,history=history[-4:-1],current_text=history[-1]['content'],
                                                     observations=[],label=LABELS[label]))
                            refs[uid]=t
                    history.append(dict(role='user' if u['speaker']=='seeker' else 'assistant',content=t))
            for i in range(3):
                dataset.extend(rng.sample(pools[i],min(1000,len(pools[i]))))
            report['es_available']={LABELS[i]:len(pools[i]) for i in range(3)}
            audit=[]
            translate=[]
            excluded=set()
            if Path('scripts/excluded.json').exists():
                excluded=set(read('scripts/excluded.json'))
            for label in LABELS:
                pool=[x for x in dataset if x['label']==label]
                audit.extend(dict(**x,reference=refs[x['id']]) for x in rng.sample(pool,30))
            save(out/'audit.jsonl',audit)
            dataset=[x for x in dataset if x['id'] not in excluded]
            for label in LABELS:
                pool=[x for x in dataset if x['label']==label and sum(len(m['content']) for m in x['history'])+len(x['current_text'])<520]
                translate.extend(rng.sample(pool,min(len(pool),200)))
            report['train_final']=Counter(x['label'] for x in dataset)
            save(out/'translate.jsonl',translate)
        save(out/(split+'.jsonl'),dataset)
    save(out/'stats.json',report)
    print(report)

if __name__=='__main__':
    build()
