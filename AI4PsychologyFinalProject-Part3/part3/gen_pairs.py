"""Recover only training replies using the exact dialogue/turn coordinates in prepare.py."""
from collections import defaultdict,Counter
import csv,hashlib,re
from .common import Path,save,rows,read,LABELS,dumps
from .bridge import safety
from .prepare import MAP

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def pairs():
    stats=read('data/stats.json')
    for f in ('ESConv.json','MESC.csv'):
        if digest('raw/'+f)!=stats['sha256'][f]:
            raise ValueError('原始数据版本不一致 '+f)
    es=read('raw/ESConv.json')
    mesc=defaultdict(list)
    with open('raw/MESC.csv',encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            mesc[r['Dialogue_ID']].append(r)
    for seq in mesc.values():
        seq.sort(key=lambda r:int(r['Utterance_ID']))
    def norm(s):
        return re.sub(r'\W+','',s.lower())
    held=rows('data/val.jsonl')+rows('data/test.jsonl')
    held_ids={x['id'].rsplit('-',1)[0] for x in held}
    held_text={norm(x['current_text']) for x in held}
    by_id={x['id']:x for x in rows('data/train.jsonl')}
    if any(k.rsplit('-',1)[0] in held_ids for k in by_id):
        raise ValueError('训练与留出对话交叉')
    pool=[]
    seen=set()
    discarded=Counter()
    for z in rows('data/zh.jsonl'):
        k=z['source_id']
        x=by_id[k]
        source,key,i=k.split('-')
        i=int(i)
        if source=='es':
            a,b=es[int(key)]['dialog'][i:i+2]
            assert a['speaker']=='seeker' and b['speaker']=='supporter'
            orig,reply,label=a['content'],b['content'],b['annotation']['strategy']
        else:
            assert source=='mesc'
            a,b=mesc[key][i:i+2]
            assert a['Speaker']=='Client' and b['Speaker']!='Client'
            orig,reply,label=a['Utterance'],b['Utterance'],b['Strategy']
        assert orig.strip()==x['current_text'] and z['label']==x['label']==LABELS[MAP[label.strip().lower()]]
        cur=z['current_text'].strip()
        reply=reply.strip()
        alltext=dumps([z['history'],cur,reply,orig])
        if norm(orig) in held_text or norm(cur) in seen:
            discarded['duplicate']+=1
        elif (not 5<=len(cur)<=205 or not 3<=len(reply.split())<=50 or re.search('[a-zA-Z]{5,}',cur)
              or re.search(r'(?:https?://|@|\d{7}|<\||[\r\n])',reply)):
            discarded['length_or_noise']+=1
        elif safety(alltext) or re.search(r'自杀|自残|轻生|想死|杀了|自尽|去死|不想活|药物|吃药|诊断|性侵|强奸|酗酒|虐待|跳楼|割腕|死了算|伤害自己|吸毒|毒品|suicid|kill |abuse|medica|self.harm|overdose|rape\b|depress|drug|alcohol|sex\b|bipolar|therapist|diagnos',alltext,re.I):
            discarded['out_of_scope']+=1
        else:
            seen.add(norm(cur))
            pool.append(dict(id=k,source=source,action={'REFLECT':'listen','CLARIFY':'explore','COLLABORATE':'suggest'}[x['label']],
                            reply_en=reply,x=dict(history=[('用户：' if m['role']=='user' else '我：')+m['content'] for m in z['history']],
                            text=cur,cue='、'.join(c for o in z['observations'] for c in o['cues']))))
    root=Path('private/dialog_data')
    save(root/'inputs.jsonl',pool)
    report=dict(inserted=len(pool),rejected=dict(discarded),actions=Counter(x['action'] for x in pool),
                hashes={name:digest(name) for name in ['raw/ESConv.json','raw/MESC.csv','data/train.jsonl','data/zh.jsonl']})
    save(root/'source.json',report)
    print(report)
if __name__=='__main__':
    pairs()
