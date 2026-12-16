from pathlib import Path
import json, os

LABELS = ('REFLECT', 'CLARIFY', 'COLLABORATE')
NAMES = dict(zip(LABELS, ('倾听与反映','开放式澄清','协商小步骤')))
MODEL = os.getenv('PART3_MODEL', os.path.expanduser('~/paper/models/Qwen3-8B'))

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def rows(path):
    with open(path,encoding='utf-8-sig') as f:
        return [json.loads(l) for l in f if l.strip()]

def dumps(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(',',':'))

def save(p, obj):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(''.join(dumps(r)+'\n' for r in obj) if p.suffix=='.jsonl' else json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(p)
