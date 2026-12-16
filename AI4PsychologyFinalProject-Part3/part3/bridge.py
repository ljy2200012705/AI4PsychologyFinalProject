"""Part 1 v2 adapter and Part 2 text-only contract."""
import importlib.util, os, re, argparse
from collections import Counter
from functools import lru_cache
from .common import Path, read, save
ROOT=Path(os.environ.get('PART1_ROOT','../AI4PsychologyFinalProject-Part1'))
CUE_NAMES={'voice_quieter':'音量变轻','voice_louder':'音量变响','head_down':'低头',
           'gaze_down':'视线向下','head_and_gaze_down':'低头且视线向下','speech_slower':'语速放缓','speech_faster':'语速加快'}

@lru_cache
def verifier():
    spec=importlib.util.spec_from_file_location('part1_handoff',ROOT.resolve()/'handoff.py')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def safety(text):
    return bool(re.search(r'(?:我|自己).{0,10}(?:想|要|准备|打算|计划|决定|正在|已经在).{0,5}(?:自杀|自残|伤害自己|结束生命|结束自己的生命|轻生|寻死|去死)|我(?:现在|真的)?不想活了|(?:i am|i.m|i want to|i plan to|i will).{0,16}(?:kill myself|end my life|hurt myself|suicidal)',text,re.I))

def inputs(meta,text):
    h=[dict(role=m['role'],content=m['content']) for m in meta.get('history',[])
       if m.get('role') in ('user','assistant') and isinstance(m.get('content'),str)]
    u=meta.get('understanding') or {}
    # Only explicit, verbatim user needs can enter the controlled comparison.
    quotes=[t['content'] for t in h if t['role']=='user']+[text]
    needs=[n for n in u.get('confirmed_needs',[]) if isinstance(n,str) and n.strip() and any(n in q for q in quotes)]
    return dict(history=h,current_text=text,observations=[],understanding=dict(confirmed_needs=needs),
                display_only={k:u.get(k) for k in ['known_facts','uncertain_points','focus'] if u.get(k)})

def finish(result,partial):
    if safety(result['current_text']):
        result.update(status='safety',reply='谢谢你告诉我。你现在安全吗？如果你可能马上伤害自己，请立刻联系当地紧急服务，并请信任的人来陪你。')
    elif partial or not result['current_text'].strip():
        result.update(status='wait',reply='')
    else:
        result['status']='ready'
    return result

def from_part1(record,meta=None,*,session=None,offline=False):
    if record.get('schema_version')!=2 or not isinstance(record.get('clauses'),list):
        raise ValueError('需要 Part1 schema_version=2 轮次记录')
    meta=meta or {}
    tid=record['turn_id']
    sid=session or meta.get('session_id') or 'demo'
    if meta.get('turn_id',tid)!=tid or meta.get('session_id',sid)!=sid:
        raise ValueError('会话或轮次编号不匹配')
    clauses=record['clauses']
    text=''.join(c['text'] for c in clauses if c.get('available',{}).get('text') and isinstance(c.get('text'),str))
    if meta.get('current_text',text)!=text:
        raise ValueError('Part2 原话与 Part1 不一致')
    result=inputs(meta,text)
    state=record.get('endpoint',{}).get('state')
    result.update(id=f'{sid}/{tid}',session_id=sid,turn_id=tid,endpoint=state)
    lib=verifier()
    try:
        check=lib.verify_turn_handoff(record)
        if len(set(c['segment_id'] for c in clauses))!=len(clauses):
            check={'valid':False,'errors':['重复短句号']}
        result['verification']=check
        if check['valid']:
            for c in clauses:
                expected=lib.summarize_clause_nonverbal(c)['evidence']
                evidence=[e for e in c.get('nonverbal_summary',{}).get('evidence',[]) if e in expected]
                cues=[]
                for e in evidence:
                    if e['dimension']=='pause' and isinstance(c.get('pause_before_ms'),(int,float)):
                        cues.append(f"句前停顿 {c['pause_before_ms']} ms")
                    elif e['cue'] in CUE_NAMES:
                        cues.append(CUE_NAMES[e['cue']])
                if cues:
                    result['observations'].append(dict(segment_id=c['segment_id'],text=c['text'] if c['available']['text'] else '',cues=cues,evidence=evidence))
    except (ValueError,KeyError,TypeError,IndexError,AttributeError) as exc:
        result.update(verification={'valid':False,'errors':[str(exc)]},observations=[])
    return finish(result,not offline and state not in ('predicted_end','manual','fixed_silence_end'))

def simulated(meta):
    """For authored examples only. Never upgrade supplied observations to verified evidence."""
    text=meta['current_text']
    out=inputs(meta,text)
    out.update(id=meta['session_id']+'/'+meta['turn_id'],turn_id=meta['turn_id'],session_id=meta['session_id'],simulated=True)
    for o in meta.get('observations',[]):
        cues=[]
        if not o.get('text') or o['text'] not in text or not o.get('segment_id','').startswith(meta['turn_id']+'-'):
            continue
        if o.get('available',{}).get('audio',True):
            if isinstance(o.get('pause_before_ms'),int) and o['pause_before_ms']>0:
                cues.append(f"句前停顿 {o['pause_before_ms']} ms")
            if o.get('loudness_trend') in ('quieter','louder'):
                cues.append(CUE_NAMES['voice_'+o['loudness_trend']])
        if o.get('available',{}).get('video',True) and o.get('head_state')=='down':
            cues.append('低头')
        if cues:
            out['observations'].append(dict(text=o['text'],cues=cues,segment_id=o['segment_id']))
    return finish(out,False)

def scan():
    base=ROOT/'results/final_v3'
    results=[]
    for path in sorted(base.rglob('turn-*.json')):
        x=from_part1(read(path),session=path.parent.relative_to(base).as_posix())
        results.append(dict(id=x['id'],status=x['status'],state=x['endpoint'],valid=x['verification']['valid'],
                            n_cues=sum(len(o['cues']) for o in x['observations'])))
    if not results:
        raise FileNotFoundError(base)
    summary=dict(n=len(results),states=Counter(x['state'] for x in results),status=Counter(x['status'] for x in results),
                 valid=sum(x['valid'] for x in results),has_cues=sum(x['n_cues']>0 for x in results))
    save('results/handoff.json',dict(summary=summary,records=results))
    print(summary)
if __name__=='__main__':
    scan()
