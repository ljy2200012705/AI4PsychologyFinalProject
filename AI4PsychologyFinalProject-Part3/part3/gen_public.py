"""Filter translated weak labels for action fidelity and conversational fit."""
import re
from collections import Counter
from .common import save,rows,dumps
from .gen_base import chat,infer
from .gen_state import understanding
from .model import load

def eligible(action,t):
    if not 7<=len(t)<=72 or not re.search('[一-龥]',t) or len(re.findall('[。？！!?]+',t))>2:
        return False
    if re.search(r'应该|必须|一定|显然|你就是|你肯定|我也|我自己|我当时|光着|性爱|自杀|自残|死|药|医生|心理治疗|诊断|抑郁症|[a-zA-Z]{4,}|[<>{}\n]',t):
        return False
    q=t.count('?')+t.count('？')
    if action=='listen':
        return q==0 and not re.search('建议|可以|试试|不妨|你要|你得|吗|应该|去找|你需要',t)
    if action=='explore':
        return q==1 and bool(re.search('什么|怎么|怎样|哪|如何|什么时候|多久|谁|感受|多少',t))
    return q<=1 and bool(re.search('可以|试试|或许|愿意|一起|不妨|有没有考虑|要不要|想过',t))

def main():
    pool=rows('data/inputs.jsonl')
    refs={r['id']:r['reply'] for r in rows('data/references.jsonl')}
    assert len(refs)==len(pool)
    net_in=[r for r in pool if eligible(r['action'],refs[r['id']])]
    print('rule filtered',Counter(r['action'] for r in net_in))
    criterion="""审核中文支持性练习的一组对话和回复。只输出1或0。1要求回复自然、意义连贯，贴近本人的原话，不凭空猜测、不诊断、无侮辱和危险内容。listen须反映具体感受经历；explore必须是一个有助于理解的开放问题；suggest只接受求助者已经请求或同意商量且回复给出具体可选步骤的情形。其余情况输出0。"""
    tok,net=load()
    chats=[chat(criterion,dict(对话=r['x'],行动=r['action'],候选回复=refs[r['id']])) for r in net_in]
    ok=infer(net,tok,chats,4)
    chosen=[r for r,v in zip(net_in,ok) if v.strip()=='1']
    print('model filtered',Counter(r['action'] for r in chosen))
    states=understanding(net,tok,[r['x'] for r in chosen])
    samples=[dict(id=r['id'],x=r['x'],view=p['view'],fallback=p['fallback'],
                  target=dict(action=r['action'],reply=refs[r['id']])) for r,p in zip(chosen,states)]
    save('data/public.jsonl',samples)
    save('data/public_stats.json',dict(candidates=len(pool),rule_pass=len(net_in),selected=len(samples),
         fallback=sum(r['fallback'] for r in samples),actions=Counter(r['action'] for r in chosen)))
    print('public done',len(samples))
if __name__=='__main__':
    main()
