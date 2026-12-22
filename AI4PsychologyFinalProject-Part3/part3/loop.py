"""A turn-based feedback controller. No action fabricates the next user observation."""
from copy import deepcopy
import argparse, hashlib, re
from .common import LABELS, dumps, save, read, Path
from .bridge import from_part1, inputs, finish

ACTIONS={'explore':'CLARIFY','permission':'CLARIFY','listen':'REFLECT','suggest':'COLLABORATE'}
TITLES={'explore':'继续探索','permission':'征询意愿','listen':'倾听与反映','suggest':'协商一个小步骤','wait':'等待发言结束','safety':'安全响应','stop':'结束对话'}
LISTEN=r'只想(?:说|聊|让|找|倾诉|静)|不(?:想|要|用|需要|必)(?:听|给|讨论|再|你|先|什么|提|具体|任何|帮我|讲){0,4}(?:建议|办法|方案|出主意|分析|问|解决|计划)|别(?:再)?(?:问|给|分析|劝)|听我说|不想谈|先不聊|不想继续'
REQUEST=r'怎么办|该怎么|如何(?:做|跟|和|向|说)|给我.{0,5}(?:建议|主意)|(?:请|能|可以|想|帮|陪|一起|咱们).{0,14}(?:想办法|想想|出主意|商量|讨论|安排|计划|写|拟|练习|定个|做点|解决)|有什么办法|我需要建议'
CORRECT=r'不是(?:这样|这个|这件事|因为|担心|想|怕)|我说错了|我指的是|其实我想|换个话题|换个方向|你误会|你理解错|不对[，。]'
REJECT=r'行不通|做不到|试过了|没用|不合适|用不了|不太行|换一个|不方便'
STOP=r'^(?:就到这[里吧了]*|先这样[吧了]*|结束对话|不聊了|再见|到此为止)[。！!，, ]*$'
YES=r'^(?:可以|好啊|好呀|好的|好吧|好|行|愿意|嗯|是的|对|想|那就试试|没问题|可以的)[。！!，, ]*$'
NO=r'^(?:不用了?|算了|不想|不了|不要|暂时不|不愿意|先不|还是算了|不)[啊吧。！!，, ]*$'

def text_turn(session,turn,text):
    result=inputs({},text.strip())
    result.update(session_id=session,turn_id=turn,id=session+'/'+turn,endpoint='manual',source='text')
    return finish(result,False)

def quote(value,sources):
    return value.strip() if isinstance(value,str) and value.strip() and any(value.strip() in t for t in sources) else ''

def analyze(state,x,p2):
    """Consume the current Part2 snapshot; fall back to conservative text rules if unavailable."""
    t=x['current_text']
    u=p2.get('understanding',{})
    new_topic=bool(re.search(CORRECT,t) or u.get('correction') is True)
    last=state.get('action')
    prev={} if new_topic else state.get('memory',{})
    sources=[t] if new_topic else [t]+[m['content'] for m in state.get('history',x['history']) if m['role']=='user']
    explicit=quote(u.get('need_quote'),[t])
    goal=quote(u.get('goal_quote'),sources) or prev.get('goal','')
    focus=str(u.get('focus','') or '')[:120]
    unresolved=u.get('uncertain_points') or []
    if not isinstance(unresolved,list) or not all(isinstance(z,str) for z in unresolved):
        raise ValueError('uncertain_points 应为字符串数组')
    missing=[s for s in unresolved if s.strip()]
    if 'blocking_points' in u:
        missing=u['blocking_points']
        if not isinstance(missing,list) or any(z not in unresolved for z in missing):
            raise ValueError('blocking_points 必须是 uncertain_points 的子集')
    intent=prev.get('intent','unknown')
    if re.search(LISTEN,t) or re.search('就想说说|就想聊聊|先听我讲',t) or re.fullmatch(NO,t) or (explicit and u.get('intent')=='listen'):
        intent='listen'
    elif re.search(REQUEST,t) or (last=='permission' and re.fullmatch(YES,t) and not new_topic) or (explicit and u.get('intent')=='plan'):
        intent='plan'
    elif explicit and u.get('intent')=='explore':
        intent='explore'
    rejected=bool(last=='suggest' and re.search(REJECT,t))
    if rejected and intent!='listen' and not missing:
        missing=['上一步哪里不适合']
    if last=='suggest' and not rejected and not re.search(REQUEST,t) and not explicit:
        intent='unknown' if intent!='listen' else 'listen'
    # In text-only previews keep a concrete, quoted task rather than guessing it from a cue.
    if not goal and intent=='plan':
        concrete=re.search(r'(?:我想|我需要|我要|我想要|我得|我希望)([^。？！，,]{3,40})',t)
        if concrete and not re.search(r'想想|办法|帮我|建议|知道|怎么办',concrete.group(1)):
            goal=concrete.group(1)
        elif re.search(r'写|开口|排一下|发消息|准备|怎么跟|怎么和|怎么向|打电话|安排',t):
            goal=t[:60]
    return dict(goal=goal,intent=intent,missing=missing[:3],focus=focus,corrected=new_topic,rejected=rejected,
                known_facts=[k for k in (u.get('known_facts') or []) if quote(k,sources)][:5],
                need_quote=explicit or (t[:90] if re.search(REQUEST,t) and intent=='plan' else prev.get('need_quote','')))

def choose(state,memory,proposal):
    m=memory
    if m['intent']=='listen':
        return 'listen','用户希望先被倾听，暂停追问和建议。',''
    if m['intent']=='plan' and m['goal'] and not m['missing']:
        return 'suggest','已有行动意愿和具体目标，暂未发现阻碍第一步的未知信息。',''
    if m['missing']:
        gap=m['missing'][0]
    elif m['intent']=='plan':
        gap='希望先解决的具体事情'
    elif m['goal']:
        gap='是否愿意一起商量做法'
    elif m['intent']=='explore' or (proposal=='CLARIFY' and not state.get('questions')):
        gap='最希望被理解的部分'
    else:
        return 'listen','先回应已经说清的内容，不主动推进到建议。',''
    questions=[] if m['corrected'] else state.get('questions',[])
    if len(questions)>=2 or gap in questions:
        return 'listen','已问过这一点或连续探索达到两次，停下来倾听。',''
    if gap=='是否愿意一起商量做法':
        return 'permission','目标已清楚，先请本人决定是否讨论行动。',gap
    return 'explore','还有一项影响下一步的信息待核实。',gap

def fallback(action,memory,t,gap):
    if action=='permission':
        return '你愿意现在一起商量一个小步骤吗？不着急，我们也可以再聊聊。'
    if action=='listen':
        if memory['intent']=='listen' and '想念' in t:
            return '嗯，你很想念他们。'
        if '说不清' in t:
            return '现在说不清也没关系，可以慢慢来。'
        return '嗯，我在听。你可以按自己的节奏说。'
    if action=='explore':
        if memory['rejected']:
            return '刚才那个办法，哪一点让你觉得不太合适？'
        if gap=='希望先解决的具体事情':
            return '你最想先一起解决哪件事？'
        if '我该在医院' in t:
            return '说到“我该在医院”的时候，你最放不下的是什么？'
        if re.search(r'时间|时候|空闲',gap):
            return '你方便留出哪段时间来做这件事？'
        if re.search(r'顾虑|担心|阻碍|困难|不方便',gap):
            return '你最担心的是哪一点？'
        return '说到这里，你最希望我理解的是什么？'
    goal=memory['goal']
    if '打电话' in goal:
        return '要不要先把电话开头想说的那句话说给我听，我们一起顺一遍？'
    if re.search('复习|安排',goal) and '准备开头' in t:
        return '要不要先留十分钟，把汇报开头试讲一遍？'
    if re.search('发消息|联系|开口|说话',goal):
        return '要不要先一起写一句你愿意发出去的开场白，写完再决定发不发？'
    return '要不要先把这件事拆开，一起挑一个今天就能试的小步骤？'

def respond(state,x,p2=None,backend=None):
    """Return (new state, Part3 action). One completed input produces at most one action."""
    p2=p2 or {}
    state=deepcopy(state or {})
    sid=x['session_id'];tid=x['turn_id']
    if state.get('session_id',sid)!=sid or p2.get('session_id',sid)!=sid or p2.get('turn_id',tid)!=tid:
        raise ValueError('会话或轮次不一致')
    if p2.get('current_text',x['current_text'])!=x['current_text']:
        raise ValueError('Part2 与本轮原话不一致')
    base=dict(session_id=sid,turn_id=tid)
    if x['status']=='wait':
        return state,dict(**base,action='wait',reply='',next='part1')
    sig=hashlib.sha256(dumps([x,p2]).encode()).hexdigest()
    if tid in state.get('seen',{}):
        if sig!=state['seen'][tid]['signature']:
            raise ValueError('同一轮次已处理，修订请从该轮之前的状态重放')
        return state,dict(state['seen'][tid]['output'],duplicate=True)
    if state.get('closed'):
        raise ValueError('会话已关闭，请新建会话')
    if p2.get('based_on_turn',state.get('last_turn'))!=state.get('last_turn'):
        raise ValueError('第二部分引用了过期状态')
    old=state.get('last_turn','')
    if old.startswith('turn-') and tid.startswith('turn-') and tid<=old:
        raise ValueError('不接收乱序轮次')
    data=deepcopy(x)
    data['history']=state.get('history',p2.get('history',x['history']))
    t=x['current_text']
    proposal=None
    memory={}
    gap=''
    model_used=False
    if x['status']=='safety':
        action,reason,reply='safety','当前轮需要优先确认安全。',x['reply']
    elif re.match(STOP,t.strip()):
        action,reason,reply='stop','用户希望结束对话。','好，我们先聊到这里。'
    else:
        memory=analyze(state,data,p2)
        if memory['corrected']:
            data['history']=[]
        data['understanding']=inputs({'history':data['history'],'understanding':p2.get('understanding',{})},t)['understanding']
        if backend:
            proposal=backend.propose(data)
        action,reason,gap=choose(state,memory,proposal)
        reply=fallback(action,memory,t,gap)
        if backend and action!='permission':
            candidate=backend.write(data,action,memory,gap)
            if usable(candidate,action,state):
                reply=candidate
                model_used=True
    strategy=ACTIONS.get(action)
    result=dict(**base,action=action,strategy=strategy,proposed_strategy=proposal,
                reason=reason,reply=reply,question_target=gap,memory=memory,
                evidence_ids=[o['segment_id'] for o in x['observations']],
                next='end' if action in ('safety','stop') else 'part1',
                reply_source='model' if model_used else 'template')
    result['to_part2']=dict(based_on_turn=tid,last_action=action,asked_about=gap,
                            assistant_reply=reply,check_next='这一步是否可行' if action=='suggest' else gap)
    previous=[] if memory.get('corrected') else state.get('questions',[])
    qs=previous+[gap] if gap else ([] if action=='suggest' else previous)
    state.update(session_id=sid,action=action,last_turn=tid,memory=memory,questions=qs,
                 history=data['history']+[{'role':'user','content':t},{'role':'assistant','content':reply}],
                 closed=result['next']=='end')
    state.setdefault('seen',{})[tid]={'signature':sig,'output':result}
    return state,result

def usable(text,action,state):
    if not text.strip() or len(text)>110 or text in [m['content'] for m in state.get('history',[]) if m['role']=='assistant']:
        return False
    n=text.count('?')+text.count('？')
    if len(re.findall('[。？！!?]+',text))>2:
        return False
    if re.search(r'一定|你就是|你肯定|低头说明|诊断|你应该|你必须|你得|[<>{}]',text):
        return False
    if action=='listen':
        return n==0 and not re.search(r'试试|建议|不妨|要不要|可以先',text)
    if action=='explore':
        return (n==1 and bool(re.search('什么|哪|怎么|怎样|如何|多少|谁|何时|几点|多久',text))
                and not re.search(r'建议|要不要|不妨|可以先|试试|你是指|是不是',text))
    return n<=1 and bool(re.search('一起|愿意|试试|要不要|不妨|你觉得|好吗|可以',text))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--state',required=True)
    ap.add_argument('--part1',required=True)
    ap.add_argument('--part2',required=True)
    ap.add_argument('--out',required=True)
    from .openai_backend import add_openai,openai_from_args
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--live-gpu',type=int)
    add_openai(ap,mode)
    args=ap.parse_args()
    meta=read(args.part2)
    x=from_part1(read(args.part1),meta)
    backend=openai_from_args(ap,args)
    if args.live_gpu is not None:
        from .demo import Worker
        backend=Worker(args.live_gpu)
    try:
        st,result=respond(read(args.state) if Path(args.state).exists() else {},x,meta,backend)
    finally:
        if backend:
            backend.close()
    save(args.state,st)
    save(args.out,result)
    print(dumps(result))
