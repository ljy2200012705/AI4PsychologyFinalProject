"""Part1 v2 -> Part2.update_turn -> Part3 -> previous_reply. One directory per session."""
import argparse, hashlib, json, os, re, sys, threading, time
from pathlib import Path
from .common import read,save,dumps
from .bridge import finish,safety
from .official import respond_packet

PARENT=Path(__file__).resolve().parents[2]
P2=Path(os.getenv('PART2_ROOT',PARENT/'AI4PsychologyFinalProject-Part2')).resolve()
P1=Path(os.getenv('PART1_ROOT',PARENT/'AI4PsychologyFinalProject-Part1')).resolve()
_LOCK=threading.RLock()

def upstream():
    if not (P1/'handoff.py').is_file() or not (P2/'part2'/'run.py').is_file():
        raise FileNotFoundError('请按说明放置 Part1、Part2 仓库，或设置 PART1_ROOT 和 PART2_ROOT')
    for directory in (P2,P1.parent):
        if str(directory) not in sys.path:
            sys.path.insert(0,str(directory))
    from part2 import run,state
    if Path(run.__file__).resolve()!=(P2/'part2/run.py').resolve():
        raise ImportError('导入的 part2 与指定仓库不一致')
    if Path(sys.modules[state.verify_turn_handoff.__module__].__file__).resolve()!=(P1/'handoff.py').resolve():
        raise ImportError('导入的 handoff 与指定仓库不一致')
    return run

def text_record(number,text):
    if not text.strip():
        raise ValueError('请输入一轮完整发言')
    tid=f'turn-{number:04d}'
    start=(number-1)*20000
    return dict(schema_version=2,turn_id=tid,media='manual-text',endpoint=dict(state='manual'),clauses=[
        dict(segment_id=tid+'-s01',text=text.strip(),start_ms=start,end_ms=start+1000,
             available=dict(text=True,audio=False,video=False),head=dict(state='unknown'),nonverbal_summary=dict(evidence=[]))])

def clean_delta(update,ctx):
    """Remove redundant bookkeeping. Never invent links or change the direction."""
    dropped=[]
    if not isinstance(update,dict):
        raise ValueError('顶层必须为对象')
    for key in ('turn_id','observations','previous_reply','status','evidence','history'):
        if key in update:
            del update[key]
            dropped.append(key)
    for field in ('known','hypotheses','focus','direction','retract','keep_active'):
        values=update.get(field)
        for item in values if isinstance(values,list) else [values]:
            if not isinstance(item,dict):
                continue
            extras=['status','resolution','resolved_text','turn_id']
            if field in ('retract','keep_active'):
                extras+=['kind','text']
            else:
                extras+=['id']
            if field in ('hypotheses','focus'):
                extras+=['kind']
            for k in extras:
                if k in item:
                    del item[k]
                    dropped.append(field+'.'+k)
            for k in ('target','resolves'):
                if k in item and item[k] is None:
                    del item[k]
                    dropped.append(field+'.'+k)
    # New hypotheses are already active in Part2. keep_active is exclusively for old IDs.
    old=ctx['previous'].get('hypotheses',[])
    if isinstance(update.get('keep_active'),list) and isinstance(update.get('hypotheses'),list):
        new={ctx['current']['turn_id']+'/hypotheses/'+str(i+1) for i in range(len(update['hypotheses']))}
        keep=[]
        for entry in update['keep_active']:
            ref=entry.get('id') if isinstance(entry,dict) else entry
            if not old or (isinstance(ref,str) and ref in new):
                dropped.append('redundant_keep_active')
            else:
                keep.append(entry)
        update['keep_active']=keep
    return dropped

COMPACT_P2_SYS = (
    "你负责中文助人对话的状态增量提取。阅读历史、上轮状态、本轮原话与视听线索。"
    "动作或停顿不能单独证明情绪；本人明确说明优先。"
    "只输出单行，严格用 | 分隔 6 项（每项不超过22字，禁止换行、禁止代码块、禁止问句）："
    "第1项：本轮已知信息类型（fact / feeling / thought / need / denial / none）；"
    "第2项：本人明确说出的核心内容摘要（若第1项为none填无）；"
    "第3项：当前关注焦点（无则填无）；"
    "第4项：一条有依据但待核实的推测（无或本人只想倾诉/商量做法时填无）；"
    "第5项：方向模式（support / explore / verify / plan / close）；"
    "第6项：下一步内部目标（简明陈述句）。"
    "规则：若本人明确说只想倾诉/拒绝建议、刚刚纠正了助人者的猜测、或仅在寒暄致谢，选 support；"
    "若本人主动请求办法或已同意商量，选 plan；若希望结束对话，选 close；"
    "若本人提到具体困扰或矛盾但最放不下的具体卡点尚未讲清，优先选 explore（或有待核实推测时选 verify）。"
)

def compact_qwen_update(worker, ctx, stats):
    run = upstream()
    refs = [k for k, v in ctx['current']['evidence'].items() if v['modality'] == 'text']
    cues = [v['detail'] for v in ctx['current']['evidence'].values() if v['modality'] != 'text']
    prev_hyps = [h for h in ctx['previous'].get('hypotheses', []) if h.get('status') == 'active']
    payload = {
        '最近对话': [m for m in ctx['history'][-4:]],
        '上轮回复': ctx.get('previous_reply'),
        '上轮焦点': (ctx['previous'].get('focus') or {}).get('text'),
        '上轮待核实推测': [h['text'] for h in prev_hyps],
        '本轮原话': ''.join(ctx['current']['evidence'][r]['detail'] for r in refs),
        '本轮视听线索': cues,
    }
    msgs = [{'role': 'system', 'content': COMPACT_P2_SYS}, {'role': 'user', 'content': dumps(payload)}]
    res = worker.request('part2_compact', messages=msgs)
    raw_line = res['text'].strip().split('\n')[0]
    parts = [x.strip(' \t。，？?!*`"\'') for x in raw_line.replace('｜', '|').split('|')]
    nulls = {'', '无', 'none', 'null', '暂无', '-'}
    kind = parts[0].lower() if len(parts) > 0 else 'fact'
    if kind not in ('fact', 'feeling', 'thought', 'need', 'denial'):
        kind = 'fact'
    k_text = parts[1] if len(parts) > 1 and parts[1].lower() not in nulls else ''.join(ctx['current']['evidence'][r]['detail'] for r in refs)[:36]
    f_text = parts[2] if len(parts) > 2 and parts[2].lower() not in nulls else ''
    h_text = parts[3] if len(parts) > 3 and parts[3].lower() not in nulls else ''
    mode = parts[4].lower() if len(parts) > 4 else 'explore'
    if mode not in ('support', 'explore', 'verify', 'plan', 'close'):
        mode = 'explore'
    g_text = parts[5] if len(parts) > 5 and parts[5].lower() not in nulls else '围绕本人本轮表达继续理解具体情况'
    known = [{'kind': kind, 'text': k_text[:48], 'refs': [refs[-1]]}] if k_text else []
    focus = {'text': f_text[:42], 'refs': [refs[-1]]} if f_text else None
    hyps, keep_active, target = [], [], None
    if mode == 'verify':
        if h_text:
            hyps = [{'text': h_text[:48], 'refs': [refs[-1]]}]
            target = f"{ctx['current']['turn_id']}/hypotheses/1"
        elif prev_hyps:
            keep_active = [prev_hyps[0]['id']]
            target = prev_hyps[0]['id']
        else:
            mode = 'explore'
    direction = {'mode': mode, 'text': g_text[:48], 'refs': [refs[-1]]}
    if target:
        direction['target'] = target
    delta = {'known': known, 'retract': [], 'focus': focus,
             'hypotheses': hyps, 'keep_active': keep_active, 'direction': direction}
    histories = {r: {'modality': 'text', 'detail': st} for m in ctx['history'] for r, st in m.get('segments', {}).items()}
    run.apply_update(ctx['previous'], ctx['current'], delta, history_text=histories)
    stats.append(dict(tokens=res['tokens'], seconds=res['seconds'], compact_slot=True))
    return delta

def validated_update(worker,ctx,stats):
    if getattr(worker, 'compact_part2', False):
        try:
            return compact_qwen_update(worker, ctx, stats)
        except Exception:
            pass
    run=upstream()
    refs=[k for k,v in ctx['current']['evidence'].items() if v['modality']=='text']
    instructions=("""
只返回一个简短的 JSON 对象，格式参照此示例（仅示意结构，不得照抄内容和编号）：
{"known":[{"kind":"fact","text":"刚换住处","refs":["turn-0099-s01"]}],"retract":[],"focus":{"text":"新的居住环境","refs":["turn-0099-s01"]},"hypotheses":[],"keep_active":[],"direction":{"mode":"explore","text":"了解搬家后最想聊的一个具体变化","refs":["turn-0099-s01"]}}
focus 只能是 null 或仅有 text、refs 两个键的对象。hypotheses 中每项只有 text 和 refs。
没有旧推测时 keep_active 必须为空。想找人说说或明确纠正感受时优先 support，主动要求商量做法时 plan，想结束时 close。
如果 mode 不是 verify，完全省略 target。不要根据动作或停顿认定感受。""")
    pending=[h['id'] for h in ctx['previous'].get('hypotheses',[])]
    rules=('keep_active 只能从这些旧编号选择 '+dumps(pending)) if pending else '没有旧推测。keep_active 必须是 []，known 不写 resolves。'
    rules+=' 新推测自动激活。若核实第一条新增推测，target 填 '+ctx['current']['turn_id']+'/hypotheses/1。'
    messages=[dict(role='system',content=run.PROMPT+instructions),
              dict(role='user',content=run.model_input(ctx)+'\n每项 refs 至少包含以下一个原话编号 '+dumps(refs)+'。'+rules)]
    histories={r:dict(modality='text',detail=s) for m in ctx['history'] for r,s in m.get('segments',{}).items()}
    for attempt in range(3):
        if attempt==2:
            # Request a smaller valid delta after rejection. Nothing is filled with old directions.
            messages=messages[:2]+[dict(role='user',content=
                '只用当前原话重新生成极简六字段增量。known 可包含本人的明确表达，retract、hypotheses、keep_active 均用空数组，focus 用 null。'
                'direction 只包含 mode、text、refs。mode 从 support、explore、plan、close 选一。所有 refs 仅选用 '+dumps(refs))]
        result=worker.request('part2',messages=messages)
        stats.append(dict(tokens=result['tokens'],seconds=result['seconds'],compact_retry=attempt==2))
        text=re.sub(r'^\x60{3}(?:json)?\s*|\s*\x60{3}$','',result['text'].strip(),flags=re.I)
        try:
            update=json.loads(text)
            stats[-1]['removed_fields']=clean_delta(update,ctx)
            run.apply_update(ctx['previous'],ctx['current'],update,history_text=histories)
            return update
        except (ValueError,KeyError,TypeError,AttributeError,IndexError) as e:
            stats[-1]['retry']=str(e)[:180]
            if attempt==2:
                raise ValueError('Part2 三次输出均未通过校验，本轮未回复。'+str(e)) from e
            messages.extend([dict(role='assistant',content=text),dict(role='user',content=
                '未通过校验。'+str(e)[:180]+'。请重写完整合法的六字段 JSON，聚焦用户明确表达的原话。'+
                '可不提新假设，focus 可以为 null。不能引用不存在的编号。本轮文字编号 '+dumps(refs))])

def run_turn(record,session,*,engine=None,worker=None,model=None,previous_reply=...):
    """Override previous_reply with edited text or None for an unsent reply."""
    backend = getattr(worker, 'engine', None)
    uses_openai = backend in ('openai', 'qwen_openai')
    engine = engine or (backend if uses_openai else 'qwen')
    if (uses_openai and engine != backend) or (not uses_openai and engine in ('openai', 'qwen_openai')):
        raise ValueError('OpenAI 引擎和推理后端不匹配')
    with _LOCK:
        return _turn(record,Path(session),engine,worker,model,previous_reply)

def _turn(record,root,engine,worker,model,previous):
    run=upstream()
    if not isinstance(record,dict):
        record=read(record)
    raw=run.read_turn(record)
    tid=raw['turn_id']
    number=int(tid[5:])
    if number<=0 or tid!=f'turn-{number:04d}':
        raise ValueError('轮次应从 turn-0001 开始')
    text=''.join(item['detail'] for item in raw['evidence'].values() if item['modality']=='text')
    statefile=root/'state.json'
    state=read(statefile) if statefile.exists() else {}
    archive=root/'turns'/f'{tid}.json'
    if raw['endpoint'] not in ('partial','manual','fixed_silence_end','predicted_end','uncertain_timeout'):
        raise ValueError('未识别的 Part1 结束状态')
    api_model = worker.model if engine in ('openai', 'qwen_openai') else None
    gpu_mode = bool(worker) and engine != 'openai'
    if state and (state['media']!=record['media'] or state['engine']!=engine or state['gpu_mode']!=gpu_mode
                  or state.get('openai_model') != api_model):
        raise ValueError('音视频来源或模型配置改变，请新建会话')
    # Part2 publishes before Part3. Also guard retries after a failed first reply.
    binding = root/'openai.json'
    if binding.exists():
        saved = read(binding)
        if saved.get('model') != api_model or saved.get('engine','openai') != engine:
            raise ValueError('模型配置改变，请新建会话')
    if api_model and not binding.exists() and (root/'part2'/f'{tid}.json').exists():
        raise ValueError('已有其他模型的第二部分存档，请新建会话')
    if previous is ...:
        last=root/'turns'/f'turn-{number-1:04d}.json'
        previous=(read(last)['part3']['reply'] or None) if number>1 and last.exists() else None
    if previous is not None and (not isinstance(previous,str) or number==1):
        raise ValueError('上一轮实际回复应为文本，第一轮须为空')
    sig=hashlib.sha256(json.dumps([raw,record['media'],previous,engine,api_model or gpu_mode],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    if archive.exists():
        old=read(archive)
        if old['signature']!=sig:
            raise ValueError('同一轮已有不同输入，请从原始轮次重试或新建会话')
        if state.get('number',0)<number:
            save(statefile,old['state_after'])
        return {**old,'duplicate':True}
    if state.get('closed'):
        raise ValueError('会话已结束')
    if number!=state.get('number',0)+1:
        raise ValueError(f"轮次不连续，期待 turn-{state.get('number',0)+1:04d}")
    if raw['endpoint']=='partial':
        return dict(turn_id=tid,part2=None,part3=dict(action='wait',reply='',next='part1',reason='partial'))
    history=list(state.get('history',[]))
    if previous:
        history.append(dict(role='assistant',content=previous))
    state['history']=history
    calls=[]
    packet=None
    if safety(text):
        out=dict(action='safety',reply=finish(dict(current_text=text),False)['reply'],next='end',
                 current_text=text,reply_source='safety',reason='优先确认安全')
    else:
        if model is None:
            if engine in ('qwen','openai','qwen_openai') and worker:
                model=lambda ctx:validated_update(worker,ctx,calls)
            elif engine=='api':
                model=run.call_model
            elif engine=='example':
                from part2.demo import example_record,EXAMPLES
                if not 1<=number<=len(EXAMPLES) or record!=example_record(number):
                    raise ValueError('示范增量仅适用于 Part2 原装五轮示例')
                model=lambda ctx:EXAMPLES[number-1]
            else:
                raise ValueError('请配置第二部分模型，或使用离线示范')
        if api_model and not binding.exists():
            save(binding,dict(model=api_model,engine=engine) if engine=='qwen_openai' else dict(model=api_model))
        packet=run.update_turn(record,root/'part2',previous_reply=previous,model=model)
        if packet is None:
            out=dict(action='wait',reply='',next='part1',reason='no_transcript')
        else:
            out=respond_packet(packet,tid,root.name,state,worker,raw)
    if text:
        history.append(dict(role='user',content=text))
    gap=out.get('question_target')
    after=dict(number=number,engine=engine,gpu_mode=gpu_mode,media=record['media'],history=history,
               closed=out['next']=='end',action=out['action'],questions=state.get('questions',[])+[gap] if gap else [])
    trace=dict(turn_id=tid,engine=engine,previous_reply=previous,signature=sig,part1=raw,part2=packet,
               part2_calls=calls,part3=out,state_after=after)
    if api_model:
        after['openai_model']=trace['openai_model']=api_model
    save(archive,trace)
    save(statefile,after)
    return trace

def follow(folder,session,**options):
    """Process Part1's atomically published turn files. Resume at the first unhandled ID."""
    statefile=session/'state.json'
    state=read(statefile) if statefile.exists() else {}
    if state.get('closed'):
        return
    number=state.get('number',0)+1
    while True:
        f=folder/f'turn-{number:04d}.json'
        if not f.is_file():
            if (folder/'session.json').exists() and not f.is_file():
                return
            time.sleep(.5)
            continue
        trace=run_turn(f,session,**options)
        yield trace
        if trace['part3']['next']=='end' or trace['part3'].get('reason')=='partial':
            return
        number+=1

def main():
    parser=argparse.ArgumentParser(description='Part1 → Part2 → Part3 多轮联调')
    choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--input',type=Path,help='单个 Part1 v2 JSON 或单段会话的文件夹')
    choice.add_argument('--demo',action='store_true',help='第二部分自带的五轮虚构输入')
    parser.add_argument('--session',required=True,type=Path)
    parser.add_argument('--watch',action='store_true',help='顺序读取 Part1 写出的新文件，见到 session.json 后结束')
    parser.add_argument('--previous-reply',help='仅单文件，覆盖上轮实际发出的文字，空串表示未发出')
    from .openai_backend import add_openai, add_part3_openai, openai_from_args, Part3OpenAI
    backend=parser.add_mutually_exclusive_group()
    backend.add_argument('--gpu',type=int,help='通过 SSH 发送会话文字及标注至 psych-gpu，在指定卡运行 Qwen3 和策略模型')
    add_openai(parser,backend)
    add_part3_openai(parser)
    parser.add_argument('--api',action='store_true',help='旧版选项，仅 Part2 走已配置的 API，可能计费。两部分均用 OpenAI 请选 --openai')
    a=parser.parse_args()
    if a.api and a.openai:
        parser.error('--api 仅控制 Part2，两个部分都用 OpenAI 时请单独指定 --openai')
    upstream()
    if a.watch and (a.demo or not a.input.is_dir() or a.previous_reply is not None):
        parser.error('--watch 需要单个输入目录，不能指定 --previous-reply')
    if a.demo:
        from part2.demo import example_record,DIALOGUE
        records=[example_record(i+1) for i in range(len(DIALOGUE))]
    else:
        records=sorted(a.input.glob('turn-*.json'),key=lambda f:int(f.stem[5:])) if a.input.is_dir() else [a.input]
        if not records and not a.watch:
            parser.error('目录中没有 turn-*.json')
    if a.previous_reply is not None and len(records)!=1:
        parser.error('覆盖上轮回复只适用于单文件')
    from .relay import Worker
    worker=openai_from_args(parser,a)
    if a.gpu is not None:
        worker=Part3OpenAI(Worker(a.gpu),worker) if a.part3_openai else Worker(a.gpu)
    engine='api' if a.api else ('example' if worker is None else None)
    if engine=='example' and not a.demo:
        parser.error('处理新的 Part1 记录需要 --openai、--gpu 或 --api')
    try:
        if a.watch:
            traces=follow(a.input,a.session,engine=engine,worker=worker)
        else:
            traces=(run_turn(record,a.session,engine=engine,worker=worker,
                             previous_reply=... if a.previous_reply is None else a.previous_reply or None)
                    for record in records)
        for trace in traces:
            out=trace['part3']
            result=dict(turn_id=trace['turn_id'],mode=out.get('mode'),action=out['action'],
                        reply=out['reply'],duplicate=trace.get('duplicate',False))
            if a.openai or a.part3_openai:
                result.update(engine=worker.engine,model=worker.model,reply_source=out.get('reply_source'))
            print(dumps(result),flush=True)
            if out['next']=='end' or out.get('reason')=='partial':
                break
    finally:
        if worker:
            worker.close()

if __name__=='__main__':
    main()
