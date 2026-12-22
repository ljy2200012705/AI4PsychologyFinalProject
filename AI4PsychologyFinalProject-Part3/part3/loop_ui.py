import html, json
from .common import Path, read
from .loop import TITLES, text_turn, respond
from .bridge import from_part1

def timeline(items):
    def h(t):
        return html.escape(str(t))
    if not items:
        return '<div class="meta">提交一轮完整发言后，系统会在这里显示判断和回复。</div>'
    result=[]
    for i,(text,d) in enumerate(items):
        m=d['memory']
        target=m.get('goal') or '尚未确认'
        missing='、'.join(m.get('missing',[])) or '无待核对项'
        tag='模型' if d['reply_source']=='model' else '规则模板'
        result.append(f"""<div class="meta" style="margin:12px 0">
        <small>第 {i+1} 轮　 /　{h(TITLES[d['action']])}　 /　{tag}</small><br>
        <strong>“{h(text)}”</strong><br>
        目标　{h(target)}　 ·　{h(missing)}<br>
        <small>{h(d['reason'])}</small>
        <div style="border-left:3px solid #38836f;padding:8px 14px;background:white;margin-top:8px">
        {h(d['reply'])}</div></div>""")
    return ''.join(result)

def render_tab(gr,worker):
    path=Path('results/feedback_model.json')
    runs=read(path if path.exists() else 'examples/feedback.json')
    names=list(dict.fromkeys(r['scene'] for r in runs))
    def show(name):
        subset=[r for r in runs if r['scene']==name]
        return timeline([(r['part2']['current_text'],r['action']) for r in subset]),subset
    with gr.Tab('多轮反馈'):
        gr.Markdown('**第一部分接收新发言 → 第二部分更新理解 → 第三部分选择并回应 → 等待下一轮**　\\n以下为虚构脚本，第二部分采用模拟交接。')
        case=gr.Dropdown(choices=names,value=names[0],label='选择一条对话路径')
        view=gr.HTML(show(names[0])[0])
        with gr.Accordion('查看逐轮输入、模型候选、实际动作与交接字段',open=False):
            detail=gr.JSON(show(names[0])[1])
        case.change(show,case,[view,detail])
    with gr.Tab('手工快照演练'):
        cloud=getattr(worker,'engine',None)=='openai'
        destination='OpenAI API（可能产生费用）' if cloud else 'SSH 服务器 psych-gpu'
        gr.Markdown('这里使用早期的 understanding 模拟输入。正式链路请打开“三部分联调”。'+(' 勾选后本轮使用'+destination+'，未勾选时使用本地规则模板。' if worker else ' 当前使用本地规则模板，可离线检查状态变化。'))
        state=gr.State({})
        turns=gr.State([])
        with gr.Row():
            with gr.Column():
                text=gr.Textbox(label='求助者发言',lines=3,value='妈妈住院两周了，我总觉得我该在医院。')
                file=gr.File(label='或选择 Part1 轮次文件（优先）',type='filepath',file_types=['.json'])
                meta=gr.Textbox(label='第二部分 · 本轮快照',lines=5,value='{"focus":"我该在医院","uncertain_points":["最放不下的是哪件事"]}')
                consent=gr.Checkbox(label='本轮允许将本会话文字和结构化信息发送至 '+destination,value=False,visible=bool(worker))
                with gr.Row():
                    go=gr.Button('处理本轮',variant='primary')
                    reset=gr.Button('新会话')
                gr.Markdown('如已明确目标，请在 goal_quote 中引用用户原话。遇到含义不清的地方，填写 uncertain_points 数组。手动输入请勿填写真实隐私。')
            with gr.Column():
                chat=gr.HTML(timeline([]))
                status=gr.JSON(label='本轮决策和发回第二部分的信息')
        def submit(st,items,utterance,f,s,allow):
            try:
                p2=json.loads(s) if s.strip() else {}
                if 'direction' in p2 and 'observations' in p2:
                    raise ValueError('这是第二部分的正式输出，请使用三部分联调或 part3.official.respond_packet。')
                if 'understanding' not in p2:
                    p2={'understanding':p2}
                sid=st.get('session_id') or p2.get('session_id','interactive')
                if f:
                    if Path(f).stat().st_size>5_000_000:
                        raise ValueError('单轮文件过大')
                    x=from_part1(read(f),p2,session=sid)
                else:
                    if not utterance.strip():
                        raise ValueError('请输入本轮发言')
                    x=text_turn(sid,p2.get('turn_id',f'turn-{len(items)+1:04}'),utterance)
                st,d=respond(st,x,p2,worker if allow else None)
                if d['action']!='wait' and not d.get('duplicate'):
                    items=items+[(x['current_text'],d)]
                return st,items,timeline(items),d,'',None,'{}',False
            except Exception as e:
                raise gr.Error(str(e)) from e
        outputs=[state,turns,chat,status,text,file,meta,consent]
        go.click(submit,[state,turns,text,file,meta,consent],outputs,api_visibility='private')
        reset.click(lambda: ({},[],timeline([]),{},'',None,'{}',False),None,outputs,api_visibility='private')
