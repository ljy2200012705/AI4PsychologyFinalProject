"""Read-only evidence replay and opt-in inference with the real Part2 state manager."""
from html import escape
from pathlib import Path
import re
from uuid import uuid4
from .common import read
from .loop import TITLES
from .pipeline import run_turn,text_record

MODES={'support':'支持表达','verify':'核实推测','explore':'了解经历','plan':'商量做法','close':'结束'}
SOURCES={'model':'Qwen3-8B 生成','template':'预设回复','safety':'独立安全回应'}
CASES={'hospital':'妈妈住院 · 五轮虚构对话','quieter':'声音变轻 · Part1 导出',
       'pause':'句前停顿 · Part1 导出','no_face':'画面遮挡 · Part1 导出',
       'neutral':'中性对照 · Part1 导出','stop':'结束意愿 · 手工输入'}


def esc(value):
    return escape(str(value or ''))


def bank():
    samples={}
    for name,title in CASES.items():
        traces=[read(f) for f in sorted((Path('results/chain_release')/name/'turns').glob('turn-*.json'))]
        if traces:
            samples[title]=traces
    for name,title in [('head_down','低头'),('neutral','中性')]:
        traces=[read(f) for f in sorted((Path('results/chain_mp4')/name/'turns').glob('turn-*.json'))]
        if traces:
            samples['从 MP4 重跑 · '+title]=traces
    return samples


def render(traces):
    if not traces:
        return '<div class="meta">等待第一轮完整发言。</div>'
    html=[]
    for t in traces:
        a=t.get('part1') or {}
        b=t.get('part2') or {}
        out=t['part3']
        d=b.get('direction') or {}
        cues=[v['detail'] for v in a.get('evidence',{}).values() if v['modality']!='text']
        text=out.get('current_text') or ''.join(v['detail'] for v in a.get('evidence',{}).values() if v['modality']=='text')
        decision=TITLES[out['action']]
        mode=MODES.get(d.get('mode'),'本轮不更新方向')
        proposal=TITLES.get(out.get('policy',{}).get('proposal'))
        source=SOURCES.get(out.get('reply_source'),'等待中')
        if t.get('engine') in ('openai','qwen_openai') and out.get('reply_source')=='model':
            source='OpenAI · '+t['openai_model']
        badge=('策略模型提议 '+proposal+'　·　' if proposal else '')+source
        feedback='上轮回传　'+esc(t['previous_reply']) if t.get('previous_reply') else '本轮没有上次回复'
        refs=' / '.join(out.get('evidence_ids',[]))
        html.append(f"""<section style="margin:14px 0 25px">
          <div class="meta"><small>{esc(t['turn_id'])}　·　{feedback}</small><br>
          <strong>{esc(text or '等待转写或发言结束')}</strong></div>
          <div class="cards">
            <div class="card"><small>01　第一部分　·　{esc(a.get('endpoint') or '等待')}</small>
              <b>可用观察</b><div>{esc('，'.join(cues) or '没有可引用的视听线索')}</div>
              <footer>{esc(refs)}</footer></div>
            <div class="card"><small>02　第二部分　·　{len(t.get('part2_calls',[]))} 次模型请求</small>
              <b>{esc(mode)}</b><div>{esc(d.get('text') or '无会谈方向')}</div>
              <footer>关注点　{esc((b.get('focus') or {}).get('text') or '未指定')}</footer></div>
            <div class="card"><small>03　第三部分　·　{esc(badge)}</small>
              <b>{esc(decision)}</b><div class="answer">{esc(out['reply'] or '暂不回复')}</div>
              <footer>{esc(out.get('reason'))}</footer></div>
          </div></section>""")
    return ''.join(html)


def submit_turn(worker,sid,utterance,f,previous,allow):
    if not allow:
        raise ValueError('请确认本轮允许发送到所选服务。请仅使用虚构对话或获授权的材料。')
    if not re.fullmatch('[0-9a-f]{32}',sid):
        raise ValueError('请新建会话')
    root=Path('private/chain')/sid
    state=read(root/'state.json') if (root/'state.json').exists() else {}
    if f:
        if Path(f).stat().st_size>5_000_000:
            raise ValueError('文件超过 5 MB')
        record=read(f)
    else:
        record=text_record(state.get('number',0)+1,utterance)
    trace=run_turn(record,root,worker=worker,previous_reply=previous.strip() or None)
    turns=[read(p) for p in sorted((root/'turns').glob('turn-*.json'))]
    if trace['part3'].get('reason')=='partial':
        turns.append(trace)
        reply=previous
    else:
        reply=trace['part3']['reply']
    return render(turns),trace,reply,'',None,False


def render_tab(gr,gpu=None,openai_worker=None):
    examples=bank()
    with gr.Tab('三部分联调'):
        if examples:
            first=next(iter(examples))
            gr.Markdown('**实测回放**　查看每轮的原话、会谈方向、策略提议和最终回复。下轮的“上轮回传”来自上一轮实际输出。')
            key=gr.Dropdown(choices=list(examples),value=first,label='会话')
            def show(choice):
                traces=examples[choice]
                return render(traces),traces
            panel=gr.HTML(show(first)[0])
            with gr.Accordion('逐轮原始交接包、推理耗时和回复来源',open=False):
                details=gr.JSON(show(first)[1])
            key.change(show,key,[panel,details],api_visibility='private')
        if gpu is None and not openai_worker:
            gr.Markdown('当前为离线回放。可用 `python -m part3.demo --openai --open` 启用 OpenAI，或用 `--chain-gpu 卡号` 启用远程 Qwen。')
            return
        if openai_worker:
            worker=openai_worker
            if worker.engine=='qwen_openai':
                destination='SSH 服务器与 OpenAI API（可能产生费用）'
                gr.Markdown(f'**第二部分 · Qwen3-8B　第三部分 · {worker.model}**　API 负责策略提议和回复生成，只发送文字和结构化线索。')
            else:
                destination='OpenAI API（可能产生费用）'
                gr.Markdown(f'**OpenAI · {worker.model}**　状态更新、策略提议和回复生成使用 API。仅发送文字和结构化线索。')
        else:
            from .relay import Worker
            worker=Worker(gpu)
            destination='SSH 服务器 '+getattr(worker,'host','psych-gpu')
        with gr.Accordion('新建模型对话 · Part1 → Part2 → Part3',open=True):
            gr.Markdown('按顺序上传同一段录音的 JSON，或一直使用手工文字。两种输入之间切换时请新建会话。会话记录保存在本机 private/chain。')
            sid=gr.State(lambda: uuid4().hex)
            previous=gr.Textbox(label='上次实际发出的回复 · 可编辑，清空表示没有发出',lines=2)
            with gr.Row():
                entry=gr.Textbox(label='本轮虚构发言',lines=3)
                file=gr.File(label='或上传 Part1 的 turn-*.json（优先使用）',file_types=['.json'],type='filepath')
            consent=gr.Checkbox(label='本轮同意将对话历史、文字与结构化线索发送至 '+destination,value=False)
            with gr.Row():
                run=gr.Button('处理本轮',variant='primary')
                reset=gr.Button('另起会话')
            live=gr.HTML(render([]))
            with gr.Accordion('本轮数据',open=False):
                data=gr.JSON({})
            def submit(*args):
                try:
                    return submit_turn(worker,*args)
                except Exception as e:
                    raise gr.Error(str(e)) from e
            outputs=[live,data,previous,entry,file,consent]
            run.click(submit,[sid,entry,file,previous,consent],outputs,api_visibility='private')
            reset.click(lambda:(uuid4().hex,render([]),{},'','',None,False),None,[sid,*outputs],api_visibility='private')
