"""Local Gradio viewer. SSH and OpenAI inference require explicit opt-in."""
import os, html, json, subprocess, threading, atexit, argparse
os.environ['GRADIO_ANALYTICS_ENABLED']='False'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['NO_PROXY']=','.join(filter(None,[os.environ.get('NO_PROXY',''),'127.0.0.1','localhost','::1']))
from .common import Path, read, rows, dumps, NAMES
from .bridge import from_part1, simulated
from .prompt import selector
from .examples import SCENES

def esc(s):
    return html.escape(str(s))

class Worker:
    def __init__(self,gpu):
        self.gpu=gpu
        self.lock=threading.Lock()
        self.proc=None
        atexit.register(self.close)
    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.stdin.close()
    def propose(self,x):
        return self.request(x,'choose')['strategy']
    def write(self,x,action,memory,gap):
        return self.request(x,'write',action=action,memory=memory,gap=gap)['reply']
    def request(self,x,mode='abc',**kwargs):
        with self.lock:
            if not self.proc or self.proc.poll() is not None:
                cmd=f'cd ~/AI4PsychologyFinalProject-Part3 && CUDA_VISIBLE_DEVICES={int(self.gpu)} OMP_NUM_THREADS=2 .venv/bin/python -u -m part3.serve'
                self.proc=subprocess.Popen(['ssh','-T','-o','BatchMode=yes','psych-gpu',cmd],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf-8')
            # Whitelist model input. Never transmit raw recordings or display-only metadata.
            payload={k:x[k] for k in ['id','current_text','history','understanding']}
            payload['observations']=[{k:o[k] for k in ('cues','text','segment_id')} for o in x['observations']]
            self.proc.stdin.write(dumps({'mode':mode,'input':payload,**kwargs})+'\n')
            self.proc.stdin.flush()
            line=self.proc.stdout.readline()
            if not line:
                raise RuntimeError('SSH 推理未返回结果，请检查服务器日志及显存。')
            out=json.loads(line)
            if 'error' in out:
                raise RuntimeError(out['error'])
            return out

CSS="""
.gradio-container {max-width:1120px!important;margin:auto!important}
#hero{background:#153c40;border:1px solid #31605b;padding:24px 28px;border-radius:18px;margin-bottom:8px}
#hero h1{font:600 26px/1.4 system-ui;color:white;margin:7px 0}
#hero small{letter-spacing:2px;color:#ade1d3} #hero p{color:#d2e5df;margin:0}
.meta{background:#eef4f1;padding:18px 22px;color:#214940;border-radius:14px;line-height:1.8}
.meta strong{color:#21554b;font-size:18px} .meta small{color:#467868}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-top:14px}
.card{border:1px solid #d2dedb;border-top:4px solid #487677;border-radius:14px;padding:20px;background:white;color:#244346}
.card:nth-child(2){border-top-color:#c2824b}.card:nth-child(3){border-top-color:#337e60}
.card b{display:block;font-size:21px;margin:16px 0 4px}.card small{color:#57756f}
.card .bar{height:5px;margin:8px 0 18px;background:#e3efeb;border-radius:4px;overflow:hidden}
.bar span{display:block;height:100%;background:#358479}.answer{font-size:17px;line-height:1.8;min-height:118px}
.card footer{margin:16px 0 0;font-size:13px;color:#466865;line-height:1.6}
@media(max-width:780px){.cards{grid-template-columns:1fr}.answer{min-height:0}}
"""
def render(x,r,tag):
    hist=' / '.join(('我' if h['role']=='user' else '对方')+' · '+h['content'] for h in x['history'])
    obs='；'.join(o['segment_id']+' · '+'、'.join(o['cues']) for o in x['observations'])
    needs='、'.join(x.get('understanding',{}).get('confirmed_needs',[]))
    info=f"""<div class="meta"><small>{esc(tag)}　·　{esc(x['id'])}</small><br>
    {esc(hist or '无前文')}<br><strong>“{esc(x['current_text'])}”</strong><br>
    视听观察　{esc(obs or '没有可引用的视听线索')}<br>已明确需要　{esc(needs or '未提供原话确认')}</div>"""
    if not r:
        return info
    cards=[]
    for g,name in zip('ABC',['仅文字 · 提示词','加入观察 · 提示词','加入观察 · LoRA']):
        d=r['groups'][g]
        p=d['probabilities'][d['strategy']]
        cards.append(f"""<div class="card"><small>{g}　{esc(name)}</small>
        <b>{NAMES[d['strategy']]}</b>三类相对概率 {p:.1%}
        <div class="bar"><span style="width:{p*100:.1f}%"></span></div>
        <div class="answer">{esc(d['reply'])}</div><footer>{esc(d['reason'])}<br>可见线索　{esc(' / '.join(d['evidence_ids']) or '无')}</footer></div>""")
    return info+'<div class="cards">'+''.join(cards)+'</div>'

def library():
    store={}
    for folder in ['rehearsal','part1-demo']:
        path=Path('results')/folder/'predictions.jsonl'
        if not path.exists():
            continue
        src=rows(f'examples/{folder}.jsonl')
        for x,r in zip(src,rows(path),strict=True):
            if x['id']!=r['id']:
                raise ValueError('回放记录不匹配')
            key=('脚本演练' if folder=='rehearsal' else 'Part1 实测')+f"　{x['id'].split('/')[0]}　{x['current_text'][:22]}"
            store[key]=(x,r)
    return store

def build(gpu=None,chain_gpu=None,openai_worker=None):
    import gradio as gr
    if openai_worker and (gpu is not None or chain_gpu is not None):
        raise ValueError('请只选择一种推理方式')
    worker=Worker(gpu) if gpu is not None else None
    bank=library()
    def show(key):
        x,r=bank[key]
        return render(x,r,'脚本模拟 · 已存模型输出' if x.get('simulated') else 'Part1 · 已存模型输出'),r
    def upload(f,meta,offline,consent):
        try:
            if not f or Path(f).stat().st_size>5_000_000:
                raise ValueError('请选择小于 5 MB 的 turn JSON。')
            record=read(f)
            m=json.loads(meta) if meta.strip() else {}
            x=from_part1(record,m,offline=offline)
            tag='离线回放' if offline else '实时模式'
            if x['status']!='ready':
                return render(x,None,tag)+'<div class="meta">'+esc(x['reply'] or '等待发言结束，暂不接话。')+'</div>',x
            if not x['verification']['valid']:
                tag+=' · 证据校验失败，仅使用文字'
            for src,r in bank.values():
                if not src.get('simulated') and selector(src,True)==selector(x,True) and src['observations']==x['observations']:
                    return render(x,r,tag+' · 已存结果'),dict(input=x,result=r)
            if not worker or not consent:
                return render(x,None,tag)+'<div class="meta">输入已解析。生成新回复需要从本机以 --live-gpu 启动，并确认本轮允许传输。</div>',x
            r=worker.request(x)
            return render(x,r,tag+' · 服务器推理'),dict(input=x,result=r)
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    first=list(bank)[1 if len(bank)>1 else 0] if bank else None
    with gr.Blocks(title='下一句怎么接 · 课程演示') as app:
        gr.HTML('<div id="hero"><small>人工智能与心理健康　 /　 多轮助人对话</small><h1>下一句怎么接？</h1><p>从原话和视听线索，到会谈方向与回应，再回到下一轮。仅供虚构情境教学。</p></div>')
        from .chain_ui import render_tab as chain_tab
        chain_tab(gr,chain_gpu,openai_worker)
        from .loop_ui import render_tab
        render_tab(gr,None if getattr(openai_worker,'engine',None)=='qwen_openai' else openai_worker or worker)
        with gr.Tab('单轮对照'):
            if first:
                case=gr.Dropdown(choices=list(bank),value=first,label='对话片段')
                view=gr.HTML(show(first)[0])
                with gr.Accordion('查看模型输出与计时',open=False):
                    debug=gr.JSON(show(first)[1])
                case.change(show,case,[view,debug])
            else:
                gr.Markdown('暂未找到回放文件，请先运行评测。')
        with gr.Tab('导入第一部分'):
            if openai_worker:
                gr.Markdown('这里保留本地 A/B/C 对照。要用 OpenAI 处理新的 JSON，请在“三部分联调”页上传。')
            gr.Markdown('仅处理经同意的虚构发言。'+('推理通过 SSH 使用 psych-gpu，默认不发送。' if worker else '离线模式在本机解析，可回放已有结果。'))
            file=gr.File(label='Part1 · turn-*.json',file_types=['.json'],type='filepath')
            meta=gr.Textbox(label='Part2 · 可选 JSON，含 history、understanding 等字段',value='{}',lines=3)
            offline=gr.Checkbox(label='该轮已人工确认完整，仅用于离线回放',value=False)
            consent=gr.Checkbox(label='本轮允许将对话文字和结构化观察发送至 psych-gpu 进行推理',value=False,visible=bool(worker))
            go=gr.Button('核验并查看结果',variant='primary')
            out=gr.HTML()
            detail=gr.JSON(label='输入及核验详情')
            go.click(upload,[file,meta,offline,consent],[out,detail],api_visibility='private')
        gr.Markdown('策略说明来自预设定义，线索编号表示模型可见的证据。概率未经校准，不代表心理状态。')
    return app

if __name__=='__main__':
    from .openai_backend import add_openai, add_part3_openai, openai_from_args, Part3OpenAI
    ap=argparse.ArgumentParser()
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--live-gpu',type=int,default=None)
    mode.add_argument('--chain-gpu',type=int,default=None)
    add_openai(ap,mode)
    add_part3_openai(ap)
    ap.add_argument('--port',type=int,default=7863)
    ap.add_argument('--open',action='store_true')
    a=ap.parse_args()
    a.gpu=a.chain_gpu
    if a.part3_openai and a.gpu is None:
        ap.error('--part3-openai 需要搭配 --chain-gpu 卡号')
    api_worker=openai_from_args(ap,a)
    if a.part3_openai:
        from .relay import Worker as StateWorker
        api_worker=Part3OpenAI(StateWorker(a.chain_gpu),api_worker)
        a.chain_gpu=None
    try:
        build(a.live_gpu,a.chain_gpu,api_worker).launch(server_name='127.0.0.1',server_port=a.port,share=False,inbrowser=a.open,css=CSS,show_error=False)
    finally:
        if api_worker:
            api_worker.close()
