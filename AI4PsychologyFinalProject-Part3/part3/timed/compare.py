"""Side-by-side comparison of two completed, independently audited replay runs."""
import argparse
from collections import Counter
from html import escape
from pathlib import Path
from statistics import median

from ..common import read, save
from ..openai_backend import ASTRA_MODEL
from .feedback import ACTIONS
from .showcase import CASES
from .report import TITLES, report
from .verify import audit, require


def compare(root):
    old, new = root/'experiment', root/'astra'
    for folder in (old,new):
        audit(folder,root/'stream')
    a,b = [read(p/'config.json') for p in (old,new)]
    require(a['model']==b['part2_model']=='Qwen3-8B' and b['part3_model']==ASTRA_MODEL, '模型配置')
    require(a['clips']==b['clips'] and a['stop_ms']==b['stop_ms'], '两批实验的原片或感知输入不同')
    paired = []
    calls = []
    sections = []
    for i,(key,title,_) in enumerate(CASES,1):
        panels=[]
        for g, label in TITLES.items():
            pair = [read(p/f'{key}-{g}.json') for p in (old,new)]
            left,right = pair
            require(all(t['score']['valid'] for t in pair), '存在无效上屏，不能直接配对')
            pa,pb = left['published'],right['published']
            require(pa['key']==pb['key'] and pa['packet']==pb['packet'],key+' '+g+' 第二部分内容不一致')
            calls.extend(c for j in right['jobs'] for c in j['calls'] if c['kind'] in ('policy','reply'))
            row = dict(clip=key,group=g)
            cards=[]
            for name,model,t in zip(('qwen','astra'),('Qwen3-8B + D_state',ASTRA_MODEL),pair):
                s=t['score']
                p=t['published']
                row[name]=dict(part2_ms=p['stage_ms']['part2'],part3_ms=p['stage_ms']['part3'],
                               screen_ms=s['latency_ms'],action=s['action'],source=s['origin'],reply=s['reply'])
                source={'model':'模型生成','template':'模板回复'}.get(s['origin'],s['origin'])
                cards.append(f'''<div class="{name}"><header><b>{model}</b>
<small>{escape(ACTIONS.get(s['action'],s['action']))} · {escape(source)}</small></header>
<p>{escape(s['reply'])}</p><small>第三部分 {p['stage_ms']['part3']/1000:.2f} 秒　停声至上屏 {s['latency_ms']/1000:.2f} 秒</small></div>''')
            paired.append(row)
            part='<section>'+''.join(cards)+'</section>'
            panels.append(part if g=='S0' else f'<details><summary>{g}　{label}</summary>{part}</details>')
        text=escape(pa['decision']['current_text'])
        focus=escape((pa['packet']['focus'] or {}).get('text') or '未指定')
        sections.append(f'''<article><header><h2>0{i}　{title}</h2><a href="review.html#{i}">原声回看 ↗</a></header>
<p>{text}</p><small>第二部分的关注点　{focus}</small>
<h3>S0　串行</h3>{''.join(panels)}</article>''')
    stats={}
    for name in ('qwen','astra'):
        stats[name]={}
        for group in ('all',*TITLES):
            subset=[r[name] for r in paired if group=='all' or r['group']==group]
            stats[name][group]={k:median(x[k] for x in subset) for k in ('part2_ms','part3_ms','screen_ms')}
            stats[name][group]['origin']=dict(Counter(x['source'] for x in subset))
    usage={k:sum(c.get(k) or 0 for c in calls) for k in ('input_tokens','tokens','cached_tokens','reasoning_tokens')}
    usage['requests']=len(calls)
    usage['by_kind']=dict(Counter(c['kind'] for c in calls))
    usage['errors']=sum(bool(c.get('error')) for c in calls)
    same=sum(r['qwen']['action']==r['astra']['action'] for r in paired)
    save(new/'compare.json',dict(pairs=paired,medians=stats,video_api_usage=usage,same_actions=same))
    table=[]
    for k,label in [('part2_ms','第二部分 · 理解'),('part3_ms','第三部分 · 策略和回复'),('screen_ms','停声至上屏')]:
        u,v=[stats[n]['all'][k]/1000 for n in ('qwen','astra')]
        table.append(f'<tr><td>{label}</td><td>{u:.2f} 秒</td><td>{v:.2f} 秒</td><td>{v-u:+.2f} 秒</td></tr>')
    html=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>第三部分实测 · Qwen 与 Astra</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
*{{box-sizing:border-box}}body{{background:#f5f5ef;margin:0;color:#173731;font:16px/1.65 "Microsoft YaHei",sans-serif}}
main{{margin:auto;max-width:1080px;padding:28px}}header{{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}}
article{{background:white;border:1px solid #dce5de;border-radius:15px;padding:20px 24px;margin:18px 0}}
section{{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:8px 0}}
section div{{padding:14px 18px;border-radius:10px;background:#edf1f5}}.astra{{background:#e1f2e8}}
p,h1,h2,h3{{margin:8px 0}}h1{{font-size:29px}}h2{{font-size:20px}}h3{{font-size:15px}}small{{color:#4c6862}}
summary,a{{cursor:pointer;color:#0e6552}}details{{border-top:1px solid #e2ebe5;padding-top:7px;margin-top:9px}}
table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}th,td{{padding:8px 6px;text-align:right;border-bottom:1px solid #dfe6df}}
td:first-child,th:first-child{{text-align:left}}@media(max-width:740px){{main,article{{padding:12px}}section{{grid-template-columns:1fr}}table{{font-size:13px}}}}
</style><main><header><small>多模态助人对话　/　五段原片 × 三种调度</small>
<a href="review.html">Astra 原声回放 ↗</a><a href="index.html">Astra 时序报告 ↗</a></header>
<h1>相同的理解，换一个模型接话</h1>
<p>逐条核对了 {len(paired)} 对结果。两次运行使用相同的原声视频和感知记录，第二部分交接内容逐条相同。最终动作有 {same} 对一致。回复是否更合适仍需人工判断。</p>
<article><h2>实测中位数</h2><table><tr><th>耗时</th><th>原方案</th><th>第三部分改用 Astra</th><th>差值</th></tr>{''.join(table)}</table>
<p>两次运行的 Qwen 分别使用 GPU {a['gpu']} 和 GPU {b['gpu']}。硬件负载和网络随时间变化，端到端差值不能全部归因于替换第三部分。</p>
<small>前两行取每次最终采用的任务耗时，不含作废任务和排队。第三行包含感知等待、调度与上屏。各行中位数不能直接相加。</small>
<p>视频实验共发出 {len(calls)} 次 API 请求，输入 {usage['input_tokens']}、输出 {usage['tokens']} tokens。计入已作废请求，不含预热、探测请求和独立多轮测试。未按单价折算费用。</p></article>
{''.join(sections)}</main></html>'''
    (new/'compare.html').write_text(html,encoding='utf8')
    report(new)
    print(stats,usage,'same actions',same)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('private/synced'))
    compare(parser.parse_args().root)
