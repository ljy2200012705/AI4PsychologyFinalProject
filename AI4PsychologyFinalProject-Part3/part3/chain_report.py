"""Verify the evidence and feedback in an existing run. Render an offline HTML replay."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
from .chain_ui import bank,esc,render
from .demo import CSS
from .common import read,save
from .official import inspect_packet,decide
from .pipeline import P1,upstream

ROOT=Path('results')


def check():
    run=upstream()
    cases=ROOT/'chain_release'
    info=read(cases/'summary.json')
    if len(info)!=11 or any('error' in row for row in info):
        raise ValueError('11 轮联调记录不完整')
    video={}
    entries=[(cases/row['case'],row) for row in info]
    for key,fixture in [('head_down','exact_hesitation_head_down_adaptive'),('neutral','exact_control_neutral_adaptive')]:
        home=ROOT/'chain_mp4'/key
        frames=read(home/'summary.json')
        data=read(home/'part1/session.json')
        if len(frames)!=data['count'] or any(f['duplicate'] for f in frames):
            raise ValueError('视频未完整运行或使用了旧缓存')
        matches=[]
        for f in frames:
            t=f['turn']+'.json'
            new=run.read_turn(read(home/'part1'/t))
            previous=run.read_turn(read(P1/'results/final_v3/av_hesitation'/fixture/t))
            matches.append(new==previous)
            if new!=read(home/'turns'/t)['part1']:
                raise ValueError('视频交接包不匹配')
            entries.append((home,f))
        video[key]=dict(sha256=data['sha256'],turns=data['count'],matches=matches,seconds=data['seconds'])
    feedback={}
    states={}
    adapter=set()
    sources=Counter()
    attempts=Counter()
    durations=[]
    for folder,row in entries:
        filename=row['turn']+'.json'
        t=read(folder/'turns'/filename)
        saved=read(folder/'part2'/filename)
        p=t['part3']
        if saved['previous_reply']!=feedback.get(folder) or t['previous_reply']!=feedback.get(folder):
            raise ValueError('上一轮实际回复未回传')
        if run.for_part3(saved['handoff'])!=t['part2'] or saved['current']!=t['part1']:
            raise ValueError('第二部分的交接记录不匹配')
        text,*_=inspect_packet(t['part2'],t['turn_id'],t['part1'])
        action,_,_=decide(text,t['part2']['direction'],states.get(folder,{}),
                          p['policy'].get('proposal'),p['memory']['confirmed_needs'])
        if action!=p['action']:
            raise ValueError(f"当前控制器与已存动作不匹配 {folder}/{filename}")
        states[folder]=t['state_after']
        if not p['reply'] or p['reply']!=row['reply'] or p['action']!=row['action']:
            raise ValueError('回复内容不匹配')
        if p['action']!='stop':
            adapter.add(p['policy']['sha256'])
        sources[p['reply_source']]+=1
        attempts[len(t['part2_calls'])]+=1
        durations.append(row['seconds'])
        feedback[folder]=p['reply']
    if len(adapter)!=1:
        raise ValueError('策略适配器不一致')
    return dict(turns=len(entries),sessions=len(feedback),links=len(entries)-len(feedback),
                adapter_sha256=adapter.pop(),video=video,sources=dict(sources),attempts=dict(attempts),
                median=round(median(durations),2),maximum=max(durations),minimum=min(durations))


def report():
    audit=check()
    save(ROOT/'chain_audit.json',audit)
    examples=bank()
    sections=[]
    for index,(name,traces) in enumerate(examples.items()):
        raw=esc(json.dumps(traces,ensure_ascii=False,indent=2))
        sections.append(f"""<details {'open' if index==0 else ''}>
        <summary>{esc(name)}<span>{len(traces)} 轮</span></summary>
        {render(traces)}
        <details><summary>查看交接 JSON 与策略分布</summary><pre>{raw}</pre></details></details>""")
    n=audit['turns']
    sources=audit['sources']
    videos=audit['video']
    total=sum(v['turns'] for v in videos.values())
    matches=sum(sum(v['matches']) for v in videos.values())
    page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>从视频到下一句话 · 三部分联调实测</title><style>{CSS}
    body{{font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;color:#163c3c;background:#f6f8f6;margin:0}}
    main{{max-width:1140px;margin:32px auto;padding:0 18px 50px}}h2{{margin-top:28px;font-size:21px}}
    details{{padding:14px 18px;margin:12px 0;background:white;border-radius:12px;border:1px solid #dce7e3}}
    summary{{cursor:pointer;color:#164745;font-weight:600}}summary span{{float:right;font-weight:400;color:#597c72}}
    .cards .card b{{margin:6px 0 4px}}.answer{{min-height:0}}pre{{font:14px/1.55 monospace;max-height:54vh;overflow:auto;white-space:pre-wrap;word-break:break-all}}
    article{{padding:15px 0}}.foot{{font-size:14px;color:#476462}}.card{{overflow-wrap:anywhere}}
    </style><main>
    <div id="hero"><small>人工智能与心理健康　 /　 联合演示　 /　 2026.12.16</small>
    <h1>从视频到下一句话</h1><p>第一部分提取原话和视听线索，第二部分更新理解，第三部分生成回复。下一轮把说出的话交回第二部分。</p></div>
    <div class="cards"><div class="card"><small>会话与反馈核验</small><b>{n} / {n} 轮有回复</b>
    共 {audit['sessions']} 个会话，{audit['links']} 次跨轮回传全部与存档一致。</div>
    <div class="card"><small>从原始文件重跑</small><b>2 段 MP4 · {total} 轮</b>低头片段 {videos['head_down']['turns']} 轮，中性片段 {videos['neutral']['turns']} 轮。{matches} 轮的标准化证据与仓库导出完全一致。</div>
    <div class="card"><small>收到 JSON 后的中位耗时</small><b>{audit['median']:.1f} 秒</b>范围 {audit['minimum']:.1f} 至 {audit['maximum']:.1f} 秒。包含 SSH、首次模型加载和重试，未计视频处理。</div></div>
    <article>联调包含 5 轮已有导出、5 轮虚构对话、1 轮结束测试、{total} 轮视频重跑。部分素材重复。第二部分使用项目原有状态程序与 Qwen3-8B，{audit['attempts'].get(1,0)} 轮首次通过校验。
    第三部分使用 F1_43 策略提议和规则约束，{sources.get('model',0)} 条回复来自模型，{sources.get('template',0)} 条来自预设措辞（含结束语）。</article>
    <div class="meta"><strong>建议先看第 4、5 轮</strong><br>当本人否认自责，先停止追问。当本人改为请求讨论补课，再一起商量。对照第二部分的方向与第三部分最终执行的动作，可以看到两者如何配合。</div>
    <h2>逐轮回放</h2>{''.join(sections)}
    <h2>需要留意的两处差异</h2>
    <p>中性视频第二轮的原话和分轮一致。“好的好的”和“我叫成毛”的边界从仓库的 7150 ms 变为 7170 ms，重跑还多了一条语速加快的观察。用两线程和四线程复跑都出现这处差异，具体原因还未确定。</p>
    <p>五轮模拟里第二部分倾向于持续核实。第四轮用户已否认自责，第三部分改为倾听，但回复仍有“心里空了一块”等未经本人确认的解读。引用能定位原话，不能保证解释恰当。</p>
    <p class="foot">视频是第一部分的端点控制样例。手工和模拟输入不代表真实咨询。本页核对数据传递、来源和流程，不能用于推断模型有效性或临床效果。当前未测试麦克风、摄像头的连续采集。</p></main></html>"""
    (ROOT/'三部分联调实测.html').write_text(page,encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=False))


if __name__=='__main__':
    report()
