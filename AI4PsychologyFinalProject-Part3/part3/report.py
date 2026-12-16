"""Produce a standalone HTML report from local results. No CDN or remote data."""
from html import escape
from collections import Counter
from .common import read,save,rows,Path,NAMES,LABELS,dumps
from .metrics import classify
import statistics,math,hashlib
R=Path('results')
def h(s):
    return escape(str(s))
def pct(x):
    return f'{100*x:.1f}%'
def delta(x):
    return f'{100*x:+.2f}'
def table(cols,items):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+h(c)+'</th>' for c in cols)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join('<td>'+h(v)+'</td>' for v in row)+'</tr>' for row in items)+'</tbody></table></div>'
def svg(body,w=680,height=225):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {height}" role="img" style="width:100%;font:13px sans-serif">'+body+'</svg>'
def curve(points):
    values=[statistics.mean(s['loss'] for s in points[max(0,i-24):i+1]) for i in range(len(points))]
    hi=math.ceil(max(values)*2)/2
    lines=''
    for i in range(5):
        y=18+39*i
        lines+=f'<path d="M48 {y}H660" stroke="#dae3de"/><text x="3" y="{y+5}" fill="#617573">{hi*(4-i)/4:.2f}</text>'
    for x in (0,1,2,3):
        pos=48+204*x
        lines+=f'<path d="M{pos} 18V174" stroke="#b3c7c0" stroke-dasharray="4 4"/><text x="{pos-12}" y="195" fill="#617573">{round(len(points)*x/3)}</text>'
    path=' '.join(f'{48+612*(i+1)/len(values):.2f},{174-156*v/hi:.2f}' for i,v in enumerate(values))
    return svg(lines+f'<polyline points="{path}" stroke="#146a65" fill="none" stroke-width="2.5"/><text x="303" y="220" fill="#526466">参数更新步数</text>')
def matrix(group,values):
    body=f'<text x="12" y="24" fill="#145952" style="font:bold 16px sans-serif">{group} 组</text>'
    for i,name in enumerate(['倾听','澄清','协商']):
        body+=f'<text x="{74+51*i}" y="52" text-anchor="middle">{name}</text><text x="8" y="{88+46*i}">{name}</text>'
    for i,row in enumerate(values):
        for j,v in enumerate(row):
            color='#106257' if i==j else '#b35b34'
            a=v/max(1,sum(row))
            body+=f'<rect x="{51+51*j}" y="{62+46*i}" width="47" height="42" rx="5" fill="{color}" fill-opacity="{.06+.94*a}"/><text text-anchor="middle" x="{74+51*j}" y="{88+46*i}" fill="{"white" if a>.6 else "#14332f"}">{v}</text>'
    return svg(body,211,207)

def verify():
    cfg=read(R/'train/config.json')
    for f,v in cfg['hashes'].items():
        if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=v:
            raise ValueError(f'训练输入哈希不匹配 {f}')
    for name,source in [('mesc','data/test.jsonl'),('rehearsal','examples/rehearsal.jsonl'),('part1-demo','examples/part1-demo.jsonl')]:
        xs=rows(source);rs=rows(R/name/'predictions.jsonl')
        assert len(xs)==len(rs)
        for x,r in zip(xs,rs):
            assert x['id']==r['id']
            a,b,c=[r['groups'][g] for g in 'ABC']
            assert b['prompt_sha256']==c['prompt_sha256'] and not a['evidence_ids']
            assert bool(x['observations'])==(a['prompt_sha256']!=b['prompt_sha256'])
            if not x['observations']:
                assert a['strategy']==b['strategy']
            cache={}
            for v in [a,b,c]:
                assert v['reply'].strip() and abs(sum(v['probabilities'].values())-1)<1e-5
                assert cache.setdefault(v['strategy'],v['reply'])==v['reply']
        if name=='mesc':
            for g in 'ABC':
                expected=classify([x['label'] for x in xs],[r['groups'][g]['strategy'] for r in rs])
                assert expected==read(R/name/'metrics.json')['all'][g]
    return cfg

def build():
    cfg=verify()
    stats=read('data/stats.json')
    m=read(R/'mesc/metrics.json');public=m['all'];sub=m['with_cue']
    quality=read(R/'mesc/audit_metrics.json')
    rs=rows(R/'mesc/predictions.jsonl')
    xs=rows('data/test.jsonl')
    demos=rows(R/'rehearsal/predictions.jsonl')
    scripts=rows('examples/rehearsal.jsonl')
    review=read('scripts/review_sample.json')
    checked={}
    for name,src in [('mesc',rs),('rehearsal',demos)]:
        lookup={(r['id'],r['reply_sha256']):r for r in review[name]}
        checked[name]={}
        for g in 'ABC':
            matches=[lookup.get((r['id'],hashlib.sha256(r['groups'][g]['reply'].encode()).hexdigest())) for r in src]
            matches=[m for m in matches if m is not None]
            checked[name][g]=dict(n=len(matches),flagged=sum(m['unsupported'] for m in matches))
    save(R/'review_checked.json',checked)
    def review_cell(name,g):
        a=checked[name][g]
        return f"{a['flagged']} / {a['n']}" if a['n'] else '本次输出未复核'
    timing=read(R/'rehearsal/metrics.json')['latency_ms']
    history=read(R/'train/history.json')
    selected=read(R/'train/best_epoch.json')
    points=read(R/'train/curve.json')
    feedback=read(R/'feedback_model.json')
    checks=read(R/'handoff.json')['summary']
    lines=curve(points)
    (R/'loss.svg').write_text(lines,encoding='utf8')
    charts=[]
    for g in 'ABC':
        plot=matrix(g,public[g]['matrix'])
        charts.append(plot)
        (R/f'matrix-{g}.svg').write_text(plot,encoding='utf8')
    system={g:public[g]['macro_f1'] for g in 'ABC'}
    diff1=delta(system['B']-system['A']);diff2=delta(system['C']-system['B'])
    def panels(key):
        return table(['组别','准确率','Macro-F1','倾听 F1','澄清 F1','协商 F1'],[
            [g,pct(key[g]['accuracy']),f"{key[g]['macro_f1']:.4f}",*[f"{key[g]['classes'][l]['f1']:.3f}" for l in LABELS]] for g in 'ABC'])
    detail=table(['组别','策略','支持数','Precision','Recall','F1'],[
        [g,NAMES[l],public[g]['classes'][l]['support'],*[f"{public[g]['classes'][l][k]:.4f}" for k in ['precision','recall','f1']]] for g in 'ABC' for l in LABELS])
    def pair(a,b):
        correct=wrong=other=0
        for x,r in zip(xs,rs):
            p=r['groups'][a]['strategy'];q=r['groups'][b]['strategy']
            if p!=q:
                if q==x['label']: correct+=1
                elif p==x['label']: wrong+=1
                else: other+=1
        return [a+' → '+b,correct+wrong+other,correct,wrong,other]
    pairtable=table(['比较','改变策略','变为匹配','变为不匹配','改变后仍不匹配'],[pair('A','B'),pair('B','C')])
    passed=sum(t['passed'] for t in feedback)
    changed=sum(bool(t['action']['proposed_strategy']) and t['action']['proposed_strategy']!=t['action']['strategy'] for t in feedback)
    modeln=sum(t['action']['reply_source']=='model' for t in feedback)
    feedtable=table(['轮次','当事人发言','模型候选','最终动作','实际回复'],[
        [i+1,t['part2']['current_text'],NAMES.get(t['action']['proposed_strategy'],'—'),t['action']['action'],t['action']['reply']] for i,t in enumerate(feedback[:5])])
    extra=''
    for name in list(dict.fromkeys(t['scene'] for t in feedback))[1:]:
        part=[t for t in feedback if t['scene']==name]
        extra+='<details><summary>'+h(name)+'</summary>'+table(['轮次','当事人发言','模型候选','最终动作','实际回复'],[
            [i+1,t['part2']['current_text'],NAMES.get(t['action']['proposed_strategy'],'—'),t['action']['action'],t['action']['reply']] for i,t in enumerate(part)])+'</details>'
    demohtml=''
    for x,r in zip(scripts,demos):
        demohtml+=f"<details><summary>{h(x['current_text'])}</summary>"+table(['组别','策略','原始输出'],[[g,NAMES[v['strategy']],v['reply']] for g,v in r['groups'].items()])+'</details>'
    def example(better):
        for a,b in ['AB','BC']:
            for x,r in zip(xs,rs):
                g=r['groups']
                if g[a]['strategy']==g[b]['strategy'] or (g[b]['strategy']==x['label'])!=better or (g[a]['strategy']==x['label'])==better:
                    continue
                observed='、'.join(c for o in x['observations'] for c in o['cues'])
                return f'<p>{h(x["id"])}　{a} → {b}，参考策略为{NAMES[x["label"]]}。仅说明与原标注的匹配变化。</p><p>“{h(x["current_text"])}”　{h(observed)}</p>'+table(['组别','策略','生成回复'],[[s,NAMES[g[s]['strategy']],g[s]['reply']] for s in [a,b]])
        return '<p>没有找到符合条件的样例。</p>'
    intro=f'在 {m["n"]} 个 MESC 测试位置上，加入观察使 Macro-F1 变化 {diff1} 个百分点，进一步加入 LoRA 后变化 {diff2} 个百分点。'
    counts=Counter(r['groups']['C']['strategy'] for r in rs)
    choice='、'.join(f'{NAMES[l]} {counts[l]} 次' for l in LABELS)
    body=f"""
<header><div class="small">人工智能与心理健康　 /　 第三部分　 /　 李佳阳</div><h1>什么时候该再听一句？</h1>
<p>基于多模态线索与 LoRA 微调的助人策略选择及回复生成</p></header>
<section><h2>01　策略选择的实测结果</h2><p class="lead">{intro}</p>
<p>A 组只读文本和历史。B 组增加当轮观察。C 组在 B 的输入上开启 LoRA。回复阶段均关闭 LoRA，同一样本选择同一策略时复用同一句回复。</p>
{panels(public)}{pairtable}
<p>参考标签由原始支持者策略映射而来。全选澄清的准确率为 {pct(165/239)}，因此主要考察三类等权的 Macro-F1。C 组实际选了{choice}。C 组正确数只比全选澄清多 {sum(public['C']['matrix'][i][i] for i in range(3))-165} 条。较高的准确率不足以证明它能区分三种需要。</p>
<div class="grid">{''.join(charts)}</div><p class="hint">混淆矩阵的行是参考策略，列是预测策略。数字为样本数，颜色深浅按每行所占比例显示。</p>
<details><summary>查看各类精确率、召回率和 F1</summary>{detail}</details></section>
<section><h2>02　视听线索能解释多少变化？</h2>
<p>102 段测试对话中筛出 239 个决策位置。其中 {sub['n']} 个位置有通过规则筛选的观察，涉及视线向下、微笑或哭泣。剩余 {239-sub['n']} 个位置的 A、B 输入相同，直接复用预测。这批可用线索均为视觉描述，无法单独检验声音特征。</p>
{panels(sub)}
<p>子集含 10 次倾听、14 次澄清、1 次协商。只有一例协商，单个预测足以改变该类召回率。公开数据使用原作者提供的描述，未重新分析影视视频。没有证据表明这些变化代表真实心理健康改善。</p></section>
<section><h2>03　让每轮回答影响下一步</h2>
<div class="flow">① 采集与对齐　→　② 更新理解　→　③ 探索 / 倾听 / 行动　↩　等本人回答</div>
<p>信息不足时只问一个问题。先核实目标和行动意愿，再协商小步骤。纠正后清除旧目标，拒绝建议后核实障碍。若当事人只想说说，或已追问两次，暂停探索。</p>
{feedtable}
<p>4 段虚构对话的 {len(feedback)} 轮中，{passed} 轮选择了预设动作，控制器改变了 {changed} 次候选策略。{modeln} 轮采用模型回复，其余使用模板。第二部分由逐轮脚本模拟，实际用户没有参与这项检查。脚本同时用于调试约束，动作命中不等于回复合适。</p>
<p>另一个关键分支是“今天不想讨论办法，我只想让你听听”。模型候选为{NAMES[feedback[6]['action']['proposed_strategy']]}，控制器给出的实际回应是“{h(feedback[6]['action']['reply'])}”</p>{extra}</section>
<section><h2>04　LoRA 训练与验证</h2>
<p>Qwen3-8B 在单张 A100 40 GB 上训练。仅更新注意力四个投影的 {cfg['trainable']:,} 个参数。BF16，r=16，α=32，dropout=0.05，学习率 0.0001，批量 {cfg['batch']} × 累积 {cfg['accum']}，随机种子 42。损失只比较三个数字标签。</p>
{lines}<p class="hint">纵轴为最近 25 个更新步的平均交叉熵。训练共 {len(points)} 步，最后一步记录时间为 {points[-1]['elapsed']/60:.1f} 分钟，含计算图预热与前两轮验证。</p>
{table(['轮次','验证准确率','验证 Macro-F1','选择'],[[z['epoch'],pct(z['accuracy']),f"{z['macro_f1']:.4f}",'保留' if z['epoch']==selected['epoch'] else ''] for z in history])}
<p>按验证集 Macro-F1 选择第 {selected['epoch']} 轮，同分取较早轮次。MESC 训练集成功对齐 {stats['train']['matched']}/{stats['train']['dialogs']} 段，验证和测试均为 102/102。逐类抽查 30 条映射样本后剔除 44 条，保留 4,787 个英文输入。600 个待译样本中 587 条通过结构校验，572 条进入训练，合计 {cfg['train_n']:,} 条。</p></section>
<section><h2>05　回复质量与运行时延</h2>
{table(['组别','策略一致率 · 模型自评','断言抽查 · 公开集','断言抽查 · 中文演练'],[[g,pct(quality[g]['strategy_match']),review_cell('mesc',g),review_cell('rehearsal',g)] for g in 'ABC'])}
<p>策略一致率由冻结基座阅读上下文和回复后分类，存在同源偏差。自动心理断言检查把所有回复都标为有问题，连开放式提问也无一例外，该项失效，原始值仅供排错。</p>
<p>另由 Codex 从公开集第 5 个位置起每隔 10 个抽一项，共 24 个位置、37 条不同回复，并检查 12 段中文演练的 20 条不同回复。表中为把未说明的心理状态当作事实的条数 / 核对数。明确的试探和近义反映不计。抽查不代表全量或真人评价。单轮测试保留原始输出，个别回复超过两句或含有臆测。</p>
{table(['中文脚本，单条推理','实际调用次数','P50 毫秒','P90 毫秒'],[[g,timing[g]['n'],timing[g]['p50'],timing[g]['p90']] for g in ['A','B','C','generate']])}
<p>延迟只计实际策略选择和生成，复用项不重复计时，未含模型启动、采集、转写和网络。第一部分 {checks['valid']}/{checks['n']} 个交接文件通过检查，其中 {checks['status']['wait']} 个在实时模式下等待续说。</p>
<h3>与参考标签更匹配的一例</h3>{example(True)}<h3>与参考标签偏离的一例</h3>{example(False)}</section>
<section><h2>06　中文脚本演练</h2><p>下列 12 段只用于演练交接、观察模型输出。请用真实录制与独立标注另行建立正式测试集。每人仅打开对应的匿名评审页，先评再解盲。</p>{demohtml}</section>
<section><h2>复核材料</h2><p>模型与数据来源　<a href="https://huggingface.co/Qwen/Qwen3-8B">Qwen3-8B</a>　<a href="https://github.com/thu-coai/Emotional-Support-Conversation">ESConv</a>　<a href="https://github.com/chuyq/MESC">MESC</a>　<a href="https://github.com/EterHF/AI4PsychologyFinalProject-Part1/tree/4da015dc4ca9855b6bacf04ae1f51bf7720c0020">第一部分</a></p>
<p>方法参考　<a href="https://arxiv.org/abs/2210.03629">ReAct</a>　<a href="https://aclanthology.org/2026.findings-acl.1/">EVA</a>　<a href="https://arxiv.org/abs/2106.09685">LoRA</a></p>
<p>仅限虚构课堂练习，原始预测可能有误。不能用来诊断、治疗或代替专业支持。</p></section>"""
    html=Path('scripts/report.html').read_text(encoding='utf8').replace('BODY_HERE',body)
    (R/'实验报告.html').write_text(html,encoding='utf8')
    print(intro,choice,'feedback',passed,changed,modeln)
if __name__=='__main__':
    build()
