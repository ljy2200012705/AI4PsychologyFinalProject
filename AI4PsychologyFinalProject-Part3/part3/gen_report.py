"""Build portable, text-free aggregate statistics plus a private offline comparison page."""
from html import escape as h
import hashlib,json
from .common import read,save,Path,rows

ROOT=Path('results/dialog_20261217a')
NAMES=['文本提示','多模态提示','三动作 SFT','四动作 GRPO','整句 SFT','整句 SFT + GRPO']

def curve(values):
    top=max(values)
    low=min(values)
    xs=[10+490*i/(len(values)-1) for i in range(len(values))]
    ys=[100-85*(v-low)/max(.001,top-low) for v in values]
    points=' '.join(f'{x:.1f},{y:.1f}' for x,y in zip(xs,ys))
    return f'<svg viewBox="0 0 510 115" role="img"><path d="M10 15H500 M10 58H500 M10 100H500" stroke="#d8e3e1"/><polyline fill="none" stroke="#087367" stroke-width="2.5" points="{points}"/></svg><small>按训练顺序绘制　最小 {low:.3f}　最大 {top:.3f}</small>'

def report():
    r=ROOT
    static={}
    for arm in 'ABCDEF':
        z=read(r/'eval'/arm/'summary.json')
        z.pop('seconds')
        static[arm]=dict(sim=z,mesc=read(r/'eval/mesc'/(arm+'.json')))
    s=read(r/'sft_done.json')
    f=read(r/'F/done.json')
    for adapter,digest in [('E',s['sha256']),('F/best',f['adapter_sha'])]:
        assert hashlib.sha256((r/adapter/'adapter_model.safetensors').read_bytes()).hexdigest()==digest
    audit=read(r/'verified.json')
    assert audit['training']['trained_tokens']==f['trained_tokens']
    blind=read(r/'eval/blind/summary.json')
    stats=dict(arms=static,sft=s,grpo=f,training=read(r/'data/prepared.json'),judge=blind,
               paired={k:v for k,v in audit['evaluation'].items() if k!='topic_deltas'})
    save('docs/generative-metrics.json',stats)
    table=''
    for (arm,data),name in zip(static.items(),NAMES):
        a=data['sim']
        b=data['mesc']
        table+=f"""<tr><td>{arm}　{name}</td><td>{a['first_accuracy']:.1%}</td><td>{a['first_macro_f1']:.3f}</td>
        <td>{a['return_mean']:.4f}</td><td>{a['premature']}</td><td>{a['penalties'].get('repeat',0)}</td>
        <td>{b['all']['macro_f1']:.4f}</td><td>{b['cue']['macro_f1']:.4f}</td></tr>"""
    cases=''
    for a,b,v in zip(rows(r/'eval/E/predictions.jsonl'),rows(r/'eval/F/predictions.jsonl'),rows(r/'eval/blind/sim.jsonl'),strict=True):
        cases+=f"""<details><summary>{h(a['id'])}　{h(a['topic'])}　首句模型偏好 {h(v['preference'])}　回报变化 {b['return']-a['return']:+.3f}</summary><div class="grid">"""
        for arm,item in zip('EF',[a,b]):
            cases+=f'<article><b>{arm}　{item["return"]:.3f}</b>'
            for t in item['turns']:
                cases+=f"""<small>{h(t['action'])}　{t['reward']:.3f}</small><p>{h(t['x']['text'])}</p>
                <blockquote>{h(t['reply'])}</blockquote><small>模拟反应　{h(t['feedback'])}</small>"""
            cases+='</article>'
        cases+='</div></details>'
    transfer=''
    if (r/'joint.jsonl').exists():
        for item in rows(r/'joint.jsonl'):
            transfer+=f"""<details><summary>{h(item['id'])}　{h(item['x']['text'])}</summary>
            <p>E　{h(item['E']['reply'])}</p><p>F　{h(item['F']['reply'])}</p></details>"""
    a=static['E']['sim']
    b=static['F']['sim']
    dev=read(r/'sft_dev.json')
    training=stats['training']
    voting='；'.join(
        f"{desc} {v['n']} 条中 F 胜 {v['votes'].get('F',0)}、负 {v['votes'].get('E',0)}、平 {v['votes'].get('tie',0)}"
        for desc,v in [('中文',blind['sim']),('MESC',blind['mesc'])])
    page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>训练整个回复以后 · 六组实测</title>
    <style>body{{max-width:1100px;margin:auto;padding:4vw 3vw;background:#f4f6f2;color:#163c40;font:16px/1.8 system-ui,sans-serif}}
    header,article,section,details{{background:white;border-radius:15px;padding:20px;margin:10px 0}}header{{background:#103c3f;color:white;padding:26px}}
    h1,h2,p{{margin:.35em 0}}h2{{margin-top:1.25em}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}
    article b{{display:block;font-size:20px}}small{{color:#50726c}}blockquote{{color:#006c60;border-left:3px solid #008773;padding-left:15px;margin:12px 0}}
    summary{{cursor:pointer}}section{{overflow:auto}}table{{white-space:nowrap;width:100%;text-align:right;border-collapse:collapse}}
    td,th{{border-bottom:1px solid #dee9e5;padding:9px}}td:first-child,th:first-child{{text-align:left}}tr:last-child{{background:#e2f3ed}}
    @media(max-width:720px){{.grid{{grid-template-columns:1fr}}}}</style><header>人工智能与心理健康　 /　 第三部分　 /　 六组对照
    <h1>训练整个回复以后，模型更懂得何时追问吗？</h1>
    在 {a['n']} 个中文模拟情境中，SFT 和继续 GRPO 的首轮准确率分别为 {a['first_accuracy']:.1%} 和 {b['first_accuracy']:.1%}。
    重复标记分别为 {a['penalties'].get('repeat',0)} 和 {b['penalties'].get('repeat',0)} 次，平均回报分别为 {a['return_mean']:.4f} 和 {b['return_mean']:.4f}。</header>
    <h2>训练过程</h2><div class="grid"><article><b>01　SFT 损失 · {s['steps']} 步</b>
    {curve([v['nll'] for v in read(r/'sft_curve.json')])}<p>{training['sft']['n']} 条样本，训练 {len(dev)-1} 个 epoch。开发集目标词元负对数似然初始为 {dev[0]['dev_nll']:.3f}，入选时为 {s['best']['dev_nll']:.3f}。</p></article>
    <article><b>02　GRPO 组内比较 · {len(read(r/'F/curve.json'))} 批</b>{curve([v['mean_return'] for v in read(r/'F/curve.json')])}
    <p>每批 8 个情境，每个情境 4 条分支，每批更新两次。曲线反映不同批次的平均回报，开发集选中第 {f['best']['step']} 步。</p></article></div>
    <section>对 Qwen3-8B 的 15,335,424 个 LoRA 参数做更新。强化学习实际采样 {f['trajectories']} 条轨迹、{f['turns']} 次输出，共 {f['trained_tokens']:,} 个目标词元，包含 {f['invalid']} 次格式错误。冻结的 SFT 参考参数通过逐位一致性检查。每个样本最多两轮。</section>
    <h2>同一批输入下的六组结果</h2><section><table><thead><tr><th>设置</th><th>首轮准确率</th><th>四类 F1</th><th>回报</th><th>过早建议</th><th>重复</th><th>公开集 F1</th><th>有线索 F1</th></tr></thead><tbody>{table}</tbody></table>
    <p>前五项来自 80 个中文模拟情境。A–C 缺少征询动作，不能直接用四类 F1 判断其优劣。最后两项是 MESC 的三类 Macro-F1，完整集 239 条，有线索子集 25 条。征询意愿不强行映射到开放式澄清。</p></section>
    <h2>模型偏好与局限</h2><section>Qwen3-14B 将不同的有效首句匿名交换顺序评两次。相同回复、顺序不稳定或差距不明显都计平。{voting}。没有真人盲评。模拟器和训练裁判共用冻结基座，同系列模型评审也可能存在偏差。仅单次训练，不作显著性或临床推断。</section>
    <h2>固定上游输入的回放</h2><p>保留既有对话历史和第二部分正式快照，逐轮替换第三部分。这里只比较该轮原始候选，未重新推进上游历史。</p>{transfer}
    <h2>80 个模拟情境 · 展开查看两轮反馈</h2>{cases}</html>"""
    (r/'生成式后训练报告.html').write_text(page,encoding='utf-8')
if __name__=='__main__':
    report()
