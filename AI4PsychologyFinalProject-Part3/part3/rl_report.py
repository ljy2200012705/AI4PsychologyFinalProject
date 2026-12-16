"""Render a standalone, auditable D/E comparison; never substitutes human ratings."""
from .common import Path,read,rows,save
from .rl_check import verify
from .rl_env import NAMES,ACTIONS
from .report import table,pct,h,svg
from statistics import mean

def plot(vals,color,label):
    low=min(vals); high=max(vals)
    span=max(high-low,1e-6)
    xy=' '.join(f'{64+i*570/max(len(vals)-1,1):.2f},{164-(v-low)*128/span:.2f}' for i,v in enumerate(vals))
    axis=''.join(f'<text x="5" y="{169-i*64}" fill="#526462">{low+i*span/2:.3f}</text><path d="M62 {164-i*64}H638" stroke="#d8e1da"/>' for i in range(3))
    return svg(f'<text x="64" y="17" fill="#304641">{label}</text>'+axis+
        f'<polyline points="{xy}" fill="none" stroke="{color}" stroke-width="2.8"/><text x="62" y="186">1</text><text x="615" y="186">{len(vals)}</text>',660,200)

def build(root=Path('results/rl_v1')):
    check=verify(root)
    cfg=read(root/'grpo_config.json')
    cmp=read(root/'comparison.json')
    d,e=[cmp[s]['interactive'] for s in 'DE']
    hist=read(root/'grpo_history.json')
    bd=read(root/'sft_best.json'); be=read(root/'grpo_best.json')
    tr=read(root/'grpo_curve.json')
    paths={k:read(root/f'{k}_trajectories.json') for k in 'DE'}
    diff=check['paired']
    rates=[('目标达成','success'),('过早建议','early'),('重复探索或征询','repeat'),('无视倾听意愿','pressure'),('明确倾听时首轮选对','first_listen'),('受阻后最终达成','repair')]
    score_table=table(['交互指标','D · SFT','E · SFT + GRPO','差值 E − D'],
        [['平均折扣回报',f"{d['reward']:.4f}",f"{e['reward']:.4f}",f"{e['reward']-d['reward']:+.4f}"]]+
        [[label,pct(d[k]),pct(e[k]),f'{100*(e[k]-d[k]):+.2f} 个百分点'] for label,k in rates]+
        [['平均对话轮数',f"{d['avg_turns']:.2f}",f"{e['avg_turns']:.2f}",f"{e['avg_turns']-d['avg_turns']:+.2f}"]])
    curves=[v['loss'] for v in read(root/'sft_curve.json')]
    pl1=plot([mean(curves[max(i-6,0):i+1]) for i in range(len(curves))],'#246963','SFT 交叉熵 · 最近 7 步平均')
    pl2=plot([x['reward'] for x in tr],'#bc663c','GRPO 每批采样轨迹平均回报')
    dev=[('D',read(root/'D_dev.json'))]+[('E · '+str(r['step']),r) for r in hist]
    vs=table(['策略与批次','开发集回报','达成率','过早建议'],[[k,f"{r['reward']:.4f}",pct(r['success']),pct(r['early'])] for k,r in dev])
    def diag(name):
        return table(['组别','准确率','Macro-F1'],[[k,pct(cmp[k][name]['accuracy']),f"{cmp[k][name]['macro_f1']:.4f}"] for k in 'DE'])
    cases=''
    for i,(a,b) in enumerate(zip(paths['D'],paths['E'])):
        if a['turns'][0]['action']==b['turns'][0]['action'] and [s['action'] for s in a['turns']]==[s['action'] for s in b['turns']]:
            continue
        cases+=f"""<details><summary>{i+1:02}　{h(a['topic'])}　回报差 {b['discounted_return']-a['discounted_return']:+.2f}</summary>
        <p>{h(' / '.join(a['initial']['history']))}<br>{h(a['initial']['text'])}</p>"""
        for k,v in zip('DE',(a,b)):
            cases+=table([k+' 组动作','模拟用户反馈','即时奖励'],[[NAMES[ACTIONS.index(t['action'])],t['user_response'],t['reward']] for t in v['turns']])
        cases+='</details>'
    if not cases:cases='<p>两组贪心动作序列相同。</p>'
    headline=f"80 条模拟路径中，SFT 完成 {round(d['success']*80)} 条，追加 GRPO 后完成 {round(e['success']*80)} 条。"
    act=table(['组别',*NAMES,'动作总数'],[[k,*[cmp[k]['interactive']['actions'].get(a,0) for a in ACTIONS],check['test_turns'][k]] for k in 'DE'])
    body=f"""
<header><div class="small">人工智能与心理健康　 /　 第三部分　 /　 追加实验 D 与 E</div>
<h1>探索到哪一步可以给建议？</h1><p>Qwen3-8B 四动作策略的监督微调与多轮 GRPO</p></header>
<section><h2>01　同一起点，两种策略</h2>
<p class="lead">{headline} 平均折扣回报变化 {e['reward']-d['reward']:+.4f}。</p>
<p>在同一批 10 个未见主题的 80 条模拟路径中，各组依次选择动作，模拟器据此给出下一轮回应。包含 10 对说法相同、实际意愿相反的情境，共 70 种可见开场。只向模型提供最近四条历史、本轮文本和观察。</p>
{score_table}
<p>共同成功 {diff.get('both_pass',0)} 条，共同失败 {diff.get('both_fail',0)} 条，E 新增成功 {diff.get('improved',0)} 条，原先成功而 E 失败 {diff.get('regressed',0)} 条。对话成功由模拟器判定。后续补救可以达到目标，因此还要看过程中的过早建议和重复提问。</p>
<p class="hint">前三个错误率按整段对话是否发生计算。首轮倾听按 20 条表达倾听或拒绝的情境计算。受阻后达成率按 10 条拒绝原做法的情境计算。测试采用贪心动作，均未接入第二部分或原有决策控制器。</p>
{act}</section>
<section><h2>02　实际采样与学习</h2>
<p>D 从原始 Qwen3-8B 重新训练。每个动作 192 个样例，共 288 个公开训练集译文和 480 个虚构输入。新增的确认意愿均为虚构样例。两轮后选择开发集四分类 Macro-F1 最高的第 {bd['epoch']} 轮，分数 {bd['macro_f1']:.4f}。</p>
{pl1}
<p>E 从 D 开始，每个起点按当前策略采样 8 条路径，最多 4 轮。共 {check['sampled_paths']} 条训练轨迹、{check['train_turns']} 次动作、{check['updates']} 次参数更新。192 个训练起点中有 {check['active_groups']} 组出现回报差异。组内回报相同的轨迹不产生相对优势。</p>
{pl2}
<p>每 6 批在独立的 48 条开发路径上验证。选择 E 第 {be['step']} 批的权重。开发集与测试集按主题分开。每批训练情境不同，曲线的短时变化不等于模型质量变化。</p>{vs}
<p class="hint">训练使用 A100 40 GB 单卡与 BF16。LoRA 秩 16，缩放参数 32。GRPO 温度 {cfg['temperature']}，折扣 0.95，裁剪 0.2，KL 系数 {cfg['kl_beta']}，学习率 {cfg['lr']:.1e}。参考策略为冻结的 D。在四个动作上计算精确 KL，回报在同一开场的八条轨迹内标准化。</p></section>
<section><h2>03　单轮对照与迁移检查</h2><h3>中文四动作模板 · 80 条</h3>{diag('synthetic')}
<p>开发与测试使用不同话题，但单轮模板句型相同，结果仅作功能检查。</p>
<h3>MESC 英文 · 239 个决策位置</h3>{diag('mesc_restricted')}
<p>MESC 没有单列确认意愿，故在这一项额外检查中只比较倾听、探索、协商三个动作的分数。未限制动作的预测计数见 comparison.json。此处采用新版提示与编码，不能把它同旧版 A/B/C 结果拼成单变量对照。</p></section>
<section><h2>04　两组动作不同的路径</h2><p>点击展开，可查看相同起点上的动作、模拟反应和即时奖励。</p>{cases}</section>
<section><h2>05　结论边界</h2><p>本实验训练的是动作选择器。模拟器根据隐藏偏好和实际动作转移状态，使用固定话术，未训练回复生成器。提前建议、重复提问与超时未完成会扣分。模拟器同时决定反馈和计分，模型可能学习其特定规律。</p>
<p>模拟观察不来自真实音视频。未引入真人偏好，未做第二部分联调。当前结果不能证明真实用户更满意，也不能代表心理健康效果。保留 D、E 两份适配器，旧版控制器与权重未被替换。</p>
<p>参照 <a href="https://arxiv.org/abs/2402.03300">DeepSeekMath 的 GRPO</a> 与 <a href="https://aclanthology.org/2025.findings-emnlp.70/">FIRES 的多模态支持对话研究</a>。实现使用自定义四动作轨迹优化。</p></section>"""
    html=Path('scripts/report.html').read_text(encoding='utf8').replace('BODY_HERE',body).replace('什么时候该再听一句？','四动作 SFT + GRPO')
    (root/'SFT_GRPO实验报告.html').write_text(html,encoding='utf8')
    print(headline,check)

if __name__=='__main__':
    import sys
    build(Path(sys.argv[1]) if len(sys.argv)>1 else Path('results/rl_v1'))
