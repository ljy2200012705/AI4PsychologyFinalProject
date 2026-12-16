"""Build a consolidated report comparing two runs from one SFT adapter."""
from .common import read,Path,save
from .rl_report import build
from .rl_env import NAMES,ACTIONS
from .report import table,h

def create():
    roots=[Path('results/rl_v1'),Path('results/rl_v2')]
    for root in roots:
        build(root)
    stats=[read(p/'comparison.json') for p in roots]
    versions=[read(p/'verified.json') for p in roots]
    assert versions[0]['checksums']['D']==versions[1]['checksums']['D']
    assert stats[0]['D']==stats[1]['D'], 'D results differ; compare each run separately'
    dev=[read(p/'grpo_best.json') for p in roots]
    d_dev=read(roots[0]/'D_dev.json')
    best=max(range(2),key=lambda i:dev[i]['reward'])
    chosen=['E1','E2'][best]
    candidate=chosen if dev[best]['reward']>d_dev['reward'] else 'D'
    groups=dict(D=stats[0]['D'],E1=stats[0]['E'],E2=stats[1]['E'])
    evals={k:v['interactive'] for k,v in groups.items()}
    main=table(['模型','开发回报','留出回报','目标达成','过早建议','重复追问或征询','明确倾听时首轮选对'],
         [[k,f"{z['reward']:.3f}",f"{m['reward']:.3f}",f"{round(m['success']*80)}/80",f"{round(m['early']*80)}/80",
           f"{round(m['repeat']*80)}/80",f"{round(m['first_listen']*20)}/20"] for (k,m),z in zip(evals.items(),[d_dev,*dev])])
    diag=table(['模型','中文四分类 Macro-F1','英文限制三分类 Macro-F1','倾听','探索','确认意愿','协商建议'],
        [[k,f"{v['synthetic']['macro_f1']:.4f}",f"{v['mesc_restricted']['macro_f1']:.4f}",
        *[v['unrestricted'].get(a,0) for a in ACTIONS]] for k,v in groups.items()])
    params=table(['实验','学习率','KL 系数','温度','选中的批次','有差异的组','实际动作数'],[
        [k,c['lr'],c['kl_beta'],c['temperature'],m['step'],str(v['active_groups'])+'/192',v['train_turns']]
        for k,c,m,v in zip(['E1','E2'],[read(p/'grpo_config.json') for p in roots],dev,versions)])
    traces=[read(roots[0]/'D_trajectories.json')]+[read(p/'E_trajectories.json') for p in roots]
    details=''
    for j,case in enumerate(zip(*traces)):
        acts=[[a['action'] for a in x['turns']] for x in case]
        if acts[0]==acts[1]==acts[2]:
            continue
        x=case[0]
        details+=f"<details><summary>{j+1:02}　{h(x['topic'])}　·　{h(x['initial']['text'])}</summary>"
        details+=table(['模型','动作序列','回报','结果'],[
            [k,' → '.join(NAMES[ACTIONS.index(a)] for a in ac),f"{u['discounted_return']:.2f}",'达成' if u['goal_achieved'] else '未达成']
            for k,ac,u in zip(groups,acts,case)])+'</details>'
    checkpoints={'best_grpo_by_dev':chosen,'best_across_all_by_dev':candidate,
        'grpo_path':(roots[best]/'E').as_posix(),'D_path':(roots[0]/'D').as_posix(),'evaluation':evals}
    save('results/rl_selection.json',checkpoints)
    header=f"在两个 GRPO 版本中，{chosen} 的开发集平均回报更高。按同一标准在三个版本中选择，结果为 {candidate}。"
    selected=evals[chosen]
    d=evals['D']
    pairs=list(zip(traces[0],traces[best+1],strict=True))
    sequence=lambda path:[t['action'] for t in path['turns']]
    changed=sum(sequence(a)!=sequence(b) for a,b in pairs)
    failures=[(i,a,b) for i,(a,b) in enumerate(pairs,1) if not a['goal_achieved'] and not b['goal_achieved']]
    changes=f"与 D 相比，{chosen} 在 {changed} 条路径上改变了动作序列。明确想被倾听时，首轮选对数从 {round(20*d['first_listen'])} 增至 {round(20*selected['first_listen'])} 条。" if selected['first_listen']>d['first_listen'] else f"与 D 相比，{chosen} 在 {changed} 条路径上改变了动作序列。"
    examples=''
    for i,(a,b) in enumerate(pairs,1):
        if a['start'] in ('listen','correct') and sequence(a)[0]!= 'listen' and sequence(b)[0]=='listen':
            examples+=f"<h3>第 {i} 条　用户已经说清楚了</h3><p>用户说“{h(a['initial']['text'])}” D 先选择{NAMES[ACTIONS.index(sequence(a)[0])]}，{chosen} 直接选择倾听。</p>"
            break
    if failures:
        i,a,b=failures[0]
        examples+=f"<h3>两组都没完成的 {len(failures)} 条路径</h3><p>以第 {i} 条为例。{h(b['initial']['history'][0])} 随后用户说“{h(b['initial']['text'])}”</p>"
        examples+=table([chosen+' 的动作','模拟用户的下一句','本轮过早建议'],[[NAMES[ACTIONS.index(t['action'])],t['user_response'],'是' if t['signals']['early'] else '否'] for t in b['turns']])
        if any(t['signals']['early'] for t in b['turns']):
            examples+='<p>用户说出了目标，是否愿意讨论做法仍需确认。这里需要区分“知道对方想做什么”和“对方已同意一起商量”。</p>'
    result=f"""<header><div class="small">人工智能与心理健康　 /　 第三部分　 /　 李佳阳</div>
    <h1>多轮策略后训练</h1><p>同一份 Qwen3-8B 四动作 SFT，两次 GRPO 训练</p></header>
    <section><h2>01　何时听、何时问、何时给建议</h2><p class="lead">{header}</p>
    {main}<p>{changes} 目标达成的判断允许后续补救，因此还要看是否过早给出建议或无视倾听意愿。前两列是按轮折扣后整段奖励的均值，越高越好。</p>
    <p>训练、开发、测试分别采用 24、6、10 个虚构主题。每个主题有 8 条路径，其中一对开场完全相同但隐藏意愿相反。留出集有 80 条路径、70 种可见开场，不代表 80 位真人。每轮依据模型动作得到新的模拟回应。第二部分未接入，原有规则控制器不参与动作选择。</p>
    <p class="hint">结果只反映固定模拟器中的行为。测试与训练共享状态转移和奖励规则，场景少且彼此相关，不能由此推出实际求助者偏好或临床效果。</p></section>
    <section><h2>02　如何训练</h2><p>D 使用 768 个平衡样本，四类各 192 个。288 个来自公开训练集译文，480 个来自中文虚构模板。新增的“确认意愿”均为模板数据。更新 15,335,424 个 LoRA 参数，回复生成器保持不变。</p>
    <p>E1、E2 各从同一份 D 出发。每次按当前策略对 192 个开场各采样 8 条最多 4 轮的路径，完成 48 次参数更新。两次合计 {sum(v['sampled_paths'] for v in versions):,} 条训练轨迹。组内回报相同的路径不提供相对优势。评测时使用贪心动作。</p>
    {params}<p>首轮开发回报随训练下降，因此 E2 降低学习率、加大对参考策略偏离的惩罚，并提高采样温度。三项同时改变，不能单独归因。两次均每 6 批验证一次，按开发集回报保留最佳权重，测试集不参与选模。</p>
    <p><a href="rl_v1/SFT_GRPO实验报告.html">E1 曲线与逐轮明细</a>　<a href="rl_v2/SFT_GRPO实验报告.html">E2 曲线与逐轮明细</a></p></section>
    <section><h2>03　策略有没有迁移到其他输入？</h2>{diag}
    <p>中文四分类使用 80 个不同于训练集的脚本，开发和测试复用句式。英文检查沿用 MESC 239 个位置，只有三种原始映射标签，计算三分类时屏蔽确认意愿。右侧四列是未屏蔽时在英文样本上的真实动作计数。两个分数面向不同任务，不能横向比较。</p></section>
    <section><h2>04　哪些对话发生了变化？</h2>{examples}<h3>动作序列对照</h3><p>下列条目仅列出三组动作序列存在差异的情境。点击展开查看全过程的动作顺序与得分。</p>{details}
    </section><section><h2>05　记录与核验</h2><p>已核对两轮的 SFT 权重哈希，重放所有训练轨迹与留出轨迹，复算每个动作的模拟反馈、折扣回报和最终状态。训练优化的是四种动作的选择，没有优化自由文本的措辞。模拟观察未使用真实用户的录音或画面。</p>
    <p>算法依据　<a href="https://arxiv.org/abs/2402.03300">DeepSeekMath · GRPO</a>　<a href="https://aclanthology.org/2025.findings-emnlp.70/">FIRES</a></p></section>"""
    template=Path('scripts/report.html').read_text(encoding='utf8')
    Path('results/多轮策略后训练.html').write_text(template.replace('BODY_HERE',result).replace('什么时候该再听一句？','SFT + GRPO 多轮策略后训练'),encoding='utf8')
    print(header,changes)

if __name__=='__main__':
    create()
