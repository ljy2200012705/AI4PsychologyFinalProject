"""Build the final E/F paired report on the server. No model loading and no test-based selection."""
import sys, statistics as st
from pathlib import Path
from .common import read, save

def summarize(root):
    data=read(root/'all_trials.json')
    cfg=read(root/'config.json')
    seeds,variants=cfg['seeds'],cfg['variant_order']
    trials={(r['variant'],r['seed']):r for r in data['trials']}
    assert len(trials)==len(variants)*len(seeds)
    lines=['# 四动作策略的多轮训练对照','',
           '每组从相同 D 适配器重新训练。每个种子按开发集平均回报选择检查点。每个测试情境按是否出现过早建议计一次。低于 D 的次数表示该问题减少。以下只衡量模拟环境内的动作。','']
    report={}
    for split,title in [('fresh','新情境'),('test','原有回归情境')]:
        b=data['baseline'][split]
        lines.extend([f"## {title}（{b['n']} 条）",'',
            '| 方法 | 种子 | 过早建议 ↓ | 最终达成 ↑ | 被纠正后倾听 ↑ | 明确要求做法时首轮响应 ↑ | 平均回报 |',
            '|---|---:|---:|---:|---:|---:|---:|'])
        def row(v,s,x):
            corr=x['correction_listened']
            plan=x['explicit_plan_served']
            return f"| {v} | {s} | {x['early_dialogues']} | {x['completed']} | {corr['correct']}/{corr['n']} | {plan['correct']}/{plan['n']} | {x['reward']:.4f} |"
        lines.append(row('D','—',b))
        summary={}
        for v in variants:
            scores=[]
            for seed in seeds:
                x=trials[v,seed]['eval'][split]
                lines.append(row(v,seed,x))
                scores.append(x['early_dialogues'])
            summary[v]=dict(mean=st.mean(scores),sample_sd=st.stdev(scores))
        lines.extend(['','按相同种子计算过早建议对话数的差值。负数表示前一组更少。',''])
        for v,u in [('F2','Efix'),('F2','F1'),('F1','Efix')]:
            diffs=[trials[v,k]['eval'][split]['early_dialogues']-trials[u,k]['eval'][split]['early_dialogues'] for k in seeds]
            name=f'{v} − {u}'
            summary[name]=dict(paired=diffs,mean=st.mean(diffs))
            lines.append(f"- {name}　{diffs}，平均 {st.mean(diffs):+.2f} 条。")
        lines.append('')
        report[split]=summary
    lines.extend(['## 训练量与选模','','| 组别 | 种子 | 入选批次 | 开发回报 | 更新次数 | 采样分支 | 模拟步数 | 计入损失的动作 | 用时秒 |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for r in data['trials']:
        lines.append('| {variant} | {seed} | {selected_step} | {best_dev:.4f} | {updates} | {branches} | {env_steps} | {actor_turns} | {seconds} |'.format(**r))
    lines.extend(['','F2 和 F1 在每个到达的状态重新采样。Efix 只在初始状态分组。更新步数和初始情境相同，分支数量与计算量可能不同。三个种子重复使用测试场景，不构成独立的真人样本。'])
    save(root/'summary.json',report)
    (root/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('REPORT_COMPLETE',root/'summary.md')

if __name__=='__main__':
    summarize(Path(sys.argv[1]))
