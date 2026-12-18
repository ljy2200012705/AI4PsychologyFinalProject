"""Aggregate all optimization metrics and generate an anonymous double-blind human evaluation ballot HTML."""
import html, json, random
from .common import Path, read, rows, save, dumps

BALLOT_TPL = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>第三部分优化前后 · 双盲真人偏好评审表</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", sans-serif; max-width: 920px; margin: 28px auto; padding: 0 18px; color: #1f2937; line-height: 1.6; background: #f8fafc; }
  h1 { font-size: 1.45rem; margin-bottom: 6px; }
  .note { background: #eff6ff; border-left: 4px solid #2563eb; padding: 10px 14px; border-radius: 6px; margin-bottom: 20px; font-size: 0.92rem; }
  .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px 18px; margin-bottom: 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }
  .hist { font-size: 0.88rem; color: #475569; background: #f1f5f9; padding: 8px 12px; border-radius: 6px; margin-bottom: 10px; }
  .utt { font-weight: 600; margin-bottom: 12px; color: #0f172a; }
  .opt-box { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 12px; }
  .cand { border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px 12px; background: #fcfcfd; }
  .votes label { margin-right: 16px; cursor: pointer; font-size: 0.93rem; }
  .flags { margin-top: 8px; font-size: 0.86rem; color: #64748b; }
  button { background: #2563eb; color: #fff; border: none; padding: 10px 18px; border-radius: 8px; font-size: 0.95rem; cursor: pointer; }
</style>
</head>
<body>
<h1>第三部分助人策略与生成优化 · 匿名双盲评审表</h1>
<div class="note">
  说明：每题展示相同的对话前文与当事人本轮发言。左右两条候选回复（甲 / 乙）来自不同版本的系统并已随机打乱顺序（盲码保存在受控的 <code>human_blind_key.json</code>）。请以当事人视角选择你更愿意听到的一句，允许选“平局”，并可勾选是否存在“被误解/臆测”或“过早给建议/重复追问”。填完点击底部导出 JSON。
</div>
<div id="items">__ITEMS__</div>
<p><button onclick="exportVotes()">导出本人盲评结果 JSON</button></p>
<script>
function exportVotes() {
  const cards = document.querySelectorAll('.card');
  const out = [];
  for (const c of cards) {
    const id = c.dataset.id;
    const pick = c.querySelector('input[name="v_'+id+'"]:checked');
    out.push({
      id: id,
      choice: pick ? pick.value : 'unrated',
      misunderstood: c.querySelector('input[name="m_'+id+'"]').checked,
      premature_or_nagging: c.querySelector('input[name="p_'+id+'"]').checked
    });
  }
  const blob = new Blob([JSON.stringify({timestamp: new Date().toISOString(), votes: out}, null, 2)], {type: 'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'human_blind_votes.json';
  a.click();
}
</script>
</body>
</html>
"""

def main():
    cal = read('opt_eval/calibration.json')
    rerank = read('opt_eval/rerank_comparison.json')
    intent = read('opt_eval/intent_classifier.json')
    sel = read('opt_eval/state_selector.json')
    gen_all = read('opt_eval/all_generative_summary.json')
    cf = read('opt_eval/counterfactual_cues.json')
    lat = read('opt_eval/latency_chain_benchmark.json')

    master = {
        '1_zero_retrain_calibration': {
            'C_3action_mesc_f1': [round(cal['C_3action_SFT']['mesc_test_before']['macro_f1'], 4),
                                  round(cal['C_3action_SFT']['mesc_test_after']['macro_f1'], 4)],
            'C_bootstrap': cal['C_3action_SFT']['bootstrap'],
            'D_F1_43_mesc_f1': cal['D_F1_43_4action']['mesc_test_f1'],
            'D_F1_43_sim80_f1': cal['D_F1_43_4action']['sim80_f1'],
            'D_bootstrap_joint': cal['D_F1_43_4action']['bootstrap_joint'],
            'B_mesc_f1': cal['B_multimodal_prompt']['mesc_test_f1'],
        },
        '2_state_conditioned_selector_D_state': {
            'sim80_first_acc': sel['sim80_first_acc'],
            'sim80_macro_f1': sel['sim80_macro_f1'],
            'sim80_premature_suggest': sel['sim80_premature_suggest'],
            'multiturn_30_acc': sel['multiturn_30_acc'],
            'multiturn_redundant_permission_on_agree': sel['multiturn_redundant_permission_on_agree'],
            'mesc_test_f1_raw_and_cal': [sel['mesc_test_f1_raw'], sel['mesc_test_f1_cal'], sel['mesc_test_f1_joint_cal']],
            'mesc_cue25_f1_raw_and_cal': [sel['mesc_cue25_f1_raw'], sel['mesc_cue25_f1_cal']],
        },
        '3_zero_retrain_best_of_n_rerank': {
            'F_orig': rerank['F_orig'],
            'F_rerank': {k: rerank['F_rerank_zero_retrain'][k] for k in ('first_accuracy', 'first_macro_f1', 'return_mean', 'penalties')},
        },
        '4_and_6_symmetric_reward_generative_E_opt_F_opt': gen_all['sim80'],
        '4b_excessive_permission_stress21': gen_all['excessive_permission_stress21'],
        '4c_mesc239_generative': gen_all['mesc239'],
        '5_freeform_14b_30topics_180cases': gen_all['freeform14b_180'],
        '5b_order_swapped_14b_blind_judge': gen_all['blind14b'],
        '7_multimodal_counterfactual_cues': cf['models'],
        '8_intent_classifier_vs_regex': {
            'regex_only_macro_f1': intent['regex_only_macro_f1'],
            'ml_only_macro_f1': intent['ml_only_macro_f1'],
            'hybrid_macro_f1': intent['hybrid_macro_f1'],
            'recovered_colloquial_paraphrases': intent['recovered_paraphrases_count'],
            'infer_ms_per_turn': intent['infer_ms_per_turn'],
        },
        '9_latency_and_live_11turn_chain': {
            'historical_ssh_median_s': lat['historical_ssh_per_call_median_s'],
            'same_gpu_baseline': lat['persistent_worker_baseline_same_gpu'],
            'same_gpu_optimized': lat['persistent_worker_optimized_same_gpu'],
            'speedup_vs_historical': lat['speedup_vs_historical_ssh'],
            'speedup_vs_same_gpu_baseline': lat['speedup_vs_same_gpu_baseline'],
        },
    }
    save('opt_eval/final_optimization_summary.json', master)

    # Build 16-item double-blind human ballot HTML (8 from stress suite + 8 diverse Sim-80 cases where F_orig != F_opt_rerank)
    rng = random.Random(20261218)
    stress_cases = read('opt_eval/excessive_permission_stress.json')['cases']
    f_orig_sim = rows('../dialog_20261217a/eval/F/predictions.jsonl')
    f_opt_sim = rows('opt_eval/F_opt_rerank/predictions.jsonl')

    ballot_pool = []
    for sc in stress_cases[:8]:
        if sc['F_orig']['reply'] != sc['F_opt_rerank']['reply']:
            ballot_pool.append({
                'id': sc['id'], 'history': sc['history'], 'text': sc['text'],
                'F_orig': sc['F_orig']['reply'], 'F_opt': sc['F_opt_rerank']['reply'],
            })
    for a, b in zip(f_orig_sim, f_opt_sim):
        ra, rb = a['turns'][0]['reply'], b['turns'][0]['reply']
        if ra != rb and len(ballot_pool) < 16:
            ballot_pool.append({
                'id': a['id'], 'history': a['turns'][0]['x']['history'], 'text': a['turns'][0]['x']['text'],
                'F_orig': ra, 'F_opt': rb,
            })

    cards_html = []
    blind_key = []
    for idx, item in enumerate(ballot_pool, 1):
        swap = rng.random() < 0.5
        left = item['F_opt'] if swap else item['F_orig']
        right = item['F_orig'] if swap else item['F_opt']
        blind_key.append({
            'item_no': idx, 'id': item['id'],
            'left_jia': 'F_opt_rerank' if swap else 'F_orig',
            'right_yi': 'F_orig' if swap else 'F_opt_rerank',
        })
        hist_html = '<br>'.join(html.escape(h) for h in item['history']) or '（对话开场）'
        cid = html.escape(item['id'])
        cards_html.append(f"""
        <div class="card" data-id="{cid}">
          <div class="hist"><strong>前文：</strong><br>{hist_html}</div>
          <div class="utt">第 {idx} 题 · 当事人说：“{html.escape(item['text'])}”</div>
          <div class="opt-box">
            <div class="cand"><strong>回复甲：</strong><br>{html.escape(left)}</div>
            <div class="cand"><strong>回复乙：</strong><br>{html.escape(right)}</div>
          </div>
          <div class="votes">
            <label><input type="radio" name="v_{cid}" value="jia"> 甲更好</label>
            <label><input type="radio" name="v_{cid}" value="yi"> 乙更好</label>
            <label><input type="radio" name="v_{cid}" value="tie"> 平局 / 差不多</label>
          </div>
          <div class="flags">
            <label><input type="checkbox" name="m_{cid}"> 存在误解或无依据臆测</label> &nbsp;&nbsp;
            <label><input type="checkbox" name="p_{cid}"> 过早给建议或重复征询/追问</label>
          </div>
        </div>""")

    Path('opt_eval/human_blind_ballot.html').write_text(BALLOT_TPL.replace('__ITEMS__', '\n'.join(cards_html)), encoding='utf-8')
    save('opt_eval/human_blind_key.json', blind_key)
    print('REPORT_AND_BALLOT_DONE', dumps({'ballot_items': len(blind_key)}), flush=True)

if __name__ == '__main__':
    main()
