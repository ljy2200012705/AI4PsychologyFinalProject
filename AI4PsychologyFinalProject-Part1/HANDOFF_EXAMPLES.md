# 第一部分 → 第二部分交接样例（`schema_version: 2`）

第二部分按轮次读取 `turn-*.json`。`media` 从 JSON 所在目录解析；`turn_id` 和 `segment_id` 在同一会话内唯一，短句起止毫秒区间为左闭右开 `[start_ms, end_ms)`。下游引用任何视听线索前，可调用 `validate.py verify-handoff` 或 `handoff.verify_turn_handoff()` 核验片段存在性与模态可用性（对应 PPT 第 9 页脚注 ①）。

| 下游所需证据 | 对应字段 |
|---|---|
| 原话与可回放片段 | `clauses[].text`、`segment_id`、`start_ms`、`end_ms` |
| 停顿续说与停顿分级 | `endpoint.resumed_pauses`、`clauses[].pause_before_ms`、`pause_grade`（`none` / `brief_breath` / `hesitation` / `long_hesitation`） |
| 端点决策与防抢话依据 | `endpoint.policy`、`endpoint.state`（`predicted_end` / `uncertain_timeout` / `manual` / `partial`）、`endpoint.checks[]`（含 `probability`、`threshold`、`visual_hesitation`） |
| K 加权相对响度 | `clauses[].refined_loudness`（`change_db`、`trend`、`compared_to_ms`、`window_ms`）及顶层 `acoustic.level_windows` |
| 相对语速与发声占比 | `clauses[].prosody`（`chars_per_sec`、`baseline_chars_per_sec`、`rate_change_pct`、`rate_trend`、`voiced_ratio`） |
| 头姿与视线向下线索 | `clauses[].head`（`state`、`cue_kind`、`peak_pitch_delta_deg`、`peak_gaze_down_delta`、`down_duration_ms`、`events`、`reason`） |
| 模态可用性与防误引 | `clauses[].available`（`text`、`audio`、`video`）与 `handoff.modality_availability` |
| 跨模态共现与客观摘要 | `clauses[].nonverbal_summary` 与顶层 `handoff`（`salient_segments`、`multimodal_clusters`、`observations`、`information_gain`） |
| 因果时间上界审计 | `causal`（`input_through_us`、`alignment_audio_through_us`、`vision_through_us`） |

---

## 样例 1：轻度低头 + 视线向下 + 语速加快（CH-SIMS `video_0038_0015`）

旧版固定 6 帧基线漏检了该片段的轻度低头；终版自适应基线与视线融合成功捕获 715 ms 的 `head_and_gaze_down`（俯仰 `+11.3°`、视线 `+0.78`），并同步对齐到第二短句的语速变化（`+49.5%`）。 [打开回放页](results/final_v3/showcase/subtle_head_gaze_down/review.html) · [完整 JSON](results/final_v3/chsims/video_0038_0015/turn-0001.json)

```json
{
  "segment_id": "turn-0001-s02",
  "text": "整天就让你加班。",
  "start_ms": 2150,
  "end_ms": 2923,
  "prosody": {"chars_per_sec": 9.06, "rate_change_pct": 49.5, "rate_trend": "faster"},
  "head": {
    "state": "down",
    "cue_kind": "head_and_gaze_down",
    "peak_pitch_delta_deg": 11.3,
    "peak_gaze_down_delta": 0.775,
    "down_duration_ms": 715
  },
  "handoff_observation": "turn-0001-s02（“整天就让你加班。”）：语速加快（9.06 字/秒，+49.5%）；轻度低头伴视线向下（俯仰 +11.3°，视线 +0.78，持续 715 ms）"
}
```

## 样例 2：视觉犹豫保护窗护住 1.8 秒长停顿（`zh__2407` + 真实低头画面）

在 1.8 秒停顿处，Smart Turn 音频概率为 `0.644`（纯音频 `smart` 与 `fixed` 均提前切轮抢断）；终版 `adaptive` 检测到 `visual_hesitation: true`，自动将提交门槛抬升至 `0.85`，护住完整 2.3 秒续说停顿并合并为 1 轮，待后半句说完且抬头（`p = 0.942`）后提交。 [打开回放页](results/final_v3/showcase/av_hesitation_guard/review.html) · [完整 JSON](results/final_v3/av_hesitation/exact_hesitation_head_down_adaptive/turn-0001.json)

## 样例 3：停顿 + K 加权声音变轻跨模态退缩共现簇（受控回放 `speaker1_quieter`）

第二短句同时对齐了句前停顿与 K 加权音量显著下降，自动归入 `multimodal_withdrawal_cluster`，每条证据均附带精确毫秒区间和 `available: true` 标记。 [打开回放页](results/final_v3/showcase/multimodal_cluster/review.html) · [完整 JSON](results/final_v3/replay/speaker1_quieter/turn-0001.json)

---

## 导出单个短句与契约核验命令

```bash
cd AI4PsychologyFinalProject-Part1
PY=.conda/envs/align/bin/python

# 导出单个短句音视频片段供第二部分或人工核查
"$PY" -s align.py clip results/final_v3/chsims/video_0038_0015/turn-0001.json turn-0001-s02 \
  --output results/my_clause.mp4

# 校验整个目录下所有 turn-*.json 的交接契约与信息增益
"$PY" -s validate.py verify-handoff results/final_v3/replay
```
