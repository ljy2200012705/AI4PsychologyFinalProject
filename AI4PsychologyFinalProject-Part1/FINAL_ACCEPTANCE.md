# 第一部分终版总验收与方法创新报告

本报告汇总第一部分（叶茂 · 多模态线索对齐）在完整端到端验收与三项核心方法创新上的全部实测结果。所有数据均由本机 Conda 环境（`.conda/envs/align`）实际执行并落盘核验，严格区分**开发诊断**、**受控实测**与**跨说话人盲测**，不编造任何指标。

---

## 一、开题目标与三代版本总验收对照

默认流水线已升级为 `--endpoint adaptive --acoustics refined --vision adaptive`（保留 `fixed`/`smart`、`legacy`/`rms`、`legacy` 开关用于一键复现消融）。在 12 条受控实时回放（单独无 CPU 争用运行）与 18 条 CH-SIMS 公开片段上的完整对照如下：

| 验收指标 | 开题目标 | 初版 v1 (`fixed + legacy`) | 上版 v2 (`smart + refined + legacy vision`) | **终版 v3 (`adaptive + refined + adaptive vision`)** |
|---|---|---:|---:|---:|
| 12 条受控回放 · 短句匹配 | 无漏检错配 | 24 / 24 | 24 / 24 | **24 / 24**（0 漏检、0 多切） |
| 12 条受控回放 · 边界误差 P90 | **≤ 300 ms** | 200.0 ms | 102.0 ms | **99.2 ms** |
| 12 条受控回放 · 出记录延迟 P90 | **≤ 3000 ms** | 1988.7 ms | 2339.9 ms | **2280.8 ms**（最慢 2284.0 ms） |
| 12 条受控回放 · 停顿误差 P90 | 精准对齐 | 288.0 ms | 88.0 ms | **88.0 ms** |
| 12 条受控回放 · 分轮正确 / 保护停顿抢断 | 12/12 · 0/12 | 12/12 · 0/12 | 12/12 · 0/12 | **12/12 · 0/12** |
| 12 条受控回放 · 轻声 / 遮画未知 | 3/3 · 3/3 | 3/3 · 3/3 | 3/3 · 3/3 | **3/3 · 3/3** |
| CH-SIMS 18 段 · 边界误差 P90 / CER | ≤ 300 ms | 185.0 ms / 12.74% | 203.0 ms / 12.42% | **203.0 ms / 12.42%** |
| CH-SIMS 18 段 · 低头正例召回 (`down`) | 召回轻度低头 | 0 / 1 | 0 / 1 | **1 / 1**（召回 `video_0038_0015`） |
| 第一→第二部分交接契约通过率 | 100% 零违规引用 | — | — | **96 / 96 轮（100.0%）** |

- 原始指标与逐句表：[受控实时回放](results/final_v3/replay/metrics.json) · [CH-SIMS 18 段](results/final_v3/chsims/metrics.json) · [EmoDialogCN 5 段](results/final_v3/av_cues/metrics.json)

---

## 二、三项核心方法创新与消融证据

### 创新 1：自适应防漂移头姿基线 + 视线向下融合检测（[cues.py](cues.py)）

- **痛点诊断**：旧版仅用最先 6 帧一次性锁死俯仰基线且永不更新，长对话坐姿漂移或开场头部未摆正（如 `video_0038_0015` 开场 0–500ms 俯仰从 6.7° 回落至中性 0.0°）会导致真实低头幅度被低估；同时单一 `≥12°` 硬阈值无法识别“轻度低头伴视线明显下移”和“头部平稳但持续低眼/垂睑思考”。
- **创新方法**：
  1. **因果防污染滑动基线**：用最近 50 帧（约 5 秒）中性帧维护滚动中位数俯仰与视线基线。每帧严格先相对**过去基线**计算偏差，仅当非活跃向下偏离（`Δpitch < 6.0°` 且 `Δgaze < 0.22`）时才纳入中性池——既能平滑跟踪长对话缓慢坐姿漂移与抬头归位，又防止持续 2–5 秒的低头污染基线。
  2. **三类物理可解释向下线索融合**（启用 MediaPipe 内置 `output_face_blendshapes=True`，零额外模型下载）：
     - `head_down`：`Δpitch ≥ 11.0°` 持续 ≥200 ms；
     - `head_and_gaze_down`：`Δpitch ≥ 6.5°` 且相对自身基线的 `ΔeyeLookDown ≥ 0.25` 持续 ≥200 ms；
     - `gaze_down`：`ΔeyeLookDown ≥ 0.35`、`eyeLookDown ≥ 0.45` 且 `Δpitch ≥ -1.5°` 持续 **≥500 ms**（利用持续时间严格过滤 100–250 ms 普通眨眼，利用相对基线消除个体眼型/机位偏置）。
  3. 严格保留遮挡、侧脸（`|yaw| > 45°`）、多脸歧义及低覆盖（`< 60%`）下的 `unknown` 门控。
- **消融与盲测结果**：
  - **12 例视觉诊断/漂移/低眼对比集**（[vision_ablation_metrics.json](results/final_v3/vision_ablation/vision_ablation_metrics.json) · [逐例表](results/final_v3/vision_ablation/vision_ablation_cases.csv)）：
    - `legacy`：**8 / 12（66.7%）**，向下正例仅命中 **1 / 5**（漏检 `video_0038_0015` 轻度低头及 3 段 EmoDialogCN 持续低眼）；
    - `adaptive`：**12 / 12（100.0%）**，向下正例 **5 / 5**、60 秒坐姿漂移中性对照 **5 / 5**、出画与双人脸歧义 **2 / 2** 全部正确。
  - **60 段跨说话人盲测（15 位未参与调参的 Chinese-LiPS 真人，255 条可用视频短句）**（[holdout_metrics.json](results/final_v3/lips_holdout/holdout_metrics.json)）：
    - 未见说话人视觉误报率为 **0 / 255（短句特异性 100.0%，视频特异性 60/60 = 100.0%）**。

### 创新 2：犹豫感知多模态端点决策与分级停顿对齐（[endpoint.py](endpoint.py) · [cues.py](cues.py)）

- **痛点诊断**：
  1. 固定 1.5s 静音切轮会在长停顿处频繁抢话；纯音频 Smart Turn 在 LiveKit 实录中仍有 `5/344` 次抢断（经排查其中 4 例由 `-56 ~ -74 dBFS` 底噪误触发 WebRTC VAD 幽灵轮次引起）及较高的尾静音延迟；
  2. 心理困扰对话中，若当事人在 1.5s 静音时正**低头或持续低眼思考**，纯音频模型一旦给出中等完成度分数（`0.50–0.85`）就会提前打断；
  3. 原短句切分只在 `≥320 ms` 关联停顿，丢失了标点处 `200–319 ms` 的短换气停顿，且未做停顿功能分级。
- **创新方法**：
  1. **因果能量门控流式 VAD**（`-50.0 dBFS`）：低于真实轻声峰值近 20 dB，在不误杀轻声的前提下彻底消除底噪幽灵轮次与尾噪拖延；
  2. **视觉犹豫保护窗（严格因果）**：在 1.5s 端点判定时检查已放行画面中是否存在活跃低头/低眼（`visual_hesitation_active`）。存在时动态将提交门槛从 `0.50` 抬升至 **`0.85`**、超时上限延至 **`2.7s`**；一旦当事人抬头结束犹豫，立即恢复 `0.50` 门槛干脆提交；
  3. **200ms+ 标点处停顿关联与四级停顿分级**：`none` / `brief_breath`（200–499ms） / `hesitation`（500–999ms） / `long_hesitation`（≥1000ms）。
- **三方消融实测**：
  - **LiveKit 中文 344 条真实语音三方对比**（[endpoint_zh/metrics.json](results/final_v3/endpoint_zh/metrics.json)）：

| 指标 | `fixed`（固定 1.5s） | `smart`（纯音频 Smart Turn） | **`adaptive`（本版能量门控+犹豫感知）** |
|---|---:|---:|---:|
| 提前抢断 | 8 / 344 | 5 / 344 | **3 / 344** |
| 正确在参考终点后提交 | 336 / 344 | 338 / 344 | **341 / 344（99.1%，0 漏提交）** |
| 决定延迟 P50 / P90 | 1580 / 2700 ms | 1710 / 2786 ms | **1440 / 2440 ms**（较 `smart` 快 270 / 346 ms） |
| 流式端点层直接命中停顿（未加 Silero） | 160 / 311 (51.4%) | 162 / 311 (52.1%) | **264 / 311 (84.9%)** |

  - **真实音视频 1.8 秒犹豫停顿对照**（`zh__2407`，Smart Turn 得分 `0.64–0.72`，[av_hesitation_metrics.json](results/final_v3/av_hesitation/av_hesitation_metrics.json)）：
    - **停顿期间低头**：`fixed` 与纯音频 `smart` 均在 5.56s **提前切轮抢断（2 轮）**；`adaptive` 检测到 `visual_hesitation=true` 自动抬高门槛至 `0.85`，成功护住 2.3 秒续说停顿并合并为 **1 个完整轮次**，待后半句说完且抬头（`p=0.942`）后提交。
    - **停顿期间平视对照（同音轨）**：`adaptive` 识别到 `visual_hesitation=false`，在 `5376 ms` 干脆提交（比 `smart` 快 184 ms）。
  - **停顿与响度回归确认**：MagicData-RAMC 180 段停顿命中保持 **167 / 180（92.8%）** 零退化（[pause_ramc/metrics.json](results/final_v3/pause_ramc/metrics.json)）；60 段 Chinese-LiPS 盲测 K 加权响度当前窗方向 **115 / 116**、明显变化 **11 / 12**、严格双窗 **102 / 116**（[loudness_regression_check.json](results/final_v3/lips_holdout/loudness_regression_check.json)）。

### 创新 3：面向第二部分的高信息密度短句交接与自动化契约核验（[handoff.py](handoff.py)）

- **解决痛点**：旧版短句字段与新版 K 加权响度割裂，缺少语速韵律与跨模态共现汇总，交付给第二部分的信息在多数短句上接近纯文字；同时缺少 PPT 第 9 页脚注 ① 所要求的程序化线索来源核验。
- **创新输出（`schema_version: 2`）**：
  - 每条短句新增：`refined_loudness`（直接对齐的 K 加权分贝变化与比较前窗）、`prosody`（语速字/秒、相对同人基线快慢变化与发声占比）、`pause_grade`（停顿分级）、`head.cue_kind / peak_pitch_delta_deg / peak_gaze_down_delta / down_duration_ms`，以及严格受 `available` 门控的 `nonverbal_summary`（含 `multimodal_withdrawal_cluster` 跨模态退缩共现识别与精确毫秒级 `evidence` 指针）。
  - 每轮顶层新增 `handoff` 对象：包含各模态可用比例、`salient_segments`、`multimodal_clusters`、基于客观数值生成的中文观察摘要 `observations`（不越界臆断情绪，符合 Barrett 2019 与 PPT 第 8–9 页原则），以及 `information_gain` 统计。
  - 实现自动化核验器 `verify_turn_handoff()`（命令行 `validate.py verify-handoff DIR`），逐项核查片段存在性、起止时间合法性、因果时间上界以及“视频/音频不可用时零违规引用”。
- **相比纯文字的有效非言语信息增益实测**：

| 数据集 | 轮数 / 契约通过 | 总短句数 | 含可核验非言语线索短句（占比） | 可核验线索总数 | 跨模态共现簇 | 各维度分布（停顿/响度/语速/视觉） |
|---|---:|---:|---:|---:|---:|---|
| 12 条受控回放 | 12 / 12 (100%) | 24 | **12 (50.0%)** | 15 | 3 | 12 / 3 / 0 / 0 |
| CH-SIMS 18 段 | 19 / 19 (100%) | 42 | **15 (35.7%)** | 21 | 1 | 6 / 3 / 9 / 3 |
| EmoDialogCN 5 段 | 5 / 5 (100%) | 13 | **8 (61.5%)** | 11 | 0 | 6 / 0 / 4 / 1 |
| Chinese-LiPS 60 段跨说话人盲测 | 60 / 60 (100%) | 255 | **124 (48.6%)** | **145**（2.42 条/段） | 6 | 95 / 21 / 29 / 0 |

---

## 三、因果前缀不变性与单元测试复核

- **已提交轮次未来扰动对照**（`speaker1_pause_1200.mp4`，截断 8.25s，8.30s 起替换音画）：409 音频块、82 画面帧及全部端点打分、原话、停顿、响度、视觉与交接契约逐字段一致。[核验结果](results/final_v3/clock_finished/verification.json)
- **讲话中截断未来扰动对照**（`019_24_F_LY_085.mp4`，截断 6.40s，6.45s 起替换音画）：320 音频块、65 画面帧及全部输出与交接契约逐字段一致。[核验结果](results/final_v3/clock_partial/verification.json)
- **单元测试**：`tests/test_alignment.py` 扩展至 **22 项单测全部通过**（覆盖自适应基线防污染、眨眼与低眼分离、犹豫保护窗与抬头释放、能量门控抗幽灵轮次、200ms 标点停顿关联、语速韵律、交接契约报错拦截与双人 IAA）。

---

## 四、可回放展示样例与本组自录双人手标接入流程

### 1. 可直接在浏览器打开的终版展示回放页
- **轻度低头 + 视线向下 + 语速加快**（CH-SIMS `video_0038_0015`）：[回放页](results/final_v3/showcase/subtle_head_gaze_down/review.html) · [轮次 JSON](results/final_v3/chsims/video_0038_0015/turn-0001.json)
- **视觉犹豫护住 1.8s 长停顿防抢话**（`zh__2407` + 真实低头画面）：[回放页](results/final_v3/showcase/av_hesitation_guard/review.html) · [轮次 JSON](results/final_v3/av_hesitation/exact_hesitation_head_down_adaptive/turn-0001.json)
- **停顿 + K 加权变轻跨模态退缩共现簇**（受控回放 `speaker1_quieter`）：[回放页](results/final_v3/showcase/multimodal_cluster/review.html) · [轮次 JSON](results/final_v3/replay/speaker1_quieter/turn-0001.json)

### 2. 本组 12 段自录模拟对话 + 两人独立手标一键验收流程
项目已补齐完整的双人标注一致性（IAA）与交接契约验收命令，现场录完 12 段视频后按以下四步即可直接出终期正式指标：

```bash
cd AI4PsychologyFinalProject-Part1
PY=.conda/envs/align/bin/python

# 1. 为每段自录视频生成回放与独立盲标页面（机器结果默认折叠）
"$PY" -s align.py run path/to/self_rec_01.mp4 --realtime --output results/self_rec/01
"$PY" -s validate.py review results/self_rec/01 --output results/self_rec/01/review.html

# 2. 两人各自用 review.html 导出标注并汇总成 annotator_a.json / annotator_b.json 后，计算双人 IAA 与共识清单
"$PY" -s validate.py iaa data/self_rec/annotator_a.json data/self_rec/annotator_b.json \
  --output results/self_rec/iaa

# 3. 用生成的共识清单执行正式实时回放总验收
"$PY" -s validate.py evaluate results/self_rec/iaa/consensus.json \
  --output results/self_rec/acceptance

# 4. 校验交付给第二部分的全部 turn-*.json 交接契约与信息增益
"$PY" -s validate.py verify-handoff results/self_rec/acceptance
```
