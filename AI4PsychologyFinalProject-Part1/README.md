# 第一部分 · 多模态线索对齐

按照《开题汇报(1).pptx》第 2–6 页实现。输入是单人普通话音视频。每轮结束后写出短句的原话、起止时间、分级句前停顿、K 加权相对响度、相对语速韵律、自适应头姿/视线线索、各模态可用性以及面向第二部分的可核验交接摘要。第二部分可以凭 `segment_id` 回放片段并自动核验线索来源。

最新实验报告、终版总验收与交接样例见：[完整实验报告](EXPERIMENT_REPORT.md) · [终版总验收与创新报告](FINAL_ACCEPTANCE.md) · [第二部分交接样例](HANDOFF_EXAMPLES.md) · [实现约定](implement-stage/ASSUMPTIONS.md)

## 给第二 / 第三部分同学（拉取即可对接）

无需先配置 Conda 环境或下载大模型，克隆仓库后即可直接使用已核验的 **96 轮 `turn-*.json` 输出**（`schema_version: 2`，位于 `results/final_v3/`）开发下游理解与策略选择模块：

- **受控回放（12 轮，含停顿/轻声/遮画）**：`results/final_v3/replay/*/turn-0001.json`
- **CH-SIMS 自然片段（19 轮，含轻度/明显低头）**：`results/final_v3/chsims/*/turn-*.json`
- **Chinese-LiPS 跨说话人实录（60 轮，15 位说话人）**：`results/final_v3/lips_holdout/records/*/turn-0001.json`
- **浏览器直接打开的交互回放页**：[轻度低头+视线向下](results/final_v3/showcase/subtle_head_gaze_down/review.html) · [低头犹豫防抢话](results/final_v3/showcase/av_hesitation_guard/review.html) · [停顿+变轻退缩共现](results/final_v3/showcase/multimodal_cluster/review.html)

```python
import json
from pathlib import Path
from handoff import verify_turn_handoff

record = json.loads(Path("results/final_v3/chsims/video_0038_0015/turn-0001.json").read_text(encoding="utf-8"))
assert verify_turn_handoff(record)["valid"]  # 自动核验片段存在性与模态可用性（零外部依赖）
for obs in record["handoff"]["observations"]:
    print(obs["summary"])
```

更多字段说明见 [HANDOFF_EXAMPLES.md](HANDOFF_EXAMPLES.md)。若需对本组新录视频运行完整推理，按文末“重建环境”安装依赖后使用下文命令即可。

## 试跑与回放

在仓库根目录运行（若已按文末创建本目录环境，使用 `-s` 隔离用户级 Python 包）：

```bash
cd AI4PsychologyFinalProject-Part1
PY=.conda/envs/align/bin/python

"$PY" -s align.py run data/acceptance/media/speaker1_pause_1200.mp4 \
  --realtime --output results/my_replay
"$PY" -s validate.py review results/my_replay --output results/my_replay/review.html
"$PY" -s align.py clip results/my_replay/turn-0001.json turn-0001-s02 \
  --output results/my_replay/s02.mp4
```

默认用 `--endpoint adaptive`、`--acoustics refined` 和 `--vision adaptive`。`--endpoint smart` / `fixed` 可复现纯音频 Smart Turn 与固定静音基线，`--vision legacy` 可复现旧版固定 6 帧 12° 视觉基线，`--acoustics rms` / `legacy` 可复现旧版声学输出。`--until-ms 8250` 可在指定媒体时间截断模型输入。截断时尚未判定结束的轮次标为 `partial`。

## 输入时钟与话语结束

`run --realtime` 把文件当作逐帧到达的输入。PCM 块在来源音频帧末端后才送入模型。视频在展示时间和已解码依赖的时间都到达后才送入模型。时钟单调推进。端点模型从当时已到达的音频取样，最终转写和线索读取当时冻结的轮次。文件读取器可以读包，模型侧只接受通过时间戳检查的 PCM 或单帧像素。`causal` 记录输入上界，`endpoint.checks` 记录每次端点打分实际使用到的音频上界。

连续静音达到 1.5 秒后，Smart Turn v3.2 查看当前轮最近的音频，完成概率达到 0.5 时发布 `predicted_end`。分数低时继续等，达到 2.4 秒时发布 `uncertain_timeout`。文件结束或回放截断仍有未决内容时会输出 `partial`。轮次冻结后，Silero 细化已收到的语音区间，≥200 ms 且随后续说的间隙写入 `resumed_pauses`。

```bash
"$PY" -s verify_causality.py --output results/my_clock_check
"$PY" -s benchmark_endpoints.py --output results/my_endpoint_eval
"$PY" -s prepare_cue_cases.py
"$PY" -s validate.py evaluate data/emodialogcn_demo/evaluate.json --output results/my_cue_eval
```

用浏览器打开生成的 `review.html`。保留同目录的 `review-preview.webm` 供页面播放。人工标注区域默认空白，机器结果默认折叠。页面支持逐句回放、半速播放、标注时间和导出 JSON。导出的文件可直接作为评测清单，按文件位置填写原始媒体相对路径。用新的输出目录复跑。

录制好的普通话片段也可直接传给 `run`，省略 `--realtime` 可快速离线分析。若媒体只有音轨，或显式传入 `--no-video`，头部线索标为 `unknown`。

## 同机采集

在接有摄像头和麦克风的 Linux 机器上运行。

```bash
"$PY" -s align.py live --camera /dev/video0 --microphone default \
  --audio-format pulse --output results/my_recording
```

回车手动提交当前发言，Ctrl+C 结束录制。录制文件为 `capture.mkv`。ALSA 设备用 `--audio-format alsa`。只采声音时用 `--camera ''`。摄像头路径不存在时会继续录音。组员现场录制时，可在开头和结尾各拍一次手来核对画面和音频的偏移。

## JSON 交接

轮次文件以 `turn-0001.json` 命名，写完即能被下游读取。

| 字段 | 含义 |
|---|---|
| `turn_id`、`trigger` | 轮次编号和提交原因。包括静音、手动、文件结束和中断。 |
| `endpoint` | 端点策略、当前状态、结束判断概率和已观察到的停顿续说。 |
| `causal` | 该轮模型输入的媒体时间上界，以及对齐音频和人脸处理所依赖的时间上界，单位为微秒。 |
| `acoustic` | 已冻结音频的输入时间上界、发声区间和独立响度窗。默认 `level_basis` 为 `k_weighted_dbfs`，每窗记录起止、`compared_to_ms` 前窗区间、`change_db`、趋势和重合短句 ID。 |
| `media` | 相对于 JSON 所在目录的原始录制路径。 |
| `clauses[].segment_id`、`text` | 可回放短句编号和识别原话。 |
| `start_ms`、`end_ms` | 同一媒体时钟的左闭右开区间。 |
| `pause_before_ms`、`pause_before` | 紧贴本句之前的可检出停顿及其区间。每轮首句为 `null`，后续短句无可关联的停顿时为 `0`。 |
| `loudness` | 有声帧的 eGeMAPS 响度中位数、相对变化率及趋势。 |
| `head` | 低头、未观察到低头、未知及其画面证据。低头事件带区间。 |
| `available`、`boundary_source` | 单句的模态可用性与边界来源。 |

端点 WebRTC VAD 以 20 ms 为步长。FunASR Paraformer 输出字词时戳，CT-Transformer 恢复标点，能定位到字词间的 ≥320 ms 声学停顿也切分短句。响度按至少 200 ms 的低能量间隙分窗，另设 500 ms 窗跨度和 280 ms 活跃时长门槛。用整窗 K 加权平均能量比较，两窗相差至少 2.5 dB 报明显变化。短句字段仍给出 openSMILE 发声窗内的 `Loudness_sma3` 中位数和 25% 阈值的趋势。MediaPipe 约每 100 ms 处理一帧，用最早一组连续稳定且可用的六个单人脸样本建立头位基线。比基线低 12° 且达到两个连续采样点时输出事件。检测不到完整单人脸、出现多脸歧义、头位基线不足或该句可用帧比例低于 60% 时记未知。

`session.json` 保存每轮实际文件写完时间。实时回放以媒体 PTS 0 的调度时刻为计时起点。采集模式以首次音频块送达估算起点，包含设备缓冲带来的测量误差。

## 数据和评测

- `data/chsims/` 保存 18 个公开原始片段和 train、dev、test 三份官方文本表。清单记录来源、原压缩包成员和划分。脚本按压缩包前缀提取少量片段，官方端点不可达时通过 hf-mirror.com 读取同一版本。 [THUIAR 发布入口](https://huggingface.co/datasets/THUIAR/MMLA-Datasets/tree/main/CH-SIMSv2.0)
- `data/chsims_reference.json` 对 6 个片段做了初标。文字来自官方表，边界和动作依据源波形与画面。其余公开片段可检验端到端处理和转写。
- `data/acceptance/controlled.json` 对应 3 个原始单人片段衍生的 12 条回放用例。每个片段分别做正常、1.2 秒静音、低增益和画面遮蔽四种输入。边界参考继承初标，停顿与干预取自编辑时间线。
- `data/eot_bench/zh-validation.parquet` 是 LiveKit 公开中文端点数据，共 344 条。包含句中停顿和真正结束的标签。 [数据入口](https://huggingface.co/datasets/livekit/eot-bench-data)
- `data/emodialogcn_demo/source.mp4` 是 EmoDialogCN 作者公开发布的一段约 60 秒双声道原始样片。`data/emodialogcn_reference.json` 保存源画面和波形初标，`prepare_cue_cases.py` 生成单人声画输入和双人画面歧义用例。 [作者仓库](https://github.com/EmoDialogCN/EmoDialog)
- `data/magicdata_ramc/` 保存 6 段实录及按官方时间标注截取的 180 段同人续说。 [MagicData-RAMC](https://openslr.org/123/)
- `data/chinese_lips/` 保存 24 段用于开发的真实音视频，`holdout/` 保存不同说话人的 60 段、合流视频和独立响度参考。 [Chinese-LiPS](https://huggingface.co/datasets/BAAI/Chinese-LiPS)
- EmotionTalk 的官方档案要求获准账号登录，可在获得权限后另取样。若一对 WAV 和 MP4 分开提供，可先用 FFmpeg 按相同片段号合流。E-DAIC 用于参考 QuestMF 的交接思路。 [EmotionTalk](https://huggingface.co/datasets/BAAI/Emotiontalk) · [USC E-DAIC](https://dcapswoz.ict.usc.edu/)

```bash
"$PY" -s -m unittest discover -s tests
"$PY" -s validate.py evaluate data/chsims/evaluate.json --output results/my_public_eval
"$PY" -s validate.py evaluate data/acceptance/controlled.json --output results/my_replay_eval
"$PY" -s validate.py verify-handoff results/my_replay_eval
"$PY" -s validate.py iaa annotator_a.json annotator_b.json --output results/my_iaa
"$PY" -s benchmark_innovations.py vision --output results/my_vision_ablation
"$PY" -s benchmark_innovations.py holdout --output results/my_holdout_gain
```

`metrics.json` 汇总边界误差、出记录延迟、字符错误率、停顿和分轮结果。`clauses.csv` 保留匹配细节。边界 P90 针对按文本和时间匹配的短句，同时列出漏检和多切。回放延迟从参考发声结束计到轮次 JSON 可读。课程正式验收仍需组员自录和两人独立标注。

## 重建环境

```bash
PYTHONNOUSERSITE=1 conda env create --prefix "$PWD/.conda/envs/align" -f environment.yml
.conda/envs/align/bin/python -s fetch_assets.py models
.conda/envs/align/bin/python -s fetch_assets.py chsims --limit 18 --preview-mib 96
.conda/envs/align/bin/python -s make_validation.py
.conda/envs/align/bin/python -s fetch_streaming_assets.py model eot video
.conda/envs/align/bin/python -s fetch_quality_assets.py model
.conda/envs/align/bin/python -s prepare_cue_cases.py
```

环境位于 `.conda/envs/align`，模型位于 `models/`。将来只需删除环境时，使用 `conda env remove --prefix "$PWD/.conda/envs/align"`。

实现依赖 [FunASR ONNX](https://github.com/modelscope/FunASR/tree/main/runtime/python/onnxruntime) · [openSMILE](https://audeering.github.io/opensmile-python/usage.html) · [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python)。
