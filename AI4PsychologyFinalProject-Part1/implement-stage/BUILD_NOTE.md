# 实现进度

| 阶段 | 核心实现与已验证里程碑 |
|---|---|
| v1 · 基础对齐流水线 | 实现同轴时钟、WebRTC VAD 1.5s 固定静音分轮、FunASR Paraformer/CT-Transformer、openSMILE eGeMAPS、MediaPipe 低头检测、`review.html` 标注与 12 条受控回放基线（边界 P90 200.0 ms，延迟 P90 1988.7 ms）。 |
| v2 · 因果流式与声学精修 | 引入严格因果 `InputClock`、Smart Turn v3.2 端点判断、Silero VAD v6.2.1 停顿细化（LiveKit 289/311、RAMC 167/180）以及 ITU-R BS.1770-5 K 加权独立响度窗（60 段跨说话人盲测 103/116、明显变化 11/12）。 |
| v3 · 终版创新与完整总验收 | 落地三项方法创新并完成全量验收：1）自适应防漂移头姿基线 + 视线向下融合（视觉消融 8/12 -> 12/12，CH-SIMS 低头正例 0/1 -> 1/1，60 段未见真人盲测 255/255 零误报）；2）`-50 dBFS` 因果能量门控 + 视觉犹豫保护窗端点（LiveKit 344 条抢断 8->5->3、延迟 P50/P90 1710/2786 -> 1440/2440 ms，1.8s 真实音视频低头犹豫停顿防抢断验证通过）；3）短句级高信息密度交接（K 加权响度、相对语速、分级停顿、跨模态共现簇、`validate.py verify-handoff` 与双人手标 `validate.py iaa`）。 |

终版全量验收详情与可复现命令见 [终版总验收与创新报告](../FINAL_ACCEPTANCE.md)、[交接样例](../HANDOFF_EXAMPLES.md) 与 [实现约定](ASSUMPTIONS.md)。
