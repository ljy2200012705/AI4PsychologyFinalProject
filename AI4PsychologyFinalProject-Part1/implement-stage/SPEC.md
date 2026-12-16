# 第一部分 · 多模态线索对齐

依据《开题汇报(1).pptx》第 2–6 页及讲稿，实现单人普通话的短句级对齐。输入为同设备录制的音视频、音频文件或同机采集流。用 VAD 等待 1.5 秒连续静音，调用 FunASR Paraformer、openSMILE eGeMAPS 和 MediaPipe Face Landmarker。

每轮即时写出 JSON。每条短句保存原话、片段编号、毫秒时间、句前停顿、响度变化、动作及信号可用性。提供回放、标注和评测入口。公开中文片段用于离线验证，受控连续回放用于测分轮和出记录延迟。

环境位于 `.conda/envs/align`。验收入口为 `python align.py run MEDIA --output DIR` 和 `python validate.py evaluate MANIFEST --output DIR`。项目由空目录创建。

