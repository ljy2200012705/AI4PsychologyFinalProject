# 实时多模态助人对话系统

人工智能与心理健康课程项目。系统逐轮核对语音和动作线索，更新对话状态，再决定倾听、继续探索、征询意愿或一起想办法。用于虚构场景下的课堂演示与研究。

## 课堂演示 · 下一句，你会怎么接？

[下载离线互动页](https://github.com/ljy2200012705/AI4PsychologyFinalProject/raw/refs/heads/main/AI4PsychologyFinalProject-Part3/classroom/index.html) · [下载三段视频合辑（1 分 57 秒）](https://github.com/ljy2200012705/AI4PsychologyFinalProject/raw/refs/heads/main/AI4PsychologyFinalProject-Part3/classroom/classroom.mp4) · [分段视频、实测结果与素材出处](AI4PsychologyFinalProject-Part3/classroom/) · [结果 JSON](AI4PsychologyFinalProject-Part3/classroom/presentation.json)

把互动页保存为 `index.html`，用 Edge 或 Chrome 打开即可。先听完模拟来访者的原声，再揭晓 Astra 的接话。第三段可以继续播放中文同伴的回应。互动页包含三次实测的记录，无需模型、密钥或联网。英文片段的模型输入采用按原声校对的中文译文。

## 三个工作区

| 独立工作区 | 代码与说明 | 职责 |
| --- | --- | --- |
| [Part1.code-workspace](Part1.code-workspace) | [第一部分](AI4PsychologyFinalProject-Part1/) | 叶茂 · 语音、停顿、响度和头部动作 |
| [Part2.code-workspace](Part2.code-workspace) | [第二部分](AI4PsychologyFinalProject-Part2/) | 王政浩 · 事实、关注点、观察、待验证推测和对话方向 |
| [Part3.code-workspace](Part3.code-workspace) | [第三部分](AI4PsychologyFinalProject-Part3/README.md) | 李佳阳 · 反馈控制、策略选择、回复生成与 SFT + GRPO |

## 快速验证

克隆一次即可。VS Code 可分别打开上表中的工作区，或打开 [All.code-workspace](All.code-workspace) 同时查看三部分。三者共享一个 Git 仓库，终端从各自的代码目录启动。保留这三个目录的名称和相邻关系。

```bash
git clone git@github.com:ljy2200012705/AI4PsychologyFinalProject.git
cd AI4PsychologyFinalProject
python -X utf8 check.py
```

推荐 Python 3.11。检查脚本在临时目录为第二部分原测试准备文件，随后运行第三部分测试和五轮离线对话。可选模型测试取决于本机依赖。离线示例使用预设状态增量和回复，无需 API、GPU 或模型权重。模型和视频入口见[联调指南](AI4PsychologyFinalProject-Part3/docs/三部分联调.md)。

## 结果与版本

- [第三部分 OpenAI 接入与本地密钥配置](AI4PsychologyFinalProject-Part3/README.md)以及[原速视频回放实验](AI4PsychologyFinalProject-Part3/docs/视频回放实验.md)和[汇总指标](AI4PsychologyFinalProject-Part3/docs/replay-metrics.json)。
- [六组实验对比和复现方法](AI4PsychologyFinalProject-Part3/docs/生成式训练实测.md) 及 [机器可读指标](AI4PsychologyFinalProject-Part3/docs/generative-metrics.json)。
- [第三部分全栈优化与低延迟联调实测](AI4PsychologyFinalProject-Part3/docs/第三部分优化实测.md) 及 [优化汇总指标 JSON](AI4PsychologyFinalProject-Part3/docs/optimization-metrics.json)。
- 第一部分完整快照来自 [EterHF · 4da015d](https://github.com/EterHF/AI4PsychologyFinalProject-Part1/tree/4da015dc4ca9855b6bacf04ae1f51bf7720c0020)。
- 第二部分完整快照来自 [wzh-super · 61a3168](https://github.com/wzh-super/AI4PsychologyFinalProject-Part2/tree/61a3168f5d849ae7bc0a9aabe081cde3c3987c8d)。
- 两个快照均保留上游原文件，含原有演示素材。独立仓库中的安装说明按需参考，整合版已包含相邻依赖。第三部分新增的训练语料、权重、逐轮预测、个人配置和评审记录不进入版本控制。
