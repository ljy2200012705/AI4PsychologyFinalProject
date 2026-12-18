# 第三部分 · 下一句话怎么接？

**李佳阳 · 人工智能与心理健康课程项目**

根据当前原话、经核验的视听记录和第二部分维护的状态，选择下一步行动并生成一句中文回复。系统每轮只说一次，等待本人继续表达。课程实验使用虚构场景，限于研究和演示。

[三部分联调](docs/三部分联调.md) · [第三部分优化实测](docs/第三部分优化实测.md) · [优化指标 JSON](docs/optimization-metrics.json) · [六组实验与复现](docs/生成式训练实测.md) · [完整指标 JSON](docs/generative-metrics.json) · [单轮 A/B/C 与盲评](docs/单轮对照复现.md) · [录制说明](docs/录制说明.md)

## 五轮离线演示

在 VS Code 打开根目录的 `Part3.code-workspace`，或进入 `AI4PsychologyFinalProject-Part3`。以下命令均从此目录执行，推荐 Python 3.11。整合版已包含两个上游快照。

```bash
python -X utf8 -m part3.pipeline --demo --session private/first
python -X utf8 -m unittest discover -s tests
```

示例使用第二部分提供的五轮虚构输入、预设状态增量和预设措辞。预期动作依次为 `listen → explore → explore → listen → suggest`。每轮状态和回复写入 `private/first/turns/`。在相同目录重放已处理的轮次会返回 `duplicate`，换用新目录可重新开始。无权重时仍可验证状态、引用和反馈流程。未安装训练依赖或没有数据的测试会跳过。

## 跨轮反馈

```mermaid
flowchart LR
  P1["Part1 原话和可用视听证据"] --> P2["Part2 更新理解状态"]
  P2 --> P3["Part3 核验引用和用户意愿"]
  P3 --> A{"下一步"}
  A --> L["倾听或澄清"]
  A --> Q["征询意愿"]
  A --> S["协商一个小步骤"]
  L --> U["等用户继续表达"]
  Q --> U
  S --> U
  U --> P1
  P3 -. "本轮实际回复供下一轮使用" .-> P2
```

- **输入**　第一部分发布 v2 JSON。第二部分通过 `part2.run.update_turn` 处理上一句实际回复和新证据，给出 `known / focus / observations / hypotheses / direction`。
- **选择**　停顿、低头和音量变化只能提示核实。存在未确认之处时可以开放澄清，用户只想被听见或纠正了推测时回到倾听。已有目标且意愿不清时只询问是否愿意一起讨论。本人明确请求办法并有足够上下文时，可直接协商一个可行的小步骤。结束、未说完和安全分流由控制器单独处理。
- **输出**　对话界面只展示 `part3.reply`。调试记录保留策略提议、最终动作和证据。若上次实际发出的内容不同，单文件模式用 `--previous-reply` 覆盖。真实交互不得用训练模拟器代答。

## 打开演示界面

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
.\.venv\Scripts\python.exe -X utf8 -m part3.demo --open
```

本机地址为 `http://127.0.0.1:7863`。新克隆可以先使用手工快照和虚构示例。历史回放需要本地 `results/`。按 Ctrl+C 退出。新输入的模型模式需要单独配置远端 SSH、运行环境和适配器，细节见[联调说明](docs/三部分联调.md)。在本机 SSH 配置中将 `psych-gpu` 指向你有权限使用的训练机。示例中的卡号需按可用资源选择。

```powershell
ssh psych-gpu nvidia-smi
python -X utf8 -m part3.pipeline --input ../AI4PsychologyFinalProject-Part1/results/final_v3/replay/speaker1_quieter/turn-0001.json --session private/sample --gpu 0
.\.venv\Scripts\python.exe -X utf8 -m part3.demo --chain-gpu 0 --open
```

以上 GPU 指令发送所选文字、上下文与结构化标注。另行使用 `part3.video` 会传输所选视频。仅处理已获许可的课堂素材。API 模式需自行配置，可能产生费用。

## 后训练结论

| 比较 | 80 个中文模拟场景首轮准确率 | 平均回报 | MESC 239 条三类 Macro-F1 |
| --- | ---: | ---: | ---: |
| E　完整回复 SFT | 90.0% | 0.8240 | 0.3199 |
| F　SFT 后继续 GRPO | 90.0% | 0.8373 | 0.3427 |

F 在 13 个模拟场景回报升高、7 个下降、60 个持平。首轮动作准确率未提高，MESC 全集仍低于纯文本提示组的 0.3517。两种模型都可能在用户已经明确请求建议后重复询问意愿。14B 模型的匿名比较不能替代组员盲评。12 段自录尚未作为正式盲评结果计入。

在线模型入口沿用 **四动作策略适配器 F1_43 加控制器**。本轮 E、F 直接生成动作和回复，保留为离线对照。`part3.gen_use` 可对同一批已保存的三部分交接记录比较两套生成式权重，不改变会话历史。早期文档中的 E1、E2 等编号只在各自的策略实验内有效。

## 代码导航

| 入口 | 作用 |
| --- | --- |
| [pipeline.py](part3/pipeline.py)、[official.py](part3/official.py) | 第一、二部分正式交接、证据核验与跨轮控制 |
| [demo.py](part3/demo.py)、[video.py](part3/video.py) | 本地 Gradio 与视频接入 |
| [gen_pairs.py](part3/gen_pairs.py)、[gen_dataset.py](part3/gen_dataset.py) | 公开训练集配对、中文改写及按主题拆分 |
| [gen_train.py](part3/gen_train.py)、[gen_grpo.py](part3/gen_grpo.py) | 整句监督训练与多轮采样、反向传播 |
| [gen_reward.py](part3/gen_reward.py)、[gen_state.py](part3/gen_state.py) | 模拟反馈、奖励和状态更新 |
| [gen_eval.py](part3/gen_eval.py)、[gen_public_eval.py](part3/gen_public_eval.py)、[gen_audit.py](part3/gen_audit.py) | 六组评测与训练轨迹核验 |
| [blind.py](part3/blind.py)、[recordings.py](part3/recordings.py) | 单轮 A/B/C 自录留出与匿名评审 |

仅发布代码、虚构示例、说明和汇总指标。训练语料、适配器、逐轮输出、原始录制与评分密钥留在受控环境，相关路径默认被 Git 忽略。公开数据的许可及论文出处见[研究依据](docs/单轮对照复现.md#研究依据)。
