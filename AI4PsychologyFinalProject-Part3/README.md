# 第三部分 · 下一句话怎么接？

**李佳阳 · 人工智能与心理健康课程项目**

根据当前原话、经核验的视听记录和第二部分维护的状态，选择下一步行动并生成一句中文回复。系统每轮只说一次，等待本人继续表达。课程实验使用虚构场景，限于研究和演示。

[三部分联调](docs/三部分联调.md) · [第三部分优化实测](docs/第三部分优化实测.md) · [优化指标 JSON](docs/optimization-metrics.json) · [六组实验与复现](docs/生成式训练实测.md) · [完整指标 JSON](docs/generative-metrics.json) · [单轮 A/B/C 与盲评](docs/单轮对照复现.md) · [录制说明](docs/录制说明.md)

## 课堂演示和三段实测

[离线互动页、四个 MP4 和完整结果](classroom/) · [实测汇总 JSON](classroom/presentation.json) · [逐段记录](classroom/records/) · [课堂讲解提纲](classroom/guide.txt)

用浏览器打开下载后的 `classroom/index.html`。前两段为 Sentio University 的模拟咨询练习，第三段为 EmoDialogCN 的同伴对话。可直接播放 `classroom/classroom.mp4`，也可用 `python -B -X utf8 -m classroom.replay` 离线核对记录。模型使用的文本、录制条件和素材许可见[演示说明](classroom/README.md)。

## 只让第三部分使用 GPT-6.3 Astra

双击 [启动Astra第三部分.cmd](启动Astra第三部分.cmd)，在“三部分联调”页输入虚构发言或上传第一部分 JSON。第二部分通过 SSH 使用 Qwen3-8B，第三部分使用 `gpt-6.3-astra` 选择策略和生成回复，控制器继续核验。勾选发送并提交后，OpenAI 会接收对话文字、历史和结构化线索，请留意费用。会话和密钥沿用本机配置，不需要手填密钥。可通过 `PART3_GPU` 修改第二部分的默认 GPU 0。

另有[五段原声回放的实测说明与复现](docs/五段原声联调.md#第三部分使用-astra)。按步骤运行后，在本机打开 `private/synced/astra/review.html`、`private/synced/astra/compare.html` 和 `private/synced/astra-conversation/index.html` 查看回放、对比和五轮反馈。本地回看无需联网，也不会发起 API 请求。

## 原速视频回放实验

[五段原声视频与五轮反馈实测](docs/五段原声联调.md)记录了 15 次原速回放、逐段延迟和独立的跨轮交接验证。本机可打开 `private/synced/experiment/review.html`、`private/synced/experiment/index.html` 和 `private/synced/conversation/index.html`。这组原速实验的原片与回放页面未随 Git 分发。

在相同增量转写、视听观察与判停时刻下，对比 S0 串行、S1 每约两秒起草、S2 语义触发。第一版只做视频回放，计时到完整首句显示。第一、二部分保持原样。

仓库提供[六次 Qwen3-8B 实测与复现说明](docs/视频回放实验.md)和[汇总指标](docs/replay-metrics.json)。两段为同一音轨的压力对照，画面原字幕与实验音轨无关。正式 12 段另测。本地跑完压力测试后，打开输出目录中的 `review.html` 可离线同步回看三组过程，`index.html` 汇总结果及原始日志。

## 用 OpenAI API 直接对话

进入第三部分目录。在装好 [Gradio 演示环境](#打开演示界面) 的 Windows 电脑上双击 **启动OpenAI联调.cmd**，或运行下列命令。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m part3.demo --openai --port 7865 --open
```

1. 第三部分启动 OpenAI 模式时优先使用 `OPENAI_API_KEY`，再读取当前用户的 Windows 凭据管理器。没有配置时才会在终端提示临时输入。要长期保存或替换，双击 **更新OpenAI密钥.cmd**，隐藏输入后重启演示。不要把密钥填入发言框、命令行参数或项目文件。
2. 打开 [本机页面](http://127.0.0.1:7865) 的“三部分联调”。输入虚构发言或按顺序上传同一段录音的 Part1 JSON。确认本轮允许发送后点“处理本轮”。
3. 查看第二部分方向、第三部分提议、最终动作和回复来源。下轮会回传上次实际发出的回复，可先编辑，清空表示未发出。

文字和 JSON 模式无需 SSH、GPU、PyTorch 或 LoRA 权重。默认模型为 `gpt-5.4-mini`。API 会接收历史对话、当前原话及结构化标注，可能计费。本地会话保存在 `private/chain/`。按 Ctrl+C 退出。

只用命令行可以跳过 Gradio 安装。从第三部分目录运行以下任意一条即可。第二条用公开样例测试一轮。

```powershell
python -X utf8 -m part3.pipeline --openai --demo --session private/openai-demo
python -X utf8 -m part3.pipeline --openai --input ../AI4PsychologyFinalProject-Part1/results/final_v3/replay/speaker1_quieter/turn-0001.json --session private/openai-single
```

`--openai` 负责第二部分状态增量、第三部分动作提议与自然语言生成。旧选项 `--api` 只影响第二部分。两者不能同时使用。切换模型时请另建会话。详见[后端选择与费用说明](docs/三部分联调.md#openai-api)。

### 管理本机凭据

在第三部分目录执行以下命令。只管理当前 Windows 用户在这台电脑上的 `AI4PsychologyFinalProject-Part3/OpenAI` 凭据。整合版和独立版共用该凭据。普通启动时临时输入的值不会自动保存。

```powershell
python -I -B -X utf8 part3/openai_key.py status
python -I -B -X utf8 part3/openai_key.py save
python -I -B -X utf8 part3/openai_key.py remove
```

`status` 仅显示有无凭据。`save` 隐藏输入并覆盖本机旧值。`remove` 只清除本机记录，已启动的进程仍需关闭。要吊销旧密钥，请在 [OpenAI 项目密钥页面](https://platform.openai.com/api-keys) 操作。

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

默认离线地址为 `http://127.0.0.1:7863`。新克隆可以先使用手工快照和虚构示例。历史回放需要本地 `results/`。按 Ctrl+C 退出。

### 使用 SSH 上的 Qwen

此模式需要单独配置 SSH、运行环境和适配器，细节见[联调说明](docs/三部分联调.md)。按实际环境设置服务器别名和卡号。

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

Qwen 联调入口使用四动作策略适配器和控制器。OpenAI 后端独立调用 API，没有加载本项目的 LoRA 权重。E、F 直接生成动作和回复，保留为离线对照。`part3.gen_use` 可对同一批已保存的三部分交接记录比较两套生成式权重，不改变会话历史。早期文档中的 E1、E2 等编号只在各自的策略实验内有效。

## 代码导航

| 入口 | 作用 |
| --- | --- |
| [pipeline.py](part3/pipeline.py)、[official.py](part3/official.py) | 第一、二部分正式交接、证据核验与跨轮控制 |
| [openai_backend.py](part3/openai_backend.py) | OpenAI API 请求、动作枚举校验及错误处理 |
| [demo.py](part3/demo.py)、[video.py](part3/video.py) | 本地 Gradio 与视频接入 |
| [gen_pairs.py](part3/gen_pairs.py)、[gen_dataset.py](part3/gen_dataset.py) | 公开训练集配对、中文改写及按主题拆分 |
| [gen_train.py](part3/gen_train.py)、[gen_grpo.py](part3/gen_grpo.py) | 整句监督训练与多轮采样、反向传播 |
| [gen_reward.py](part3/gen_reward.py)、[gen_state.py](part3/gen_state.py) | 模拟反馈、奖励和状态更新 |
| [gen_eval.py](part3/gen_eval.py)、[gen_public_eval.py](part3/gen_public_eval.py)、[gen_audit.py](part3/gen_audit.py) | 六组评测与训练轨迹核验 |
| [blind.py](part3/blind.py)、[recordings.py](part3/recordings.py) | 单轮 A/B/C 自录留出与匿名评审 |

仅发布代码、虚构示例、说明和汇总指标。训练语料、适配器、逐轮输出、原始录制与评分密钥留在受控环境，相关路径默认被 Git 忽略。公开数据的许可及论文出处见[研究依据](docs/单轮对照复现.md#研究依据)。
