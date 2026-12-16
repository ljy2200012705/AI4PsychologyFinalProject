# 人工智能与心理健康 · 第二部分

第二部分逐轮更新求助者的状态，给出下一步要弄清或支持的一件事。**第三部分接收五项状态，自行选择助人技术、生成回复，再把实际说出的话传回来。**

```text
第一部分  原话、时间区间、声音与动作标注
    ↓ 一轮完整的 turn-XXXX.json
第二部分  结合全部文字历史、上轮状态和本轮证据，更新理解
    ↓ known · focus · observations · hypotheses · direction
第三部分  选择助人技术，生成并发出回复
    ↳ 下一轮与新发言一起传回 previous_reply
```

课程原型使用虚构案例。动作帮助定位值得留意的原话，不能单独证明某种情绪或动机。

## 第三部分可以直接从这里开始

读取样例只需要 Python 标准库，无需密钥或第一部分仓库。可以直接下载 ZIP，也可以用 Git 获取代码。

```bash
git clone https://github.com/wzh-super/AI4PsychologyFinalProject-Part2.git
cd AI4PsychologyFinalProject-Part2
```

在仓库根目录运行以下 Python 代码。

```python
import json
from pathlib import Path

folder = Path("part2/examples/internship/cues")
for path in sorted(folder.glob("turn-*.json")):
    state = json.loads(path.read_text(encoding="utf-8"))
    utterance = "".join(s["text"] or "" for s in state["observations"] if s["current"])
    goal = state["direction"]
    print(path.stem, utterance)
    print(goal["mode"], goal["text"])
```

这段对话中，同学说室友已经签约，自己还在准备笔试。第三部分会依次收到 `verify → explore → verify → explore → support`。点开每一轮可以查看完整 JSON。

| 轮次 | 求助者说了什么 | 第三部分应当注意什么 |
| --- | --- | --- |
| [第 1 轮](part2/examples/internship/cues/turn-0001.json) | 跟我一起投简历的室友昨天签约了。 | 提到签约时停顿 1.5 秒、声音变轻、短暂低头。可能存在同伴比较，先保留其他解释。 |
| [第 2 轮](part2/examples/internship/cues/turn-0002.json) | 先聊笔试吧。 | 转向做计时题时卡住的经历，先前的推测改为暂存。 |
| [第 3 轮](part2/examples/internship/cues/turn-0003.json) | 室友在旁边跟家里报喜，我就把计时器按停了。 | 原推测重新活跃。也可能只是通话声干扰了注意力。 |
| [第 4 轮](part2/examples/internship/cues/turn-0004.json) | 我确实很在意她先签了。 | 本人确认的感受进入 `known`，不再重复核实。 |
| [第 5 轮](part2/examples/internship/cues/turn-0005.json) | 今晚先别给我安排做题计划。 | 目标改为给对方讲述反复比较的疲累留出空间。 |

更多例子见 [十轮对话与边界案例](part2/examples/README.md)。其中包含明确否认、话题切换、只想倾诉、主动商量做法和结束对话。

## 五项状态怎么用

每次成功更新后，返回一个恰好包含以下五个字段的字典。它是合并后的当前状态，第三部分可以直接使用。

| 字段 | 数据内容 | 第三部分的用法 |
| --- | --- | --- |
| `known` | 本人明确说出的经历、想法、感受、需要和否认 | 读取 `kind`、`text`、`refs`。否认的范围以本人原话为准。 |
| `focus` | 当前最在意的事情或冲突，含 `text` 和 `refs` | 决定围绕什么谈。焦点不明确时为 `null`。 |
| `observations` | 本轮短句与仍被引用的历史片段、时间、声画线索和本人表达的感受 | 用 `current` 选出本轮。区分 `cues` 中的行为和 `reported_feelings` 中的自述。 |
| `hypotheses` | 有依据但未确认的解释 | `active` 仍有助于本轮理解，`deferred` 暂时搁置。两者都不能作为事实陈述。 |
| `direction` | 本轮唯一目标，包括 `mode`、`text`、`refs`，核实时另有 `target` | 由第三部分决定怎样表达。不要把内部目标直接发给求助者。 |

**读目标时先看 `mode`，再看 `text`。**

| 模式 | 目标 |
| --- | --- |
| `support` | 给本人表达感受或经历的空间，尊重暂缓讨论的意愿。 |
| `explore` | 沿已经明确的话题继续了解具体经历。 |
| `verify` | 用 `target` 找到一条活跃推测，弄清影响下一步的分歧。允许本人纠正，不要求直接提问。 |
| `plan` | 本人主动想商量做法。沿目标中写明的事项和限制展开。 |
| `close` | 本人希望结束，收束对话。 |

**追溯依据。** `refs` 中的短句编号对应 `observations[].segment_id`，带 `#` 的线索编号对应 `observations[].cues[].id`。短句与线索各有自己的 `time_ms`，采用左闭右开的毫秒区间。例如 [室友签约的首轮记录](part2/examples/internship/cues/turn-0001.json) 中，停顿为 5.4–6.9 秒，原话为 6.9–10.3 秒，低头为 7.15–8.65 秒。

## 怎样接入实时对话

从第二部分仓库根目录执行。Python 3.10 或更新版本即可。运行状态更新时，第一部分的仓库目录要和 `part2/` 并排，程序会导入其中的 [交接校验函数](https://github.com/EterHF/AI4PsychologyFinalProject-Part1/blob/4da015dc4ca9855b6bacf04ae1f51bf7720c0020/handoff.py)。已有该目录可跳过克隆。

```bash
git clone https://github.com/EterHF/AI4PsychologyFinalProject-Part1.git
python3 -m unittest part2.test_state
python3 -m part2.demo --output local/offline
```

离线演示使用人工编写的状态增量，输出目录须为新目录。在 `local/offline/part3/` 看五字段结果，在 `local/offline/input/` 看对应的第一部分模拟输入。

### 模型与密钥

建议使用 **GPT-6.1 Terra，低推理档**。联调时请显式指定模型，未配置时程序默认使用 `gpt-5.4-mini`。指定 Terra 后，[调用代码](part2/run.py) 会自动设置 `reasoning_effort=low`。

将个人 OpenAI API 密钥单独一行放入仓库根目录的 `.private/openai_api_key.txt`，或在本机配置环境变量 `PART2_API_KEY`。不要提交密钥、私人对话或个人会话存档。以下示例在 Bash 中运行，会向 OpenAI 接口发送模拟文字和标注并产生 API 用量。

```bash
export PART2_MODEL=gpt-6.1-terra
python3 -m part2.demo --live --output local/live
```

### Python 调用

```python
from pathlib import Path
from part2.run import update_turn

# 每段对话使用独立的存档目录。首次调用 previous_reply 为 None。
session = Path("sessions/case01")

def on_user_turn(record, previous_reply=None):
    packet = update_turn(record, session, previous_reply=previous_reply)
    if packet is None:
        return None  # 等待，第三部分此时不生成回复
    return packet   # 第三部分读取上述五个字段
```

- `record` 接受第一部分**完整**的 v2 JSON 字典或文件 `Path`。只传 `handoff.observations` 会漏掉没有动作标注的原话。详见[第一部分的交接约定](https://github.com/EterHF/AI4PsychologyFinalProject-Part1/blob/4da015dc4ca9855b6bacf04ae1f51bf7720c0020/HANDOFF_EXAMPLES.md)。
- `previous_reply` 是上轮助人者实际发出的完整文字。上一轮没有发出回复时传 `None`。下一轮若求助者只说“是”或“没有”，模型需要这句话判断本人究竟确认了什么。
- 同一段会话从 `turn-0001` 开始按序调用，保持同一来源和输入方式。重复提交相同输入会复用存档。更换模型或提示词做对照时使用新目录。
- `partial` 会返回 `None`，不写入该轮，等同一轮说完后再提交。完整轮次缺少可用转写时也返回 `None`，程序会保存已有观察，等待下一轮。
- 模型调用失败、格式或引用校验失败会报错。保留原输入，处理失败后可重试这一轮。不要复用上一轮方向回复新发言。

## 第二部分如何更新理解

每轮有完整转写时，[程序](part2/run.py) 把双方完整文字历史、上轮状态和本轮原话及标注交给模型，调用一次。模型返回变化项，[状态处理代码](part2/state.py) 核对引用与编号、合并状态。原始音视频留在第一部分。

1. **更新事实与焦点。** 本人的新说明优先。更正过的事实和已被替代的请求可以撤回。否认自责仍可保留本人说过的难受。
2. **检查非言语线索。** 结合原话检查同一处的多种变化、语气与措辞的反差、同一话题反复出现的表现。本人不愿讨论时尊重其选择。
3. **维护推测。** 从担心的后果、自我评价、关系需要、现实冲突、触发与应对等角度寻找有用的解释。每轮最多新增两条，也可为空。已有解释可补证、暂存、重新激活。
4. **记录确认与否认。** 解决的推测移出待核实列表。对应的 `known` 条目用 `resolves` 关联旧编号，`resolution` 为 `confirmed` 或 `denied`。`resolved_text` 保存的是旧推测，实际结论以 `text` 为准。
5. **选出一个目标。** 第三部分根据这个目标、本人意愿和上下文选择助人技术。详见[当前提示词](part2/prompt.txt)。

## 为什么选 Terra

早期选型实验中，Terra 完成 36/36 段五轮对话，Luna 完成 31/36 段。Terra 的中位响应时间较长，但它在跨轮引用和保留已知信息上更稳定，因此本项目优先使用 Terra。

[查看模型选型与非言语标注对照](docs/evaluation.md)。这些结果只描述课程模拟对话中的状态更新表现。程序能检查引用是否存在，无法保证模型对原话的理解一定正确。
