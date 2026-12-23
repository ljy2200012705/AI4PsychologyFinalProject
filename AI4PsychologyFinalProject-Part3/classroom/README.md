# 下一句，你会怎么接？

[下载互动页](https://github.com/ljy2200012705/AI4PsychologyFinalProject/raw/refs/heads/main/AI4PsychologyFinalProject-Part3/classroom/index.html) · [下载三段合辑（1 分 57 秒）](https://github.com/ljy2200012705/AI4PsychologyFinalProject/raw/refs/heads/main/AI4PsychologyFinalProject-Part3/classroom/classroom.mp4) · [课堂讲解提纲](guide.txt) · [三段实测数据](presentation.json)

保存 `index.html` 后用 Edge 或 Chrome 打开。原声、画面、中文字幕和结果都在这个文件里，课堂回放无需联网或配置密钥。GitHub 文件预览不会运行互动页。需要拷到教室电脑时，也可[下载整仓 ZIP](https://github.com/ljy2200012705/AI4PsychologyFinalProject/archive/refs/heads/main.zip)，解压后打开第三部分的 `classroom/index.html`。

## 课堂怎么演示

先播放 Maria，听到她纠正对方后，问同学“如果刚才是你理解错了，你的第一句会怎么接？”请一位同学先说，再点“查看 Astra 的接话”。讨论模型为什么先道歉。时间允许时切到第三段，播放器在第 12.5 秒自动暂停。展示模型的接话后点“听同伴怎么接”，比较两种回应如何影响下一轮对话。

| 可单独插入 PPT 的成片 | 第二部分的关注点 | 第三部分的选择 | 逐轮记录 |
| --- | --- | --- | --- |
| [01　Maria · 44 秒](demo-1.mp4) | 丈夫的变化 | 倾听与反映 | [maria.json](records/maria.json) |
| [02　Simone · 49 秒](demo-2.mp4) | 工作环境与竞争 | 倾听与反映 | [simone.json](records/simone.json) |
| [03　中文同伴 · 25 秒](demo-3.mp4) | 感到被拖延和无奈 | 开放式澄清 | [peer_turn.json](records/peer_turn.json) |

## 模型实际说了什么

**Maria**　对不起，刚才我理解错了。你丈夫变了，你都不知道他现在是个什么样的人了，你真的很伤心、很难受。

**Simone**　我确实不了解你这个行业的竞争有多激烈，也不了解你在这个位置上遇到的那些阻碍。

**中文同伴**　你说大家一直在等，没完没了的，你自己是什么感受？

三段中，第二部分均建议继续探索。前两段的来访者都在纠正对方的理解，第三部分选择先倾听。Simone 这一段值得讨论，承认自己了解有限之后，还能怎样回应她提到的具体阻碍？

## 数据和实验边界

1. 第一部分提取转写、停顿、音量和可用动作线索。两段英文自动识别有误，后两部分使用听原声校对的中文译文，保留片段编号与视听证据，移除按中文字数计算的语速。中文片段仅输入左侧说话人的这一轮原始识别结果。互动页额外提供同伴原声用于对照。
2. 第二部分用 Qwen3-8B 更新关注点和方向。第三部分用 GPT-6.3 Astra 提出策略，经程序核验后再生成回复。三个独立片段合计 3 次策略请求和 3 次回复请求，全部使用模型回复。以上内容为已保存的输出，页面输入框只供课堂练习。
3. [展示数据](presentation.json)包含字幕、实测结果和课堂提示。每条记录的 `raw` 与 `input` 分别给出原始与实际使用的证据，`result.packet` 为第二部分输出，`result.decision` 为第三部分输出，`calls` 与 `result.stage_ms` 记录请求和耗时。耗时未包含第一部分处理及界面显示，无法据此推算实时响应速度。展示数据中的 `sha` 对应互动页内嵌视频，记录的 `sha256` 对应交给第一部分的片段，中文案例的处理片段只含左侧发言。
4. 三个教学场景用于检查交接和接话。没有临床评估、盲评或同一输入下的对照组，不能据此判断模型优劣或临床效果。

在第三部分目录执行 `python -B -X utf8 -m classroom.replay` 可离线核对输入、证据、模型记录、回复及内嵌视频，并打印三条结果。加 `--pack` 可在本机生成只含演示资料的 `private/classroom-kit.zip`。以上操作无需 API。

如需重新调用模型，先按[第三部分说明](../README.md)准备 SSH、Qwen 和 OpenAI 凭据，再运行 `python -B -X utf8 -m classroom.replay --gpu 0 --allow-api`。该命令复用已经整理好的第一部分输入，向服务端发送文字及结构化线索并产生 API 费用。按实际情况调整显卡编号。新结果写入本机独立目录，原有实测保持不变。服务端须支持对应模型，重跑输出可能不同。

## 录像出处和使用条件

- Maria 和 Simone 分别节选自 [Sentio University · FIS Batch #2](https://sentio.org/fis2) 的[第 5 段](https://www.youtube.com/watch?v=BMDB6DRXqMw)和[第 7 段](https://www.youtube.com/watch?v=6NgFcIcY95M)。模拟来访者直接向镜头说话，原片留白供学生练习回应。节选后添加中文字幕与课堂提问，教育和培训使用请保留 Sentio University 署名。
- 中文同伴对话节选自 [EmoDialogCN](https://github.com/EmoDialogCN/EmoDialog) 的 `test.mp4`，用于非商业教学和研究。Copyright (c) 2025 Kuaishou Technology. All rights reserved. 请保留[原项目许可、使用条件及免责声明](EmoDialogCN-LICENSE.txt)。
