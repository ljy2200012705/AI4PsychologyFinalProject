# 多轮助人策略的 SFT 与 GRPO

打开 实验总报告（本地文件 `results/多轮策略后训练.html`） 查看模型对比和反例。两个子报告提供训练曲线、开发集选模记录及逐轮动作。解压复现包后请保留文件夹结构。

## 先看哪些权重

| 模型 | 适配器目录 | 选择依据 |
| --- | --- | --- |
| D | `results/rl_v1/D` | 重新从 Qwen3-8B 做四动作 SFT，开发集 Macro-F1 最高的第 2 轮 |
| E1 | `results/rl_v1/E` | 从 D 开始 GRPO，开发集平均回报最高的第 6 批 |
| E2 | `results/rl_v2/E` | 独立从同一个 D 开始 GRPO，第 6 批，开发集回报最高，本次默认模型 |

每份 E 都包含从 D 继续更新后的完整 LoRA 参数。推理只需要在原始 Qwen3-8B 上装载一份适配器。两次实验各自带一份完全相同的 D，便于独立核对。复现包不含基座、原始语料、翻译缓存或私人资料。原有 A/B/C 三组与演示仍沿用原来的三分类器和控制器。

## 离线验证

在项目根目录执行以下命令。第一条仅使用 Python 3.11 标准库，逐步重放所有动作，复算模拟奖励、回报和终止状态，并重新生成报告。第二条运行新增单元测试，缺少训练缓存或 PyTorch 时对应测试会跳过。完整套件另需 README 中指定的第一部分仓库。

```bash
python -X utf8 -m part3.rl_compare
python -X utf8 -m unittest discover -s tests -p test_rl.py -v
```

每次训练的 `verified.json` 保存权重哈希、轨迹数和配对结果。`rollouts.jsonl` 保存每批初始观察、采样动作与回报。`D_trajectories.json` 和 `E_trajectories.json` 保存留出路径的模拟反馈、每轮动作概率及得分。测试中出现过一次过早建议就记一条，后续补救不会抹掉该标记。

## 使用服务器上已训练的模型

在终端运行 `ssh psych-gpu`，再在服务器执行以下命令。用 `nvidia-smi` 检查当前空闲卡，按实际情况修改编号。本次使用单张 A100 40 GB、Python 3.11、PyTorch 2.5.1+cu124、Transformers 4.52.0、PEFT 0.17.1。

```bash
cd ~/AI4PsychologyFinalProject-Part3
source .venv/bin/activate
nvidia-smi
export CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export PART3_MODEL="$HOME/paper/models/Qwen3-8B"
python -m part3.rl_predict examples/rl_probe.json --adapter results/rl_v2/E
python -m part3.rl_reload results/rl_v2
```

`rl_predict` 接受 JSON 数组。每项的 `text` 是当前发言，`history` 为带说话人标识的字符串数组，`cue` 为可见观察。只保留最近四条历史，超过 224 个 token 时从左侧截断。输出四个候选动作的相对概率。省略适配器参数时读取 `results/rl_selection.json`。样例中用户先说“我在考虑跟领导谈一次”，E2 选择确认意愿。用户同意一起想开场白后，E2 才选择协商建议。

`rl_reload` 重新读取磁盘权重，按保存的轨迹还原留出集每轮可见输入，用独立的前向计算逐一检查动作和概率。本次 E2 的 162 次选择全部一致，最大概率差约为 1.2 × 10⁻⁷。详见 `results/rl_v2/E_reload.json`。这项核对只验证权重与记录的一致性。

## 在新目录重新训练

以下操作使用新的工作目录以保留已有实验。在同一台服务器、已激活上述环境且当前位于项目根目录时执行。其他机器需先根据 README 安装环境、准备基座并按顺序运行 `scripts/download.py`、`part3.prepare`、`part3.translate`。要复算当前结果，应使用同一份翻译缓存，重新翻译及更换运行环境可能造成差异。

```bash
set -e
work=$(mktemp -d "$HOME/p3-retrain.XXXXXX")
cp -r part3 scripts examples "$work/"
mkdir "$work/data"
cp data/zh.jsonl data/test.jsonl "$work/data/"
cd "$work"
sha256sum data/zh.jsonl data/test.jsonl
python -m part3.rl_sft --out results/rl_v1
python -m part3.grpo --out results/rl_v1
mkdir results/rl_v2
cp -r results/rl_v1/D results/rl_v1/sft*.json results/rl_v2/
python -m part3.grpo --out results/rl_v2 --conservative
python -m part3.rl_compare
```

| 输入文件 | 本次 SHA-256 |
| --- | --- |
| data/zh.jsonl | `f5498efb787863f7adf9548de203787a38722f00ecf1aefc62d404298b9430f3` |
| data/test.jsonl | `5e477f765d9bf0108141fc0c07c737e2dbf9a280883679a9dbfad0250a8be0c3` |

## 训练时发生了什么

1. **SFT 学四个动作。** 倾听、探索、确认意愿、协商建议对应数字 1 到 4。288 条公开训练集译文和 480 条虚构情境构成 768 条输入，每类 192 条。确认意愿全部为人工编写的模板。仅对四个候选数字计算交叉熵。LoRA 作用于 q、k、v、o 投影，秩 16，alpha 32，dropout 0.05。BF16 基座，学习率 3e-5，每步 4 × 4 条，2 轮共 96 步。种子 42。
2. **按模型动作产生下一轮观察。** 模拟器预设用户是否想要做法。策略只能看到历史、本轮文字和可见观察。支持者话术由固定模板给出，模拟用户会澄清、同意、拒绝或纠正。模型可在任一轮自主选择四个动作，包括选错。明确只想倾诉时，倾听即可完成。目标清楚且愿意讨论时才奖励协商建议。
3. **以整段回报训练。** 当前策略在同一个初始状态采样 8 条最多 4 轮的轨迹。每轮得分为模拟进展分，加上终止分，减去过早建议的 0.7、连续重复探索或征求意愿的 0.3，以及每轮成本 0.05。成功终止加 1，超时扣 1。进展分见 [模拟器代码](../part3/simulator.py)。按 0.95 折扣求和后，在每组中减均值、除以标准差，回报完全相同的组优势为零。
4. **只更新动作策略。** 自定义 [GRPO 目标](../part3/rl_math.py) 使用每条轨迹的平均动作损失，重要性比率裁剪范围为 0.8 至 1.2。四个动作可以直接求和计算当前策略相对冻结 D 的 KL 散度。每批 8 个起点，各采 8 条轨迹，做 2 次更新。每个实验共 24 批，每 6 批验证。E1 和 E2 的学习率、KL 系数、温度分别为 (4e-6, 0.04, 1.25) 和 (1e-6, 0.25, 1.75)。两个版本同时改变了三项设置，无法单独归因。方法参考 [DeepSeekMath](https://arxiv.org/abs/2402.03300)，本项目将每次决策限制在四个离散动作上。
5. **按开发集选择。** 训练、开发、留出分别有 24、6、10 个虚构主题，每个主题 8 种情境。SFT 用单轮开发集 Macro-F1，GRPO 用 48 条开发路径的平均折扣回报。留出集采用贪心动作。英文 MESC 只用于单轮诊断，三分类评分时屏蔽确认意愿。不能把这个分数直接与旧 A/B/C 比较。

## 结论边界

D 与 E2 的留出动作序列仅有 3 条发生变化，其中两条对相同的拒绝句式响应更好。第 9、33、57 条都在探索后过早给出建议。E1 的留出平均回报虽更高，却有更多过早建议，故保留完整结果，继续按开发集选择 E2。训练与评测共享模拟规则，模板复用且只有一个随机种子。第二部分尚未接入，未使用新录音视频、真实用户偏好或真人盲评，回复生成器未参与强化学习。结果仅供虚构课堂研究。
