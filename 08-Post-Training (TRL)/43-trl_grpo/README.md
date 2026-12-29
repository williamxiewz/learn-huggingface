# 43 强化学习推理训练：GRPO

不需要人工标注的好坏回答，只要答案能自动判分，就能用强化学习训练模型的推理能力：同一道题多答几遍，奖励答得比平均水平好的，压低答得差的。

## 学习目标

- 理解 GRPO 为什么能去掉 PPO 中的价值模型，以及“组内相对优势”的含义
- 准备 `prompt` + `answer` 格式的可验证数据，知道额外的列如何传给奖励函数
- 编写格式奖励与正确性奖励，并在训练之前完成单元测试
- 用 `reward_weights` 组合多个奖励，识别并防范“奖励作弊”
- 掌握 `GRPOConfig` 的关键参数，并配合 LoRA 训练
- 读懂奖励、KL、回答长度等曲线，了解 vLLM 与 `AsyncGRPOTrainer` 的加速思路

## PPO、DPO 与 GRPO 对比

| 对比项 | PPO | DPO | GRPO |
|-------|-----|-----|------|
| 训练信号 | 奖励模型打分 | 成对的偏好数据 | 奖励函数打分，也可以用奖励模型 |
| 需要的数据 | 提示词 | `prompt` / `chosen` / `rejected` | 提示词 + 可用于判分的信息，如标准答案 |
| 价值模型（Critic） | **需要** | 不需要 | **不需要**，用组内平均分代替 |
| 参考模型 | 需要 | 需要，使用 LoRA 时可省去 | `beta=0` 或使用 LoRA 时不需要另外加载 |
| 训练中生成文本 | 需要 | 不需要 | 需要，每题生成多个回答 |
| 主要开销 | 多个模型 + 生成 | 前向与反向计算 | 生成 |
| 适合的任务 | 有可靠的奖励模型 | 风格、语气、安全性 | 数学、代码、逻辑等能自动判分的任务 |

## 组内相对优势

强化学习需要知道一个回答“比预期好多少”。PPO 专门训练一个价值模型来估计预期，GRPO 则对同一道题采样一组回答，直接用**组内平均分**作为预期：

$$A_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G) + 10^{-4}}$$

以一组 4 个回答为例，权重为格式 0.3、正确性 0.7：

| 回答 | 格式分 | 正确性 | 加权总分 | 优势 | 训练效果 |
|-----|-------|-------|---------|------|---------|
| 格式完整且答对 | 1.0 | 1 | 1.000 | +1.09 | 提高概率 |
| 答对，但没有标签 | 0.25 | 1 | 0.775 | +0.56 | 提高概率 |
| 格式完整，但答错 | 1.0 | 0 | 0.300 | −0.56 | 降低概率 |
| 推理被截断 | 0.25 | 0 | 0.075 | −1.09 | 降低概率 |

由此得到一个重要结论：**如果一组回答的奖励全部相同，优势就都是 0，这道题不会带来策略梯度**。因此题目太难（全错）或太简单（全对）都学不到东西，奖励函数也要能拉开差距。

## 数据格式

```json
{"prompt": [{"role": "user", "content": "计算：12 × 5 + 3 = ？"}], "answer": "63"}
```

`prompt` 是必需的列，**不需要**提供参考回答。其余的列（如 `answer`）会作为关键字参数原样传给奖励函数。

使用训练脚本时，自定义的 JSONL 文件只需包含 `question` 和 `answer` 两列，脚本会自动加上系统提示词。标准答案支持 GSM8K 的写法（`解析 #### 72`）。

## 奖励函数设计指南

奖励函数接收一批回答，返回等长的分数列表：

```python
def accuracy_reward_func(completions, answer, **kwargs):  # answer 来自数据集的同名列
    return [1.0 if extract_final_answer(_extract_text(c)) == gold else 0.0 for c, gold in zip(completions, answer)]
```

以上为简化写法，完整实现见 `grpo_train.py`。

> ⚠️ `prompt` 是消息列表时，每个 `completion` 也是**消息列表**（`[{"role": "assistant", "content": "..."}]`）；`prompt` 是字符串时，`completion` 才是**字符串**。本章用 `_extract_text()` 统一处理两种情况。

本章的两个奖励：

| 奖励函数 | 权重 | 评分规则 |
|---------|-----|---------|
| `format_reward_func` | 0.3 | 恰好一个 `<think>`、恰好一个 `</think>`、有唯一的最终答案、整体结构完整，各 0.25 分 |
| `accuracy_reward_func` | 0.7 | 最终答案与标准答案的数值相等得 1 分，否则 0 分 |

设计要点：

1. **以正确性为主**。格式只是辅助，权重过大时，模型会学成“格式漂亮但答错”。
2. **分级给分**。小模型一开始很难写出完整格式，全有或全无的奖励会让整组得分相同，学不到东西。
3. **先写单元测试**。奖励函数的漏洞会被模型放大，训练前务必测试答错、截断、多个答案、空回答等情况。
4. **防范奖励作弊**。例如同时猜多个答案、推理内容留空、把中间结果当成答案。
5. **接收 `**kwargs`**。训练器还会传入 `prompts`、`completion_ids`、`trainer_state` 等参数。
6. **不适用时返回 `None`**。该样本会跳过这个奖励函数，而不是记为 0 分。

### 内置的 accuracy_reward

TRL 自带 `trl.rewards.accuracy_reward`，能判断 LaTeX 表达式是否等价，适合更复杂的数学题，需要安装 `trl[math_verify]`。它与本章的自定义版本有三点不同：

- 标准答案的列名必须是 **`solution`**，不是 `answer`
- 只支持对话格式，不支持字符串格式
- 只识别 LaTeX 形式的答案，提示词中应要求模型把答案写进 `\boxed{}`

## 关键参数

| 参数 | TRL 默认值 | 本章取值 | 说明 |
|------|-----------|---------|------|
| `num_generations` | `8` | `8` | 每道题采样的回答数，至少为 2。越大优势估计越准，也越慢 |
| `max_completion_length` | `512` | `256` | 回答的最大 token 数，太小会截断推理 |
| `beta` | **`0.0`** | `0.01` | KL 系数。为 0 时不约束，也**不会记录 `kl` 指标** |
| `learning_rate` | `1e-6` | `5e-6` | 通常取 `1e-6`～`5e-6`。使用 LoRA 且变化太慢时，可以逐步调大 |
| `per_device_train_batch_size` | `8` | `8` | 单位是**回答**，不是题目 |
| `gradient_accumulation_steps` | `1` | `2` | 批大小 × 累积步数 × 进程数，必须能被 `num_generations` 整除 |
| `reward_weights` | 全部为 1 | `[0.3, 0.7]` | 顺序与 `reward_funcs` 一致 |
| `activation_checkpointing` | TRL 默认开启 | `True` | 用更多计算换取更低显存 |
| `use_vllm` | `False` | `False` | 用 vLLM 加速采样 |

按本章的设置，每步生成 8 × 2 = 16 个回答，对应 2 道题。

> ⚠️ 从 Transformers 5.23 起，`gradient_checkpointing` 改名为 `activation_checkpointing`，旧名称会触发弃用警告。

## 训练指标

| 指标 | 含义 | 健康的表现 |
|------|------|-----------|
| `reward` | 加权总分的平均值 | 波动中上升 |
| `rewards/<函数名>/mean` | 每个奖励函数的平均分（未加权） | 格式分通常先升，正确性随后 |
| `kl` | 与参考模型的差异 | 从 0 附近缓慢增大，不应突然飙升 |
| `completions/mean_length` | 回答的平均 token 数 | 相对稳定，不会一直逼近上限 |
| `completions/clipped_ratio` | 达到长度上限、被截断的比例 | 越低越好 |
| `frac_reward_zero_std` | 组内奖励全部相同的比例 | 越低越好，接近 1 说明几乎没有学习信号 |
| `entropy` | 输出的随机程度 | 缓慢下降，过快下降说明失去探索能力 |

**不要用 `loss` 判断效果**。优势在组内的平均值为 0，所以损失通常在 0 附近波动，与回答质量没有直接关系。

## 硬件与 vLLM 加速

| 场景 | 建议硬件 |
|------|---------|
| `--test-rewards`：测试奖励函数 | 任意电脑，只需要 Python |
| `--dry-run`：检查训练流程 | CPU |
| 0.5B 模型 + LoRA 的演示训练 | NVIDIA GPU，或内存充足的 Apple Silicon（采样较慢） |
| 真正的训练：更长的推理、更大的模型 | 24 GB 以上显存的 GPU |

GRPO 的时间大多花在生成回答上。vLLM 能显著提升采样吞吐量，有两种使用方式：

| `vllm_mode` | 做法 | 适合场景 |
|-------------|------|---------|
| `"colocate"`（默认） | vLLM 与训练共用 GPU，由 `vllm_gpu_memory_utilization` 控制显存比例 | 单卡，或每张卡各自采样 |
| `"server"` | vLLM 独占部分 GPU，训练进程通过网络请求 | 多卡，采样与训练分离 |

```bash
pip install "trl[vllm]==1.21.0"      # 建议使用 Linux + NVIDIA GPU
accelerate launch grpo_train.py --use-vllm
```

服务器模式与 `AsyncGRPOTrainer` 的用法见 Notebook 的 Step7。

## 环境准备

**软件**：Python 3.11 及以上。本章按 `trl` 1.21.0 的接口编写，适用于 `transformers` 5.27+ 和 `peft` 0.22+。

> ⚠️ 请为本章单独创建虚拟环境。仓库根目录的 `requirements.txt` 面向旧章节，固定使用 `transformers==4.42.4`，与本章不兼容。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows：.venv\Scripts\activate

# NVIDIA GPU 用户请先按 https://pytorch.org/get-started/locally/ 安装对应版本的 PyTorch
pip install -U trl peft datasets transformers accelerate
pip install matplotlib jupyter   # 运行 Notebook 时需要
pip install "trl[math_verify]"   # 可选：使用内置的 accuracy_reward
```

如果以后的新版本出现不兼容，可以固定版本：`pip install "trl==1.21.0"`。

**下载量**：默认模型 `Qwen/Qwen2.5-0.5B-Instruct` 约 1 GB，题目由程序生成，不需要下载数据集。`--dry-run` 只下载配置和分词器，约十几 MB。

国内网络可以在运行前设置镜像：`export HF_ENDPOINT=https://hf-mirror.com`。

## 文件说明

| 文件 | 说明 |
|------|------|
| [`trl_grpo.ipynb`](./trl_grpo.ipynb) | 主教程，按 Step1–Step7 讲解 |
| [`grpo_train.py`](./grpo_train.py) | 命令行训练脚本，内置题目生成器、奖励函数与单元测试 |

训练结果保存在 `outputs/` 目录，该目录已被 Git 忽略。

## 运行训练脚本

建议按下面的顺序，逐步确认每个环节：

```bash
python grpo_train.py --help

# 1. 测试奖励函数：不联网，也不需要安装 trl
python grpo_train.py --test-rewards

# 2. 检查流程：用随机初始化的微型模型在 CPU 上跑 2 步，不下载权重
python grpo_train.py --dry-run

# 3. 冒烟测试：确认真实模型能跑通
python grpo_train.py --max-steps 5

# 4. 默认：LoRA，训练 50 步，并对比训练前后的正确率
python grpo_train.py

# 训练更久，并打印采样到的回答（打印需要 pip install rich）
python grpo_train.py --max-steps 300 --train-size 1000 --log-completions

# 调整奖励权重、约束强度
python grpo_train.py --reward-weights 0.2 0.8 --beta 0.04

# 全量微调：beta 不为 0 时会额外加载一份参考模型
python grpo_train.py --no-use-lora --lr 1e-6

# 使用自己的数据，或换用其他模型
python grpo_train.py --data-file my_math.jsonl --max-steps 500
python grpo_train.py --model Qwen/Qwen3-0.6B --max-completion-length 1024
```

> 默认的 50 步用于熟悉流程，学习率也比较保守，正确率不一定有明显提升。验证集只有 20 道题，一道题就会让正确率变化 5%，小幅波动不能说明问题。

## 常见问题

**报错 `generation_batch_size must be divisible by num_generations`**

批大小 × 梯度累积 × 进程数必须是 `num_generations` 的整数倍，这样每一步才能包含完整的组。

**`frac_reward_zero_std` 一直接近 1，奖励没有变化**

组内奖励全部相同，没有学习信号。可以换用难度合适的题目，在提示词中给出格式示例，改用分级奖励，或增大 `num_generations`。

**日志里没有 `kl`**

`beta` 的默认值是 0，此时不会计算 KL。设置为非零值即可，例如 `0.001`～`0.04`。

**`clipped_ratio` 很高**

回答没写完就被截断，得不到正确性奖励。应增大 `max_completion_length`。`Qwen/Qwen3-0.6B` 默认会输出较长的思考过程，建议设为 1024 以上。

**报错 `does not support nn.DataParallel`**

直接用 `python` 启动，但机器上有多张 GPU。请改用 `accelerate launch grpo_train.py`，或设置 `CUDA_VISIBLE_DEVICES=0` 只使用一张卡。

**奖励上升，回答质量却下降**

很可能是奖励作弊。用 `--log-completions` 查看高分回答，把发现的漏洞补进单元测试，再修改奖励函数。也可以增大 `beta`。

**显存不足**

依次尝试：减小 `--batch-size` 并增大 `--grad-accum`，缩短 `--max-completion-length`，减少 `--num-generations`。例如 `--batch-size 4 --grad-accum 4` 与默认设置的每步回答总数相同。

## 参考资料

- [GRPO Trainer 文档](https://huggingface.co/docs/trl/grpo_trainer)
- [TRL 内置奖励函数](https://huggingface.co/docs/trl/rewards)
- [TRL 与 vLLM 集成](https://huggingface.co/docs/trl/vllm_integration)
- [DeepSeekMath 论文（提出 GRPO）](https://huggingface.co/papers/2402.03300)
- [DeepSeek-R1 论文](https://huggingface.co/papers/2501.12948)
