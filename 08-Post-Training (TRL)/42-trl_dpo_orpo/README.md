# 42 偏好对齐：DPO 与 ORPO

让模型不仅“会回答”，还能给出人更喜欢的回答：用成对的好坏样本，完成 DPO 与 ORPO 偏好训练。

## 学习目标

- 理解 DPO 为什么能用一个二分类损失，代替“奖励模型 + PPO”的复杂流程
- 构造 `prompt` / `chosen` / `rejected` 偏好数据，区分对话格式与标准格式
- 掌握 `DPOConfig` 的关键参数：`beta`、`loss_type`、`max_length`、`eval_strategy` 等
- 用 LoRA 配合 `ref_model=None` 训练，省去第二份参考模型的显存
- 读懂 `rewards/chosen`、`rewards/rejected`、`rewards/margins`、`rewards/accuracies`
- 用实验性的 `ORPOTrainer` 做对比，知道两种方法各自适合什么场景

## RLHF、DPO 与 ORPO 对比

| 对比项 | RLHF（奖励模型 + PPO） | DPO | ORPO |
|-------|---------------------|-----|------|
| 训练阶段 | SFT → 奖励模型 → PPO | SFT → DPO | 一个阶段完成 |
| 训练数据 | 偏好对 + 在线生成的回答 | 偏好对 | 偏好对 |
| 奖励模型 | 需要 | 不需要 | 不需要 |
| 参考模型 | 需要 | 需要，使用 LoRA 时可省去 | 不需要 |
| 训练中生成文本 | 需要 | 不需要 | 不需要 |
| 损失 | 策略梯度 + 价值损失 + KL 惩罚 | 对奖励差做二分类 | SFT 损失 + 几率比惩罚 |
| 调参难度 | 高 | 较低 | 较低 |
| TRL 中的状态 | PPO 不在本章范围内 | 稳定 | **实验性** |

**不知道怎么选时**：已经有 SFT 或 Instruct 模型，用 DPO + LoRA；只有基座模型和偏好数据，想一步完成，可以尝试 ORPO。

## 偏好数据格式

**对话格式**（推荐）：三列都是消息列表，训练器会自动套用对话模板。

```json
{"prompt": [{"role": "user", "content": "怎么给手机省电？"}], "chosen": [{"role": "assistant", "content": "可以调低屏幕亮度……"}], "rejected": [{"role": "assistant", "content": "买个新的不就行了。"}]}
```

**标准格式**：三列都是字符串，不套用模板，适合没有对话模板的基座模型。

```json
{"prompt": "天空是", "chosen": "蓝色的。", "rejected": "一种水果。"}
```

两种格式都可以保存为 JSONL（每行一条），通过 `--data-file` 传给训练脚本。

> `chosen` 与 `rejected` 最好只在你关心的方面不同。如果好回答总是更长，模型学到的可能只是“写得越长越好”。

## 关键参数

| 参数 | 默认值 | 说明 |
|------|-------|------|
| `beta`（DPO） | `0.1` | 对参考模型的约束强度，越大越保守 |
| `beta`（ORPO） | `0.1` | 偏好项的权重（论文中的 λ），越大越重视偏好 |
| `loss_type` | `"sigmoid"` | 仅 DPO：可选 `"sigmoid"`、`"ipo"`、`"hinge"` 等 |
| `max_length` | `1024` | 提示词 + 回答的总长度上限，超出时截掉末尾 |
| `learning_rate` | `1e-6` | 默认值面向全量微调，使用 LoRA 时通常要调大，本章使用 `5e-5` |
| `eval_strategy` | `"no"` | 建议设为 `"steps"`，及时发现过拟合 |
| `activation_checkpointing` | TRL 默认开启 | 用更多计算换取更低显存，旧名称是 `gradient_checkpointing` |

> ⚠️ **与旧教程的差异**
>
> - `max_prompt_length` 已从 `DPOConfig` 和 `ORPOConfig` 中移除，传入会报 `TypeError`。请使用 `max_length`，并提前过滤过长的提示词。
> - 从 Transformers 5.23 起，`gradient_checkpointing` 改名为 `activation_checkpointing`，旧名称会触发弃用警告。

### 省显存的关键：LoRA + ref_model=None

DPO 需要一份冻结的参考模型。使用 LoRA 时，基座权重没有变化，关闭适配器得到的就是训练前的模型，因此不必加载第二份权重：

```python
trainer = DPOTrainer(
    model=model,
    ref_model=None,                      # 自动关闭 LoRA 适配器作为参考模型
    args=DPOConfig(output_dir="./outputs/dpo", beta=0.1),
    train_dataset=train_dataset,
    processing_class=tokenizer,
    peft_config=LoraConfig(task_type="CAUSAL_LM", target_modules="all-linear"),
)
```

如果不使用 LoRA，`ref_model=None` 会让训练器自动再加载一份完整模型，显存占用明显增加。

## 训练指标

| 指标 | DPO 中的含义 | 健康的表现 |
|------|------------|-----------|
| `rewards/chosen` | `beta` × chosen 相对参考模型的对数概率变化 | 从 0 开始，上升或小幅波动 |
| `rewards/rejected` | 同上，对象是 rejected | 从 0 开始下降 |
| `rewards/margins` | 前两者之差 | 稳步增大 |
| `rewards/accuracies` | chosen 奖励高于 rejected 的比例 | 逐渐升高，在验证集上明显超过 0.5 |

使用默认的 sigmoid 损失时，DPO 的初始损失约为 0.693（即 ln2）。

ORPO 的指标同名，但奖励是 `beta` × 平均每个 token 的对数概率，始终为负，**不能与 DPO 的数值直接比较**。此外还应关注 `nll_loss` 和 `log_odds_chosen`。

以下是默认设置（40 步，MPS）某次运行的验证集结果，仅供参考，不同设备和版本会有差异：

| 步数 | DPO 损失 | DPO margin | DPO 准确率 | ORPO 损失 | ORPO margin | ORPO 准确率 |
|-----|---------|-----------|-----------|----------|------------|------------|
| 10 | 0.361 | 1.076 | 1.00 | 1.977 | 0.150 | 1.00 |
| 20 | 0.250 | 2.127 | 0.75 | 1.503 | 0.144 | 1.00 |
| 30 | 0.232 | 2.810 | 0.75 | 1.384 | 0.150 | 1.00 |
| 40 | 0.234 | 2.914 | 0.75 | 1.363 | 0.154 | 1.00 |

DPO 的训练损失最终降到 0.002，而验证损失在第 30 步后不再下降，说明已经过拟合。验证集只有 4 对，一对数据就会让准确率变化 0.25，不能据此判断哪种方法更好。

## ORPO 的版本提醒

> ⚠️ 在 TRL v1.21 中，ORPO 位于实验性模块，需要这样导入：
>
> ```python
> from trl.experimental.orpo import ORPOConfig, ORPOTrainer
> ```
>
> 实验性接口可能**不经弃用期就修改或移除**，请固定 `trl` 版本。旧教程中的 `from trl import ORPOTrainer` 已经不能使用。导入时出现 `TRLExperimentalWarning` 属于正常现象，可以设置环境变量 `TRL_EXPERIMENTAL_SILENCE=1` 关闭提醒。

## 环境准备

**硬件**：代码会按 CUDA → MPS → CPU 的顺序自动选择设备。默认的 0.5B 模型 + LoRA 对硬件要求不高，建议 8 GB 以上显存，或 16 GB 以上内存的 Apple Silicon。仅用 CPU 也能运行，但速度较慢，建议先用 `--max-steps 5` 试跑。训练更大的模型时，建议使用 16 GB 以上显存的 GPU。

**下载量**：默认模型 `Qwen/Qwen2.5-0.5B-Instruct` 约 1 GB，偏好数据已内置。`--dry-run` 只下载配置和分词器，约十几 MB。

**软件**：Python 3.11 及以上。本章在 `trl` 1.21.0、`transformers` 5.27.1、`peft` 0.22.0 上测试通过。

> ⚠️ 请为本章单独创建虚拟环境。仓库根目录的 `requirements.txt` 面向旧章节，固定使用 `transformers==4.42.4`，与本章不兼容。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows：.venv\Scripts\activate

# NVIDIA GPU 用户请先按 https://pytorch.org/get-started/locally/ 安装对应版本的 PyTorch
pip install "trl==1.21.0" "transformers>=5.23,!=5.25.0" "peft>=0.22" accelerate datasets torch
pip install jupyter              # 使用 VS Code 等自带环境时无需安装
```

国内网络可以在运行前设置镜像：`export HF_ENDPOINT=https://hf-mirror.com`。

> 如果提示找不到 `trl==1.21.0`，可能是国内 PyPI 镜像尚未同步，可以加上 `-i https://pypi.org/simple` 从官方源安装。

## 文件说明

| 文件 | 说明 |
|------|------|
| [`trl_dpo_orpo.ipynb`](./trl_dpo_orpo.ipynb) | 主教程，按 Step1–Step7 讲解 |
| [`dpo_train.py`](./dpo_train.py) | 命令行训练脚本，支持 DPO 与 ORPO，内置中文偏好数据 |

训练结果保存在 `outputs/` 目录，该目录已被 Git 忽略。

## 运行训练脚本

```bash
python dpo_train.py --help

# 检查流程：用随机初始化的微型模型在 CPU 上跑 2 步，不下载权重
python dpo_train.py --dry-run
python dpo_train.py --dry-run --method orpo

# 冒烟测试：确认真实模型能跑通
python dpo_train.py --max-steps 5

# 默认：DPO + LoRA，训练 40 步，并对比训练前后的回答
python dpo_train.py

# 改用 ORPO
python dpo_train.py --method orpo

# 调整约束强度，或换用其他损失
python dpo_train.py --beta 0.3
python dpo_train.py --loss-type ipo

# 全量微调：需要更小的学习率，DPO 还会额外加载一份参考模型
python dpo_train.py --no-use-lora --lr 5e-6

# 使用自己的数据，或换用其他模型
python dpo_train.py --data-file my_pairs.jsonl --max-steps 500
python dpo_train.py --model Qwen/Qwen3-0.6B
```

## 常见问题

**报错 `unexpected keyword argument 'max_prompt_length'`**

该参数已经移除，请改用 `max_length`，过滤长提示词的写法见 Notebook 的 Step3。

**第一步的 `rewards/accuracies` 是 0**

正常。DPO 训练开始时模型与参考模型相同，两个奖励都等于 0，而准确率要求严格大于。

**损失很快接近 0，但生成效果变差**

通常是过拟合。可以减少步数、降低学习率、增大 `beta`，或者补充更多样的数据。

**显存不足**

依次尝试：加上 `--gradient-checkpointing`，减小 `--batch-size` 并增大 `--grad-accum`，缩短 `--max-length`。每对数据包含两条序列，批大小为 2 时实际要计算 4 条。

**训练后仍然会编造事实**

少量偏好数据主要改变回答风格，不能增加知识。要减少幻觉，需要更多高质量数据，或结合检索等手段。

## 参考资料

- [DPO Trainer 文档](https://huggingface.co/docs/trl/dpo_trainer)
- [ORPO Trainer 文档](https://huggingface.co/docs/trl/orpo_trainer)
- [TRL 数据集格式](https://huggingface.co/docs/trl/dataset_formats)
- [DPO 论文](https://huggingface.co/papers/2305.18290)
- [ORPO 论文](https://huggingface.co/papers/2403.07691)
