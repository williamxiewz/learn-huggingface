# 41 TRL SFT

用 TRL 的 `SFTTrainer` 完成监督微调：准备好数据，其余的模板、分词、标签和 LoRA 都交给训练器。

## 学习目标

- 说清 `SFTTrainer` 与第 16 章手动写法的区别
- 掌握 TRL 的四种数据格式，把 Alpaca 数据转换成 `messages` 或 prompt-completion
- 用 `completion_only_loss` 和 `assistant_only_loss` 控制损失范围，并学会检查结果
- 理解序列打包（packing）的作用、隔离方式和注意事项
- 通过 `peft_config` 接入 LoRA，完成训练、保存与合并
- 了解长上下文训练的常用设置

## 从 `Trainer` 到 `SFTTrainer`

| 工作 | 第 16 章：`Trainer` | 本章：`SFTTrainer` |
|------|------|------|
| 对话格式 | 手动拼接 `"Human: ... Assistant: ..."` | 自动套用模型自带的对话模板 |
| 分词与截断 | 自己写 `process_func` | 自动处理，由 `max_length` 控制 |
| 标签掩码 | 手动填 `-100` | `completion_only_loss` 或 `assistant_only_loss` |
| 组成批次 | `DataCollatorForSeq2Seq` | 内置 |
| 多轮对话 | 需要自己拼接和计算位置 | 直接支持 |
| LoRA | 手动调用 `get_peft_model` | 传入 `peft_config` |
| 序列打包 | 自己实现 | `packing=True` |
| 配置类 | `TrainingArguments` | `SFTConfig`（继承自 `TrainingArguments`） |

## 环境准备

**硬件**：默认模型 `Qwen/Qwen2.5-0.5B-Instruct` 约 1 GB。冒烟测试可用 CPU 或 Apple Silicon，完整训练建议使用 16 GB 显存的 GPU。

**软件**：Python 3.11 及以上，`trl` 1.21 及以上，`transformers` 5.0 及以上，`peft` 0.22 及以上。

> ⚠️ 请为本章单独创建虚拟环境。仓库根目录的 `requirements.txt` 面向旧章节，固定了 `transformers==4.42.4`，与本章不兼容。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows：.venv\Scripts\activate

pip install -U trl peft datasets transformers accelerate
pip install jupyter              # 使用 VS Code 等自带环境时无需安装
```

部分国内镜像同步较慢。如果装到的 `trl` 低于 1.21，可以加上 `-i https://pypi.org/simple` 从官方源安装。

无法直接访问 Hub 时，可以在启动 Python 或 Jupyter 之前设置镜像：`export HF_ENDPOINT=https://hf-mirror.com`。

## 文件说明

| 文件 | 说明 |
|------|------|
| [`trl_sft.ipynb`](./trl_sft.ipynb) | 主教程，按 Step1–Step7 讲解 |
| [`sft_train.py`](./sft_train.py) | 命令行训练脚本，内置迷你中文数据，也支持 Alpaca 和自定义数据 |

训练结果位于 `outputs/` 目录，该目录已被 Git 忽略。

## 运行方式

### Notebook

用 Jupyter 或 VS Code 打开 `trl_sft.ipynb`，从头到尾依次运行即可。

### 命令行

```bash
# 只检查数据与配置：仅下载分词器和配置文件，不下载权重
python sft_train.py --dry-run

# 冒烟测试：训练 5 步，确认流程能跑通
python sft_train.py --max-steps 5

# 默认训练：LoRA，40 步；--merge 会额外保存合并后的模型
python sft_train.py --merge

# 开启打包，并使用仓库自带的 Alpaca 数据
python sft_train.py --dataset alpaca --packing --max-length 1024 --max-steps 500 --eval-steps 100

# 全量微调，学习率要调小；建议在 GPU 上运行
python sft_train.py --no-use-lora --lr 2e-5

# 自己的数据：JSON 或 JSONL，包含 messages、prompt + completion 或 text 列
python sft_train.py --data-file my_data.jsonl --max-steps -1 --epochs 3
```

脚本自动选择 CUDA、MPS 或 CPU，加上 `--cpu` 可以强制使用 CPU。完整参数见 `python sft_train.py --help`。

## 四种数据格式

**1. 对话式语言建模**：自动套用对话模板，适合多轮对话。

```json
{"messages": [{"role": "user", "content": "1+1等于几？"}, {"role": "assistant", "content": "等于2。"}]}
```

**2. 对话式 prompt-completion**：自动套用对话模板，并区分提问与回答。

```json
{"prompt": [{"role": "user", "content": "1+1等于几？"}], "completion": [{"role": "assistant", "content": "等于2。"}]}
```

**3. 标准语言建模**：普通文本，不套用模板，适合续写或继续预训练。

```json
{"text": "床前明月光，疑是地上霜。"}
```

**4. 标准 prompt-completion**：普通文本，不套用模板，适合格式固定的生成任务。

```json
{"prompt": "上联：春风得意\n下联：", "completion": "秋月怡情"}
```

### 损失范围

| 数据格式 | 默认计算损失的部分 | 只对回答计算损失 |
|------|------|------|
| `messages` | 全部 token，包括用户的问题 | `assistant_only_loss=True` |
| `prompt` + `completion` | 仅 `completion` | 默认就是，也可以写明 `completion_only_loss=True` |
| `text` | 全部 token | 不支持 |

> ⚠️ `messages` 数据搭配 `completion_only_loss=True` **不会报错，也不会生效**，结果仍是对全部 token 计算损失。训练前请打印一条样本确认，方法见 Notebook 的 Step3。

## 序列打包与长上下文

### 序列打包

打包把多条短样本拼进同一行，减少 padding。在 1000 条 Alpaca 数据上，批次大小为 8、`max_length=1024` 时，有效 token 的比例从 61% 提高到 99%。

| 设置 | 作用 | 注意事项 |
|------|------|------|
| `packing=True` | 把多条样本拼进一行，每行最多 `max_length` 个 token | 支持 `sdpa`、`eager` 和 FlashAttention |
| `packing_strategy="bfd"` | 默认策略，保持样本完整 | 超出 `max_length` 的部分会被丢弃 |
| `packing_strategy="bfd_split"` | 切开超长样本，继续使用 | 可能破坏对话的完整性，适合长文档 |
| `packing_strategy="wrapped"` | 首尾相连，填满每一行 | 会从中间切断样本，适合预训练 |
| `eval_packing=False` | 验证集不打包 | 便于比较开关打包时的 `eval_loss` |
| `padding_free=True` | 把整个批次展平成一行，完全去掉 padding | **只支持 FlashAttention 2 / 3** |

- 默认策略会为每条样本重新计算 `position_ids`，样本之间不会互相看到。
- `sdpa` 和 `eager` 需要构造“长度 × 长度”的注意力掩码。行很长时，建议改用 FlashAttention。
- 打包后每个 epoch 的步数变少，通常需要调整批次大小或学习率。

### 长上下文

| 方法 | 设置 | 说明 |
|------|------|------|
| 混合精度 | `bf16=True` | TRL 默认开启，不支持的设备要设为 `False` |
| 梯度检查点 | `gradient_checkpointing=True` | TRL 默认开启，用时间换显存 |
| 降低权重精度 | `model_init_kwargs={"dtype": "bfloat16"}` | 传入模型名时，TRL 默认以 `float32` 加载 |
| FlashAttention | `model_init_kwargs={"attn_implementation": "flash_attention_2"}` | 需要支持的 GPU，并安装 `flash-attn` |
| Liger Kernel | `use_liger_kernel=True` | 需要 `pip install liger-kernel`，不支持 macOS，已弃用 |
| Hub 优化算子 | `model_init_kwargs={"use_kernels": True}` | 用来代替 Liger Kernel |
| 减小批次 | `per_device_train_batch_size=1` | 配合 `gradient_accumulation_steps` 使用 |

> **名称变化**：`transformers` 5.23 起，`gradient_checkpointing` 改名为 `activation_checkpointing`，旧名称会给出弃用提示。TRL 1.21 的 `SFTTrainer` 已弃用 `use_liger_kernel`，计划在 v2.0 移除。

## 常见问题

**训练损失正常，回答却没有变化**

先确认计算损失的部分是否正确，再检查推理时是否使用了对话模板和相同的 system 提示。

**训练中损失突然升高，回答开始重复**

通常是学习率过大，或者批次太小。本章的迷你数据在批次大小为 4、学习率为 `2e-4` 时就会出现这种情况，默认值因此设为 8 和 `1e-4`。

**模型学会了语气，却答错了价格或时间**

这是正常现象。SFT 擅长教风格和格式，不能保证事实准确。这类信息更适合用检索增强（RAG）或工具调用来提供。

**提示显存或内存不足**

依次尝试：减小 `--batch-size`、减小 `--max-length`、使用 `--dtype bfloat16`、保持使用 LoRA。全量微调还要保存梯度和优化器状态，占用远大于 LoRA，24 GB 内存的 Mac 也可能不够用。

**报错提示至少有一条样本没有 assistant token**

`assistant_only_loss=True` 需要模板包含 `{% generation %}` 标记。TRL 会为常见模型自动替换模板；其他模型需要自己添加，方法见第 37 章的 Step5。如果是数据中缺少 assistant 消息，请先清理数据。

**多张 GPU 时报错，提示不支持 `nn.DataParallel`**

请使用 `accelerate launch sft_train.py` 启动，或者用 `CUDA_VISIBLE_DEVICES=0` 只保留一张卡。

## 参考资料

- [SFTTrainer 官方文档](https://huggingface.co/docs/trl/sft_trainer)
- [TRL 数据格式](https://huggingface.co/docs/trl/dataset_formats)
- [PEFT LoRA 文档](https://huggingface.co/docs/peft/package_reference/lora)
- [对话模板：第 37 章](../../07-LLM%20Generation%20&%20Agents/37-chat_template/README.md)
