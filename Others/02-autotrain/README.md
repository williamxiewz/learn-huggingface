# 02 低代码微调：从 AutoTrain 到 TRL 命令行

不写训练代码，用一份 YAML 和一条命令完成大模型的 SFT、DPO 和 GRPO 微调。

> ⚠️ **`autotrain-advanced` 已停止维护，不建议新项目使用。** 如果安装时遇到依赖冲突，不必逐个修复，建议直接迁移到 TRL 命令行。本章只介绍 AutoTrain 的历史和迁移方法，不再讲解它的安装与使用。

## 学习目标

- 了解 AutoTrain 解决过什么问题，以及为什么不再推荐
- 用 `trl sft`、`trl dpo`、`trl grpo` 启动训练
- 用 YAML 管理训练配置，并在训练前发现常见错误
- 启动多卡训练，或把任务提交到 HF Jobs
- 判断什么时候用命令行，什么时候写 Python 脚本

## 三种方式对比

| 对比项 | AutoTrain | `trl` 命令行 | Python 脚本 |
|------|------|------|------|
| 维护状态 | **已停止维护** | 活跃 | 活跃 |
| 使用方式 | 网页、命令行、YAML | 命令行、YAML | 写代码 |
| 是否需要写训练代码 | 否 | 否 | 是 |
| 支持的任务 | 大模型、分类、图像等 | 大模型与视觉语言模型的后训练 | 不限 |
| 新模型与新方法 | 不再更新 | 随 TRL 更新 | 随 TRL 更新 |
| 数据处理 | 列名映射 | 需要提前整理成标准格式 | 完全自定义 |
| 自定义损失、回调 | 不支持 | 不支持 | 支持 |
| 自定义奖励函数 | 不支持 | 支持（GRPO） | 支持 |
| 云端训练 | Space 硬件 | HF Jobs | HF Jobs |
| 适合 | 仅维护旧项目 | **标准任务、快速基线、批量实验** | 复杂数据与定制训练 |

## 环境准备

**硬件**：默认模型 `Qwen/Qwen2.5-0.5B-Instruct` 约 1 GB。冒烟测试可用 CPU 或 Apple Silicon，完整训练建议使用 16 GB 以上显存的 GPU，也可以使用 HF Jobs。

**软件**：Python 3.11 及以上。辅助脚本 `generate_trl_cli_cmd.py` 只依赖标准库，Python 3.10 即可运行。

> ⚠️ 请单独创建虚拟环境。仓库根目录的 `requirements.txt` 固定了 `transformers==4.42.4`，与本章不兼容。

```bash
python -m venv .venv
source .venv/bin/activate              # Windows：.venv\Scripts\activate

pip install "trl[peft]==1.21.0"
pip install "trl[quantization]"        # 可选：QLoRA，需要 NVIDIA GPU
pip install "trl[math_verify]"         # 可选：GRPO 内置的 accuracy_reward
pip install jupyter                    # 使用 VS Code 等自带环境时无需安装
```

无法直接访问 Hub 时，可以先设置镜像：`export HF_ENDPOINT=https://hf-mirror.com`。

**验证情况**：参数和行为依据 `trl` 1.21.0、`transformers` 5.27.1、`accelerate` 1.16.0 和 `huggingface_hub` 2.8.0 的源码核对，**脚本、Notebook 和训练命令尚未实际运行**。请先用 `--validate` 检查，再用 `--max_steps 5` 试跑。

## 文件说明

| 文件 | 说明 |
|------|------|
| [`low_code_finetuning.ipynb`](./low_code_finetuning.ipynb) | 主教程，按 Step1–Step6 讲解，默认只打印训练命令 |
| [`sft_cli_config.yaml`](./sft_cli_config.yaml) | 带注释的 LoRA SFT 配置，默认面向支持 bf16 的 NVIDIA GPU |
| [`generate_trl_cli_cmd.py`](./generate_trl_cli_cmd.py) | 离线检查配置，并生成 `trl` 命令 |

训练结果位于 `outputs/` 目录，该目录已被 Git 忽略。

## 快速开始

```bash
# 1. 检查配置
python generate_trl_cli_cmd.py --config sft_cli_config.yaml --validate

# 2. 冒烟测试：只训练 5 步
trl sft --config sft_cli_config.yaml --max_steps 5

# 3. 正式训练
trl sft --config sft_cli_config.yaml
```

在 Mac 或 CPU 上，先生成适合本机的命令，再复制运行：

```bash
python generate_trl_cli_cmd.py --config sft_cli_config.yaml --device mps --set max_steps=5
python generate_trl_cli_cmd.py --config sft_cli_config.yaml --device cpu --set max_steps=5
```

## 命令速查

### SFT：监督微调

```bash
trl sft \
    --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
    --dataset_name trl-lib/Capybara \
    --assistant_only_loss true \
    --use_peft true --lora_r 16 --lora_target_modules all-linear \
    --learning_rate 1e-4 \
    --output_dir outputs/sft-lora
```

### DPO：偏好对齐

```bash
trl dpo \
    --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
    --dataset_name trl-lib/ultrafeedback_binarized \
    --beta 0.1 \
    --use_peft true --lora_r 16 --lora_target_modules all-linear \
    --learning_rate 5e-5 \
    --output_dir outputs/dpo-lora
```

### GRPO：用奖励函数训练

```bash
trl grpo \
    --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
    --dataset_name trl-lib/DeepMath-103K \
    --reward_funcs accuracy_reward \
    --num_generations 8 --max_completion_length 512 \
    --use_peft true --lora_r 16 --lora_target_modules all-linear \
    --learning_rate 5e-6 --max_steps 200 \
    --output_dir outputs/grpo-lora
```

自定义奖励写成 `模块名.函数名`，例如 `--reward_funcs my_rewards.short_reward`，并在 `my_rewards.py` 所在目录运行命令。

### 视觉语言模型

**没有 `trl vlm_sft` 命令**，同样使用 `trl sft`。模型换成 VLM，数据包含 `image` 或 `images` 列，训练器会自动识别：

```bash
pip install "trl[peft,vlm]==1.21.0"

trl sft \
    --model_name_or_path Qwen/Qwen2.5-VL-3B-Instruct \
    --dataset_name trl-lib/llava-instruct-mix \
    --max_length none \
    --use_peft true --lora_target_modules all-linear \
    --per_device_train_batch_size 1 --gradient_accumulation_steps 8 \
    --output_dir outputs/vlm-sft-lora
```

`--max_length none` 表示不截断，避免图像 token 被切掉。图像数据不支持 `packing`。

### 其他命令

| 命令 | 用途 |
|------|------|
| `trl kto` / `trl reward` / `trl rloo` / `trl distillation` | 其他训练方法 |
| `trl vllm-serve` | 启动 vLLM 服务，配合 GRPO 使用 |
| `trl env` | 打印环境信息 |
| `trl sft --help` | 查看全部参数和默认值 |

## YAML 工作流

优先级：**命令行参数 > YAML > 默认值**。可以固定一份 YAML，再用命令行调整个别参数。

使用本地数据、数据切片或混合多个数据集时，用 `datasets` 代替 `dataset_name`：

```yaml
datasets:
  - path: json                       # 本地 JSON / JSONL
    data_files: data/train.jsonl
  - path: trl-lib/Capybara           # Hub 数据集，只取前 200 条
    split: "train[:200]"
test_split_size: 0.1                 # 开启评估时必填
```

混合的数据集必须包含相同的列。各任务的数据格式见第 41–43 章。

### 常见错误

| 写法 | 结果 | 正确写法 |
|------|------|------|
| `eval_strategy: no` | `no` 被解析成 `false`，报错 | `eval_strategy: "no"` |
| `dataset_train_split: train[:200]` | 找不到划分，报错 | 使用 `datasets` 列表 |
| 只写 `lora_r: 16` | **不报错**，但会进行全量微调 | 加上 `use_peft: true` |
| `reward_funcs: accuracy_reward` | 字符串被逐个字符读取，报错 | `reward_funcs: [accuracy_reward]` |
| `--bf16` | 缺少取值，报错 | `--bf16 true` |
| `max_seq_length`、`evaluation_strategy` | 旧名称，报错 | `max_length`、`eval_strategy` |

除 `--bf16` 外，辅助脚本都能检查出来。

### 辅助脚本

```bash
# 内置预设：sft-lora、dpo-lora、grpo-lora
python generate_trl_cli_cmd.py --preset dpo-lora
python generate_trl_cli_cmd.py --preset grpo-lora --device cuda-fp16      # T4 / V100

# 把预设保存为 YAML，再自行修改
python generate_trl_cli_cmd.py --preset dpo-lora --write-yaml dpo_cli_config.yaml

# 把 YAML 展开成完整参数
python generate_trl_cli_cmd.py --config sft_cli_config.yaml --expand

# 多卡与云端
python generate_trl_cli_cmd.py --config sft_cli_config.yaml --nproc 2
python generate_trl_cli_cmd.py --config sft_cli_config.yaml --launcher jobs --flavor a10g-small
```

脚本不联网，也不会启动训练。检查出错误时退出码为 1，可以用于 CI。它内置简易的 YAML 解析器，遇到多行字符串、锚点等不支持的语法会直接报错。参数表对应 `trl` 1.21.0，换用其他版本时请以 `trl sft --help` 为准。

## 多卡训练

`trl` 会自动使用所有可见的 GPU。用 `--nproc_per_node` 可以指定数量：

```bash
trl sft --config sft_cli_config.yaml --nproc_per_node 2
CUDA_VISIBLE_DEVICES=0 trl sft --config sft_cli_config.yaml      # 只用一张卡
```

> ⚠️ 旧教程中的 `trl sft --num_processes 2` 和 `--accelerate_config` 已弃用，计划在 TRL v2.0 移除。需要沿用 `accelerate` 配置时，可以直接启动 TRL 自带的脚本：
>
> ```bash
> accelerate launch --num_processes 2 --module trl.scripts.sft --config sft_cli_config.yaml
> ```
>
> 自己编写的训练脚本仍然推荐用 `accelerate launch train.py` 启动。FSDP2 的配置方法见第 46 章。

## HF Jobs 云端训练

HF Jobs 在 Hugging Face 的服务器上运行命令，按使用时长计费，需要账户有可用额度。

```bash
hf auth login            # Token 需要写权限
hf jobs hardware         # 查看硬件与价格

hf jobs uv run \
    --flavor a10g-small \
    --timeout 2h \
    --secrets HF_TOKEN \
    --with "trl[peft]==1.21.0" \
    trl sft \
    --config sft_cli_config.yaml \
    --push_to_hub true \
    --hub_model_id your-name/your-model
```

- **必须上传结果**：任务结束后磁盘会清空，请开启 `push_to_hub`。
- **设置超时时间**：官方文档说明默认为 30 分钟，超时后任务会被终止。
- **本地文件**：命令中直接出现的 YAML 会自动上传，YAML 内部引用的本地数据不会。
- **先检查再提交**：在 `uv run` 后面加上 `--dry-run`，只打印配置，不提交任务。
- **选择硬件**：T4 不支持 bf16，需要设置 `--bf16 false --fp16 true --dtype float32`。

```bash
hf jobs ls -a                 # 查看所有任务
hf jobs logs -f <job_id>      # 持续查看日志
hf jobs cancel <job_id>       # 取消任务
```

## 从 AutoTrain 迁移

| AutoTrain YAML | TRL YAML |
|------|------|
| `task: llm-sft` / `llm-dpo` | 改用命令 `trl sft` / `trl dpo` |
| `base_model` | `model_name_or_path` |
| `project_name` | `output_dir` |
| `data.path`、`data.train_split` | `dataset_name`、`dataset_train_split` |
| `data.column_mapping` | 无，需要提前修改列名 |
| `params.block_size` | `max_length` |
| `params.epochs`、`params.batch_size` | `num_train_epochs`、`per_device_train_batch_size` |
| `params.lr`、`params.gradient_accumulation` | `learning_rate`、`gradient_accumulation_steps` |
| `params.peft`、`params.target_modules` | `use_peft`、`lora_target_modules` |
| `params.quantization: int4` | `load_in_4bit: true` |
| `params.mixed_precision: bf16` | `bf16: true` |
| `hub.push_to_hub` | `push_to_hub`，并设置 `hub_model_id` |
| `hub.token` | 不写进文件，改用 `hf auth login` |

TRL 的配置只有一层，不使用 `data`、`params`、`hub` 分组。

TRL 命令行不包含的任务：

| AutoTrain 任务 | 替代方案 |
|------|------|
| 文本分类、命名实体识别等 | `Trainer`，见第 07–12 章 |
| DreamBooth / 文生图 LoRA | `diffusers` 官方训练脚本 |
| ORPO | `trl.experimental.orpo`，见第 42 章 |

## 常见问题

**参数名写错，却看到 `accelerate` 的报错**

`trl` 会把不认识的参数当作启动参数，依次转交给 `torchrun` 和 `accelerate`。请先用 `--validate` 检查拼写。

**单卡训练也提示 `accelerate launch` 已弃用**

本机运行过 `accelerate config`，留下了默认配置文件，`trl` 会读取它。加上 `--nproc_per_node 1` 即可不使用该配置。

**报错提示不支持 bf16**

TRL 默认开启 bf16。旧显卡使用 `--bf16 false --fp16 true`，CPU 使用 `--bf16 false --use_cpu true`。

**显存不足**

依次尝试：减小 `per_device_train_batch_size` 并增大 `gradient_accumulation_steps`，减小 `max_length`，在 NVIDIA GPU 上开启 `load_in_4bit`。

**训练后只有几十 MB 的文件**

使用 LoRA 时只保存适配器。合并成完整模型的方法见 Notebook 的 Step4。

## 参考资料

- [TRL 命令行文档](https://huggingface.co/docs/trl/clis)
- [TRL 数据格式](https://huggingface.co/docs/trl/dataset_formats)
- [HF Jobs 指南](https://huggingface.co/docs/huggingface_hub/guides/jobs)
- [AutoTrain Advanced 仓库（已停止维护）](https://github.com/huggingface/autotrain-advanced)
- [第 41 章：TRL SFT](../../08-Post-Training%20%28TRL%29/41-trl_sft/README.md)
- [第 42 章：DPO 与 ORPO](../../08-Post-Training%20%28TRL%29/42-trl_dpo_orpo/README.md)
- [第 43 章：GRPO](../../08-Post-Training%20%28TRL%29/43-trl_grpo/README.md)
- [第 46 章：FSDP2 与多卡并行](../../09-Modern%20Quantization%20&%20Scaling/46-fsdp2_and_parallelism/README.md)
