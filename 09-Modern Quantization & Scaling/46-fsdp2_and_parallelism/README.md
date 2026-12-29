# 46 FSDP2 与多卡并行

模型太大，一张卡放不下怎么办？本章接着第 33 章的 DeepSpeed ZeRO-2/3，介绍 PyTorch 原生的 FSDP2 训练，以及两种多卡推理方式：`device_map="auto"` 和张量并行。

**没有多张 GPU 也能学习**：Notebook 和两个脚本的 `dry-run` 模式都可以在 CPU 或 Mac 上运行，只下载模型的配置文件。

## 学习目标

- 估算训练显存，说清 DDP、ZeRO-2/3 和 FSDP2 分别切分了什么
- 理解 FSDP2 的分片与聚合过程，以及它取代 FSDP1 的原因
- 看懂并修改 `fsdp2_config.yaml`，用 `Trainer` + FSDP2 完成全量微调或 LoRA
- 用 `device_map="auto"` 和 `max_memory` 把模型分到多张卡上推理
- 用 `tp_plan="auto"` 启动张量并行，并解释它为什么更快
- 正确保存、恢复和合并分片检查点
- 了解序列并行与专家并行在整体方案中的位置

## 环境准备

**硬件**：`dry-run` 和 Notebook 用 CPU 即可。实际训练和张量并行需要 2 张及以上支持 bf16 的 GPU。

**软件**：Python 3.11 及以上，`transformers` 5.27 及以上，`accelerate` 1.16 及以上，`peft` 0.22 及以上。

> ⚠️ 请单独创建虚拟环境。仓库根目录的 `requirements.txt` 固定了 `transformers==4.42.4`，与本章不兼容。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows：.venv\Scripts\activate

pip install -U "transformers>=5.27" "accelerate>=1.16" peft datasets
pip install jupyter              # 使用 VS Code 等自带环境时无需安装
```

**验证情况**：本章的参数和行为依据 `transformers` 5.27.1 与 `accelerate` 1.16.0 的源码核对，**代码尚未实际运行，也没有在多卡环境中测试**。请先运行 `dry-run`，再用较小的 `--max-steps` 试跑。

## 文件说明

| 文件 | 说明 |
|------|------|
| [`fsdp2_and_parallelism.ipynb`](./fsdp2_and_parallelism.ipynb) | 主教程，按 Step1–Step7 讲解 |
| [`fsdp2_config.yaml`](./fsdp2_config.yaml) | 带注释的 Accelerate FSDP2 配置，默认单机 2 卡 |
| [`fsdp2_train.py`](./fsdp2_train.py) | 训练脚本，支持全量微调和 LoRA，`--dry-run` 可检查配置并估算显存 |
| [`tp_inference.py`](./tp_inference.py) | 推理脚本，对比 `device_map="auto"` 与张量并行 |

训练结果位于 `outputs/` 目录，该目录已被 Git 忽略。

## 命令速查

### 不需要 GPU

```bash
# 检查 YAML，估算每张卡的显存
python fsdp2_train.py --dry-run
python fsdp2_train.py --dry-run --model Qwen/Qwen2.5-7B-Instruct --num-gpus 4 --gpu-memory 24 --use-lora

# 预览两种推理切分方案
python tp_inference.py --mode dry-run --model Qwen/Qwen2.5-7B-Instruct --tp-size 2
```

### 训练

```bash
# 冒烟测试：先跑 5 步
accelerate launch --config_file fsdp2_config.yaml fsdp2_train.py --use-lora --max-steps 5 --save-steps 0

# 全量微调 / LoRA
accelerate launch --config_file fsdp2_config.yaml fsdp2_train.py
accelerate launch --config_file fsdp2_config.yaml fsdp2_train.py --use-lora

# 使用 4 张卡，不用修改 YAML
accelerate launch --config_file fsdp2_config.yaml --num_processes 4 fsdp2_train.py --use-lora

# 断点续训
accelerate launch --config_file fsdp2_config.yaml fsdp2_train.py --max-steps 100 --resume

# 不用 YAML，在 TrainingArguments 中开启 FSDP2
torchrun --nproc-per-node=2 fsdp2_train.py --fsdp-via-args --use-lora
```

自己的数据用 `--data-file my_data.jsonl` 传入，每行包含 `instruction`、`output` 和可选的 `input`。

### 推理

```bash
# 按层切分：普通 Python 进程
python tp_inference.py --mode auto
python tp_inference.py --mode auto --max-memory "0=14GiB,1=14GiB,cpu=30GiB"

# 张量并行：每张卡一个进程
torchrun --nproc-per-node=2 tp_inference.py --mode tp
```

### 配置与检查点

```bash
accelerate to-fsdp2 --config_file old_config.yaml --output_file new_config.yaml              # FSDP1 配置转换
accelerate merge-weights outputs/fsdp2_train/checkpoint-40/pytorch_model_fsdp_0 outputs/merged  # 合并分片权重
```

## 怎么选

| | DDP | ZeRO-2 | ZeRO-3 | FSDP2 | 张量并行 |
|------|------|------|------|------|------|
| 主要用途 | 训练 | 训练 | 训练 | 训练 | 推理为主，也可与 FSDP2 组合训练 |
| 参数 | 每卡完整 | 每卡完整 | 切成 N 份 | 切成 N 份 | 切成 N 份 |
| 梯度与优化器状态 | 每卡完整 | 切成 N 份 | 切成 N 份 | 切成 N 份 | 随参数切分 |
| 计算时的参数 | 完整 | 完整 | 逐层临时聚合 | 逐层临时聚合 | 始终只有一部分 |
| 每张卡处理的数据 | 不同 | 不同 | 不同 | 不同 | **相同** |
| 通信量 | 低 | 中 | 高 | 高 | 高，对延迟敏感 |
| 额外依赖 | 无 | DeepSpeed | DeepSpeed | 无 | 无 |
| 启动方式 | `accelerate` / `torchrun` | `accelerate` / `deepspeed` | `accelerate` / `deepspeed` | `accelerate` / `torchrun` | `torchrun` |
| 适合 | 单卡放得下，追求吞吐量 | 参数放得下，优化器状态放不下 | 需要卸载到 NVMe，或已有 DeepSpeed 流程 | **放不下时的首选** | 降低单个请求的延迟 |

推理时如果只想把模型跑起来，用 `device_map="auto"` 最简单。它支持放到内存和硬盘，但各张卡轮流工作，**不会提高速度**。

**估算方法**：全量微调时，每个参数约占 16 字节（fp32 参数 4 + 梯度 4 + AdamW 状态 8），冻结参数占 2 字节。以 70 亿参数、2 张卡为例，不含激活值：

| 方法 | 每张卡 |
|------|------|
| DDP | 约 112 GB |
| ZeRO-2 | 约 63 GB |
| ZeRO-3 / FSDP2 | 约 56 GB |

## 新旧写法

| 旧写法 | 5.27 推荐写法 |
|------|------|
| `fsdp="full_shard auto_wrap"` | `fsdp=True`，其余设置放进 `fsdp_config` |
| `gradient_checkpointing=True` | `activation_checkpointing=True`；使用 FSDP 时放进 `fsdp_config` 或 YAML |
| `from_pretrained(..., tp_plan="auto")` | `from_pretrained(..., distributed_config=DistributedConfig(tp_plan="auto"))` |
| `fsdp_sharding_strategy: FULL_SHARD` | `fsdp_reshard_after_forward: true` |

前三种旧写法在 5.27.1 中仍可使用，但会提示已弃用。

## 常见问题

**训练结束后，输出目录中没有权重**

`SHARDED_STATE_DICT` 模式下，`trainer.save_model()` 不会写出权重，也不会报错。保存前先切换为 `FULL_STATE_DICT`，参考 `fsdp2_train.py` 中的 `save_final_model`。

**保存或评估时程序卡住**

聚合参数需要所有进程参与。检查是否把 `save_model()` 或 `evaluate()` 写进了“只在主进程执行”的判断中。

**报错提示两个 `activation_checkpointing` 不能同时为 True**

YAML 和 `TrainingArguments` 都开启了激活检查点。使用 FSDP 时，只保留 YAML 中的设置。

**设置了 FSDP2，实际却是 FSDP1**

检查 YAML 中是否写了 `fsdp_version: 2`。`accelerate` 省略这一项时使用 FSDP1。

**QLoRA 使用 FSDP2 后，显存没有减少**

4-bit 权重默认以 `uint8` 存放，不会被分片。请在 `BitsAndBytesConfig` 中设置 `bnb_4bit_quant_storage=torch.bfloat16`，并用相同的 `dtype` 加载模型。

**张量并行提示头数不能整除**

注意力头不能从中间切开。例如 `Qwen2.5-0.5B` 只有 2 个 KV 头，最多用 2 张卡；`Qwen2.5-7B` 有 4 个 KV 头，可以用 2 或 4 张卡。

**张量并行比单卡还慢**

模型太小或卡间带宽太低时，通信时间会超过节省的计算时间。请换成更大的模型测试，并用 `nvidia-smi topo -m` 查看显卡之间的连接方式。

**`max_memory` 设置后仍然显存不足**

`max_memory` 只限制权重，不包括 KV Cache 和中间结果。请调低上限，或减少生成长度与批次大小。

## 参考资料

- [Accelerate：FSDP 使用指南](https://huggingface.co/docs/accelerate/usage_guides/fsdp)
- [Accelerate：FSDP1 与 FSDP2 对比](https://huggingface.co/docs/accelerate/concept_guides/fsdp1_vs_fsdp2)
- [Transformers：FSDP](https://huggingface.co/docs/transformers/fsdp)
- [Transformers：多卡推理](https://huggingface.co/docs/transformers/perf_infer_gpu_multi)
- [Accelerate：大模型推理](https://huggingface.co/docs/accelerate/usage_guides/big_modeling)
- [第 33 章：Accelerate + DeepSpeed](../../05-Distributed%20Training/33-accelerate_deepspeed/)
