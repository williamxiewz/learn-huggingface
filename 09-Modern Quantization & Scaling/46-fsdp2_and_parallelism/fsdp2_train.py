"""用 Trainer + FSDP2 微调语言模型（可选 LoRA）

没有多张 GPU 也能检查配置、估算显存：
    python fsdp2_train.py --dry-run
    python fsdp2_train.py --dry-run --model Qwen/Qwen2.5-7B-Instruct --num-gpus 4 --use-lora

多卡训练：
    accelerate launch --config_file fsdp2_config.yaml fsdp2_train.py                # 全量微调
    accelerate launch --config_file fsdp2_config.yaml fsdp2_train.py --use-lora     # LoRA
    torchrun --nproc-per-node=2 fsdp2_train.py --fsdp-via-args --use-lora           # 不用 YAML
"""

import argparse
import os
from pathlib import Path

import torch
from datasets import Dataset, load_dataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed,
)

GIB = 1024**3
DEFAULT_CONFIG = Path(__file__).resolve().parent / "fsdp2_config.yaml"

# FSDP1 时代的选项，FSDP2 会忽略它们或不支持
OBSOLETE_KEYS = (
    "fsdp_sharding_strategy",
    "fsdp_backward_prefetch",
    "fsdp_forward_prefetch",
    "fsdp_use_orig_params",
    "fsdp_sync_module_states",
)

# 内置的迷你数据，只用来确认流程能跑通
TRAIN_ROWS = [
    ("什么是数据并行？", "每张卡都有完整的模型，各自处理不同的数据，再汇总梯度。"),
    ("FSDP 是什么？", "FSDP 是完全分片数据并行：参数、梯度和优化器状态都切开，分给各张卡保存。"),
    ("FSDP2 和 FSDP1 最大的区别是什么？", "FSDP2 对每个参数单独分片，FSDP1 会先把多个参数压平拼在一起。"),
    ("什么是张量并行？", "把同一层的权重切开，多张卡同时计算这一层的不同部分。"),
    ("什么是流水线并行？", "把模型按层切成几段，每张卡负责其中一段。"),
    ("激活检查点有什么用？", "不保存中间结果，反向传播时重新计算，用时间换显存。"),
    ("为什么优化器很占显存？", "AdamW 要为每个可训练参数保存两份状态，通常是 32 位浮点数。"),
    ("LoRA 为什么省显存？", "它只训练少量新增参数，梯度和优化器状态都很小。"),
    ("什么是 all-gather？", "每张卡拿出自己的分片，拼成完整数据后，所有卡都得到一份。"),
    ("什么是 reduce-scatter？", "先把各卡的数据相加，再把结果切开，每张卡只保留一片。"),
    ("什么是混合精度训练？", "用低精度做前向和反向计算，用高精度保存和更新参数。"),
    ("MoE 模型是什么？", "它包含许多专家网络，每个 token 只会经过其中少数几个。"),
]
EVAL_ROWS = [
    ("请解释一下完全分片数据并行。", "参数、梯度和优化器状态都切开，分给各张卡保存。"),
    ("张量并行是怎么切模型的？", "把同一层的权重切开，多张卡同时计算这一层的不同部分。"),
    ("怎样用计算时间换显存？", "可以使用激活检查点，反向传播时重新计算中间结果。"),
    ("专家混合模型有什么特点？", "它包含许多专家网络，每个 token 只会经过其中少数几个。"),
]


# ------------------------------------------------------------
# 一、规划：不下载权重，在 CPU 上检查配置、估算显存
# ------------------------------------------------------------
def build_empty_model(model_name):
    """只搭出模型结构，不分配内存。meta 设备上的张量只有形状，没有数据。"""
    config = AutoConfig.from_pretrained(model_name)
    with torch.device("meta"):
        return AutoModelForCausalLM.from_config(config)


def count_parameters(model, use_lora=False, lora_r=16):
    """返回（冻结参数量，可训练参数量）。"""
    total = sum(param.numel() for param in model.parameters())
    if not use_lora:
        return 0, total
    # 每个线性层增加 A（输入 × r）和 B（r × 输出）两个小矩阵，输出层 lm_head 除外
    head = model.get_output_embeddings()
    lora = sum(
        lora_r * (module.in_features + module.out_features)
        for module in model.modules()
        if isinstance(module, torch.nn.Linear) and module is not head
    )
    return total, lora


def plan_memory(frozen, trainable, num_gpus):
    """估算每张卡的固定显存（GiB），不含激活值、通信缓冲和框架开销。

    冻结参数按 bf16 计：2 字节。
    可训练参数按 fp32 计：参数 4 + 梯度 4 + AdamW 两份状态 8 = 16 字节。
    ZeRO-2 的每张卡都有完整的 bf16 参数（2 字节），只切分梯度（2）和优化器中的 fp32 参数与状态（12）。
    """
    full = 2 * frozen + 16 * trainable
    zero2 = 2 * (frozen + trainable) + 14 * trainable / num_gpus
    return {
        "单卡 / DDP": full / GIB,
        "DeepSpeed ZeRO-2": zero2 / GIB,
        "ZeRO-3 / FSDP2": full / num_gpus / GIB,
    }


def estimate_gather_buffer(model):
    """估算 FSDP2 临时聚合参数的开销（GiB）：约两层 Transformer，加上输入与输出词表，按 bf16 计。"""
    layer_names = set(model._no_split_modules or [])
    largest_layer = max(
        (
            sum(param.numel() for param in module.parameters())
            for module in model.modules()
            if type(module).__name__ in layer_names
        ),
        default=0,
    )
    # 输入与输出共享权重时只计一次
    embeddings = {id(m.weight): m.weight for m in (model.get_input_embeddings(), model.get_output_embeddings()) if m}
    return 2 * (2 * largest_layer + sum(weight.numel() for weight in embeddings.values())) / GIB


def check_config(path):
    """用 accelerate 自己的解析器读取 YAML，再检查 FSDP2 的常见错误。返回（配置，问题列表）。"""
    from accelerate.commands.config.config_args import load_config_from_file
    from accelerate.utils import DistributedType

    config = load_config_from_file(str(path))
    fsdp = config.fsdp_config
    problems = []
    if config.distributed_type != DistributedType.FSDP:
        problems.append("distributed_type 应为 FSDP")
    if str(fsdp.get("fsdp_version", 1)) != "2":
        problems.append("fsdp_version 应为 2，省略时会使用 FSDP1")
    if not isinstance(fsdp.get("fsdp_reshard_after_forward", True), bool):
        problems.append("fsdp_reshard_after_forward 在 FSDP2 中只能是 true 或 false")
    if fsdp.get("fsdp_auto_wrap_policy") not in ("TRANSFORMER_BASED_WRAP", "SIZE_BASED_WRAP"):
        problems.append("fsdp_auto_wrap_policy 建议使用 TRANSFORMER_BASED_WRAP，否则不会按层分片")
    if fsdp.get("fsdp_state_dict_type", "SHARDED_STATE_DICT") not in ("SHARDED_STATE_DICT", "FULL_STATE_DICT"):
        problems.append("fsdp_state_dict_type 只能是 SHARDED_STATE_DICT 或 FULL_STATE_DICT")
    problems += [f"{key} 是 FSDP1 的选项，请删除" for key in OBSOLETE_KEYS if key in fsdp]
    return config, problems


def dry_run(args):
    config, problems = check_config(args.config_file)
    print(f"[配置] {args.config_file}")
    print(f"  进程数 {config.num_processes}，混合精度 {config.mixed_precision}")
    for key, value in config.fsdp_config.items():
        print(f"  {key}: {value}")
    print("[检查] " + ("通过" if not problems else "发现以下问题："))
    for problem in problems:
        print(f"  - {problem}")

    num_gpus = args.num_gpus or max(config.num_processes, 1)
    model = build_empty_model(args.model)
    frozen, trainable = count_parameters(model, args.use_lora, args.lora_r)
    print(f"\n[模型] {args.model}")
    print(f"  冻结参数 {frozen / 1e9:.3f} B，可训练参数 {trainable / 1e9:.3f} B")

    print(f"\n[显存] {num_gpus} 张卡，每张卡的固定占用（估算）")
    for name, size in plan_memory(frozen, trainable, num_gpus).items():
        # 留出 30% 给激活值、通信缓冲和框架开销
        verdict = "可以尝试" if size <= args.gpu_memory * 0.7 else "很可能不够"
        print(f"  {name:<18}{size:>9.2f} GiB   {args.gpu_memory:g} GiB 显卡：{verdict}")
    print(f"  FSDP2 还需临时聚合参数，约 {estimate_gather_buffer(model):.2f} GiB")
    print("  激活值取决于批次大小和序列长度，请以实际运行为准")

    command = f"accelerate launch --config_file {Path(args.config_file).name} --num_processes {num_gpus}"
    print(f"\n[启动命令]\n  {command} fsdp2_train.py --model {args.model}" + (" --use-lora" if args.use_lora else ""))


# ------------------------------------------------------------
# 二、数据：只对回答计算损失
# ------------------------------------------------------------
def load_rows(args):
    if args.data_file is None:
        columns = ("instruction", "output")
        return (
            Dataset.from_list([dict(zip(columns, row)) for row in TRAIN_ROWS]),
            Dataset.from_list([dict(zip(columns, row)) for row in EVAL_ROWS]),
        )
    dataset = load_dataset("json", data_files=args.data_file, split="train")
    splits = dataset.train_test_split(test_size=min(200, max(1, len(dataset) // 20)), seed=args.seed)
    return splits["train"], splits["test"]


def build_tokenize_function(tokenizer, max_length):
    def tokenize(example):
        question = "\n".join(part for part in (example["instruction"], example.get("input")) if part)
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
        )
        # 模板已经包含特殊标记，不要重复添加
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(example["output"] + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
        input_ids = (prompt_ids + answer_ids)[:max_length]
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": ([-100] * len(prompt_ids) + answer_ids)[:max_length],
        }

    return tokenize


# ------------------------------------------------------------
# 三、训练配置与模型
# ------------------------------------------------------------
def build_training_args(args, use_bf16, launched_with_fsdp):
    extra = {}
    if args.fsdp_via_args:
        # 不用 YAML，直接在 TrainingArguments 中开启 FSDP2。键名不带 fsdp_ 前缀也可以
        extra["fsdp"] = True
        extra["fsdp_config"] = {
            "version": 2,
            "reshard_after_forward": True,
            "auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
            "cpu_ram_efficient_loading": True,
            "state_dict_type": "SHARDED_STATE_DICT",
            "activation_checkpointing": args.activation_checkpointing,
        }
    elif not launched_with_fsdp and args.activation_checkpointing:
        # 单卡或 DDP：使用 Trainer 的激活检查点。
        # 使用 FSDP 时应由 FSDP 的配置负责，两边同时开启会报错
        extra["activation_checkpointing"] = True
        extra["activation_checkpointing_kwargs"] = {"use_reentrant": False}
    if args.save_steps > 0:
        extra.update(save_strategy="steps", save_steps=args.save_steps, save_total_limit=2)
    else:
        extra["save_strategy"] = "no"

    return TrainingArguments(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr or (1e-4 if args.use_lora else 2e-5),
        warmup_steps=0.1,  # v5 中小于 1 的值表示占总步数的比例
        lr_scheduler_type="cosine",
        bf16=use_bf16,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        prediction_loss_only=True,  # 评估时只保留损失，不收集体积庞大的 logits
        logging_steps=args.logging_steps,
        report_to="none",
        dataloader_pin_memory=torch.cuda.is_available(),
        seed=args.seed,
        **extra,
    )


def load_model(args, use_bf16, use_fsdp):
    # LoRA 的底座被冻结，用 bf16 即可；全量微调时，FSDP2 会自动把可训练参数转成 fp32 再更新。
    # 没有 FSDP 的全量微调需要自己用 fp32 加载，否则学习率很小时更新量会被舍入掉
    dtype = torch.bfloat16 if use_bf16 and (args.use_lora or use_fsdp) else torch.float32
    # 不要在这里传 device_map：参数放到哪张卡由 FSDP2 决定
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    if args.use_lora:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(
            model,
            LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_r * 2,
                target_modules="all-linear",  # 所有线性层，自动排除输出层
                task_type="CAUSAL_LM",
            ),
        )
    return model


def save_final_model(trainer, output_dir):
    """保存成 from_pretrained 能直接读取的格式。必须在所有进程上调用，因为聚合参数需要每张卡参与。"""
    if trainer.is_fsdp_enabled:
        # SHARDED_STATE_DICT 模式下 save_model 不会写出权重，保存前先切换到完整格式
        trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")
    trainer.save_model(str(output_dir))


# ------------------------------------------------------------
# 四、主流程
# ------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Trainer + FSDP2 微调示例")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct", help="Hub 模型名或本地模型目录")
    parser.add_argument("--data-file", default=None, help="JSON / JSONL 文件，包含 instruction、output 和可选的 input")
    parser.add_argument("--output-dir", default="./outputs/fsdp2_train")
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=2, help="每张卡的批次大小")
    parser.add_argument("--grad-accum", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--lr", type=float, default=None, help="默认：LoRA 为 1e-4，全量微调为 2e-5")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--eval-steps", type=int, default=20)
    parser.add_argument("--save-steps", type=int, default=20, help="保存检查点的间隔，0 表示不保存")
    parser.add_argument("--resume", action="store_true", help="从 output-dir 中最新的检查点继续训练")
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument(
        "--activation-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="激活检查点。用 accelerate 启动 FSDP 时，以 YAML 中的设置为准",
    )
    parser.add_argument("--fsdp-via-args", action="store_true", help="通过 TrainingArguments 开启 FSDP2，配合 torchrun")
    parser.add_argument("--seed", type=int, default=42)
    # 以下参数只用于 --dry-run
    parser.add_argument("--dry-run", action="store_true", help="只检查配置并估算显存，不下载权重，也不训练")
    parser.add_argument("--config-file", default=str(DEFAULT_CONFIG), help="要检查的 accelerate 配置文件")
    parser.add_argument("--num-gpus", type=int, default=None, help="按多少张卡估算，默认读取 YAML 中的 num_processes")
    parser.add_argument("--gpu-memory", type=float, default=24, help="每张卡的显存（GiB）")
    args = parser.parse_args()
    if args.num_gpus is not None and args.num_gpus < 1:
        parser.error("--num-gpus 需要是正整数")
    return args


def main():
    args = parse_args()
    if args.dry_run:
        dry_run(args)
        return

    # accelerate launch 会把 YAML 中的设置写入环境变量，Trainer 自动读取
    launched_with_fsdp = os.environ.get("ACCELERATE_USE_FSDP", "false").lower() == "true"
    if args.fsdp_via_args and launched_with_fsdp:
        raise SystemExit("YAML 已经开启 FSDP，请去掉 --fsdp-via-args，两种方式选一种即可")
    if args.fsdp_via_args and int(os.environ.get("WORLD_SIZE", 1)) < 2:
        raise SystemExit("--fsdp-via-args 需要多进程启动：torchrun --nproc-per-node=2 fsdp2_train.py --fsdp-via-args")
    use_fsdp = launched_with_fsdp or args.fsdp_via_args
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
    if use_fsdp and not use_bf16:
        raise SystemExit("本脚本的 FSDP2 训练需要支持 bf16 的 GPU。没有这样的环境时，请使用 --dry-run")

    set_seed(args.seed)
    # 先创建 TrainingArguments：它会初始化分布式环境，之后加载模型才能做到“只有 0 号进程读权重”
    training_args = build_training_args(args, use_bf16, launched_with_fsdp)
    if args.fsdp_via_args:
        from accelerate.utils import enable_fsdp_ram_efficient_loading

        enable_fsdp_ram_efficient_loading()  # 用 accelerate launch 启动时会自动设置

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    with training_args.main_process_first():  # 主进程先处理数据，其他进程直接读缓存
        train_dataset, eval_dataset = load_rows(args)
        tokenize = build_tokenize_function(tokenizer, args.max_length)
        train_dataset = train_dataset.map(tokenize, remove_columns=train_dataset.column_names)
        eval_dataset = eval_dataset.map(tokenize, remove_columns=eval_dataset.column_names)

    trainer = Trainer(
        model=load_model(args, use_bf16, use_fsdp),
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True),  # labels 自动用 -100 补齐
    )
    is_main = trainer.is_world_process_zero()
    if is_main:
        mode = "FSDP2" if use_fsdp else "未启用 FSDP2（单卡或 DDP）"
        print(f"[模式] {mode}，进程数 {training_args.world_size}")

    trainer.train(resume_from_checkpoint=True if args.resume else None)
    metrics = trainer.evaluate()  # 评估也要在所有进程上调用
    if is_main:
        print(f"[评估] eval_loss = {metrics['eval_loss']:.4f}")
    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / GIB
        print(f"[显存] 进程 {training_args.process_index} 的峰值：{peak:.2f} GiB")

    final_dir = Path(args.output_dir) / "final"
    save_final_model(trainer, final_dir)
    if is_main:
        print(f"[保存] {'LoRA 适配器' if args.use_lora else '完整模型'}：{final_dir}")


if __name__ == "__main__":
    main()
