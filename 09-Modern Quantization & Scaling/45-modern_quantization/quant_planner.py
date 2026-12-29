"""量化规划工具：估算显存，并推荐量化方案（只依赖标准库，不需要 GPU，也不需要安装 torch）

功能：
    1. 估算 FP32 / BF16 / FP8 / INT8 / NF4 / 2-bit 下的权重、KV Cache 与 LoRA/QLoRA 训练显存
    2. 根据硬件和目标推荐量化方案，并打印可以直接使用的 from_pretrained(...) 代码

用法示例：
    python quant_planner.py                                             # 默认：7B，cuda-ampere，推理
    python quant_planner.py --model-size 14b --hardware cuda-hopper --context 32768
    python quant_planner.py --model-size 7b --goal qlora --vram 24      # 24GB 显存能否微调 7B
    python quant_planner.py --params 32 --vram 24                       # 任意参数量（单位：十亿）
    python quant_planner.py --config config.json                        # 读取 HF 模型的 config.json，最准确

估算只适用于普通的稠密 Transformer，不适用于 MoE 和 MLA 等特殊结构。
结果用于判断“大概放不放得下”，实际占用以运行时的测量为准。
"""

import argparse
import json
import math
import unicodedata
from dataclasses import dataclass, replace

GB = 1024**3
PLACEHOLDER_ID = "your-name/your-model"

# 每个被量化的参数占多少字节，包含缩放系数等附加信息
BYTES_PER_PARAM = {
    "FP32": 4.0,
    "BF16": 2.0,
    "FP8": 1.0,
    "INT8": 1.0,
    "NF4": 0.516,  # 4 bit + 双重量化后的缩放系数（约 0.127 bit）；其他 4-bit 方案也很接近
    "2-bit": 0.3125,  # 2 bit + 每 64 个参数一组的缩放系数和零点（约 0.5 bit）
}
UNQUANTIZED = ("FP32", "BF16")

HARDWARE = {
    "cuda-hopper": "NVIDIA Hopper 及更新（H100 / H200 等），原生支持 FP8",
    "cuda-ampere": "NVIDIA Ampere（A100 / RTX 30 系列等），支持 BF16，不支持 FP8",
    "mps": "Apple Silicon（M 系列芯片）",
    "cpu": "仅 CPU",
}


# ------------------------------------------------------------
# 一、模型结构
# ------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    name: str
    repo_id: str
    layers: int
    hidden: int
    intermediate: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    tied: bool  # 词嵌入与 lm_head 是否共享权重
    params_override: float | None = None  # 用户直接指定的参数量

    @property
    def linear_shapes(self):
        """一层中所有线性层的 (输入维度, 输出维度)。"""
        q_out = self.heads * self.head_dim
        kv_out = self.kv_heads * self.head_dim
        return [
            (self.hidden, q_out),  # q_proj
            (self.hidden, kv_out),  # k_proj
            (self.hidden, kv_out),  # v_proj
            (q_out, self.hidden),  # o_proj
            (self.hidden, self.intermediate),  # gate_proj
            (self.hidden, self.intermediate),  # up_proj
            (self.intermediate, self.hidden),  # down_proj
        ]

    @property
    def total_params(self):
        if self.params_override is not None:
            return self.params_override
        embedding = self.vocab * self.hidden * (1 if self.tied else 2)
        return embedding + self.layers * sum(a * b for a, b in self.linear_shapes)

    @property
    def embedding_params(self):
        """词嵌入与 lm_head 的参数量，默认不会被量化。"""
        embedding = self.vocab * self.hidden * (1 if self.tied else 2)
        return min(embedding, self.total_params * 0.5)  # 防止极小的自定义模型出现负数

    def lora_params(self, rank):
        """对所有线性层（不含 lm_head）添加 LoRA 时的参数量。"""
        return self.layers * rank * sum(a + b for a, b in self.linear_shapes)


PRESETS = {
    "0.6b": ModelSpec("Qwen3-0.6B", "Qwen/Qwen3-0.6B", 28, 1024, 3072, 16, 8, 128, 151936, True),
    "7b": ModelSpec("Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct", 28, 3584, 18944, 28, 4, 128, 152064, False),
    "14b": ModelSpec("Qwen3-14B", "Qwen/Qwen3-14B", 40, 5120, 17408, 40, 8, 128, 151936, False),
    "70b": ModelSpec(
        "Llama-3.3-70B", "meta-llama/Llama-3.3-70B-Instruct", 80, 8192, 28672, 64, 8, 128, 128256, False
    ),
}


def spec_from_params(billions):
    """只知道参数量时，从规模最接近的预设等比例推算结构，KV Cache 的误差会大一些。"""
    target = billions * 1e9
    base = min(PRESETS.values(), key=lambda spec: abs(math.log(target / spec.total_params)))
    # 参数量约正比于 层数 × 隐藏维度²，所以各维度按立方根缩放
    factor = (target / base.total_params) ** (1 / 3)
    heads = max(1, round(base.heads * factor))
    return replace(
        base,
        name=f"{billions:g}B（按 {base.name} 的结构推算）",
        repo_id=PLACEHOLDER_ID,
        layers=max(1, round(base.layers * factor)),
        hidden=max(64, round(base.hidden * factor / 64) * 64),
        intermediate=max(64, round(base.intermediate * factor / 64) * 64),
        heads=heads,
        kv_heads=min(base.kv_heads, heads),
        params_override=target,
    )


def spec_from_config(path):
    """从 HF 模型的 config.json 读取真实结构。"""
    try:
        with open(path, encoding="utf-8") as file:
            config = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"无法读取 {path}：{error}")

    model_type = config.get("model_type", "自定义模型")
    config = config.get("text_config") or config  # 多模态模型的语言部分放在 text_config 中
    moe_keys = ("num_experts", "num_local_experts", "n_routed_experts")
    if any(config.get(key) for key in moe_keys):
        raise SystemExit("这是 MoE 模型，本工具只支持稠密模型的结构估算")
    try:
        heads = config["num_attention_heads"]
        return ModelSpec(
            name=f"{model_type}（来自 config.json）",
            repo_id=PLACEHOLDER_ID,
            layers=config["num_hidden_layers"],
            hidden=config["hidden_size"],
            intermediate=config["intermediate_size"],
            heads=heads,
            kv_heads=config.get("num_key_value_heads") or heads,
            head_dim=config.get("head_dim") or config["hidden_size"] // heads,
            vocab=config["vocab_size"],
            tied=config.get("tie_word_embeddings", False),
        )
    except KeyError as error:
        raise SystemExit(f"config.json 中缺少 {error}，请改用 --params 指定参数量")


# ------------------------------------------------------------
# 二、显存估算
# ------------------------------------------------------------
def weight_bytes(spec, precision, float_bytes=2):
    """量化只作用于线性层；词嵌入和 lm_head 保持浮点格式，每个参数占 float_bytes 字节。"""
    per_param = BYTES_PER_PARAM[precision]
    if precision in UNQUANTIZED:
        return spec.total_params * per_param
    quantized_params = spec.total_params - spec.embedding_params
    return spec.embedding_params * float_bytes + quantized_params * per_param


def kv_cache_bytes(spec, context, batch_size, bytes_per_value=2):
    # 开头的 2 代表 Key 和 Value 各一份
    return 2 * spec.layers * spec.kv_heads * spec.head_dim * context * batch_size * bytes_per_value


def training_bytes(spec, precision, seq_len, batch_size, rank):
    """粗略估算 LoRA / QLoRA 训练显存，假设开启梯度检查点并使用 AdamW。"""
    tokens = seq_len * batch_size
    # prepare_model_for_kbit_training 会把没有量化的参数转成 float32，因此词嵌入每个参数占 4 字节
    base = weight_bytes(spec, precision, float_bytes=4)
    # LoRA 参数以 float32 训练：权重 4 + 梯度 4 + AdamW 两份动量 8 = 16 字节
    lora = spec.lora_params(rank) * 16
    # 激活值 = 每层的检查点 + 反向传播时重新计算的一层
    checkpoints = spec.layers * tokens * spec.hidden * 2
    one_layer = tokens * (6 * spec.hidden + 3 * spec.intermediate) * 4
    # logits 与它的梯度，float32
    logits = tokens * spec.vocab * 8
    return base + lora + checkpoints + one_layer + logits


def with_overhead(size):
    """运行余量：框架与 CUDA 上下文约 0.5GB，再加 5% 的碎片和临时张量（经验值）。"""
    return size * 1.05 + 0.5 * GB


def estimate(spec, args):
    """返回 {精度: {weights, cache, inference, training}}，单位为 GB。"""
    # 推荐方案在 CPU 上使用 float32，在其他设备上使用半精度
    float_bytes = 4 if args.hardware == "cpu" else 2
    results = {}
    for precision in BYTES_PER_PARAM:
        value_bytes = {"FP32": 4, "BF16": 2}.get(precision, float_bytes)
        weights = weight_bytes(spec, precision, float_bytes)
        cache = kv_cache_bytes(spec, args.context, args.batch_size, value_bytes)
        training = training_bytes(spec, precision, args.train_seq_len, args.train_batch_size, args.lora_rank)
        results[precision] = {
            "weights": weights / GB,
            "cache": cache / GB,
            "inference": with_overhead(weights + cache) / GB,
            "training": with_overhead(training) / GB,
        }
    return results


# ------------------------------------------------------------
# 三、方案推荐
# ------------------------------------------------------------
@dataclass
class Plan:
    method: str
    precision: str  # 对应估算表中的哪一行
    install: str
    code: str
    reasons: list
    alternatives: list


def build_code(
    model_id, *, config=None, config_class=None, imports=(), dtype="torch.bfloat16", device_map='"auto"', tail=""
):
    """拼出可以直接运行的加载代码。"""
    names = ["AutoModelForCausalLM", "AutoTokenizer"] + ([config_class] if config_class else [])
    lines = ["import torch", *imports, f"from transformers import {', '.join(names)}", "", f'model_id = "{model_id}"']
    if config:
        lines.append(f"quantization_config = {config}")
    lines += [
        "",
        "tokenizer = AutoTokenizer.from_pretrained(model_id)",
        "model = AutoModelForCausalLM.from_pretrained(",
        "    model_id,",
        f"    dtype={dtype},",
        f"    device_map={device_map},",
    ]
    if config:
        lines.append("    quantization_config=quantization_config,")
    lines.append(")")
    if tail:
        lines += ["", tail]
    return "\n".join(lines)


def plan_fp8(model_id):
    return Plan(
        method="FineGrainedFP8Config（FP8）",
        precision="FP8",
        install='pip install -U accelerate "transformers[kernels]"',
        code=build_code(model_id, config="FineGrainedFP8Config()", config_class="FineGrainedFP8Config"),
        reasons=["Hopper 有原生 FP8 计算单元，速度快，精度损失通常很小", "加载时直接量化，不需要校准数据"],
        alternatives=[
            "Hub 上名称带 -FP8 的预量化模型：直接 from_pretrained，下载量也更小",
            "FbgemmFp8Config：需要安装 fbgemm-gpu，并且显卡计算能力不低于 9.0",
        ],
    )


def plan_torchao_int4(model_id):
    config = 'TorchAoConfig(\n    Int4WeightOnlyConfig(group_size=128, int4_packing_format="tile_packed_to_4d")\n)'
    return Plan(
        method="TorchAoConfig + Int4WeightOnlyConfig（INT4）",
        precision="NF4",
        install="pip install -U accelerate torchao",
        code=build_code(
            model_id,
            config=config,
            config_class="TorchAoConfig",
            imports=["from torchao.quantization import Int4WeightOnlyConfig"],
        ),
        reasons=["权重约为半精度的 1/4，不需要校准数据", "支持 torch.compile，适合追求推理速度的场景"],
        alternatives=[
            "AWQ / GPTQ 预量化模型：经过校准，4-bit 精度通常更好，需要安装 gptqmodel",
            "BitsAndBytesConfig(load_in_4bit=True)：兼容性最好，但推理通常较慢",
        ],
    )


def plan_torchao_int8(model_id, on_cpu):
    return Plan(
        method="TorchAoConfig + Int8WeightOnlyConfig（INT8）",
        precision="INT8",
        install="pip install -U accelerate torchao",
        code=build_code(
            model_id,
            config="TorchAoConfig(Int8WeightOnlyConfig())",
            config_class="TorchAoConfig",
            imports=["from torchao.quantization import Int8WeightOnlyConfig"],
            dtype="torch.float32" if on_cpu else "torch.bfloat16",
            device_map='"cpu"' if on_cpu else '"auto"',
        ),
        reasons=["8-bit 的精度损失比 4-bit 小，不需要校准数据"]
        + (["torchao 支持 CPU，不依赖 CUDA"] if on_cpu else ["显存足够时，优先选择精度更高的 8-bit"]),
        alternatives=[
            "GGUF + llama.cpp / Ollama：专为 CPU 优化，只需要对话、不需要 PyTorch 时更合适"
            if on_cpu
            else "TorchAoConfig + Int4WeightOnlyConfig：更省显存，速度通常也更快"
        ],
    )


def plan_metal(model_id, bits):
    return Plan(
        method=f"MetalConfig（{bits}-bit）",
        precision="NF4" if bits == 4 else "INT8",
        install='pip install -U accelerate "transformers[kernels]"',
        code=build_code(
            model_id,
            config=f"MetalConfig(bits={bits}, group_size=64)",
            config_class="MetalConfig",
            dtype="torch.float16",
            device_map='"mps"',
        ),
        reasons=["专为 Apple Silicon 设计，使用 Metal 内核直接计算量化权重", "加载时直接量化，不需要校准数据"],
        alternatives=[
            "GGUF + llama.cpp / Ollama：生态最成熟。用 Transformers 加载时，多数架构会还原为浮点权重，不省内存",
            "QuantoConfig：纯 PyTorch 实现，兼容性好，但在 Transformers 中不能保存",
        ],
    )


def plan_qlora(model_id, rank):
    config = (
        "BitsAndBytesConfig(\n"
        "    load_in_4bit=True,\n"
        '    bnb_4bit_quant_type="nf4",\n'
        "    bnb_4bit_use_double_quant=True,\n"
        "    bnb_4bit_compute_dtype=torch.bfloat16,\n"
        ")"
    )
    return Plan(
        method="BitsAndBytesConfig（NF4 + QLoRA）",
        precision="NF4",
        install="pip install -U accelerate bitsandbytes peft",
        code=build_code(
            model_id,
            config=config,
            config_class="BitsAndBytesConfig",
            imports=["from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training"],
            device_map='{"": 0}',
            tail="model = prepare_model_for_kbit_training(model)\n" + lora_code(rank),
        ),
        reasons=["QLoRA 的标准方案，与 PEFT、TRL 配合最成熟", "训练后可以用 model.dequantize() 还原，便于合并 LoRA"],
        alternatives=["TRL 的 SFTTrainer：传入 peft_config 即可，不用手动调用 get_peft_model，见第 41 章"],
    )


def plan_plain_lora(model_id, hardware, rank):
    return Plan(
        method="不量化，使用 BF16 + 普通 LoRA",
        precision="BF16",
        install="pip install -U accelerate peft",
        code=build_code(
            model_id,
            imports=["from peft import LoraConfig, get_peft_model"],
            device_map=f'"{hardware}"',
            tail=lora_code(rank),
        ),
        reasons=["QLoRA 依赖的 bitsandbytes 主要面向 CUDA，在此硬件上不推荐", "小模型直接用半精度 LoRA，流程更简单"],
        alternatives=["模型超过 1B 时，建议租用一张 NVIDIA 显卡做 QLoRA，再把合并后的模型拿回本地使用"],
    )


def lora_code(rank):
    return (
        f'lora_config = LoraConfig(r={rank}, lora_alpha={rank * 2}, target_modules="all-linear", task_type="CAUSAL_LM")\n'
        "model = get_peft_model(model, lora_config)\n"
        "model.print_trainable_parameters()"
    )


def recommend(estimates, args, model_id):
    """返回推荐方案。提供 --vram 时，选择放得下的方案中精度最高的一个。"""
    if args.goal == "qlora":
        if args.hardware.startswith("cuda"):
            return plan_qlora(model_id, args.lora_rank)
        return plan_plain_lora(model_id, args.hardware, args.lora_rank)

    # 候选方案按精度从高到低排列，第二项为没有提供 --vram 时的默认选择
    candidates, default = {
        "cuda-hopper": ([plan_fp8(model_id), plan_torchao_int4(model_id)], 0),
        "cuda-ampere": ([plan_torchao_int8(model_id, on_cpu=False), plan_torchao_int4(model_id)], 1),
        "mps": ([plan_metal(model_id, 8), plan_metal(model_id, 4)], 1),
        "cpu": ([plan_torchao_int8(model_id, on_cpu=True)], 0),
    }[args.hardware]
    if args.vram is None:
        return candidates[default]
    fitting = [plan for plan in candidates if estimates[plan.precision]["inference"] <= args.vram]
    return fitting[0] if fitting else candidates[-1]


# ------------------------------------------------------------
# 四、输出
# ------------------------------------------------------------
def pad(text, width, right=False):
    """按终端显示宽度补空格，一个中文字符占两列。"""
    text = str(text)
    shown = sum(2 if unicodedata.east_asian_width(char) in "WF" else 1 for char in text)
    spaces = " " * max(0, width - shown)
    return spaces + text if right else text + spaces


def print_estimates(spec, estimates, args):
    print(f"模型      {spec.name}，{spec.total_params / 1e9:.2f}B 参数，{spec.layers} 层，{spec.kv_heads} 个 KV 头")
    print(f"硬件      {args.hardware}：{HARDWARE[args.hardware]}")
    print(f"推理设置  上下文 {args.context} token，batch {args.batch_size}")
    print(f"训练设置  序列 {args.train_seq_len} token，batch {args.train_batch_size}，LoRA rank {args.lora_rank}\n")

    columns = [("精度", 8), ("权重", 10), ("KV Cache", 10), ("推理合计", 10), ("LoRA训练合计", 14)]
    if args.vram is not None:
        columns.append((f"{args.vram:g}GB 能否放下", 20))
    print("".join(pad(title, width, right=index > 0) for index, (title, width) in enumerate(columns)))
    print("-" * sum(width for _, width in columns))
    for precision, row in estimates.items():
        cells = [precision] + [f"{row[key]:.2f}" for key in ("weights", "cache", "inference", "training")]
        if args.vram is not None:
            needed = row["training" if args.goal == "qlora" else "inference"]
            cells.append("可以" if needed <= args.vram else "不够")
        print("".join(pad(cell, width, right=i > 0) for i, (cell, (_, width)) in enumerate(zip(cells, columns))))
    print("\n单位 GB（1024³ 字节）。合计已包含运行余量；词嵌入和 lm_head 按不量化计算。")


def print_plan(plan, estimates, args):
    key = "training" if args.goal == "qlora" else "inference"
    needed = estimates[plan.precision][key]
    print("\n" + "=" * 72)
    print(f"推荐方案  {plan.method}")
    print(f"预计占用  约 {needed:.1f} GB（{'训练' if key == 'training' else '推理'}）")
    for reason in plan.reasons:
        print(f"  - {reason}")

    if args.vram is not None:
        if needed > args.vram:
            advice = "减小训练序列长度或 batch" if key == "training" else "缩短上下文、使用多张显卡"
            print(f"\n[注意] 预计超过 {args.vram:g}GB，可以换更小的模型，或者{advice}。")
        elif plan.precision != "BF16" and estimates["BF16"][key] <= args.vram:
            print(f"\n[提示] BF16 也放得下（约 {estimates['BF16'][key]:.1f} GB），追求精度时可以不量化。")

    print(f"\n安装依赖\n  {plan.install}")
    print("\n加载代码\n" + "-" * 72)
    print(plan.code)
    print("-" * 72)
    print("\n其他选择")
    for item in plan.alternatives:
        print(f"  - {item}")


def parse_args():
    parser = argparse.ArgumentParser(description="估算大模型显存，并推荐 Hugging Face 量化方案")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model-size", choices=list(PRESETS), default="7b", help="使用内置的模型结构")
    source.add_argument("--params", type=float, metavar="B", help="任意参数量，单位为十亿，例如 32 表示 32B")
    source.add_argument("--config", metavar="PATH", help="HF 模型的 config.json，按真实结构计算")
    parser.add_argument("--model-id", help="写入代码的 Hub 模型名，默认与所选模型对应")
    parser.add_argument("--hardware", choices=list(HARDWARE), default="cuda-ampere", help="目标硬件")
    parser.add_argument("--goal", choices=["inference", "qlora"], default="inference", help="推理，或 QLoRA 微调")
    parser.add_argument("--vram", type=float, metavar="GB", help="可用显存（MPS 为统一内存，CPU 为内存）")
    parser.add_argument("--context", type=int, default=8192, help="推理的上下文长度（提示词 + 生成）")
    parser.add_argument("--batch-size", type=int, default=1, help="推理的并发数")
    parser.add_argument("--train-seq-len", type=int, default=2048, help="训练的序列长度")
    parser.add_argument("--train-batch-size", type=int, default=1, help="训练的 batch 大小")
    parser.add_argument("--lora-rank", type=int, default=16, help="LoRA 的秩")
    args = parser.parse_args()

    integers = (args.context, args.batch_size, args.train_seq_len, args.train_batch_size, args.lora_rank)
    if min(integers) < 1:
        parser.error("长度、batch 和 rank 都必须大于等于 1")
    if any(value is not None and value <= 0 for value in (args.params, args.vram)):
        parser.error("--params 和 --vram 必须大于 0")
    return args


def main():
    args = parse_args()
    if args.config:
        spec = spec_from_config(args.config)
    elif args.params:
        spec = spec_from_params(args.params)
    else:
        spec = PRESETS[args.model_size]

    estimates = estimate(spec, args)
    print_estimates(spec, estimates, args)
    print_plan(recommend(estimates, args, args.model_id or spec.repo_id), estimates, args)


if __name__ == "__main__":
    main()
