"""多卡推理：对比 device_map="auto"（按层切分）与张量并行 tp_plan="auto"（层内切分）

    python tp_inference.py --mode dry-run                          # 只看切分方案，CPU / Mac 可运行
    python tp_inference.py --mode auto                             # 单进程，按层分到多张卡
    python tp_inference.py --mode auto --max-memory "0=14GiB,1=14GiB,cpu=30GiB"
    torchrun --nproc-per-node=2 tp_inference.py --mode tp          # 每张卡一个进程，同时计算每一层
"""

import argparse
import math
import os
import re
import time
from collections import defaultdict

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

GIB = 1024**3
# TP 规则对应的切分维度。线性层的权重形状是 [输出, 输入]，没有列出的规则按不切分处理
SPLIT_DIM = {"colwise": 0, "colwise_gather_output": 0, "embedding_rowwise": 0, "rowwise": 1}


def parse_max_memory(text):
    """把 "0=14GiB,cpu=30GiB" 转成 {0: "14GiB", "cpu": "30GiB"}。GPU 编号必须是整数。"""
    if not text:
        return None
    pairs = (item.split("=") for item in text.split(","))
    return {int(key) if key.strip().isdigit() else key.strip(): value.strip() for key, value in pairs}


# ------------------------------------------------------------
# 一、dry-run：用没有权重的空模型预览两种切分方案
# ------------------------------------------------------------
def build_empty_model(model_name):
    config = AutoConfig.from_pretrained(model_name)
    with torch.device("meta"):  # 只有形状，不占内存
        return AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)


def preview_device_map(model, max_memory):
    """模拟 device_map="auto"：先让各卡尽量均衡，再按顺序逐层放置。"""
    from accelerate.utils import get_balanced_memory, infer_auto_device_map

    options = {"no_split_module_classes": list(model._no_split_modules or []), "dtype": torch.bfloat16}
    balanced = get_balanced_memory(model, max_memory=dict(max_memory), **options)
    return infer_auto_device_map(model, max_memory=balanced, **options)


def summarize_device_map(model, device_map):
    """统计每个设备分到的模块数和权重大小（GiB）。"""
    summary = defaultdict(lambda: [0, 0.0])
    for device in device_map.values():
        summary[device][0] += 1
    for name, param in model.named_parameters():
        while name and name not in device_map:  # 逐级向上查找所属模块
            name = name.rpartition(".")[0]
        summary[device_map.get(name, "未分配")][1] += param.numel() * param.element_size() / GIB
    return dict(summary)


def preview_tp_plan(model, tp_size):
    """根据模型自带的 TP 方案，计算切分后的形状。返回（规则列表，每张卡的权重 GiB）。"""
    rules, per_rank = {}, 0
    for name, param in model.named_parameters():
        module_name, _, kind = name.rpartition(".")
        pattern = re.sub(r"\.\d+(?=\.|$)", ".*", module_name)  # model.layers.3.mlp → model.layers.*.mlp
        style = model.tp_plan.get(pattern, "不切分")
        shape = list(param.shape)
        dim = SPLIT_DIM.get(style)
        if dim is not None and dim < param.ndim:
            shape[dim] = math.ceil(shape[dim] / tp_size)
        per_rank += math.prod(shape) * param.element_size()
        rules.setdefault(f"{pattern}.{kind}", (style, list(param.shape), shape))
    return rules, per_rank / GIB


def check_heads(config, tp_size):
    """注意力头不能从中间切开，因此头数要能被卡数整除。"""
    text_config = config.get_text_config()
    heads = {
        "注意力头数": text_config.num_attention_heads,
        "KV 头数": getattr(text_config, "num_key_value_heads", None) or text_config.num_attention_heads,
    }
    return [f"{name} {count} 不能被 {tp_size} 整除" for name, count in heads.items() if count % tp_size]


def run_dry(args):
    model = build_empty_model(args.model)
    total = sum(param.numel() * param.element_size() for param in model.parameters()) / GIB
    print(f"[模型] {args.model}，bf16 权重 {total:.2f} GiB")

    max_memory = parse_max_memory(args.max_memory) or {0: "14GiB", 1: "14GiB", "cpu": "30GiB"}
    print(f'\n[方案一] device_map="auto"，max_memory={max_memory}')
    device_map = preview_device_map(model, max_memory)
    for device, (count, size) in summarize_device_map(model, device_map).items():
        print(f"  设备 {device}：{count} 个模块，{size:.2f} GiB")

    print(f'\n[方案二] tp_plan="auto"，{args.tp_size} 张卡')
    rules, per_rank = preview_tp_plan(model, args.tp_size)
    for pattern, (style, before, after) in rules.items():
        print(f"  {pattern:<46}{style:<24}{before} → {after}")
    print(f"  每张卡约 {per_rank:.2f} GiB")
    problems = check_heads(model.config, args.tp_size)
    print("  头数检查：" + ("通过" if not problems else "；".join(problems) + "，请更换卡数"))


# ------------------------------------------------------------
# 二、真正的多卡推理
# ------------------------------------------------------------
@torch.inference_mode()
def generate_and_time(model, tokenizer, prompt, new_tokens):
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    model.generate(**inputs, max_new_tokens=8, do_sample=False)  # 预热
    start = time.perf_counter()
    # 固定生成长度，便于比较速度；TP 的各进程必须选出相同的 token，因此使用贪心解码
    outputs = model.generate(**inputs, min_new_tokens=new_tokens, max_new_tokens=new_tokens, do_sample=False)
    token_ids = outputs[0][inputs["input_ids"].shape[1] :].tolist()  # 转成列表会等待 GPU 完成计算
    seconds = time.perf_counter() - start
    return tokenizer.decode(token_ids, skip_special_tokens=True), len(token_ids) / seconds


def run_auto(args):
    """按层切分：一个进程管理所有 GPU，数据依次流过各张卡。"""
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory=parse_max_memory(args.max_memory),  # 不设置时使用全部可用显存
        offload_folder=args.offload_folder,  # 显存和内存都不够时，其余权重放到硬盘
    )
    print("[设备分布]")
    # 整个模型都在同一个设备上时，没有 hf_device_map 这个属性
    device_map = getattr(model, "hf_device_map", None) or {"": model.device}
    for device, (count, size) in summarize_device_map(model, device_map).items():
        print(f"  设备 {device}：{count} 个模块，{size:.2f} GiB")
    return model


def run_tp(args):
    """张量并行：每张卡一个进程，各自只读取并计算每一层的一部分。"""
    from transformers.distributed import DistributedConfig

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size < 2:
        raise SystemExit("张量并行需要多进程启动：torchrun --nproc-per-node=2 tp_inference.py --mode tp")
    problems = check_heads(AutoConfig.from_pretrained(args.model), world_size)
    if problems:
        raise SystemExit("；".join(problems) + "，请调整 --nproc-per-node")
    # 不能同时传 device_map：每个进程使用哪张卡由 torchrun 的 LOCAL_RANK 决定。
    # 旧写法 from_pretrained(..., tp_plan="auto") 效果相同，但已弃用
    return AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        distributed_config=DistributedConfig(tp_plan="auto"),
    )


def parse_args():
    parser = argparse.ArgumentParser(description="多卡推理：device_map 与张量并行")
    parser.add_argument("--mode", choices=["auto", "tp", "dry-run"], default="dry-run")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct", help="Hub 模型名或本地模型目录")
    parser.add_argument("--prompt", default="用三句话介绍张量并行。")
    parser.add_argument("--new-tokens", type=int, default=128)
    parser.add_argument("--max-memory", default=None, help='每个设备的上限，例如 "0=14GiB,1=14GiB,cpu=30GiB"')
    parser.add_argument("--offload-folder", default="./outputs/offload")
    parser.add_argument("--tp-size", type=int, default=2, help="dry-run 时按多少张卡预览张量并行")
    args = parser.parse_args()
    if args.tp_size < 1:
        parser.error("--tp-size 需要是正整数")
    return args


def main():
    args = parse_args()
    if args.mode == "dry-run":
        run_dry(args)
        return

    model = run_tp(args) if args.mode == "tp" else run_auto(args)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    text, speed = generate_and_time(model, tokenizer, args.prompt, args.new_tokens)
    # TP 的每个进程都会得到相同的结果，只让 0 号进程打印
    if int(os.environ.get("RANK", 0)) == 0:
        print(f"[回答] {text}\n[速度] {speed:.1f} tokens/s")
    if torch.cuda.is_available():
        devices = [torch.cuda.current_device()] if args.mode == "tp" else range(torch.cuda.device_count())
        for index in devices:
            print(f"[显存] GPU {index} 峰值 {torch.cuda.max_memory_allocated(index) / GIB:.2f} GiB")
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
