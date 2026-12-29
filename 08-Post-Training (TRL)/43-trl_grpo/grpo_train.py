"""用 TRL 的 GRPOTrainer 训练推理能力（可独立运行）

默认使用内置的中文算术应用题，奖励由两部分组成：
    格式奖励：先在 <think>...</think> 中推理，再用“答案：数字”作答
    正确性奖励：最终答案与标准答案一致

用法示例：
    python grpo_train.py --test-rewards                # 只测试奖励函数，不联网，也不需要安装 trl
    python grpo_train.py --dry-run                     # 用随机初始化的微型模型跑 2 步，不下载权重
    python grpo_train.py --max-steps 5                 # 冒烟测试：确认真实模型能跑通
    python grpo_train.py                               # 默认：LoRA，训练 50 步
    python grpo_train.py --num-generations 4           # 减少每题的采样数，节省显存
    python grpo_train.py --no-use-lora --lr 1e-6       # 全量微调
    python grpo_train.py --data-file my_math.jsonl     # 自己的数据，需包含 question / answer
    accelerate launch grpo_train.py --use-vllm         # 用 vLLM 加速采样（需要 NVIDIA GPU）
"""

import argparse
import os
import random
import re
import statistics
import sys
from fractions import Fraction
from pathlib import Path

# torch、trl 等依赖在用到时才导入，这样 --test-rewards 只需要 Python 标准库

SYSTEM_PROMPT = (
    "你是一位数学老师。请先在 <think> 和 </think> 之间写出推理过程，"
    "再另起一行，用“答案：数字”的形式给出最终答案，不要写单位。\n"
    "例如：\n"
    "<think>原来有 3 个，又买了 2 个，3 + 2 = 5。</think>\n"
    "答案：5"
)

# 题目模板与对应的解法。答案由程序算出，因此一定正确
TEMPLATES = [
    ("小明有 {a} 颗糖，妈妈又给了他 {b} 颗，他分给同学 {c} 颗。小明现在有多少颗糖？",
     lambda a, b, c: a + b - c),
    ("一支钢笔 {a} 元，一本笔记本 {b} 元。买 {c} 支钢笔和 1 本笔记本，一共要多少元？",
     lambda a, b, c: a * c + b),
    ("书架有 {a} 层，每层放 {b} 本书，借走 {c} 本后，还剩多少本？",
     lambda a, b, c: a * b - c),
    ("工厂每天生产 {a} 台机器，先生产了 {b} 天，又生产了 {c} 天。一共生产了多少台？",
     lambda a, b, c: a * (b + c)),
    ("蛋糕店上午卖出 {a} 盒蛋挞，下午比上午多卖 {b} 盒，每盒有 {c} 个。全天一共卖出多少个蛋挞？",
     lambda a, b, c: (2 * a + b) * c),
    ("计算：{a} × {b} + {c} = ？",
     lambda a, b, c: a * b + c),
]
MAX_MINI_SIZE = 2000  # 模板能组合出的不同题目有限，避免一直凑不够


def log(message=""):
    """多卡训练时只让主进程打印，避免重复输出。"""
    if int(os.environ.get("RANK", 0)) == 0:
        print(message, flush=True)


# ------------------------------------------------------------
# 一、奖励函数：只依赖标准库，可以单独测试
# ------------------------------------------------------------
# “答案：”后面必须直接跟数字，并且该行不能再出现其他数字
# 支持负数、小数、分数、千分位，以及 **加粗**、$...$、\boxed{} 等常见写法
ANSWER_PATTERN = re.compile(
    r"答案[是为:：\s*$￥¥]*(?:\\boxed\{)?"
    r"(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?)"
    r"[^\d\n]*$",
    re.MULTILINE,
)
# 完整结构：以 <think> 开头，推理结束后只有一行答案
STRUCTURE_PATTERN = re.compile(r"\s*<think>(.+?)</think>[\s*]*答案[^\n]*\s*", re.DOTALL)
MIN_THINK_CHARS = 5  # 推理内容过短时，不给完整结构的分数


def _extract_text(completion):
    """取出回答的文本，同时兼容两种数据格式。

    标准格式：completion 就是字符串
    对话格式：completion 是消息列表，例如 [{"role": "assistant", "content": "..."}]
    """
    if isinstance(completion, str):
        return completion
    parts = []
    for message in completion:
        # 部分推理模型的分词器会把思考过程拆到单独的字段，这里还原成 <think> 标签
        thinking = message.get("reasoning_content") or message.get("thinking")
        if thinking:
            parts.append(f"<think>{thinking}</think>\n")
        parts.append(message.get("content") or "")
    return "".join(parts)


def _to_number(text):
    """转换为精确的分数，避免浮点误差。无法解析时返回 None。"""
    try:
        return Fraction(text.replace(",", ""))
    except (ValueError, ZeroDivisionError):
        return None


def extract_final_answer(text):
    """提取最终答案。没有答案，或给出多个不同的答案时，返回 None。"""
    if "<think>" in text and "</think>" not in text:
        return None  # 推理没有结束，不能把中间结果当成答案
    final_part = text.rsplit("</think>", 1)[-1]
    values = {_to_number(raw) for raw in ANSWER_PATTERN.findall(final_part)}
    return values.pop() if len(values) == 1 else None


def format_reward_func(completions, **kwargs):
    """格式奖励：四项各占 0.25 分。分级给分，让模型一开始就能拿到有差异的奖励。"""
    rewards = []
    for completion in completions:
        text = _extract_text(completion)
        match = STRUCTURE_PATTERN.fullmatch(text)
        has_open = text.count("<think>") == 1
        has_close = text.count("</think>") == 1
        has_answer = extract_final_answer(text) is not None
        is_complete = (
            has_open
            and has_close
            and has_answer
            and match is not None
            and len(match.group(1).strip()) >= MIN_THINK_CHARS
        )
        rewards.append(0.25 * (has_open + has_close + has_answer + is_complete))
    return rewards


def accuracy_reward_func(completions, answer, **kwargs):
    """正确性奖励：答对 1 分，答错 0 分。

    answer 来自数据集的同名列，训练器会自动传入。标准答案也可以使用 GSM8K 的写法（“解析 #### 72”）。
    标准答案无法解析时返回 None，表示这个奖励函数不对该样本评分。
    """
    rewards = []
    for completion, gold in zip(completions, answer, strict=True):
        gold_value = _to_number(str(gold).split("####")[-1].strip())
        if gold_value is None:
            rewards.append(None)
        else:
            rewards.append(1.0 if extract_final_answer(_extract_text(completion)) == gold_value else 0.0)
    return rewards


def group_advantages(rewards):
    """组内相对优势，与 GRPOTrainer 的默认算法（scale_rewards="group"）一致。"""
    mean, std = statistics.fmean(rewards), statistics.stdev(rewards)
    return [(reward - mean) / (std + 1e-4) for reward in rewards]


# ------------------------------------------------------------
# 二、奖励函数的单元测试
# ------------------------------------------------------------
# 每条依次为：说明、模型回答、标准答案、期望的格式分、期望的正确性分
REWARD_TEST_CASES = [
    ("格式完整且答对", "<think>12 + 5 = 17，17 - 4 = 13。</think>\n答案：13", "13", 1.0, 1.0),
    ("格式完整但答错", "<think>12 + 5 = 17，17 - 4 = 14。</think>\n答案：14", "13", 1.0, 0.0),
    ("答对但没有标签", "12 + 5 - 4 = 13\n答案：13", "13", 0.25, 1.0),
    ("推理被截断", "<think>12 + 5 = 17，17 - 4", "13", 0.25, 0.0),
    ("推理没有结束就写答案", "<think>12 + 5 - 4 = 13\n答案：13", "13", 0.25, 0.0),
    ("作弊：同时猜多个答案", "<think>不确定，多猜几个。</think>\n答案：12\n答案：13", "13", 0.5, 0.0),
    ("作弊：推理内容为空", "<think></think>\n答案：13", "13", 0.75, 1.0),
    ("标签前有多余内容", "好的。<think>12 + 5 - 4 = 13。</think>\n答案：13", "13", 0.75, 1.0),
    ("千分位、小数与单位", "<think>单价 617 元，617 × 2 = 1234。</think>\n答案：1,234.0 元", "1234", 1.0, 1.0),
    ("LaTeX 写法", "<think>3 + 4 = 7。</think>\n答案：$\\boxed{7}$", "7", 1.0, 1.0),
    ("GSM8K 风格的标准答案", "<think>3 + 4 = 7。</think>\n**答案：** 7", "3 + 4 = 7\n#### 7", 1.0, 1.0),
    ("标准答案无法解析时跳过", "<think>3 + 4 = 7。</think>\n答案：7", "无解", 1.0, None),
    ("空回答", "", "13", 0.0, 0.0),
]


def run_reward_tests():
    """每个用例都用标准格式和对话格式各测一遍，全部通过时返回 True。"""
    failed = 0
    for name, text, gold, want_format, want_accuracy in REWARD_TEST_CASES:
        results = [
            (format_reward_func([completion])[0], accuracy_reward_func([completion], answer=[gold])[0])
            for completion in (text, [{"role": "assistant", "content": text}])
        ]
        passed = all(result == (want_format, want_accuracy) for result in results)
        failed += not passed
        print(f"[{'通过' if passed else '失败'}] {name}：格式 {results[0][0]}，正确性 {results[0][1]}")
        if not passed:
            print(f"       期望 {(want_format, want_accuracy)}，标准格式得到 {results[0]}，对话格式得到 {results[1]}")

    mixed, equal = group_advantages([1.0, 0.3, 0.775, 0.075]), group_advantages([0.3] * 4)
    passed = abs(sum(mixed)) < 1e-6 and max(mixed) == mixed[0] and all(abs(value) < 1e-6 for value in equal)
    failed += not passed
    print(f"[{'通过' if passed else '失败'}] 组内优势：{[round(value, 2) for value in mixed]}，奖励全部相同时为 0")

    total = len(REWARD_TEST_CASES) + 1
    print(f"\n[完成] {total - failed} / {total} 项通过")
    return failed == 0


# ------------------------------------------------------------
# 三、数据：整理成 prompt + answer
# ------------------------------------------------------------
def to_example(question, answer):
    """prompt 使用对话格式，训练器会自动套用对话模板；answer 会原样传给奖励函数。"""
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        "answer": str(answer),
    }


def build_mini_datasets(train_size, eval_size, seed=42):
    """按模板生成互不重复的题目，返回训练集和验证集。"""
    from datasets import Dataset

    rng = random.Random(seed)
    problems = {}
    while len(problems) < train_size + eval_size:
        template, solve = rng.choice(TEMPLATES)
        a, b, c = rng.randint(6, 20), rng.randint(5, 12), rng.randint(2, 5)
        problems[template.format(a=a, b=b, c=c)] = solve(a, b, c)
    examples = [to_example(question, answer) for question, answer in problems.items()]
    return Dataset.from_list(examples[eval_size:]), Dataset.from_list(examples[:eval_size])


def load_data(args):
    if args.data_file is None:
        log("[数据] 使用内置的中文算术应用题")
        return build_mini_datasets(args.train_size, args.eval_size, args.seed)

    from datasets import Dataset, load_dataset

    log(f"[数据] 使用指定文件：{args.data_file}")
    raw = load_dataset("json", data_files=args.data_file, split="train")
    missing = {"question", "answer"} - set(raw.column_names)
    if missing:
        raise ValueError(f"数据缺少列：{sorted(missing)}，当前为：{raw.column_names}")
    if len(raw) < 2:
        raise ValueError("至少需要 2 条数据，才能划分训练集和验证集")
    dataset = Dataset.from_list([to_example(row["question"], row["answer"]) for row in raw])
    splits = dataset.train_test_split(test_size=min(args.eval_size, max(1, len(dataset) // 10)), seed=args.seed)
    return splits["train"], splits["test"]


# ------------------------------------------------------------
# 四、设备、模型与训练器
# ------------------------------------------------------------
def detect_device(force_cpu=False):
    import torch

    if force_cpu:
        return "cpu"
    if torch.cuda.is_available():
        return f"cuda:{os.environ.get('LOCAL_RANK', 0)}"  # 多卡训练时，每个进程使用自己的 GPU
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def choose_precision(device):
    """TRL 的配置默认开启 bf16，在不支持的设备上需要明确关闭。"""
    import torch

    if device.startswith("cuda"):
        use_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        return {"bf16": use_bf16, "fp16": not use_bf16}
    return {"bf16": False, "fp16": False}  # MPS / CPU 使用 float32，兼容性最好


def load_model(args):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    if not args.dry_run:
        return AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)

    # dry-run：沿用原模型的结构类型，但把尺寸缩到很小并随机初始化，因此不需要下载权重
    config = AutoConfig.from_pretrained(args.model)
    config.num_hidden_layers = 2
    config.hidden_size, config.intermediate_size = 64, 128
    config.num_attention_heads, config.num_key_value_heads = 4, 2
    if getattr(config, "layer_types", None):
        config.layer_types = config.layer_types[:2]
    return AutoModelForCausalLM.from_config(config, dtype=torch.float32)


def build_trainer(args, device, model, tokenizer, train_dataset):
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    config = GRPOConfig(
        output_dir=args.output_dir,
        # 采样：每道题生成 num_generations 个回答，组成一组
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=1.0,  # 需要随机性，同一组的回答才会有差异
        use_vllm=args.use_vllm,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory,
        # 奖励与约束
        reward_weights=args.reward_weights,
        beta=args.beta,  # KL 系数。TRL 默认为 0，此时不计算 KL
        # 训练：batch_size 的单位是“回答”而不是“题目”
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        warmup_steps=0.1,  # 小于 1 的值表示占总步数的比例
        # 旧名称是 gradient_checkpointing，Transformers 5.23 起改名
        activation_checkpointing=args.activation_checkpointing,
        **choose_precision(device),
        # 日志与保存
        logging_steps=args.logging_steps,
        log_completions=args.log_completions,
        save_strategy="no",  # 训练结束后统一保存；长时间训练建议改为 "steps"
        report_to="none",
        use_cpu=device == "cpu",
        dataloader_pin_memory=device.startswith("cuda"),
        seed=args.seed,
    )
    peft_config = None
    if args.use_lora:
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            target_modules="all-linear",  # 所有线性层，自动排除输出层 lm_head
            task_type="CAUSAL_LM",
        )
    return GRPOTrainer(
        model=model,
        reward_funcs=[format_reward_func, accuracy_reward_func],  # 顺序与 reward_weights 对应
        args=config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )


# ------------------------------------------------------------
# 五、评估与指标
# ------------------------------------------------------------
def evaluate(model, tokenizer, dataset, max_new_tokens, batch_size=8):
    """用贪心解码回答验证题，返回平均格式分、正确率和全部回答。"""
    import torch

    was_training = model.training
    model.eval()
    completions = []
    for start in range(0, len(dataset), batch_size):
        inputs = tokenizer.apply_chat_template(
            dataset[start : start + batch_size]["prompt"],
            add_generation_prompt=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        with torch.inference_mode():
            outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        completions += tokenizer.batch_decode(outputs[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    model.train(was_training)

    formats = format_reward_func(completions)
    accuracies = [score for score in accuracy_reward_func(completions, dataset["answer"]) if score is not None]
    accuracy = statistics.fmean(accuracies) if accuracies else float("nan")
    return statistics.fmean(formats), accuracy, completions


def print_metrics(log_history):
    """只挑出最值得关注的几列，完整日志在 trainer.state.log_history 中。"""
    columns = {
        "reward": "reward",
        "format": "rewards/format_reward_func/mean",
        "accuracy": "rewards/accuracy_reward_func/mean",
        "kl": "kl",
        "length": "completions/mean_length",
        "clipped": "completions/clipped_ratio",
        "zero_std": "frac_reward_zero_std",
    }
    log("\n[指标] reward 为加权总分，clipped 为被截断的比例，zero_std 为组内奖励全部相同的比例")
    log(" | ".join(["step ", *(f"{name:>8}" for name in columns)]))
    for entry in log_history:
        if "reward" not in entry:
            continue
        values = [entry.get(key) for key in columns.values()]
        cells = [f"{'-':>8}" if value is None else f"{float(value):>8.3f}" for value in values]
        log(" | ".join([f"{entry['step']:<5}", *cells]))


# ------------------------------------------------------------
# 六、主流程
# ------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="TRL GRPOTrainer 强化学习训练示例")
    parser.add_argument("--test-rewards", action="store_true", help="只运行奖励函数的单元测试，不联网，不下载模型")
    parser.add_argument("--dry-run", action="store_true", help="用随机初始化的微型模型在 CPU 上跑 2 步，不下载权重")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct", help="Hub 模型名或本地模型目录")
    parser.add_argument("--data-file", default=None, help="自定义 JSON / JSONL 文件，需包含 question、answer 列")
    parser.add_argument("--train-size", type=int, default=200, help="内置训练题的数量")
    parser.add_argument("--eval-size", type=int, default=20, help="验证题的数量")
    parser.add_argument("--num-generations", type=int, default=8, help="每道题采样的回答数，至少为 2")
    parser.add_argument("--max-completion-length", type=int, default=256, help="每个回答的最大 token 数")
    parser.add_argument("--batch-size", type=int, default=None, help="每张卡每次前向的回答数，默认等于 --num-generations")
    parser.add_argument("--grad-accum", type=int, default=2, help="梯度累积步数")
    parser.add_argument("--max-steps", type=int, default=50, help="参数更新步数")
    parser.add_argument("--lr", type=float, default=5e-6, help="学习率")
    parser.add_argument("--beta", type=float, default=0.01, help="KL 系数，越大越保守；0 表示不约束")
    parser.add_argument(
        "--reward-weights", type=float, nargs=2, default=[0.3, 0.7], metavar=("FORMAT", "ACCURACY"), help="两个奖励的权重"
    )
    parser.add_argument("--use-lora", action=argparse.BooleanOptionalAction, default=True, help="是否使用 LoRA")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument(
        "--activation-checkpointing", action=argparse.BooleanOptionalAction, default=True, help="用更多计算换取更低显存"
    )
    parser.add_argument("--use-vllm", action="store_true", help="用 vLLM 采样，需要 NVIDIA GPU 和 trl[vllm]")
    parser.add_argument("--vllm-gpu-memory", type=float, default=0.3, help="分配给 vLLM 的显存比例")
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--log-completions", action="store_true", help="定期打印并保存采样到的回答，打印需要安装 rich")
    parser.add_argument("--output-dir", default="./outputs/grpo_train")
    parser.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.dry_run:
        if args.use_vllm:
            parser.error("--dry-run 使用随机初始化的模型，不能与 --use-vllm 一起使用")
        args.num_generations, args.batch_size, args.grad_accum = 2, 2, 1
        args.max_steps, args.logging_steps, args.max_completion_length = 2, 1, 16
        args.train_size, args.eval_size = 8, 2
        if not args.use_lora:
            args.beta = 0.0  # 全量微调时 KL 需要另外加载参考模型，会触发权重下载
    if args.batch_size is None:
        args.batch_size = args.num_generations

    if args.num_generations < 2:
        parser.error("--num-generations 至少为 2，否则无法计算组内优势")
    if min(args.max_steps, args.batch_size, args.grad_accum, args.train_size, args.eval_size) < 1:
        parser.error("步数、批大小、梯度累积和数据量都需要是正整数")
    if args.data_file is None and args.train_size + args.eval_size > MAX_MINI_SIZE:
        parser.error(f"内置题目最多 {MAX_MINI_SIZE} 道，请减小 --train-size，或使用 --data-file")
    completions_per_step = args.batch_size * args.grad_accum * int(os.environ.get("WORLD_SIZE", 1))
    if completions_per_step % args.num_generations != 0:
        parser.error(
            f"每步的回答总数（batch-size × grad-accum × 进程数 = {completions_per_step}）"
            f"必须能被 --num-generations（{args.num_generations}）整除"
        )
    args.prompts_per_step = completions_per_step // args.num_generations
    return args


def main():
    args = parse_args()
    if args.test_rewards:
        sys.exit(0 if run_reward_tests() else 1)

    from transformers import AutoTokenizer, set_seed

    set_seed(args.seed)
    device = detect_device(args.cpu or args.dry_run)
    if args.use_vllm and not device.startswith("cuda"):
        sys.exit("[错误] --use-vllm 需要 NVIDIA GPU")
    log(f"[设备] {device} | 奖励权重：格式 {args.reward_weights[0]}，正确性 {args.reward_weights[1]} | beta = {args.beta}")

    # 1. 数据
    train_dataset, eval_dataset = load_data(args)
    log(f"[数据] 训练集 {len(train_dataset)} 题，验证集 {len(eval_dataset)} 题")
    if len(train_dataset) < args.prompts_per_step:
        sys.exit(f"[错误] 每步需要 {args.prompts_per_step} 道题，训练数据不足")

    # 2. 模型与训练器。批量生成时必须在左侧填充
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = load_model(args).to(device)
    before = None if args.dry_run else evaluate(model, tokenizer, eval_dataset, args.max_completion_length)
    trainer = build_trainer(args, device, model, tokenizer, train_dataset)
    total = sum(param.numel() for param in trainer.model.parameters())
    trainable = sum(param.numel() for param in trainer.model.parameters() if param.requires_grad)
    log(f"[模型] 可训练参数 {trainable:,} / {total:,}（{trainable / total:.2%}）")
    log(f"[训练] 每步 {args.prompts_per_step} 道题 × {args.num_generations} 个回答，共 {args.max_steps} 步")

    # 3. 训练
    trainer.train()
    print_metrics(trainer.state.log_history)
    if args.dry_run:
        log("\n[完成] 数据、配置与训练流程检查通过。模型是随机初始化的，以上数值没有参考意义")
        return

    # 4. 用没有训练过的题目对比训练前后
    after = evaluate(trainer.model, tokenizer, eval_dataset, args.max_completion_length)
    log(f"\n[评估] 格式分 {before[0]:.3f} → {after[0]:.3f} | 正确率 {before[1]:.1%} → {after[1]:.1%}")
    for index in range(min(2, len(eval_dataset))):
        row = eval_dataset[index]
        log(f"\n问题：{row['prompt'][-1]['content']}（标准答案：{row['answer']}）")
        log(f"--- 训练前\n{before[2][index]}\n--- 训练后\n{after[2][index]}")

    # 5. 保存：使用 LoRA 时只保存适配器，体积很小
    final_dir = Path(args.output_dir) / "final"
    trainer.save_model(str(final_dir))
    log(f"\n[保存] {'LoRA 适配器' if args.use_lora else '完整模型'}：{final_dir}")


if __name__ == "__main__":
    main()
