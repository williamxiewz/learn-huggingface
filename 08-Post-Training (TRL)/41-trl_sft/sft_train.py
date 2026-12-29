"""用 TRL 的 SFTTrainer 做监督微调（可独立运行）

默认使用内置的迷你中文多轮对话：训练一个虚构书店“青禾书店”的客服“小禾”。

用法示例：
    python sft_train.py --dry-run                      # 只检查数据与配置，不下载模型权重
    python sft_train.py --max-steps 5                  # 冒烟测试：确认流程能跑通
    python sft_train.py                                # 默认：LoRA，训练 40 步
    python sft_train.py --packing --max-length 512     # 开启序列打包
    python sft_train.py --no-use-lora --lr 2e-5        # 全量微调
    python sft_train.py --dataset alpaca --max-steps 500 --eval-steps 100
    python sft_train.py --data-file my_data.jsonl      # 自己的数据
"""

import argparse
from pathlib import Path

import torch
from datasets import Dataset, load_dataset
from peft import AutoPeftModelForCausalLM, LoraConfig
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer

# 仓库 16 章自带的数据，按脚本位置推算相对路径
ALPACA_DIR = Path(__file__).resolve().parents[2] / "02-NLP Tasks/16-generative_chatbot/alpaca_data_zh"

SYSTEM_PROMPT = "你是青禾书店的客服小禾。"

# 每段对话按“用户、客服、用户、客服……”的顺序排列。书店信息均为虚构
TRAIN_DIALOGS = [
    ["你好，你是谁？", "您好，我是青禾书店的客服小禾，很高兴为您服务 📚",
     "你们几点开门？", "小禾告诉您：书店每天 10:00 开门，21:30 关门 📚"],
    ["您怎么称呼？", "您好，我是青禾书店的客服小禾 📚",
     "你能帮我做什么？", "小禾告诉您：营业时间、会员、退换、邮寄等问题都可以问我 📚"],
    ["你叫什么？", "您好，我是青禾书店的客服小禾 📚",
     "你是真人吗？", "小禾告诉您：我是书店的智能客服，不是真人 📚"],
    ["今天营业到几点？", "小禾告诉您：书店每天营业到 21:30 📚",
     "周末也一样吗？", "小禾告诉您：周末也一样，都是 10:00 到 21:30 📚"],
    ["怎么办会员？", "小禾告诉您：到一楼收银台就能办理，年费 39 元 📚",
     "会员有什么好处？", "小禾告诉您：会员买书打九折，还能免费参加读书会 📚"],
    ["会员年费多少钱？", "小禾告诉您：会员年费是 39 元 📚",
     "买书能打几折？", "小禾告诉您：会员买书打九折 📚"],
    ["我想办一张会员卡。", "小禾告诉您：欢迎，会员年费 39 元，到一楼收银台办理 📚",
     "一年一共要交多少？", "小禾告诉您：一年 39 元，没有其他费用 📚"],
    ["会员贵不贵？", "小禾告诉您：不贵，会员年费只要 39 元 📚",
     "在哪里办？", "小禾告诉您：在一楼收银台办理 📚"],
    ["书买错了可以退吗？", "小禾告诉您：7 天内、未拆封的书可以凭小票退换 📚",
     "拆开了还能退吗？", "小禾告诉您：拆封后只有存在质量问题才能退换 📚"],
    ["退书需要带什么？", "小禾告诉您：请带上小票和未拆封的书，7 天内都可以办理 📚",
     "超过 7 天呢？", "小禾告诉您：超过 7 天就不能退换了，请您谅解 📚"],
    ["书店在哪里？", "小禾告诉您：书店在梧桐路 18 号 📚",
     "坐地铁怎么去？", "小禾告诉您：乘地铁 3 号线到梧桐路站，从 B 口出来就到 📚"],
    ["你们的地址是什么？", "小禾告诉您：地址是梧桐路 18 号，地铁 3 号线可以直达 📚",
     "从哪个出口出来？", "小禾告诉您：从梧桐路站 B 口出来就到 📚"],
    ["店里有咖啡吗？", "小禾告诉您：有的，咖啡区在二楼 📚",
     "拿铁多少钱？", "小禾告诉您：拿铁 22 元一杯 📚"],
    ["咖啡区在几楼？", "小禾告诉您：咖啡区在二楼 📚",
     "可以带书上去看吗？", "小禾告诉您：可以，请注意不要弄脏书 📚"],
    ["有适合孩子看的书吗？", "小禾告诉您：有的，儿童区在一楼东侧 📚",
     "孩子可以坐着看吗？", "小禾告诉您：可以，儿童区准备了小桌椅 📚"],
    ["读书会什么时候举办？", "小禾告诉您：读书会在每周六下午 3 点举办 📚",
     "要收费吗？", "小禾告诉您：会员免费，非会员每次 15 元 📚"],
    ["我想参加读书会。", "小禾告诉您：欢迎，每周六下午 3 点在二楼开始 📚",
     "需要提前报名吗？", "小禾告诉您：需要，请提前一天到店里或打电话报名 📚"],
    ["可以寄到外地吗？", "小禾告诉您：可以，买书满 99 元包邮 📚",
     "不满 99 元呢？", "小禾告诉您：不满 99 元收取 8 元邮费 📚"],
    ["邮费怎么算？", "小禾告诉您：满 99 元包邮，不满则收取 8 元 📚",
     "多久能收到？", "小禾告诉您：一般 3 天左右送达 📚"],
    ["店里没有我要的书怎么办？", "小禾告诉您：可以登记书名，小禾帮您订货 📚",
     "要等多久？", "小禾告诉您：一般 5 天左右到货，到了会通知您 📚"],
]

# 验证集换一种问法，用来观察模型是否只记住了原句
EVAL_DIALOGS = [
    ["请问你叫什么名字？", "您好，我是青禾书店的客服小禾，很高兴为您服务 📚",
     "晚上最晚几点关门？", "小禾告诉您：书店每天 21:30 关门 📚"],
    ["办一张会员卡要花多少钱？", "小禾告诉您：会员年费是 39 元 📚",
     "办了之后买书便宜多少？", "小禾告诉您：会员买书打九折 📚"],
    ["想喝杯咖啡，去几楼？", "小禾告诉您：咖啡区在二楼 📚",
     "一杯拿铁什么价？", "小禾告诉您：拿铁 22 元一杯 📚"],
    ["买多少钱的书可以包邮？", "小禾告诉您：满 99 元包邮 📚",
     "大概几天能到？", "小禾告诉您：一般 3 天左右送达 📚"],
]

# 训练前后各问一遍，对比效果
TEST_QUESTIONS = ["你叫什么名字？", "办会员要多少钱？", "请问你们店的营业时间？"]
GENERAL_QUESTIONS = ["保持健康的三个提示。", "用一句话解释什么是光合作用。"]


# ------------------------------------------------------------
# 一、数据：统一整理成 prompt-completion 或 messages 格式
# ------------------------------------------------------------
def dialog_to_messages(turns):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for index, text in enumerate(turns):
        messages.append({"role": "assistant" if index % 2 else "user", "content": text})
    return messages


def split_by_turn(messages):
    """把一段多轮对话拆成多条 prompt-completion 样本，让每一轮回答都参与训练。"""
    return [
        {"prompt": messages[:index], "completion": [message]}
        for index, message in enumerate(messages)
        if message["role"] == "assistant"
    ]


def alpaca_to_prompt_completion(example):
    question = "\n".join(part for part in (example["instruction"], example["input"]) if part)
    return {
        "prompt": [{"role": "user", "content": question}],
        "completion": [{"role": "assistant", "content": example["output"]}],
    }


def build_mini_dataset():
    def convert(dialogs):
        return Dataset.from_list([row for turns in dialogs for row in split_by_turn(dialog_to_messages(turns))])

    return convert(TRAIN_DIALOGS), convert(EVAL_DIALOGS)


def load_data(args):
    """返回训练集、验证集，以及推理时使用的 system 提示（没有则为 None）。"""
    if args.data_file is not None:
        # 用户明确指定了文件，读取失败应直接报错，不能悄悄换成别的数据
        print(f"[数据] 使用指定文件：{args.data_file}")
        dataset = load_dataset("json", data_files=args.data_file, split="train")
    elif args.dataset == "alpaca" and ALPACA_DIR.exists():
        print("[数据] 使用仓库自带的 alpaca_data_zh")
        # 读入内存，避免 datasets 把缓存文件写进第 16 章的数据目录
        dataset = Dataset.load_from_disk(str(ALPACA_DIR), keep_in_memory=True)
        dataset = dataset.map(alpaca_to_prompt_completion, remove_columns=dataset.column_names)
    else:
        if args.dataset == "alpaca":
            print("[数据] 没有找到 alpaca_data_zh，改用内置的迷你数据集")
        else:
            print("[数据] 使用内置的迷你数据集")
        return *build_mini_dataset(), SYSTEM_PROMPT

    if len(dataset) < 2:
        raise ValueError("至少需要 2 条数据，才能划分训练集和验证集")
    dataset = dataset.shuffle(seed=args.seed)
    if args.max_samples is not None:
        dataset = dataset.select(range(min(max(args.max_samples, 2), len(dataset))))
    splits = dataset.train_test_split(test_size=min(200, max(1, len(dataset) // 20)), seed=args.seed)
    return splits["train"], splits["test"], None


def choose_loss_options(dataset):
    """按数据格式选择损失范围，尽量只对回答计算损失。"""
    columns = dataset.column_names
    if "prompt" in columns and "completion" in columns:
        return {"completion_only_loss": True}
    if "messages" in columns:
        # messages 格式不能用 completion_only_loss：它不会报错，但也不起作用
        return {"assistant_only_loss": True}
    if "text" in columns:
        return {}  # 纯文本没有角色信息，只能对全部 token 计算损失
    raise ValueError(f"数据需要包含 messages、prompt + completion 或 text 列，当前为：{columns}")


# ------------------------------------------------------------
# 二、设备与训练配置
# ------------------------------------------------------------
def detect_device(force_cpu=False):
    if force_cpu:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def choose_precision(device):
    """SFTConfig 默认开启 bf16，在不支持的设备上需要明确关闭。"""
    if device == "cuda":
        use_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        return {"bf16": use_bf16, "fp16": not use_bf16}
    return {"bf16": False, "fp16": False}  # MPS / CPU 使用 float32，兼容性最好


def build_config(args, device, loss_options):
    # 传入模型名时，TRL 按这里的参数加载模型
    model_init_kwargs = {"dtype": args.dtype}
    if args.attn_implementation:
        model_init_kwargs["attn_implementation"] = args.attn_implementation

    return SFTConfig(
        output_dir=args.output_dir,
        # 数据
        max_length=args.max_length,
        packing=args.packing,
        eval_packing=False,  # 验证集不打包，开关 packing 时 eval_loss 才方便比较
        dataset_num_proc=args.num_proc,
        **loss_options,
        # 训练
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=0.1,  # v5 中小于 1 的值表示占总步数的比例
        lr_scheduler_type="cosine",
        model_init_kwargs=None if args.dry_run else model_init_kwargs,
        **choose_precision(device),
        # 评估、日志与保存
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        logging_steps=args.logging_steps,
        save_strategy="no",  # 训练结束后统一保存；长时间训练建议改为 "steps"
        report_to="none",
        use_cpu=device == "cpu",
        dataloader_pin_memory=device == "cuda",
        seed=args.seed,
    )


# ------------------------------------------------------------
# 三、检查与推理
# ------------------------------------------------------------
class DryRunTrainer(SFTTrainer):
    """模型只有结构、没有权重（meta 设备），因此跳过移动到计算设备的步骤。"""

    def _move_model_to_device(self, *_):
        pass


def build_empty_model(model_name):
    config = AutoConfig.from_pretrained(model_name)
    with torch.device("meta"):
        return AutoModelForCausalLM.from_config(config)


def report_dataset(trainer, tokenizer):
    """打印处理后的第一条样本。训练前务必确认“计算损失”的部分就是想让模型学会的内容。"""
    dataset = trainer.train_dataset
    total = sum(len(ids) for ids in dataset["input_ids"])
    trained = sum(sum(label != -100 for label in labels) for labels in dataset["labels"])
    print(f"[检查] 处理后共 {len(dataset)} 行，{total} 个 token，其中 {trained} 个计算损失（{trained / total:.0%}）")
    if "seq_lengths" in dataset.column_names:
        lengths = dataset["seq_lengths"][:]
        capacity = len(dataset) * trainer.args.max_length
        print(f"[检查] 打包：{sum(map(len, lengths))} 条样本装入 {len(dataset)} 行，填充率 {total / capacity:.0%}")

    row = dataset[0]
    length = row["seq_lengths"][0] if "seq_lengths" in row else len(row["input_ids"])
    ids, labels = row["input_ids"][:length], row["labels"][:length]
    print("[检查] 第一条样本的完整输入：\n" + tokenizer.decode(ids))
    print("[检查] 其中计算损失的部分：\n" + tokenizer.decode([label for label in labels if label != -100]))


@torch.inference_mode()
def generate_replies(model, tokenizer, questions, system_prompt=None):
    was_training = model.training
    model.eval()
    replies = []
    for question in questions:
        messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
        messages.append({"role": "user", "content": question})
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(model.device)
        outputs = model.generate(**inputs, max_new_tokens=80, do_sample=False)
        replies.append(tokenizer.decode(outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip())
    model.train(was_training)
    return replies


# ------------------------------------------------------------
# 四、主流程
# ------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="TRL SFTTrainer 监督微调示例")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct", help="Hub 模型名或本地模型目录")
    parser.add_argument("--dataset", choices=["mini", "alpaca"], default="mini", help="内置迷你数据或仓库自带的 Alpaca")
    parser.add_argument("--data-file", default=None, help="自定义 JSON / JSONL 文件，优先于 --dataset")
    parser.add_argument("--max-samples", type=int, default=None, help="最多使用多少条数据（对内置数据无效）")
    parser.add_argument("--max-steps", type=int, default=40, help="参数更新步数；设为 -1 时改用 --epochs")
    parser.add_argument("--epochs", type=float, default=3, help="训练轮数，仅在 --max-steps -1 时生效")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--lr", type=float, default=1e-4, help="学习率；全量微调建议改为 2e-5 左右")
    parser.add_argument("--max-length", type=int, default=512, help="单行最大 token 数；打包时也是每行的容量")
    parser.add_argument("--packing", action="store_true", help="开启序列打包")
    parser.add_argument("--use-lora", action=argparse.BooleanOptionalAction, default=True, help="是否使用 LoRA")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "auto"], default="float32", help="模型权重的精度")
    parser.add_argument("--attn-implementation", default=None, help="例如 sdpa、flash_attention_2")
    parser.add_argument("--num-proc", type=int, default=None, help="数据预处理的进程数")
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--eval-steps", type=int, default=10)
    parser.add_argument("--output-dir", default="./outputs/sft_train")
    parser.add_argument("--merge", action="store_true", help="训练后把 LoRA 合并进基座模型，另存一份")
    parser.add_argument("--dry-run", action="store_true", help="只检查数据与配置，不下载权重，也不训练")
    parser.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_steps == 0 or args.max_steps < -1:
        parser.error("--max-steps 需要是正整数或 -1")
    if args.merge and not args.use_lora:
        parser.error("--merge 只能与 LoRA 一起使用")
    return args


def main():
    args = parse_args()
    set_seed(args.seed)
    # dry-run 不做计算，固定按 CPU 处理
    device = detect_device(args.cpu or args.dry_run)
    print(f"[设备] {device}")

    # 1. 数据：不需要手动套用对话模板，也不需要手动分词
    train_dataset, eval_dataset, system_prompt = load_data(args)
    print(f"[数据] 训练集 {len(train_dataset)} 条，验证集 {len(eval_dataset)} 条")

    # 2. LoRA 配置：直接交给 SFTTrainer，不必自己调用 get_peft_model
    peft_config = None
    if args.use_lora:
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            target_modules="all-linear",  # 所有线性层，自动排除输出层 lm_head
            task_type="CAUSAL_LM",
        )

    # 3. 训练器
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    trainer_cls = DryRunTrainer if args.dry_run else SFTTrainer
    trainer = trainer_cls(
        model=build_empty_model(args.model) if args.dry_run else args.model,
        args=build_config(args, device, choose_loss_options(train_dataset)),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    report_dataset(trainer, tokenizer)
    total = sum(param.numel() for param in trainer.model.parameters())
    trainable = sum(param.numel() for param in trainer.model.parameters() if param.requires_grad)
    print(f"[模型] 可训练参数 {trainable:,} / {total:,}（{trainable / total:.2%}）")
    if args.dry_run:
        print("[完成] 数据与配置检查通过，未进行训练")
        return

    # 4. 训练，并对比训练前后的回答
    questions = TEST_QUESTIONS if system_prompt else GENERAL_QUESTIONS
    before = generate_replies(trainer.model, tokenizer, questions, system_prompt)
    trainer.train()
    print(f"[评估] eval_loss = {trainer.evaluate()['eval_loss']:.4f}")
    after = generate_replies(trainer.model, tokenizer, questions, system_prompt)
    for question, old, new in zip(questions, before, after):
        print(f"\n问题：{question}\n  训练前：{old}\n  训练后：{new}")

    # 5. 保存：使用 LoRA 时只保存适配器，体积很小
    final_dir = Path(args.output_dir) / "final"
    trainer.save_model(str(final_dir))
    print(f"\n[保存] {'LoRA 适配器' if args.use_lora else '完整模型'}：{final_dir}")
    if args.merge:
        merged_dir = Path(args.output_dir) / "merged"
        merged = AutoPeftModelForCausalLM.from_pretrained(str(final_dir), dtype="auto").merge_and_unload()
        merged.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))
        print(f"[保存] 合并后的模型：{merged_dir}")


if __name__ == "__main__":
    main()
