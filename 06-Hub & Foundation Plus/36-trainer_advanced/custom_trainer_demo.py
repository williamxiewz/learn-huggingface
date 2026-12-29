"""Trainer 高级定制：WeightedLossTrainer + 自定义 TrainerCallback（可独立运行）

任务：在“好评多、差评少”的不平衡中文评论上做二分类，重点提升少数类（差评）的识别效果。

用法示例：
    python custom_trainer_demo.py                          # 默认：加权交叉熵，训练 3 个 epoch
    python custom_trainer_demo.py --max-steps 20           # 只跑 20 步，快速检查流程
    python custom_trainer_demo.py --loss focal --gamma 2   # 换成 Focal Loss
    python custom_trainer_demo.py --use-trackio            # 用 Trackio 记录实验
"""

import argparse
import itertools
import random
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from datasets import Dataset
from huggingface_hub import hf_hub_download
from sklearn.metrics import classification_report, f1_score, recall_score
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BertForSequenceClassification,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

LABEL_NAMES = ["差评", "好评"]
HUB_DATASET_CSV = "hf://datasets/dirtycomputer/ChnSentiCorp_htl_all/ChnSentiCorp_htl_all.csv"
# 仓库 07 章自带的同一份数据，按脚本位置推算相对路径
LOCAL_DATASET_CSV = Path(__file__).resolve().parents[2] / "01-Getting Started/07-trainer/ChnSentiCorp_htl_all.csv"

# hfl/rbt3 只提供旧格式的 pytorch_model.bin，新版 PyTorch 的安全模式（weights_only=True）会拒绝加载。
# pickle 文件可能夹带恶意代码，所以只对“来源可信 + 固定提交”的模型放行，其他模型仍走默认的安全加载。
TRUSTED_LEGACY_MODELS = {"hfl/rbt3": "0aa0527ff4170f29e1dfd3eb6ef60dc67e1bf75c"}


# ------------------------------------------------------------
# 一、数据：加载评论，并构造不平衡的训练集与验证集
# ------------------------------------------------------------
def build_synthetic_reviews():
    """离线兜底：用模板拼出一份小数据集，只用于跑通流程，指标没有参考意义。"""
    subjects = ["房间", "早餐", "前台服务", "卫生间", "床铺", "隔音", "空调", "网络", "地理位置", "停车场"]
    opinions = {
        1: ["非常不错", "让人满意", "超出预期", "干净舒适", "值得推荐", "比想象中好", "很贴心", "体验很棒"],
        0: ["非常糟糕", "让人失望", "低于预期", "又脏又旧", "不推荐", "比想象中差", "很敷衍", "体验很差"],
    }
    prefixes = ["", "这次入住，", "出差住了两晚，", "带家人来玩，", "总的来说，", "说实话，"]
    endings = ["。", "，价格也还可以。", "，周边比较热闹。"]
    rows = [
        {"review": f"{prefix}{subject}{opinion}{ending}", "label": label}
        for label, words in opinions.items()
        for prefix, subject, opinion, ending in itertools.product(prefixes, subjects, words, endings)
    ]
    return pd.DataFrame(rows)


def load_reviews(data_file=None, synthetic=False):
    """依次尝试：指定文件 → 仓库自带 CSV → Hub → 合成数据。"""
    if synthetic:
        print("[数据] 使用合成数据")
        return build_synthetic_reviews()
    if data_file is not None:
        # 用户明确指定了文件，读取失败应直接报错，不能悄悄换成别的数据
        print(f"[数据] 使用指定文件：{data_file}")
        frame = pd.read_csv(data_file)
    elif LOCAL_DATASET_CSV.exists():
        print("[数据] 使用仓库自带的 ChnSentiCorp")
        frame = pd.read_csv(LOCAL_DATASET_CSV)
    else:
        try:
            print("[数据] 从 Hub 下载 ChnSentiCorp")
            frame = pd.read_csv(HUB_DATASET_CSV)
        except Exception as error:  # 网络或镜像问题的类型很多，这里统一兜底
            print(f"[数据] 下载失败（{type(error).__name__}），改用合成数据")
            return build_synthetic_reviews()
    # 去掉空评论和重复评论，避免同一条评论同时出现在训练集和验证集
    return frame.dropna(subset=["review"]).drop_duplicates(subset=["review"])


def make_imbalanced_splits(frame, ratio=10, max_train_major=2000, max_eval_major=1000, seed=42):
    """按 好评:差评 = ratio:1 抽样，返回互不重叠的训练集与验证集。"""
    rng = random.Random(seed)
    reviews = {label: frame.loc[frame["label"] == label, "review"].tolist() for label in (0, 1)}
    for items in reviews.values():
        rng.shuffle(items)

    train_major = min(max_train_major, int(len(reviews[1]) * 0.7))
    eval_major = min(max_eval_major, len(reviews[1]) - train_major)
    sizes = {1: (train_major, eval_major), 0: (train_major // ratio, eval_major // ratio)}

    train_rows, eval_rows = [], []
    for label, (n_train, n_eval) in sizes.items():
        if min(n_train, n_eval) == 0 or len(reviews[label]) < n_train + n_eval:
            raise ValueError(f"“{LABEL_NAMES[label]}”样本不足，请调整数据或 --ratio")
        train_rows += [{"review": text, "label": label} for text in reviews[label][:n_train]]
        eval_rows += [{"review": text, "label": label} for text in reviews[label][n_train : n_train + n_eval]]
    rng.shuffle(train_rows)
    return Dataset.from_list(train_rows), Dataset.from_list(eval_rows)


def compute_class_weights(labels, num_labels=2):
    """balanced 权重：总数 / (类别数 × 该类样本数)，样本越少权重越大。"""
    counts = torch.bincount(torch.tensor(labels), minlength=num_labels)
    return counts.sum() / (num_labels * counts.float())


def compute_metrics(eval_pred):
    """不平衡任务不要只看 accuracy：全部预测成多数类也能拿到约 91%。"""
    logits, labels = eval_pred
    predictions = logits.argmax(axis=-1)
    return {
        "accuracy": float((predictions == labels).mean()),
        "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
        "minority_recall": recall_score(labels, predictions, pos_label=0, zero_division=0),
    }


# ------------------------------------------------------------
# 二、继承 Trainer：改变“怎么算损失”和“怎么建优化器”
# ------------------------------------------------------------
class WeightedLossTrainer(Trainer):
    """支持类别加权交叉熵 / Focal Loss，并为主干和分类头设置不同学习率。"""

    def __init__(self, *args, class_weights=None, focal_gamma=0.0, head_learning_rate=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        self.focal_gamma = focal_gamma  # 0 表示普通交叉熵，大于 0 表示 Focal Loss
        self.head_learning_rate = head_learning_rate

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        # 不把 labels 传给模型，避免模型内部再算一次默认损失
        outputs = model(**{name: value for name, value in inputs.items() if name != "labels"})
        logits = outputs.logits.float()

        # 先保留每条样本的损失，最后再统一决定除以多少
        loss = F.cross_entropy(logits, labels, reduction="none")
        if self.focal_gamma > 0:
            # exp(-交叉熵) 就是模型给正确类别的概率 p_t；p_t 越高越“简单”，权重越小
            loss = (1 - torch.exp(-loss)) ** self.focal_gamma * loss
        if self.class_weights is not None:
            loss = loss * self.class_weights.to(loss.device)[labels]

        if num_items_in_batch is None:
            # 没有总数时返回小批次平均，Trainer 会再除以梯度累积步数
            loss = loss.mean()
        else:
            # num_items_in_batch 是一次参数更新用到的全部样本数（含梯度累积的所有小批次）
            loss = loss.sum() / num_items_in_batch
            if self.args.average_tokens_across_devices:
                # DDP 会对各进程的梯度取平均，而这里的分母已经是全局总数，需要乘回进程数
                loss = loss * self.accelerator.num_processes
        return (loss, outputs) if return_outputs else loss

    def create_optimizer(self, model=None):
        if self.optimizer is not None:
            return self.optimizer
        opt_model = self.model if model is None else model
        decay_names = set(self.get_decay_parameter_names(opt_model))  # 不含 bias 和 LayerNorm
        backbone_prefix = self.model.base_model_prefix  # BERT 类模型是 "bert"
        learning_rates = {
            "backbone": self.args.learning_rate,
            "head": self.head_learning_rate or self.args.learning_rate,
        }

        groups = {}
        for name, param in opt_model.named_parameters():
            if not param.requires_grad:
                continue
            part = "backbone" if backbone_prefix in name.split(".") else "head"
            use_decay = name in decay_names
            group = groups.setdefault(
                (part, use_decay),
                {
                    "params": [],
                    "lr": learning_rates[part],
                    "weight_decay": self.args.weight_decay if use_decay else 0.0,
                    "group_name": part,  # 自定义字段，供回调识别参数组
                },
            )
            group["params"].append(param)

        # 沿用 TrainingArguments 里选择的优化器（默认 AdamW）；参数组中的 lr 优先于全局 lr
        optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args, opt_model)
        self.optimizer = optimizer_cls(list(groups.values()), **optimizer_kwargs)
        return self.optimizer


# ------------------------------------------------------------
# 三、TrainerCallback：不改训练计算，只观察状态、发出控制信号
# ------------------------------------------------------------
class EpochMonitorCallback(TrainerCallback):
    """记录各组学习率与梯度范数、汇总每次评估，并在指标达标时提前结束训练。"""

    def __init__(self, metric_name="eval_macro_f1", target=None, use_trackio=False):
        self.metric_name = metric_name
        self.target = target
        self.use_trackio = use_trackio
        self.history = []
        self.in_training = False

    def on_train_begin(self, args, state, control, **kwargs):
        self.history, self.latest_loss, self.monitor = [], None, {}
        self.in_training = True
        self.train_start = time.perf_counter()
        print(f"[监控] 开始训练，共 {state.max_steps} 步")

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.epoch_start = time.perf_counter()

    def on_pre_optimizer_step(self, args, state, control, optimizer=None, **kwargs):
        # 此时梯度已裁剪、尚未更新；global_step 还没加 1。只在即将写日志的那一步计算，节省开销
        if (state.global_step + 1) % state.logging_steps != 0:
            return
        self.monitor = {}
        for part in ("backbone", "head"):
            groups = [group for group in optimizer.param_groups if group.get("group_name") == part]
            grads = [p.grad for group in groups for p in group["params"] if p.grad is not None]
            if grads:
                self.monitor[f"monitor/lr_{part}"] = groups[0]["lr"]
                self.monitor[f"monitor/grad_norm_{part}"] = torch.nn.utils.get_total_norm(grads).item()

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == 1:
            control.should_log = True  # 无论 logging_steps 多大，都记录第 1 步，方便尽早发现异常

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.latest_loss = logs["loss"]
            if self.use_trackio and self.monitor and state.is_world_process_zero:
                import trackio

                trackio.log({**self.monitor, "train/global_step": state.global_step})
                self.monitor = {}

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        # 训练前后手动调用 trainer.evaluate() 也会触发本事件，这里只处理训练过程中的评估
        if not self.in_training or self.metric_name not in (metrics or {}):
            return
        value = metrics[self.metric_name]
        self.history.append(
            {
                "epoch": round(state.epoch, 2),
                "step": state.global_step,
                "train_loss": self.latest_loss,
                "eval_loss": metrics.get("eval_loss"),
                self.metric_name: value,
                "seconds": round(time.perf_counter() - self.epoch_start, 1),
            }
        )
        if state.is_world_process_zero:
            print(f"[监控] epoch {state.epoch:.2f} | {self.metric_name} = {value:.4f}")
        if self.target is not None and value >= self.target:
            print(f"[监控] 已达到目标 {self.target}，提前结束训练")
            control.should_training_stop = True

    def on_train_end(self, args, state, control, **kwargs):
        self.in_training = False
        print(f"[监控] 训练结束：{state.global_step} 步，用时 {time.perf_counter() - self.train_start:.1f} 秒")


# ------------------------------------------------------------
# 四、主流程
# ------------------------------------------------------------
def load_tokenizer_and_model(model_name):
    label_config = {
        "num_labels": len(LABEL_NAMES),
        "id2label": dict(enumerate(LABEL_NAMES)),
        "label2id": {name: index for index, name in enumerate(LABEL_NAMES)},
    }
    revision = TRUSTED_LEGACY_MODELS.get(model_name)
    if revision is None:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        return tokenizer, AutoModelForSequenceClassification.from_pretrained(model_name, **label_config)

    # 旧格式权重：自己读取固定提交的文件，再通过 state_dict 交给 from_pretrained（rbt3 是 BERT 结构）
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    config = AutoConfig.from_pretrained(model_name, revision=revision, **label_config)
    weights_path = hf_hub_download(model_name, "pytorch_model.bin", revision=revision)
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
    model = BertForSequenceClassification.from_pretrained(None, config=config, state_dict=state_dict)
    return tokenizer, model


def detect_device(force_cpu=False):
    if force_cpu:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_args():
    parser = argparse.ArgumentParser(description="Trainer 高级定制示例")
    parser.add_argument("--model-name", default="hfl/rbt3", help="Hub 模型名或本地模型目录")
    parser.add_argument("--epochs", type=float, default=3, help="训练轮数")
    parser.add_argument("--max-steps", type=int, default=-1, help="最大更新步数，大于 0 时覆盖 --epochs")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-5, help="主干学习率")
    parser.add_argument("--head-lr", type=float, default=3e-4, help="分类头学习率")
    parser.add_argument("--loss", choices=["weighted", "focal", "ce"], default="weighted")
    parser.add_argument("--gamma", type=float, default=2.0, help="Focal Loss 的 gamma")
    parser.add_argument("--ratio", type=int, default=10, help="好评与差评的数量比")
    parser.add_argument("--patience", type=int, default=2, help="连续多少次评估没有提升就停止")
    parser.add_argument("--target-f1", type=float, default=None, help="验证集 macro F1 达标后停止")
    parser.add_argument("--data-file", default=None, help="自定义 CSV，需包含 review 和 label（0/1）两列")
    parser.add_argument("--synthetic", action="store_true", help="使用合成数据（无需下载数据集）")
    parser.add_argument("--use-trackio", action="store_true", help="用 Trackio 记录实验（默认只保存在本机）")
    parser.add_argument("--output-dir", default="./checkpoints/custom_trainer_demo")
    parser.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = detect_device(args.cpu)
    print(f"[设备] {device}")

    # 1. 数据
    train_raw, eval_raw = make_imbalanced_splits(
        load_reviews(args.data_file, args.synthetic), ratio=args.ratio, seed=args.seed
    )
    class_weights = compute_class_weights(train_raw["label"][:])
    print(f"[数据] 训练集 {len(train_raw)} 条，验证集 {len(eval_raw)} 条")
    print("[数据] 类别权重：" + "，".join(f"{n}={w:.2f}" for n, w in zip(LABEL_NAMES, class_weights.tolist())))

    # 2. 分词器与模型
    tokenizer, model = load_tokenizer_and_model(args.model_name)

    def tokenize(batch):
        encoded = tokenizer(batch["review"], max_length=args.max_length, truncation=True)
        encoded["labels"] = batch["label"]
        return encoded

    train_dataset = train_raw.map(tokenize, batched=True, remove_columns=train_raw.column_names)
    eval_dataset = eval_raw.map(tokenize, batched=True, remove_columns=eval_raw.column_names)

    # 3. 训练参数
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_steps=0.1,  # v5 中小于 1 的值表示占总步数的比例
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        save_only_model=True,  # 不保存优化器状态，节省磁盘；代价是不能断点续训
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        use_cpu=device == "cpu",
        dataloader_pin_memory=device == "cuda",
        report_to="trackio" if args.use_trackio else "none",
        project="learn-hf-trainer-advanced",
        run_name=f"{args.loss}-{time.strftime('%m%d-%H%M%S')}",
        seed=args.seed,
    )

    # 4. Trainer 与回调
    monitor = EpochMonitorCallback(target=args.target_f1, use_trackio=args.use_trackio)
    trainer = WeightedLossTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        class_weights=None if args.loss == "ce" else class_weights,
        focal_gamma=args.gamma if args.loss == "focal" else 0.0,
        head_learning_rate=args.head_lr,
        callbacks=[monitor, EarlyStoppingCallback(early_stopping_patience=args.patience)],
    )
    trainer.train()

    # 5. 查看结果（load_best_model_at_end=True，此时已是验证集上最好的模型）
    prediction = trainer.predict(eval_dataset)
    print("\n[结果] 每次评估的记录")
    print(pd.DataFrame(monitor.history).to_string(index=False))
    print("\n[结果] 验证集分类报告")
    print(
        classification_report(
            prediction.label_ids,
            prediction.predictions.argmax(axis=-1),
            target_names=LABEL_NAMES,
            digits=4,
            zero_division=0,
        )
    )

    if args.use_trackio:
        import trackio

        # 训练结束后的 predict() 会重新打开同一个 run，需要手动收尾
        trackio.finish()
        print("查看面板：trackio show --project learn-hf-trainer-advanced")


if __name__ == "__main__":
    main()
