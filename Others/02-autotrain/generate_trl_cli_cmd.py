"""TRL 命令生成器：检查 YAML 配置，并打印可以直接复制的训练命令

只依赖标准库，不联网，不需要安装 trl，也不会启动训练。需要 Python 3.10 及以上。

用法示例：
    python generate_trl_cli_cmd.py --preset sft-lora                     # 内置预设，默认面向支持 bf16 的 NVIDIA GPU
    python generate_trl_cli_cmd.py --preset dpo-lora --device mps        # Apple Silicon
    python generate_trl_cli_cmd.py --config sft_cli_config.yaml --validate   # 只检查，有错误时退出码为 1
    python generate_trl_cli_cmd.py --config sft_cli_config.yaml --device cpu --set max_steps=5
    python generate_trl_cli_cmd.py --preset grpo-lora --nproc 2          # 多卡
    python generate_trl_cli_cmd.py --config sft_cli_config.yaml --launcher jobs --flavor a10g-small
    python generate_trl_cli_cmd.py --preset dpo-lora --write-yaml dpo_cli_config.yaml

参数表按 trl 1.21.0 与 transformers 5.27.1 的源码整理。换用其他版本时，以 `trl sft --help` 为准。
"""

import argparse
import difflib
import json
import re
import shlex
from dataclasses import dataclass
from pathlib import Path

TRL_VERSION = "1.21.0"
METHODS = ("sft", "dpo", "grpo")


# ------------------------------------------------------------
# 一、参数表：参数名 -> 类型
# ------------------------------------------------------------
def make_fields(**groups):
    return {name: kind for kind, names in groups.items() for name in names.split()}


# list 必须写成列表；str_or_list 写成单个字符串也可以
COMMON_FIELDS = make_fields(
    str="""
        dataset_name dataset_config dataset_train_split dataset_test_split
        model_name_or_path model_revision dtype attn_implementation lora_task_type
        bnb_4bit_quant_type bnb_4bit_quant_storage
        output_dir lr_scheduler_type optim optim_args torch_compile_backend torch_compile_mode
        logging_strategy eval_strategy save_strategy log_level log_level_replica
        run_name project trackio_space_id trackio_bucket_id
        hub_token hub_model_id hub_strategy hub_revision metric_for_best_model
        dataloader_multiprocessing_context train_sampling_strategy length_column_name
        ddp_backend resume_from_checkpoint
    """,
    bool="""
        dataset_streaming ignore_bias_buffers streaming
        use_peft use_rslora use_dora load_in_8bit load_in_4bit use_bnb_nested_quant trust_remote_code
        average_tokens_across_devices bf16 fp16 bf16_full_eval fp16_full_eval tf32
        activation_checkpointing gradient_checkpointing torch_compile use_liger_kernel use_cache
        auto_find_batch_size logging_first_step log_on_each_node logging_nan_inf_filter disable_tqdm
        prediction_loss_only eval_on_start eval_do_concat_batches eval_use_gather_object batch_eval_metrics
        save_only_model save_on_each_node enable_jit_checkpoint push_to_hub hub_private_repo hub_always_push
        load_best_model_at_end greater_is_better ignore_data_skip restore_callback_states_from_checkpoint
        full_determinism use_cpu dataloader_drop_last dataloader_pin_memory dataloader_persistent_workers
        dataloader_in_order remove_unused_columns ddp_find_unused_parameters ddp_broadcast_buffers
        ddp_static_graph skip_memory_metrics do_train do_eval do_predict
    """,
    int="""
        lora_r lora_alpha per_device_train_batch_size per_device_eval_batch_size max_steps
        gradient_accumulation_steps eval_accumulation_steps torch_empty_cache_steps save_total_limit
        seed data_seed dataloader_num_workers dataloader_prefetch_factor ddp_bucket_cap_mb ddp_timeout local_rank
    """,
    float="""
        test_split_size lora_dropout num_train_epochs learning_rate warmup_steps weight_decay
        adam_beta1 adam_beta2 adam_epsilon max_grad_norm label_smoothing_factor neftune_noise_alpha
        logging_steps eval_steps eval_delay save_steps router_aux_loss_coef
    """,
    list="datasets lora_modules_to_save include_for_metrics label_names",
    str_or_list="lora_target_modules lora_target_parameters report_to optim_target_modules",
    dict="""
        env model_init_kwargs lr_scheduler_kwargs activation_checkpointing_kwargs
        gradient_checkpointing_kwargs liger_kernel_config accelerator_config parallelism_config
    """,
    any="fsdp fsdp_config deepspeed debug include_num_input_tokens_seen trackio_static_space_id pad_to_multiple_of",
)

METHOD_FIELDS = {
    "sft": make_fields(
        str="chat_template_path dataset_text_field eos_token truncation_mode packing_strategy loss_type pad_token",
        bool="""
            shuffle_dataset packing padding_free eval_packing completion_only_loss
            assistant_only_loss activation_offloading
        """,
        int="dataset_num_proc max_length",
        dict="dataset_kwargs",
    ),
    "dpo": make_fields(
        str="truncation_mode f_divergence_type pad_token",
        bool="""
            disable_dropout padding_free precompute_ref_log_probs use_weighting
            activation_offloading sync_ref_model
        """,
        int="dataset_num_proc max_length precompute_ref_batch_size ref_model_sync_steps",
        float="ld_alpha f_alpha_divergence_coef label_smoothing beta discopop_tau ref_model_mixup_alpha",
        list="loss_weights",
        str_or_list="loss_type",
    ),
    "grpo": make_fields(
        str="""
            reward_model_name_or_path cache_implementation vllm_mode vllm_model_impl
            vllm_structured_outputs_regex vllm_server_base_url vllm_server_host importance_sampling_level
            multi_objective_aggregation loss_type vllm_importance_sampling_mode log_completions_hub_repo
        """,
        bool="""
            disable_dropout cast_lm_head_to_fp32 ds3_gather_for_generation shuffle_dataset use_vllm
            vllm_enable_sleep_mode mask_truncated_completions sync_ref_model use_adaptive_entropy
            vllm_importance_sampling_correction use_bias_correction_kl log_completions log_multimodal
            log_unique_prompts use_transformers_continuous_batching use_transformers_paged
        """,
        int="""
            num_generations num_generations_eval max_completion_length generation_batch_size
            steps_per_generation top_k vllm_server_port vllm_group_port vllm_max_model_length
            vllm_tensor_parallel_size num_iterations ref_model_sync_steps max_tool_calling_iterations
            num_completions_to_print
        """,
        float="""
            temperature top_p min_p repetition_penalty vllm_server_timeout vllm_gpu_memory_utilization
            beta epsilon delta epsilon_high sapo_temperature_neg sapo_temperature_pos
            vespo_k_pos vespo_lambda_pos vespo_k_neg vespo_lambda_neg ref_model_mixup_alpha
            top_entropy_quantile entropy_coef entropy_coef_min entropy_coef_max entropy_coef_delta
            entropy_target vllm_importance_sampling_clip_max vllm_importance_sampling_clip_min
            off_policy_mask_threshold vllm_importance_sampling_cap
        """,
        list="reward_funcs reward_weights",
        dict="generation_kwargs chat_template_kwargs transformers_continuous_batching_config",
        any="scale_rewards",
    ),
}

CHOICES = {
    "dtype": ("auto", "bfloat16", "float16", "float32"),
    "bnb_4bit_quant_type": ("fp4", "nf4"),
    "logging_strategy": ("no", "steps", "epoch"),
    "eval_strategy": ("no", "steps", "epoch"),
    "save_strategy": ("no", "steps", "epoch", "best"),
    "truncation_mode": ("keep_start", "keep_end"),
    "packing_strategy": ("bfd", "bfd_split", "wrapped"),
}
BUILTIN_REWARDS = (
    "accuracy_reward",
    "reasoning_accuracy_reward",
    "think_format_reward",
    "get_soft_overlong_punishment",
)
DATASET_KEYS = {"path", "name", "data_dir", "data_files", "split", "columns", "fraction"}

# 训练脚本不认识、但 trl 会转交给 torchrun 的启动参数
TORCHRUN_KEYS = {
    "nproc_per_node", "nnodes", "node_rank", "master_addr", "master_port",
    "rdzv_backend", "rdzv_endpoint", "rdzv_id", "rdzv_conf", "max_restarts",
}  # fmt: skip
ACCELERATE_KEYS = {"accelerate_config", "num_processes", "num_machines", "machine_rank", "mixed_precision", "gpu_ids"}

# 旧版 Transformers / TRL 和 AutoTrain 中的名称 -> 修改建议
RENAMED = {
    "max_seq_length": "请改用 max_length",
    "max_prompt_length": "已移除，请改用 max_length，并提前过滤过长的提示词",
    "evaluation_strategy": "请改用 eval_strategy",
    "torch_dtype": "请改用 dtype",
    "warmup_ratio": "请改用 warmup_steps，小于 1 的值表示占总步数的比例",
    "no_cuda": "请改用 use_cpu",
    "group_by_length": "请改用 train_sampling_strategy: group_by_length",
    "overwrite_output_dir": "已移除，直接删除这一行",
    "logging_dir": "已移除，直接删除这一行",
    "tokenizer": "命令行会自动加载与模型配套的分词器，直接删除这一行",
    "model": "请改用 model_name_or_path",
    "base_model": "请改用 model_name_or_path",
    "project_name": "请改用 output_dir",
    "lr": "请改用 learning_rate",
    "epochs": "请改用 num_train_epochs",
    "batch_size": "请改用 per_device_train_batch_size",
    "gradient_accumulation": "请改用 gradient_accumulation_steps",
    "block_size": "请改用 max_length",
    "model_max_length": "请改用 max_length",
    "peft": "请改用 use_peft",
    "quantization": "请改用 load_in_4bit: true 或 load_in_8bit: true",
    "target_modules": "请改用 lora_target_modules",
}


# ------------------------------------------------------------
# 二、预设
# ------------------------------------------------------------
LORA = {
    "model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct",
    "use_peft": True,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_target_modules": ["all-linear"],
}
LOGGING = {
    "logging_steps": 10,
    "save_strategy": "steps",
    "save_steps": 100,
    "save_total_limit": 2,
    "report_to": "none",
    "seed": 42,
}

PRESETS = {
    "sft-lora": {
        **LORA,
        "dataset_name": "trl-lib/Capybara",
        "output_dir": "outputs/sft-lora",
        "max_length": 1024,
        "assistant_only_loss": True,
        "num_train_epochs": 1,
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 4,
        "learning_rate": 1e-4,
        "warmup_steps": 0.05,
        "lr_scheduler_type": "cosine",
        "eval_strategy": "steps",
        "eval_steps": 100,
        **LOGGING,
    },
    "dpo-lora": {
        **LORA,
        "dataset_name": "trl-lib/ultrafeedback_binarized",
        "output_dir": "outputs/dpo-lora",
        "max_length": 1024,
        "beta": 0.1,
        "loss_type": ["sigmoid"],
        "num_train_epochs": 1,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 8,
        "learning_rate": 5e-5,
        "warmup_steps": 0.05,
        **LOGGING,
    },
    "grpo-lora": {
        **LORA,
        "dataset_name": "trl-lib/DeepMath-103K",
        "output_dir": "outputs/grpo-lora",
        "reward_funcs": ["accuracy_reward"],
        "num_generations": 8,
        "max_completion_length": 512,
        "max_steps": 200,
        "per_device_train_batch_size": 8,
        "gradient_accumulation_steps": 2,
        "learning_rate": 5e-6,
        **LOGGING,
    },
}

# 只调整精度和设备，不改批次大小：GRPO 的批次必须与 num_generations 配合
DEVICES = {
    "cuda": {"dtype": "bfloat16", "bf16": True, "fp16": False},
    "cuda-fp16": {"dtype": "float32", "bf16": False, "fp16": True},
    "mps": {"dtype": "float32", "bf16": False, "fp16": False, "dataloader_pin_memory": False},
    "cpu": {"dtype": "float32", "bf16": False, "fp16": False, "use_cpu": True},
}
DEVICE_HELP = "cuda：支持 bf16 的 NVIDIA GPU；cuda-fp16：T4 / V100 等旧卡；mps：Apple Silicon；cpu：仅适合冒烟测试"


# ------------------------------------------------------------
# 三、简易 YAML 解析：支持训练配置常用的写法，遇到其他语法会报错，不会猜测
# ------------------------------------------------------------
class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Line:
    number: int
    indent: int
    text: str


KEY_PATTERN = re.compile(r"([^\s:#\[\]{}][^:]*?)\s*:(?:\s+(.*))?")
INT_PATTERN = re.compile(r"[-+]?\d+")
FLOAT_PATTERN = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def strip_comment(text):
    """去掉行尾注释，保留引号中的 #。"""
    quote = None
    for index, char in enumerate(text):
        before = text[index - 1] if index else " "
        if quote:
            if char == quote and not (quote == '"' and before == "\\"):
                quote = None
        elif char in "\"'" and before in " [{,:'":
            quote = char
        elif char == "#" and before in " \t":
            return text[:index].rstrip()
    return text.rstrip()


def split_inline(body):
    """按逗号拆分 [a, b] 或 {a: 1} 的内容，忽略引号和嵌套括号中的逗号。"""
    parts, current, depth, quote = [], "", 0, None
    for char in body:
        if quote:
            quote = None if char == quote else quote
        elif char in "\"'":
            quote = char
        elif char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(current)
            current = ""
            continue
        current += char
    if current.strip():
        parts.append(current)
    return parts


def parse_scalar(text):
    text = text.strip()
    if text.lower() in ("", "~", "null"):
        return None
    if text[0] in "\"'":
        if len(text) < 2 or text[-1] != text[0]:
            raise ConfigError(f"引号没有成对出现：{text}")
        if text[0] == "'":
            return text[1:-1].replace("''", "'")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            raise ConfigError(f"无法解析双引号字符串：{text}") from None
    if text[0] in "[{":
        if text[-1] != {"[": "]", "{": "}"}[text[0]]:
            raise ConfigError(f"括号需要写在同一行内：{text}")
        parts = split_inline(text[1:-1])
        if text[0] == "[":
            return [parse_scalar(part) for part in parts]
        result = {}
        for part in parts:
            key, colon, value = part.partition(":")
            if not colon:
                raise ConfigError(f"大括号中应为“键: 值”：{part.strip()}")
            result[key.strip().strip("\"'")] = parse_scalar(value)
        return result
    if text[0] in "|>&*!%@`":
        raise ConfigError(f"本工具不支持这种 YAML 语法：{text}")
    # 与 TRL 使用的 PyYAML 一致：不带引号的 yes / no / on / off 也是布尔值
    if text.lower() in ("true", "yes", "on"):
        return True
    if text.lower() in ("false", "no", "off"):
        return False
    if INT_PATTERN.fullmatch(text):
        return int(text)
    if FLOAT_PATTERN.fullmatch(text):
        return float(text)
    return text


def parse_value(line, text):
    try:
        return parse_scalar(text)
    except ConfigError as error:
        raise ConfigError(f"第 {line.number} 行：{error}") from None


def is_list_item(text):
    return text == "-" or text.startswith("- ")


def check_indent(lines, index, indent):
    if index < len(lines) and lines[index].indent > indent:
        raise ConfigError(f"第 {lines[index].number} 行：缩进不正确，或使用了不支持的多行写法")


def parse_block(lines, index):
    if is_list_item(lines[index].text):
        return parse_list(lines, index)
    return parse_mapping(lines, index)


def parse_mapping(lines, index):
    indent, result = lines[index].indent, {}
    while index < len(lines) and lines[index].indent == indent and not is_list_item(lines[index].text):
        line = lines[index]
        match = KEY_PATTERN.fullmatch(line.text)
        if not match:
            raise ConfigError(f"第 {line.number} 行：应为“键: 值”，冒号后要有空格：{line.text}")
        key = match[1].strip("\"'")
        if key in result:
            raise ConfigError(f"第 {line.number} 行：重复的参数 {key}")
        index += 1
        if match[2]:
            result[key] = parse_value(line, match[2])
        elif index < len(lines) and (
            lines[index].indent > indent or (lines[index].indent == indent and is_list_item(lines[index].text))
        ):
            result[key], index = parse_block(lines, index)
        else:
            result[key] = None
    check_indent(lines, index, indent)
    return result, index


def parse_list(lines, index):
    indent, items = lines[index].indent, []
    while index < len(lines) and lines[index].indent == indent and is_list_item(lines[index].text):
        line = lines[index]
        rest = line.text[1:].lstrip()
        if not rest:
            index += 1
            value = None
            if index < len(lines) and lines[index].indent > indent:
                value, index = parse_block(lines, index)
        elif rest[0] not in "\"'[{" and KEY_PATTERN.fullmatch(rest):
            # “- path: json”：把短横线后面的内容当作一个缩进更深的映射
            lines[index] = Line(line.number, indent + len(line.text) - len(rest), rest)
            value, index = parse_mapping(lines, index)
        else:
            value = parse_value(line, rest)
            index += 1
        items.append(value)
    check_indent(lines, index, indent)
    return items, index


def parse_yaml(text):
    lines = []
    for number, raw in enumerate(text.splitlines(), start=1):
        content = strip_comment(raw)
        body = content.lstrip()
        if not body or (body == "---" and not lines):
            continue
        leading = content[: len(content) - len(body)]
        if "\t" in leading:
            raise ConfigError(f"第 {number} 行：YAML 不能用 Tab 缩进，请改用空格")
        lines.append(Line(number, len(leading), body))
    if not lines:
        raise ConfigError("配置文件是空的")
    config, index = parse_block(lines, 0)
    if index != len(lines):
        raise ConfigError(f"第 {lines[index].number} 行：缩进与前文不一致")
    if not isinstance(config, dict):
        raise ConfigError("配置文件的最外层应为“键: 值”")
    return config


def load_config(path):
    try:
        return parse_yaml(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError) as error:
        raise ConfigError(f"无法读取 {path}：{error}") from None


def dump_yaml(config, method):
    def render(value):
        if value is None:
            return "null"
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, list):
            return "[" + ", ".join(render(item) for item in value) + "]"
        if isinstance(value, dict):
            return "{" + ", ".join(f"{key}: {render(item)}" for key, item in value.items()) + "}"
        if isinstance(value, float):
            text = repr(value)
            # PyYAML 会把 5e-05 当成字符串，写成 5.0e-05 才是数字
            return text.replace("e", ".0e") if "e" in text and "." not in text else text
        return json.dumps(value, ensure_ascii=False)

    lines = [f"# 由 generate_trl_cli_cmd.py 生成，用法：trl {method} --config <本文件>"]
    return "\n".join(lines + [f"{key}: {render(value)}" for key, value in config.items()]) + "\n"


# ------------------------------------------------------------
# 四、检查
# ------------------------------------------------------------
@dataclass(frozen=True)
class Issue:
    level: str  # error 或 warning
    message: str


def infer_method(config):
    """选择能识别最多参数的方法；数量相同时，按 sft、dpo、grpo 的顺序选择。"""
    return max(METHODS, key=lambda method: sum(key in METHOD_FIELDS[method] for key in config))


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def describe_type_problem(name, kind, value):
    """类型正确时返回 None，否则返回说明。"""
    if name in CHOICES:
        if value is False and "no" in CHOICES[name]:
            return '不带引号的 no 会被 YAML 解析成 false，请写成 "no"'
        return None if value in CHOICES[name] else f"可选值为 {'、'.join(CHOICES[name])}，当前为 {value!r}"
    valid, expected = {
        "str": (isinstance(value, str), "字符串，纯数字或 yes / no 需要加引号"),
        "bool": (isinstance(value, bool), "true 或 false"),
        "int": (isinstance(value, int) and not isinstance(value, bool), "整数"),
        "float": (is_number(value), "数字"),
        "list": (isinstance(value, list), "列表，只有一项时也要写成 [值]"),
        "str_or_list": (isinstance(value, (str, list)), "字符串或列表"),
        "dict": (isinstance(value, dict), "“键: 值”形式的映射"),
        "any": (True, ""),
    }[kind]
    return None if valid else f"应为{expected}，当前为 {value!r}"


def check_names_and_types(method, config):
    fields = {**COMMON_FIELDS, **METHOD_FIELDS[method]}
    issues = []
    for name, value in config.items():
        if name in fields:
            if value is None:
                if name not in ("max_length", "max_completion_length"):
                    issues.append(Issue("warning", f"{name} 的值为空，会覆盖默认值；不需要时请删除这一行"))
            elif problem := describe_type_problem(name, fields[name], value):
                issues.append(Issue("error", f"{name}：{problem}"))
        elif name in TORCHRUN_KEYS:
            continue
        elif name in ACCELERATE_KEYS:
            issues.append(Issue("warning", f"{name} 是 accelerate 的启动参数，trl 计划在 v2.0 移除，请改用 nproc_per_node"))
        elif name in RENAMED:
            issues.append(Issue("error", f"{name}：{RENAMED[name]}"))
        elif owners := [other for other in METHODS if name in METHOD_FIELDS[other]]:
            commands = "、".join(f"trl {owner}" for owner in owners)
            issues.append(Issue("error", f"{name} 不适用于 trl {method}，只能用于 {commands}"))
        else:
            similar = difflib.get_close_matches(name, fields, n=1, cutoff=0.7)
            hint = f"，是否想写 {similar[0]}？" if similar else ""
            issues.append(Issue("error", f"未知参数 {name}{hint}"))
    return issues


def check_data(config):
    issues = []
    datasets, name = config.get("datasets"), config.get("dataset_name")
    evaluating = config.get("eval_strategy", "no") != "no"
    if not datasets and not name:
        issues.append(Issue("error", "缺少数据：请设置 dataset_name 或 datasets"))
    if datasets and name:
        issues.append(Issue("warning", "同时设置了 datasets 和 dataset_name，dataset_name 会被忽略"))
    if not datasets:
        for key in ("dataset_train_split", "dataset_test_split"):
            if "[" in str(config.get(key, "")):
                issues.append(Issue("error", f"{key} 不支持切片，请改用 datasets 列表，并在其中设置 split"))
        return issues
    if not isinstance(datasets, list):
        return issues  # 类型错误已经报告过

    for number, item in enumerate(datasets, start=1):
        if not isinstance(item, dict) or not item.get("path"):
            issues.append(Issue("error", f"datasets 第 {number} 项缺少 path；本地 JSONL 应写 path: json 和 data_files"))
            continue
        if unknown := sorted(set(item) - DATASET_KEYS):
            issues.append(Issue("error", f"datasets 第 {number} 项包含未知参数：{'、'.join(unknown)}"))
    fractions = [item.get("fraction") is not None for item in datasets if isinstance(item, dict)]
    if any(fractions) and not all(fractions):
        issues.append(Issue("error", "fraction 要么每个数据集都设置，要么都不设置"))
    if evaluating and config.get("test_split_size") is None:
        issues.append(Issue("error", '使用 datasets 并开启评估时，必须设置 test_split_size；也可以设 eval_strategy: "no"'))
    return issues


def check_values(method, config):
    issues = []
    for key in ("model_name_or_path", "output_dir"):
        if not config.get(key):
            issues.append(Issue("error", f"缺少必填项 {key}"))

    positive = (
        "learning_rate", "num_train_epochs", "per_device_train_batch_size", "per_device_eval_batch_size",
        "gradient_accumulation_steps", "max_length", "max_completion_length", "lora_r", "lora_alpha",
        "logging_steps", "eval_steps", "save_steps",
    )  # fmt: skip
    for key in positive:
        if is_number(config.get(key)) and config[key] <= 0:
            issues.append(Issue("error", f"{key} 必须大于 0"))
    if config.get("max_steps") == 0:
        issues.append(Issue("error", "max_steps 应为正整数；-1 表示按 num_train_epochs 训练"))
    dropout = config.get("lora_dropout")
    if is_number(dropout) and not 0 <= dropout < 1:
        issues.append(Issue("error", "lora_dropout 应在 0 到 1 之间"))

    # 精度与量化
    if config.get("bf16") and config.get("fp16"):
        issues.append(Issue("error", "bf16 和 fp16 不能同时开启"))
    quantized = config.get("load_in_4bit") or config.get("load_in_8bit")
    if config.get("load_in_4bit") and config.get("load_in_8bit"):
        issues.append(Issue("error", "load_in_4bit 和 load_in_8bit 不能同时开启"))
    if quantized and not config.get("use_peft"):
        issues.append(Issue("error", "量化后的模型只能配合 LoRA 训练，请设置 use_peft: true"))
    if quantized and (config.get("use_cpu") or config.get("dataloader_pin_memory") is False):
        issues.append(Issue("warning", "bitsandbytes 量化主要面向 NVIDIA GPU，在 CPU 或 Mac 上建议关闭"))
    if not config.get("use_peft") and any(key.startswith("lora_") for key in config):
        issues.append(Issue("warning", "没有开启 use_peft，lora_* 参数不会生效，将进行全量微调"))

    # 评估与保存
    if config.get("load_best_model_at_end") and config.get("save_strategy", "steps") != "best":
        if config.get("eval_strategy", "no") != config.get("save_strategy", "steps"):
            issues.append(Issue("error", "load_best_model_at_end 要求 eval_strategy 与 save_strategy 相同"))
    if config.get("push_to_hub") and not config.get("hub_model_id"):
        issues.append(Issue("warning", "没有设置 hub_model_id，仓库名将根据 output_dir 生成"))

    # 安全
    env = config.get("env") if isinstance(config.get("env"), dict) else {}
    if config.get("hub_token") or any("TOKEN" in str(key).upper() or "API_KEY" in str(key).upper() for key in env):
        issues.append(Issue("error", "不要把 Token 或密钥写进配置，请使用 hf auth login 或环境变量"))
    if config.get("trust_remote_code"):
        issues.append(Issue("warning", "trust_remote_code 会执行模型仓库中的代码，请先确认来源可信"))

    # 已弃用
    if "gradient_checkpointing" in config:
        issues.append(Issue("warning", "gradient_checkpointing 已改名为 activation_checkpointing，TRL 默认开启"))
    if config.get("use_liger_kernel"):
        issues.append(Issue("warning", "use_liger_kernel 已弃用，请改用 model_init_kwargs: {use_kernels: true}"))

    if method == "sft":
        if config.get("assistant_only_loss") and config.get("completion_only_loss"):
            issues.append(Issue("warning", "assistant_only_loss 用于对话数据，completion_only_loss 用于 prompt-completion，通常只选一个"))
        rate = config.get("learning_rate")
        if not config.get("use_peft") and is_number(rate) and rate > 5e-5:
            issues.append(Issue("warning", "全量微调的学习率偏大，建议从 2e-5 开始"))
    return issues


def check_grpo(config, nproc):
    issues = []
    rewards = config.get("reward_funcs")
    if not rewards and not config.get("reward_model_name_or_path"):
        issues.append(Issue("error", "GRPO 需要奖励：请设置 reward_funcs 或 reward_model_name_or_path"))
    if isinstance(rewards, list):
        for name in rewards:
            if name not in BUILTIN_REWARDS and "." not in str(name):
                issues.append(Issue("error", f"未知奖励函数 {name}；自定义函数应写成“模块名.函数名”"))
        weights = config.get("reward_weights")
        count = len(rewards) + bool(config.get("reward_model_name_or_path"))
        if isinstance(weights, list) and len(weights) != count:
            issues.append(Issue("error", f"reward_weights 有 {len(weights)} 项，但共有 {count} 个奖励"))
    if config.get("auto_find_batch_size"):
        issues.append(Issue("error", "GRPO 不支持 auto_find_batch_size"))

    group = config.get("num_generations", 8)
    batch = config.get("per_device_train_batch_size", 8)
    steps = config.get("steps_per_generation") or config.get("gradient_accumulation_steps", 1)
    if not all(isinstance(value, int) and value > 0 for value in (group, batch, steps)):
        return issues  # 类型或取值错误已经报告过
    total = config.get("generation_batch_size") or batch * steps * nproc
    if group < 2:
        issues.append(Issue("error", "num_generations 至少为 2，否则无法比较同一题的回答"))
    elif isinstance(total, int) and total % group:
        issues.append(Issue("error", f"每次共生成 {total} 个回答，不能被 num_generations={group} 整除"))
    if config.get("eval_strategy", "no") != "no":
        eval_batch = config.get("per_device_eval_batch_size", 8)
        eval_group = config.get("num_generations_eval") or group
        if isinstance(eval_batch, int) and isinstance(eval_group, int) and eval_batch * nproc % eval_group:
            issues.append(Issue("error", f"评估批次总大小 {eval_batch * nproc} 不能被每题的回答数 {eval_group} 整除"))
    return issues


def check_jobs(config, flavor):
    issues = []
    if not config.get("push_to_hub"):
        issues.append(Issue("error", "HF Jobs 的磁盘是临时的，必须设置 push_to_hub: true，否则训练结果会丢失"))
    uses_bf16 = config.get("bf16") if config.get("bf16") is not None else not config.get("fp16")
    if flavor.startswith("t4") and uses_bf16:
        issues.append(Issue("error", "T4 不支持 bf16，请加上 --device cuda-fp16，或换用其他硬件"))
    if flavor.startswith("cpu") and not config.get("use_cpu"):
        issues.append(Issue("warning", "选择了 CPU 硬件，建议同时加上 --device cpu"))
    datasets = config.get("datasets") if isinstance(config.get("datasets"), list) else []
    local_files = any(
        isinstance(item, dict) and item.get("data_files") and "://" not in str(item["data_files"]) for item in datasets
    )
    if local_files or str(config.get("dataset_name", "")).startswith((".", "/", "~")):
        issues.append(Issue("warning", "YAML 中引用的本地数据不会自动上传，请先上传到 Hub，或用 hf jobs 的 -v 挂载"))
    return issues


def validate(method, config, *, nproc=1, launcher="trl", flavor=""):
    if "params" in config and "base_model" in config:
        return [Issue("error", "这是 AutoTrain 的配置，不能直接用于 TRL；请对照 README 中的迁移表改写")]
    issues = check_names_and_types(method, config) + check_data(config)
    issues += check_values(method, config)
    if method == "grpo":
        issues += check_grpo(config, nproc)
    if launcher == "jobs":
        issues += check_jobs(config, flavor)
    return issues


# ------------------------------------------------------------
# 五、生成命令
# ------------------------------------------------------------
def to_flags(config):
    """把配置转换成命令行参数，每组对应一个参数。"""
    groups = []
    for key, value in config.items():
        if key == "env":
            continue
        if value is None:
            # none 只对可以为空的数字参数有意义，其余空值直接省略
            if key in ("max_length", "max_completion_length"):
                groups.append([f"--{key}", "none"])
        elif isinstance(value, bool):
            # 明确写出 true / false：bf16 等参数后面必须带值
            groups.append([f"--{key}", str(value).lower()])
        elif isinstance(value, list):
            groups.append([f"--{key}", *map(str, value)])
        elif isinstance(value, dict):
            groups.append([f"--{key}", json.dumps(value, ensure_ascii=False)])
        else:
            groups.append([f"--{key}", str(value)])
    return groups


def package_spec(method, config):
    extras = []
    if config.get("use_peft"):
        extras.append("peft")
    if config.get("load_in_4bit") or config.get("load_in_8bit"):
        extras.append("quantization")
    if method == "grpo":
        if any("accuracy_reward" in str(name) for name in config.get("reward_funcs") or []):
            extras.append("math_verify")
        if config.get("use_vllm"):
            extras.append("vllm")
    return f"trl[{','.join(extras)}]=={TRL_VERSION}" if extras else f"trl=={TRL_VERSION}"


def build_command(method, groups, config, args, env=None):
    env = env or {}
    head = []
    if args.launcher == "jobs":
        head = ["hf", "jobs", "uv", "run"]
        prefix = [["--flavor", args.flavor], ["--timeout", args.timeout], ["--secrets", "HF_TOKEN"]]
        prefix += [["--env", f"{key}={value}"] for key, value in env.items()]
        prefix += [["--with", package_spec(method, config)], ["trl", method]]
        env = {}
    elif args.launcher == "accelerate":
        # 直接启动 TRL 自带的训练脚本，不经过 trl 命令中已弃用的 accelerate 兼容层
        head = ["accelerate", "launch"]
        prefix = [["--num_processes", str(args.nproc or 1)], ["--module", f"trl.scripts.{method}"]]
        # 这时没有 trl 命令负责转交，训练脚本不认识 torchrun 的参数
        groups = [group for group in groups if group[0].removeprefix("--") not in TORCHRUN_KEYS]
    else:
        head = ["trl", method]
        prefix = []
    if args.nproc and args.launcher != "accelerate":
        prefix.append(["--nproc_per_node", str(args.nproc)])

    first = " ".join([f"{key}={shlex.quote(str(value))}" for key, value in env.items()] + head)
    return " \\\n".join([first] + ["    " + " ".join(map(shlex.quote, group)) for group in prefix + groups])


def print_commands(method, config, overrides, args):
    if args.launcher == "jobs":
        print("\n安装依赖（本机只需要 hf 命令，训练依赖由云端安装）\n  pip install -U huggingface_hub")
    else:
        print(f"\n安装依赖\n  pip install -U {shlex.quote(package_spec(method, config))}")

    if args.config:
        # 命令行参数的优先级高于 YAML，因此只需要追加有变化的部分
        groups = [["--config", args.config]] + to_flags(overrides)
        print("\n# 使用 YAML（推荐）\n" + build_command(method, groups, config, args))
        if not args.expand:
            return
    if "datasets" in config:
        print("\n[提示] datasets 列表无法用命令行参数完整表示，只能通过 --config 使用。")
        return
    title = "展开为完整参数" if args.config else f"预设 {args.preset}"
    env = config.get("env") or {}
    print(f"\n# {title}\n" + build_command(method, to_flags(config), config, args, env))


# ------------------------------------------------------------
# 六、主流程
# ------------------------------------------------------------
def parse_override(text):
    key, equals, value = text.partition("=")
    if not equals or not key.strip():
        raise argparse.ArgumentTypeError(f"应为 参数名=值，当前为 {text}")
    try:
        return key.strip().lstrip("-"), parse_scalar(value)
    except ConfigError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def positive_int(text):
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"应为正整数，当前为 {text}")
    return value


def parse_args():
    parser = argparse.ArgumentParser(description="离线检查 TRL 配置，并生成 trl sft / dpo / grpo 命令")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--preset", choices=list(PRESETS), help="使用内置预设；不指定 --config 时默认为 sft-lora")
    source.add_argument("--config", metavar="PATH", help="读取 YAML 配置")
    parser.add_argument("--method", choices=METHODS, help="配置对应的训练方法，默认根据参数推断；仅用于 --config")
    parser.add_argument("--validate", action="store_true", help="只检查配置，不打印命令；有错误时退出码为 1")
    parser.add_argument("--device", choices=list(DEVICES), help=DEVICE_HELP)
    parser.add_argument(
        "--set", dest="overrides", action="append", type=parse_override, default=[], metavar="KEY=VALUE",
        help='覆盖某个参数，可重复使用，例如 --set max_steps=5；字符串 no 要写成 --set \'eval_strategy="no"\'',
    )  # fmt: skip
    parser.add_argument("--launcher", choices=["trl", "accelerate", "jobs"], default="trl", help="启动方式")
    parser.add_argument("--nproc", type=positive_int, help="每台机器的进程数，通常等于 GPU 数量")
    parser.add_argument("--flavor", default="a10g-small", help="HF Jobs 的硬件，可用 hf jobs hardware 查询")
    parser.add_argument("--timeout", default="2h", help="HF Jobs 的最长运行时间，例如 30m、2h")
    parser.add_argument("--expand", action="store_true", help="使用 --config 时，同时打印展开后的完整参数")
    parser.add_argument("--write-yaml", metavar="PATH", help="把最终配置写入新的 YAML 文件，不会覆盖已有文件")
    args = parser.parse_args()
    if args.method and not args.config:
        parser.error("--method 只能与 --config 一起使用")
    if not args.config and not args.preset:
        args.preset = "sft-lora"
    return args


def main():
    args = parse_args()
    if args.config:
        try:
            base = load_config(args.config)
        except ConfigError as error:
            print(f"[错误] {error}")
            return 1
        method = args.method or infer_method(base)
        print(f"配置    {args.config}")
    else:
        base = PRESETS[args.preset]
        method = args.preset.split("-")[0]
        print(f"预设    {args.preset}")
    print(f"方法    trl {method}{'' if args.method or args.preset else '（根据参数推断，可用 --method 指定）'}")

    # 使用 YAML 时，只有明确指定 --device 才会改动其中的精度设置
    device = args.device or (None if args.config else "cuda")
    overrides = dict(DEVICES[device]) if device else {}
    if args.launcher == "jobs":
        overrides["push_to_hub"] = True
        if not base.get("hub_model_id"):
            overrides["hub_model_id"] = "your-name/your-model"
    overrides.update(args.overrides)
    overrides = {key: value for key, value in overrides.items() if key not in base or base[key] != value}
    config = {**base, **overrides}

    issues = validate(method, config, nproc=args.nproc or 1, launcher=args.launcher, flavor=args.flavor)
    errors = [issue for issue in issues if issue.level == "error"]
    for issue in issues:
        print(f"[{'错误' if issue.level == 'error' else '注意'}] {issue.message}")
    if errors:
        print(f"\n检查未通过：{len(errors)} 个错误，{len(issues) - len(errors)} 个提醒")
        return 1
    print(f"检查通过：{len(config)} 个参数，{len(issues)} 个提醒")

    if args.write_yaml:
        if any(isinstance(value, list) and any(isinstance(x, dict) for x in value) for value in config.values()):
            print("[错误] 暂不支持导出 datasets 列表，请直接编辑原来的 YAML")
            return 1
        try:
            with open(args.write_yaml, "x", encoding="utf-8") as file:
                file.write(dump_yaml(config, method))
        except OSError as error:
            print(f"[错误] 无法写入 {args.write_yaml}：{error}")
            return 1
        print(f"已写入  {args.write_yaml}")
    if args.validate:
        return 0

    print_commands(method, config, overrides, args)
    if config.get("hub_model_id") == "your-name/your-model":
        print("\n[提示] 请把 your-name/your-model 换成自己的仓库名。")
    if args.launcher == "jobs":
        print("[提示] HF Jobs 按使用时长计费。在 uv run 后面加上 --dry-run，可以只查看配置而不提交任务。")
    if device == "cpu":
        print("\n[提示] CPU 训练很慢，建议加上 --set max_steps=5 先跑通流程。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
