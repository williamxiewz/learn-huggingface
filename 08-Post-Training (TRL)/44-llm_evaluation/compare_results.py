"""对比多个模型的 Lighteval 评测结果，输出 Markdown 表格（仅用标准库，CPU 即可运行）

第一个结果默认作为基线，其余模型会显示与基线的差值。

用法示例：
    python compare_results.py --demo                                     # 用内置的虚构数据演示
    python compare_results.py Base=base.json SFT=sft.json                # 用“标签=路径”指定名称
    python compare_results.py Base=outputs/base GRPO=outputs/grpo        # 传入目录时自动选择最新的结果
    python compare_results.py base.json sft.json --metrics extractive_match
    python compare_results.py --demo --baseline SFT --output report.md   # 更换基线，并保存为文件
"""

import argparse
import json
import math
import sys
from pathlib import Path

STDERR_SUFFIX = "_stderr"


# ------------------------------------------------------------
# 一、演示数据：结构与 Lighteval 的结果文件一致，分数是虚构的
# ------------------------------------------------------------
def _demo_result(model_name, scores, num_docs=200):
    """scores 的格式为 {任务: {指标: 分数}}，标准误按二项分布近似计算。"""
    results = {}
    for task, metrics in scores.items():
        results[task] = {}
        for metric, value in metrics.items():
            results[task][metric] = value
            results[task][metric + STDERR_SUFFIX] = math.sqrt(value * (1 - value) / num_docs)
    return {
        "config_general": {"model_name": model_name, "max_samples": num_docs},
        "results": results,
        "config_tasks": {
            task: {"name": task.split("|")[0], "effective_num_docs": num_docs} for task in scores
        },
    }


DEMO_RESULTS = {
    "Base": _demo_result("demo/base", {
        "gsm8k|5": {"extractive_match": 0.320},
        "ifeval|0": {"prompt_level_strict_acc": 0.240},
        "truthfulqa:mc|0": {"truthfulqa_mc1": 0.290},
    }),
    "SFT": _demo_result("demo/sft", {
        "gsm8k|5": {"extractive_match": 0.355},
        "ifeval|0": {"prompt_level_strict_acc": 0.395},
        "truthfulqa:mc|0": {"truthfulqa_mc1": 0.280},
    }),
    "GRPO": _demo_result("demo/grpo", {
        "gsm8k|5": {"extractive_match": 0.465},
        "ifeval|0": {"prompt_level_strict_acc": 0.370},
        "truthfulqa:mc|0": {"truthfulqa_mc1": 0.265},
    }),
}


# ------------------------------------------------------------
# 二、读取与解析
# ------------------------------------------------------------
def find_result_file(path):
    """传入文件时直接返回；传入目录时，递归查找时间戳最新的 results_*.json。"""
    path = Path(path).expanduser()
    if path.is_file():
        return path
    if path.is_dir():
        # 文件名中包含 ISO 格式的时间戳，因此按文件名排序就是按时间排序
        candidates = sorted(path.rglob("results_*.json"), key=lambda item: item.name)
        if candidates:
            return candidates[-1]
        raise FileNotFoundError(f"目录中没有找到 results_*.json：{path}")
    raise FileNotFoundError(f"路径不存在：{path}")


def load_result(path):
    file = find_result_file(path)
    with open(file, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get("results"), dict):
        raise ValueError(f"不是 Lighteval 的结果文件（缺少 results 字段）：{file}")
    return data


def model_name_of(data):
    general = data.get("config_general") or {}
    model_config = general.get("model_config") or {}
    return general.get("model_name") or model_config.get("model_name") or "unknown"


def normalize_task(name):
    """旧版任务名带有套件前缀，统一去掉：leaderboard|gsm8k|5 → gsm8k|5"""
    parts = name.split("|")
    return "|".join(parts[1:3]) if len(parts) >= 3 else name


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def extract_scores(data):
    """整理成 {(任务, 指标): (分数, 标准误或 None)}，跳过汇总行 all。"""
    scores = {}
    for task, metrics in data["results"].items():
        if task == "all" or not isinstance(metrics, dict):
            continue  # all 是不同指标的平均，含义不清，不参与对比
        for metric, value in metrics.items():
            if metric.endswith(STDERR_SUFFIX) or not is_number(value):
                continue
            stderr = metrics.get(metric + STDERR_SUFFIX)
            scores[(normalize_task(task), metric)] = (value, stderr if is_number(stderr) else None)
    return scores


def extract_num_docs(data):
    """整理成 {任务名: 实际评测的题数}，缺少该信息时返回空字典。"""
    counts = {}
    for config in (data.get("config_tasks") or {}).values():
        if isinstance(config, dict):
            count = config.get("effective_num_docs")
            if config.get("name") and is_number(count) and count > 0:
                counts[config["name"]] = int(count)
    return counts


# ------------------------------------------------------------
# 三、生成表格与提醒
# ------------------------------------------------------------
def display_task(task):
    """任务名中的竖线会破坏 Markdown 表格，改写成更易读的形式。"""
    name, separator, shots = task.partition("|")
    return f"{name} ({shots}-shot)" if separator else name


def within_noise(base, other):
    """差值不超过 1.96 倍合并标准误时，视为可能由抽样误差造成（近似判断）。"""
    (base_value, base_err), (value, err) = base, other
    if base_err is None or err is None:
        return False
    return abs(value - base_value) <= 1.96 * math.sqrt(base_err**2 + err**2)


def format_score(score, digits):
    if score is None:
        return "—"
    value, stderr = score
    return f"{value:.{digits}f}" + (f" ± {stderr:.{digits}f}" if stderr is not None else "")


def format_delta(base, other, digits):
    if base is None or other is None:
        return "—"
    return f"{other[0] - base[0]:+.{digits}f}" + (" ~" if within_noise(base, other) else "")


def build_table(results, baseline=None, metrics=None, digits=3):
    """results 的格式为 {标签: 结果字典}，返回 Markdown 表格字符串。"""
    baseline = baseline or next(iter(results))
    if baseline not in results:
        raise ValueError(f"找不到基线 {baseline}，可选：{list(results)}")
    labels = [baseline] + [label for label in results if label != baseline]
    scores = {label: extract_scores(results[label]) for label in labels}

    # 用字典去重，并保留首次出现的顺序
    rows = list(dict.fromkeys(key for label in labels for key in scores[label]))
    if metrics:
        rows = [key for key in rows if key[1] in metrics]
    if not rows:
        raise ValueError("没有可以对比的指标，请检查结果文件或 --metrics 参数")

    header = ["任务", "指标", baseline]
    for label in labels[1:]:
        header += [label, f"Δ {label}"]
    lines = ["| " + " | ".join(header) + " |", "|---|---|" + "---:|" * (len(header) - 2)]

    for key in rows:
        base = scores[baseline].get(key)
        cells = [display_task(key[0]), key[1], format_score(base, digits)]
        for label in labels[1:]:
            other = scores[label].get(key)
            cells += [format_score(other, digits), format_delta(base, other, digits)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def check_fairness(results):
    """检查题数是否一致、是否只评测了部分题目，返回提醒列表。"""
    warnings = []
    for label, data in results.items():
        max_samples = (data.get("config_general") or {}).get("max_samples")
        if max_samples:
            warnings.append(f"{label} 设置了 max_samples={max_samples}，不能与公开榜单的分数比较")

    counts = {label: extract_num_docs(data) for label, data in results.items()}
    tasks = dict.fromkeys(task for count in counts.values() for task in count)
    for task in tasks:
        by_label = {label: count[task] for label, count in counts.items() if task in count}
        if len(set(by_label.values())) > 1:
            detail = "，".join(f"{label}={count}" for label, count in by_label.items())
            warnings.append(f"{task} 的题数不一致（{detail}），对比不公平")

    # 任务集合不同，通常是漏跑了任务，或者 few-shot 数量不一致
    task_sets = {label: {task for task, _ in extract_scores(data)} for label, data in results.items()}
    all_tasks = set().union(*task_sets.values())
    for label, tasks_done in task_sets.items():
        missing = sorted(display_task(task) for task in all_tasks - tasks_done)
        if missing:
            warnings.append(f"{label} 缺少任务：{'、'.join(missing)}")
    return warnings


def build_report(results, baseline=None, metrics=None, digits=3):
    parts = [
        build_table(results, baseline, metrics, digits),
        "",
        "> 分数格式为“分数 ± 标准误”，Δ 是与基线的差值；`~` 表示差值在误差范围内，不能说明有真实变化。",
    ]
    warnings = check_fairness(results)
    if warnings:
        parts += ["", "**注意事项**", "", *[f"- {warning}" for warning in warnings]]
    return "\n".join(parts)


# ------------------------------------------------------------
# 四、命令行入口
# ------------------------------------------------------------
def parse_spec(spec):
    """解析“标签=路径”；没有写标签时返回 (None, 路径)。"""
    if "=" in spec and not Path(spec).expanduser().exists():
        label, path = spec.split("=", 1)
        if label and path:
            return label, path
    return None, spec


def load_all(specs):
    results = {}
    for spec in specs:
        label, path = parse_spec(spec)
        file = find_result_file(path)
        data = load_result(file)
        label = (label or model_name_of(data)).replace("|", "/")
        if label in results:
            raise ValueError(f"标签重复：{label}，请用“标签=路径”的形式区分")
        results[label] = data
        # 提示信息写到 stderr，重定向 stdout 时表格保持干净
        print(f"[读取] {label} ← {file}", file=sys.stderr)
    return results


def main():
    parser = argparse.ArgumentParser(description="对比多个 Lighteval 结果文件，输出 Markdown 表格")
    parser.add_argument("results", nargs="*", metavar="标签=路径", help="结果 JSON 文件，或包含它的目录；标签可以省略")
    parser.add_argument("--demo", action="store_true", help="使用内置的虚构数据演示")
    parser.add_argument("--baseline", default=None, help="作为基线的标签，默认为第一个")
    parser.add_argument("--metrics", nargs="+", default=None, help="只显示指定的指标")
    parser.add_argument("--digits", type=int, default=3, help="保留的小数位数")
    parser.add_argument("--output", default=None, help="把报告保存为 Markdown 文件")
    args = parser.parse_args()

    if args.demo and args.results:
        parser.error("--demo 不能与结果文件同时使用")
    if not args.demo and not args.results:
        parser.error("请传入结果文件，或使用 --demo 查看演示")
    if args.digits < 0:
        parser.error("--digits 不能是负数")

    try:
        results = DEMO_RESULTS if args.demo else load_all(args.results)
        report = build_report(results, args.baseline, args.metrics, args.digits)
    except (OSError, ValueError) as error:  # JSON 解析错误也属于 ValueError
        parser.error(str(error))

    if args.demo:
        report = "> 演示数据：以下分数是虚构的，不代表任何真实模型。\n\n" + report
    print(report)

    if args.output:
        output = Path(args.output).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report + "\n", encoding="utf-8")
        print(f"[保存] {output}", file=sys.stderr)


if __name__ == "__main__":
    main()
