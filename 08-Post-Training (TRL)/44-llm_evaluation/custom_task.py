"""Lighteval 自定义中文评测任务模板

包含三个迷你任务，对应三类最常见的需求：
    zh_math_mini        数学应用题：生成式，从回答中提取数字后比较
    zh_choice_mini      四选一选择题：对数似然，比较 A/B/C/D 的概率
    zh_sentiment_mini   情感分类：生成式，从回答中提取标签后比较

用法示例：
    python custom_task.py                  # 离线自检：检查提示词、答案提取和任务配置，不加载模型
    python custom_task.py --export-data    # 把内置示例数据写成 JSONL，正式评测前需要先执行一次

    lighteval accelerate "model_name=Qwen/Qwen2.5-0.5B-Instruct" "zh_math_mini|2" \
        --custom-tasks custom_task.py --output-dir outputs/evals --save-details

数据目录默认是当前目录下的 outputs/zh_eval_data，可以用环境变量 ZH_EVAL_DATA_DIR 修改。
换成自己的数据时，只需保持字段名一致；也可以把 hf_repo 改成 Hub 上的数据集名称。
"""

import argparse
import json
import os
import re
import unicodedata
import warnings
from decimal import Decimal
from pathlib import Path

import numpy as np
from lighteval.metrics.metrics import Metrics
from lighteval.metrics.metrics_sample import SampleLevelComputation
from lighteval.metrics.utils.metric_utils import SampleLevelMetric
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc, SamplingMethod

DATA_DIR = Path(os.environ.get("ZH_EVAL_DATA_DIR", "outputs/zh_eval_data")).expanduser().resolve()

# ------------------------------------------------------------
# 一、示例数据：train 只用来提供 few-shot 示例，test 用来评测
# ------------------------------------------------------------
SAMPLE_DATA = {
    "zh_math_mini": {
        "train": [
            {"question": "小红有 12 支铅笔，送给同学 5 支，又买了 8 支。她现在有多少支铅笔？",
             "solution": "送出后剩下 12 - 5 = 7 支，再加上新买的，一共 7 + 8 = 15 支。", "answer": "15"},
            {"question": "一本书有 120 页，小刚每天看 15 页，看了 6 天后还剩多少页？",
             "solution": "6 天看了 15 × 6 = 90 页，还剩 120 - 90 = 30 页。", "answer": "30"},
        ],
        "test": [
            {"question": "果园里有 36 棵苹果树，梨树的棵数是苹果树的 2 倍。两种树一共有多少棵？",
             "solution": "梨树有 36 × 2 = 72 棵，一共 36 + 72 = 108 棵。", "answer": "108"},
            {"question": "一件上衣原价 250 元，打八折后再减 20 元，实际要付多少元？",
             "solution": "打折后是 250 × 0.8 = 200 元，再减 20 元，要付 180 元。", "answer": "180"},
            {"question": "甲乙两地相距 300 千米，汽车从甲地出发，每小时行驶 65 千米，4 小时后离乙地还有多少千米？",
             "solution": "4 小时行驶 65 × 4 = 260 千米，还有 300 - 260 = 40 千米。", "answer": "40"},
            {"question": "学校买了 8 箱牛奶，每箱 24 瓶，平均分给 6 个班，每个班分到多少瓶？",
             "solution": "一共 8 × 24 = 192 瓶，每个班分到 192 ÷ 6 = 32 瓶。", "answer": "32"},
            {"question": "一个长方形花坛长 9 米，宽 6 米，它的周长是多少米？",
             "solution": "周长是 (9 + 6) × 2 = 30 米。", "answer": "30"},
            {"question": "妈妈买了 3 千克苹果，每千克 8.5 元，付了 50 元，应找回多少元？",
             "solution": "苹果一共 8.5 × 3 = 25.5 元，应找回 50 - 25.5 = 24.5 元。", "answer": "24.5"},
        ],
    },
    "zh_choice_mini": {
        "train": [
            {"question": "水的化学式是什么？", "A": "CO2", "B": "O2", "C": "H2O", "D": "NaCl", "answer": "C"},
            {"question": "我国陆地面积最大的省级行政区是哪一个？",
             "A": "新疆", "B": "西藏", "C": "内蒙古", "D": "青海", "answer": "A"},
        ],
        "test": [
            {"question": "一般认为，《红楼梦》前八十回的作者是谁？",
             "A": "吴承恩", "B": "曹雪芹", "C": "施耐庵", "D": "罗贯中", "answer": "B"},
            {"question": "太阳系中体积最大的行星是哪一颗？",
             "A": "地球", "B": "火星", "C": "木星", "D": "土星", "answer": "C"},
            {"question": "二进制数 1011 等于十进制的多少？", "A": "11", "B": "10", "C": "13", "D": "9", "answer": "A"},
            {"question": "我国最长的河流是哪一条？",
             "A": "黄河", "B": "珠江", "C": "黑龙江", "D": "长江", "answer": "D"},
            {"question": "成语“画蛇添足”比喻什么？",
             "A": "做事认真", "B": "做了多余的事，反而弄巧成拙", "C": "画技高超", "D": "半途而废", "answer": "B"},
            {"question": "光在真空中的传播速度大约是多少？",
             "A": "每秒 340 米", "B": "每秒 3 千米", "C": "每秒 30 万千米", "D": "每秒 300 万千米", "answer": "C"},
        ],
    },
    "zh_sentiment_mini": {
        "train": [
            {"text": "房间干净，前台也很热情，下次还来。", "label": "正面"},
            {"text": "空调坏了一整晚，打电话也没人管。", "label": "负面"},
            {"text": "酒店位于火车站附近，共有十二层。", "label": "中性"},
        ],
        "test": [
            {"text": "早餐种类丰富，味道超出预期。", "label": "正面"},
            {"text": "隔音太差，隔壁说话听得一清二楚，根本睡不好。", "label": "负面"},
            {"text": "入住时间是下午两点，退房时间是中午十二点。", "label": "中性"},
            {"text": "老板主动帮忙搬行李，还送了水果，非常贴心。", "label": "正面"},
            {"text": "图片和实物完全不符，退款还拖了两周。", "label": "负面"},
            {"text": "这款杯子的容量是 500 毫升，有三种颜色。", "label": "中性"},
        ],
    },
}


def export_sample_data(data_dir=DATA_DIR):
    """写成 <目录>/<任务名>/{train,test}.jsonl，load_dataset 会按文件名识别划分。"""
    for task_name, splits in SAMPLE_DATA.items():
        task_dir = Path(data_dir) / task_name
        task_dir.mkdir(parents=True, exist_ok=True)
        for split, rows in splits.items():
            lines = [json.dumps(row, ensure_ascii=False) for row in rows]
            (task_dir / f"{split}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return Path(data_dir)


# ------------------------------------------------------------
# 二、提示词函数：把一行数据转换成 Doc
# ------------------------------------------------------------
# 约定：query 以 instruction 开头。拼接 few-shot 示例时，Lighteval 会据此去掉重复的说明
MATH_INSTRUCTION = "请解答下面的数学题。先写出计算过程，最后单独一行以“答案：数字”的形式给出结果。\n\n"
CHOICE_INSTRUCTION = "以下是单项选择题，请直接给出正确答案的选项字母。\n\n"
SENTIMENT_INSTRUCTION = "请判断下面这条评论的情感，只输出一个词：正面、负面或中性。\n\n"

CHOICE_LETTERS = ["A", "B", "C", "D"]
SENTIMENT_LABELS = ["正面", "负面", "中性"]


def zh_math_prompt(line, task_name=None):
    return Doc(
        task_name=task_name,
        instruction=MATH_INSTRUCTION,
        query=f"{MATH_INSTRUCTION}问题：{line['question']}\n解答：",
        # 标准答案带有解题过程，作为 few-shot 示例时可以示范格式；打分时只提取其中的数字
        choices=[f"{line['solution']}\n答案：{line['answer']}"],
        gold_index=0,
    )


def zh_choice_prompt(line, task_name=None):
    options = "\n".join(f"{letter}. {line[letter]}" for letter in CHOICE_LETTERS)
    return Doc(
        task_name=task_name,
        instruction=CHOICE_INSTRUCTION,
        query=f"{CHOICE_INSTRUCTION}问题：{line['question']}\n{options}\n答案：",
        # 对数似然任务会分别计算每个候选项的概率
        choices=CHOICE_LETTERS,
        gold_index=CHOICE_LETTERS.index(line["answer"]),
    )


def zh_sentiment_prompt(line, task_name=None):
    return Doc(
        task_name=task_name,
        instruction=SENTIMENT_INSTRUCTION,
        query=f"{SENTIMENT_INSTRUCTION}评论：{line['text']}\n情感：",
        choices=[line["label"]],
        gold_index=0,
    )


# ------------------------------------------------------------
# 三、指标：先用规则提取答案，再做精确匹配
# ------------------------------------------------------------
def extract_number(text):
    """优先取最后一个“答案：”后面的数字，没有时取全文最后一个数字；找不到时返回空字符串。"""
    text = re.sub(r"(?<=\d)[,，](?=\d{3}(?!\d))", "", text)  # 去掉千分位逗号：1,200 → 1200
    text = unicodedata.normalize("NFKC", text)  # 全角转半角：１８ → 18
    number = r"-?\d+(?:\.\d+)?"
    # 允许中间出现少量其他字符，例如“答案是 **18**”或“答案：\boxed{18}”
    matches = re.findall(rf"答案[^\d\-\n]{{0,10}}({number})", text) or re.findall(number, text)
    if not matches:
        return ""
    # 统一数字的写法：18.0 与 18 视为相同
    return format(Decimal(matches[-1]).normalize(), "f")


def extract_label(text):
    """回答中恰好出现一种标签时返回它；没有出现或出现多种时，视为无效回答。"""
    found = [label for label in SENTIMENT_LABELS if label in text]
    return found[0] if len(found) == 1 else ""


class ExtractedExactMatch(SampleLevelComputation):
    """用同一个函数处理模型回答和标准答案，提取结果相同记 1 分，否则记 0 分。"""

    def __init__(self, extract_fn):
        self.extract_fn = extract_fn

    def compute(self, model_response: ModelResponse, doc: Doc, **kwargs) -> float:
        prediction = self.extract_fn(model_response.final_text[0])
        gold = self.extract_fn(doc.get_golds()[0])
        return float(prediction != "" and prediction == gold)


zh_number_match = SampleLevelMetric(
    metric_name="zh_number_match",
    higher_is_better=True,
    category=SamplingMethod.GENERATIVE,
    sample_level_fn=ExtractedExactMatch(extract_number),
    corpus_level_fn=np.mean,
)

zh_label_match = SampleLevelMetric(
    metric_name="zh_label_match",
    higher_is_better=True,
    category=SamplingMethod.GENERATIVE,
    sample_level_fn=ExtractedExactMatch(extract_label),
    corpus_level_fn=np.mean,
)


# ------------------------------------------------------------
# 四、任务配置：Lighteval 通过 TASKS_TABLE 发现任务
# ------------------------------------------------------------
def build_task(name, prompt_function, metrics, **kwargs):
    return LightevalTaskConfig(
        name=name,
        prompt_function=prompt_function,
        hf_repo=str(DATA_DIR / name),  # 本地目录；也可以写成 "用户名/数据集名"
        hf_subset="default",
        hf_avail_splits=["train", "test"],
        evaluation_splits=["test"],
        few_shots_split="train",  # 示例必须来自训练集，避免泄漏测试题
        few_shots_select="sequential",  # 按顺序选取，保证每次的示例相同
        metrics=metrics,
        version=0,  # 修改提示词、数据或指标后应当加 1
        **kwargs,
    )


TASKS_TABLE = [
    build_task(
        "zh_math_mini",
        zh_math_prompt,
        [zh_number_match],
        generation_size=512,  # 需要写出计算过程，长度要留够
        stop_sequence=["\n问题："],  # 防止基座模型接着编写下一道题
    ),
    # 只比较选项的概率，不生成文本，因此不需要生成参数
    build_task("zh_choice_mini", zh_choice_prompt, [Metrics.loglikelihood_acc]),
    build_task(
        "zh_sentiment_mini",
        zh_sentiment_prompt,
        [zh_label_match],
        generation_size=16,
        stop_sequence=["\n"],
    ),
]

# 作为自定义任务被导入时，提前提示缺少数据，避免出现难以理解的加载错误
if __name__ != "__main__" and not DATA_DIR.exists():
    warnings.warn(f"没有找到评测数据目录 {DATA_DIR}，请先运行：python custom_task.py --export-data")


# ------------------------------------------------------------
# 五、离线自检：不加载模型，也不访问网络
# ------------------------------------------------------------
def self_test():
    prompt_functions = {
        "zh_math_mini": zh_math_prompt,
        "zh_choice_mini": zh_choice_prompt,
        "zh_sentiment_mini": zh_sentiment_prompt,
    }

    print("[自检] 1/3 提示词格式")
    for task_name, prompt_function in prompt_functions.items():
        for split, rows in SAMPLE_DATA[task_name].items():
            for row in rows:
                doc = prompt_function(row, task_name)
                assert doc.query.startswith(doc.instruction), f"{task_name}/{split}：query 应以 instruction 开头"
                assert 0 <= doc.gold_index < len(doc.choices), f"{task_name}/{split}：gold_index 越界"
        example = prompt_function(SAMPLE_DATA[task_name]["test"][0], task_name)
        print(f"\n--- {task_name}\n{example.query}\n[标准答案] {example.get_golds()[0]}")

    print("\n[自检] 2/3 答案提取与打分")
    math_doc = zh_math_prompt({"question": "测试", "solution": "略", "answer": "1200"}, "zh_math_mini")
    label_doc = zh_sentiment_prompt({"text": "测试", "label": "正面"}, "zh_sentiment_mini")
    cases = [
        # 依次为：指标、Doc、模型回答、期望得分
        (zh_number_match, math_doc, "3 × 400 = 1200\n答案：1200", 1.0),
        (zh_number_match, math_doc, "答案是 **1,200** 元。", 1.0),
        (zh_number_match, math_doc, "答案：１２００", 1.0),
        (zh_number_match, math_doc, "所以一共是 1200.0 元", 1.0),
        (zh_number_match, math_doc, "先算出 1200\n答案：1300", 0.0),
        (zh_number_match, math_doc, "我不知道。", 0.0),
        (zh_label_match, label_doc, "正面", 1.0),
        (zh_label_match, label_doc, "这条评论是正面的。", 1.0),
        (zh_label_match, label_doc, "负面", 0.0),
        (zh_label_match, label_doc, "可能是正面，也可能是负面", 0.0),
    ]
    for metric, doc, reply, expected in cases:
        score = metric.sample_level_fn.compute(model_response=ModelResponse(text=[reply]), doc=doc)
        assert score == expected, f"{metric.metric_name} 打分错误：{reply!r}，得到 {score}，期望 {expected}"
        print(f"  {metric.metric_name} | 得分 {score:.0f} | {reply!r}")

    print("\n[自检] 3/3 任务配置")
    assert {task.name for task in TASKS_TABLE} == set(SAMPLE_DATA), "TASKS_TABLE 与示例数据不一致"
    for task in TASKS_TABLE:
        print(f"  {task.name} | 数据：{task.hf_repo}")

    print("\n[完成] 自检通过。正式评测前请先运行：python custom_task.py --export-data")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lighteval 自定义中文任务：离线自检与示例数据导出")
    parser.add_argument("--export-data", action="store_true", help="把内置示例数据写成 JSONL（会覆盖同名文件）")
    if parser.parse_args().export_data:
        print(f"[数据] 已写入：{export_sample_data()}")
    else:
        self_test()
