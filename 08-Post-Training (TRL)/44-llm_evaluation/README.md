# 44 大模型评测：Lighteval

给大模型“考试”：用统一的题目、提示词和评分规则，判断微调后的模型是否真的变好了。

## 学习目标

- 理解大模型评测为什么不能只靠 accuracy 和 F1
- 区分对数似然与生成式两种评测方式，知道各自适合什么任务
- 用 `lighteval` 命令行查找任务、查看样本，并完成冒烟测试
- 用 Python 的 `Pipeline` 接口运行评测，保存 JSON 结果和逐题明细
- 用 `LightevalTaskConfig` 编写自己的中文评测任务
- 对比 Base、SFT、DPO / GRPO 的结果，并判断差异是否可信

## evaluate 与 lighteval 对比

| 对比项 | `evaluate`（[第 06 章](../../01-Getting%20Started/06-evaluate/)） | `lighteval` |
|-------|------------|-------------|
| 解决的问题 | 已有预测和标签，计算指标 | 从加载模型到输出分数的完整流程 |
| 典型场景 | 单个数据集上的分类、摘要、翻译 | 多任务基准评测 |
| 提示词与 few-shot | 自己处理 | 由任务统一定义 |
| 模型推理 | 自己处理 | 内置多种后端 |
| 评测方式 | 只比较预测结果 | 支持对数似然与生成式 |
| 逐题明细 | 自己保存 | 可保存为 Parquet |

两者并不冲突：训练分类模型时用 `evaluate` 更简单，评测大模型的综合能力时用 `lighteval`。

## 如何选择后端

| 命令 | 需要本地 GPU | 适合场景 | 注意事项 |
|------|------------|---------|---------|
| `lighteval accelerate` | 建议有 | 入门、小模型、调试 | 兼容性最好，生成式任务较慢 |
| `lighteval vllm` | 需要 | 完整评测、长回答 | 需安装 `lighteval[vllm]` |
| `lighteval sglang` | 需要 | 与 vLLM 类似 | 需另外安装 SGLang |
| `lighteval endpoint inference-providers` | 不需要 | 评测 Hub 上的大模型 | 需要 HF 令牌，可能产生费用 |
| `lighteval endpoint litellm` | 不需要 | 评测各家商业 API | 需安装 `lighteval[litellm]` 并配置密钥 |
| `lighteval eval` | 取决于模型来源 | 使用 inspect-ai 后端和日志查看器 | 只支持已适配的任务，日志格式不同 |

**不知道怎么选时**：先用 `accelerate` 跑通流程，需要完整评测时换成 `vllm`。

> - 云端接口通常不提供所需的概率，因此更适合生成式任务。
> - 本章的 `custom_task.py` 没有适配 inspect-ai，`compare_results.py` 也不能读取它的日志，请不要与 `lighteval eval` 混用。

## 常用评测基准

| 基准 | 语言 | 考察能力 | 规模 | 常见评测方式 | 任务名示例 |
|------|-----|---------|------|------------|-----------|
| MMLU | 英文 | 57 个学科的知识 | 约 1.4 万题 | 对数似然 | `mmlu:abstract_algebra` |
| C-Eval | 中文 | 52 个学科的知识 | 约 1.4 万题 | 对数似然 | 见下方命令 |
| CMMLU | 中文 | 67 个主题，含中国特色内容 | 约 1.2 万题 | 对数似然 | 见下方命令 |
| GSM8K | 英文 | 小学数学应用题 | 测试集 1319 题 | 生成式 | `gsm8k` |
| TruthfulQA | 英文 | 是否会复述常见误解 | 817 题 | 对数似然 | `truthfulqa:mc` |
| IFEval | 英文 | 能否遵守明确的格式要求 | 541 题 | 生成式 | `ifeval` |

```bash
# 中文任务属于多语言任务，默认不加载；任务名可能随版本变化，以输出为准
lighteval tasks list --load-tasks-multilingual | grep -iE "ceval|cmmlu"
```

## 环境准备

**硬件**：默认的 0.5B 模型只评测少量题目，有 8 GB 左右显存即可，CPU 也能运行但较慢。评测更大的模型或完整基准时，建议使用 16 GB 以上显存的 GPU。`compare_results.py` 只需要 CPU。

**下载量**：默认模型约 1 GB，GSM8K 数据集只有几 MB。

**软件**：Python 3.10 及以上。本章按 `lighteval` 0.13.0 的接口编写。

> ⚠️ 请为本章单独创建虚拟环境。仓库根目录的 `requirements.txt` 面向旧章节，与本章不兼容。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows：.venv\Scripts\activate

pip install -U lighteval         # 安装最新版
# pip install "lighteval==0.13.0"  # 需要与本章保持一致时，固定版本
pip install jupyter              # 使用 VS Code 等自带环境时无需安装

# 可选依赖
pip install "lighteval[vllm]"            # vLLM 后端
pip install "lighteval[extended_tasks]"  # IFEval 等扩展任务
```

国内网络可以在运行前设置镜像：`export HF_ENDPOINT=https://hf-mirror.com`。

## 文件说明

| 文件 | 说明 |
|------|------|
| [`llm_evaluation.ipynb`](./llm_evaluation.ipynb) | 主教程，按 Step1–Step7 讲解 |
| [`custom_task.py`](./custom_task.py) | 自定义中文任务模板：数学、选择题、情感分类，支持离线自检 |
| [`compare_results.py`](./compare_results.py) | 结果对比工具，输出 Markdown 表格，只依赖标准库 |

评测结果保存在 `outputs/` 目录，该目录已被 Git 忽略。

## 快速开始

以下命令都在本章目录中运行。

```bash
# 1. 查找任务，并查看一条样本
lighteval tasks list
lighteval tasks inspect "gsm8k|0" --num-samples 1 --show-config

# 2. 冒烟测试：只评测 20 题。Apple Silicon 可改为 dtype=float16，CPU 可改为 dtype=float32
lighteval accelerate "model_name=Qwen/Qwen2.5-0.5B-Instruct,dtype=bfloat16" "gsm8k|5" \
    --max-samples 20 --output-dir outputs/evals --save-details

# 3. 自定义中文任务：先自检，再导出数据，最后评测
python custom_task.py
python custom_task.py --export-data
lighteval accelerate "model_name=Qwen/Qwen2.5-0.5B-Instruct" "zh_math_mini|2,zh_choice_mini|2,zh_sentiment_mini|0" \
    --custom-tasks custom_task.py --output-dir outputs/evals --save-details

# 4. 对比结果
python compare_results.py --demo
python compare_results.py Base=outputs/evals_base SFT=outputs/evals_sft --output outputs/report.md
```

最后一条命令中的两个目录需要替换成你自己的评测结果。

任务字符串的格式是 `任务名|few-shot 数量`，例如 `gsm8k|5`。旧教程中常见的 `leaderboard|gsm8k|5` 多了一个套件前缀。其中的 `|` 是命令行的管道符，因此必须加引号。

### 对比表示例

以下是 `--demo` 输出的一部分，分数是**虚构的**：

| 任务 | 指标 | Base | SFT | Δ SFT | GRPO | Δ GRPO |
|---|---|---:|---:|---:|---:|---:|
| gsm8k (5-shot) | extractive_match | 0.320 ± 0.033 | 0.355 ± 0.034 | +0.035 ~ | 0.465 ± 0.035 | +0.145 |
| ifeval (0-shot) | prompt_level_strict_acc | 0.240 ± 0.030 | 0.395 ± 0.035 | +0.155 | 0.370 ± 0.034 | +0.130 |

`~` 表示差值在误差范围内，不能说明模型有真实变化。

## 常见问题

**分数接近 0，但模型的回答看起来是对的**

通常是答案提取规则与输出格式不匹配，或者回答被截断。请加上 `--save-details`，查看逐题明细。

**分数与官方报告不一致**

提示词、few-shot 数量、对话模板和提取规则都会影响分数。对比模型时，请用相同的设置重新评测基线。

**自定义任务提示找不到数据**

先运行 `python custom_task.py --export-data`，并确认评测命令也在本章目录中执行。使用其他目录时，请设置环境变量 `ZH_EVAL_DATA_DIR`。

**显存不足**

在模型参数中加上 `batch_size=1`，例如 `"model_name=...,batch_size=1"`。

**评测 LoRA 适配器**

建议先合并成完整模型再评测，写法见 Notebook 的 Step6。

**结果会自动上传吗**

不会。只有加上 `--push-to-hub`，或在 Python 中设置 `push_to_hub=True` 才会上传。明细包含完整的题目和回答，使用内部数据时请不要上传。

## 参考资料

- [Lighteval 文档](https://huggingface.co/docs/lighteval)
- [Lighteval 仓库](https://github.com/huggingface/lighteval)
- [MMLU 论文](https://huggingface.co/papers/2009.03300)
- [C-Eval 论文](https://huggingface.co/papers/2305.08322)
- [CMMLU 论文](https://huggingface.co/papers/2306.09212)
- [GSM8K 论文](https://huggingface.co/papers/2110.14168)
- [TruthfulQA 论文](https://huggingface.co/papers/2109.07958)
- [IFEval 论文](https://huggingface.co/papers/2311.07911)
