# 38 文本生成与流式输出

学会控制大语言模型“怎么说话”：选择合适的解码策略，逐字输出结果，并用小模型加速大模型。

## 学习目标

- 用 `GenerationConfig` 管理、保存和加载生成参数，理解参数的优先级
- 区分贪心解码、束搜索和采样，会调 `temperature`、`top_k`、`top_p`、`min_p`
- 用 `repetition_penalty` 和 `no_repeat_ngram_size` 控制重复
- 用 `TextStreamer` 和 `TextIteratorStreamer` 实现逐字输出，并正确处理子线程的异常与中断
- 用左填充进行批量生成
- 用 `stop_strings` 和自定义 `StoppingCriteria` 提前停止
- 用 `assistant_model` 进行辅助解码（投机解码）

## 解码策略对比

| 策略 | 关键参数 | 结果是否固定 | 速度与显存 | 适合场景 |
|------|---------|------------|-----------|---------|
| 贪心解码 | `do_sample=False` | 固定 | 最省 | 信息抽取、分类、计算等有标准答案的任务 |
| 束搜索 | `num_beams=4`、`early_stopping=True` | 固定 | 计算量和缓存大致随 `num_beams` 成倍增加 | 翻译、摘要等输出比较固定的任务 |
| 采样 | `do_sample=True`、`temperature`、`top_p` / `min_p` | 随机，可用种子复现 | 与贪心接近 | 对话、创意写作 |
| 辅助解码 | `assistant_model=草稿模型` | 取决于是否采样 | 可能更快，但要多加载一个模型 | 单条请求、目标模型远大于草稿模型 |

辅助解码不是独立的选词策略，而是贪心解码或采样的加速方法，不会降低目标模型的输出质量。

**不知道怎么选时**：有标准答案的任务用贪心解码；对话从 `temperature=0.7`、`top_p=0.9` 开始；想要更有创意，可以尝试 `temperature=1.0–1.3` 搭配 `min_p=0.05–0.1`。

## 环境准备

**硬件**：代码会按 CUDA → MPS → CPU 的顺序自动选择设备。

| 设备 | Step1–Step6 与命令行工具（0.5B） | Step7 辅助解码（0.5B + 1.5B） |
|------|-------------------------------|------------------------------|
| NVIDIA GPU（8 GB 显存） | 流畅 | 可以运行 |
| Apple Silicon（MPS） | 流畅 | 建议 16 GB 及以上内存 |
| 仅 CPU | 可以运行，速度较慢 | 建议 16 GB 及以上内存，也可以跳过 |

**下载量**：默认模型 `Qwen/Qwen2.5-0.5B-Instruct` 约 1 GB；Step7 的 `Qwen/Qwen2.5-1.5B-Instruct` 约 3 GB，把 `RUN_ASSISTED` 改为 `False` 即可跳过。

**软件**：Python 3.10 及以上，`transformers` 5.0 及以上。

> ⚠️ 请为本章单独创建虚拟环境。仓库根目录的 `requirements.txt` 面向旧章节，固定使用 `transformers==4.42.4`，与本章不兼容。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows：.venv\Scripts\activate

# NVIDIA GPU 用户请先按 https://pytorch.org/get-started/locally/ 安装对应版本的 PyTorch
pip install -U "transformers>=5.0" torch accelerate
pip install jupyter              # 使用 VS Code 等自带环境时无需安装
```

国内网络可以在运行前设置镜像：`export HF_ENDPOINT=https://hf-mirror.com`。

## 文件说明

| 文件 | 说明 |
|------|------|
| [`generation_and_streaming.ipynb`](./generation_and_streaming.ipynb) | 主教程，按 Step1–Step7 讲解 |
| [`streaming_chat_cli.py`](./streaming_chat_cli.py) | 命令行对话工具：逐字输出，支持单轮和多轮对话 |

Notebook 保存的生成配置位于 `outputs/` 目录，该目录已被 Git 忽略。

## 运行命令行工具

```bash
python streaming_chat_cli.py --help

# 单轮：回答完即退出
python streaming_chat_cli.py --prompt "用三句话介绍一下长城"

# 多轮：不传 --prompt 时进入交互模式
python streaming_chat_cli.py

# 调整生成参数
python streaming_chat_cli.py --prompt "写一首关于秋天的小诗" \
    --temperature 0.9 --top-p 0.95 --max-new-tokens 200

# 温度为 0 时使用贪心解码，结果固定
python streaming_chat_cli.py --prompt "1+1=？" --temperature 0

# 换用其他对话模型
python streaming_chat_cli.py --model Qwen/Qwen3-0.6B
```

交互模式下，输入 `/clear` 清空历史，输入 `/exit` 退出，生成过程中按 `Ctrl+C` 可以打断当前回答。

> Qwen3 默认会先输出 `<think>` 思考过程，再给出正式回答，属于正常现象。

## 常见问题

**设置了 `do_sample=False`，结果却和预期的贪心解码不同**

没有设置的参数会沿用模型自带的 `generation_config`。例如 Qwen2.5-0.5B-Instruct 自带 `repetition_penalty=1.1`，需要显式设为 `1.0` 才能关闭。

**批量生成的结果混乱，单条却正常**

检查是否设置了 `tokenizer.padding_side = "left"`，以及是否传入了 `attention_mask`。

**使用 `TextIteratorStreamer` 时程序卡住**

通常是子线程中的 `generate` 出错，主线程一直收不到结束信号。请捕获子线程的异常并调用 `streamer.end()`，写法见 Notebook 的 Step4。

**使用 `stop_strings` 时报错**

需要同时传入 `tokenizer=tokenizer`。

**辅助解码没有变快**

草稿模型本身也有开销，两个模型大小接近时往往没有收益。请换用更大的目标模型，或者调整草稿模型的 `generation_config.num_assistant_tokens`。

## 参考资料

- [文本生成指南](https://huggingface.co/docs/transformers/llm_tutorial)
- [解码策略](https://huggingface.co/docs/transformers/generation_strategies)
- [辅助解码](https://huggingface.co/docs/transformers/assisted_decoding)
- [生成相关 API](https://huggingface.co/docs/transformers/main_classes/text_generation)
