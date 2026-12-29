# 48 视觉语言模型（VLM）

让语言模型看懂图片：从图文对话、小票信息提取，到用 LoRA 微调自己的视觉语言模型。

## 学习目标

- 说清 VLM 的三个组成部分，以及图片如何变成 token
- 用 `image-text-to-text` pipeline 和 `AutoModelForImageTextToText` 完成图文对话
- 掌握多模态消息格式与 `processor.apply_chat_template`
- 从小票图片中提取 JSON，并在一次对话中比较多张图片
- 编写多模态数据整理器，只对回答计算损失
- 用 LoRA 微调语言模型部分，同时保持视觉编码器不变，并了解 QLoRA 的注意事项

## VLM 的结构

```mermaid
flowchart LR
    A["图片"] --> B["视觉编码器<br/>ViT / SigLIP"]
    B --> C["投影层<br/>Projector / Connector"]
    C --> E["按位置填入<br/>图像占位符"]
    D["文本 + 图像占位符"] --> F["词嵌入"]
    F --> E
    E --> G["语言模型<br/>LLM"]
    G --> H["文本回答"]
```

| 部分 | 作用 | 微调时的常见做法 |
|------|------|------|
| 视觉编码器 | 把图片切成小块，提取图像特征 | 冻结 |
| 投影层 | 把图像特征转换成语言模型能接收的向量，并减少数量 | 冻结；图片类型差异很大时再考虑训练 |
| 语言模型 | 结合图像和文字，生成回答 | 添加 LoRA |

## 模型选择

| 模型 | 参数量 | 中文能力 | 适合场景 |
|------|------|------|------|
| `HuggingFaceTB/SmolVLM-256M-Instruct` | 约 0.26B | 弱，以英文训练为主 | **本章默认**，用来跑通流程 |
| `HuggingFaceTB/SmolVLM-500M-Instruct` | 约 0.5B | 弱 | 资源有限的英文任务 |
| `OpenGVLab/InternVL3-1B-hf` | 约 0.9B | 较好 | 轻量的中文图文任务 |
| `Qwen/Qwen2.5-VL-3B-Instruct` | 约 3.8B | 强 | **中文 OCR 与文档理解** |

- InternVL 请选择名称以 `-hf` 结尾的版本，它们可以直接用 `transformers` 加载。
- 各模型的许可证不同，商用前请查看模型页面。

## 环境准备

**硬件**：

| 任务 | SmolVLM-256M | Qwen2.5-VL-3B |
|------|------|------|
| 推理 | CPU、Apple Silicon 或任意 GPU | 建议 12 GB 及以上显存 |
| LoRA 微调 | 建议 8 GB 显存或统一内存；CPU 可以运行，但较慢 | 建议 24 GB 显存；显存不足时使用 QLoRA |

表中数值是粗略估计，实际占用与图片大小、批次大小有关。

**软件**：Python 3.10 及以上，`transformers` 5.27 及以上，`peft` 0.22 及以上，`Pillow` 10.1 及以上。

> ⚠️ 请为本章单独创建虚拟环境。仓库根目录的 `requirements.txt` 面向旧章节，固定了 `transformers==4.42.4`，与本章不兼容。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows：.venv\Scripts\activate

pip install -U transformers peft datasets accelerate Pillow
pip install -U torch torchvision # Qwen2.5-VL 的视频处理器需要 torchvision
pip install jupyter              # 使用 VS Code 等自带环境时无需安装

pip install -U trl               # 可选：用 SFTTrainer 训练，需要 1.21 及以上
pip install -U bitsandbytes      # 可选：QLoRA
```

无法直接访问 Hub 时，可以在启动 Python 或 Jupyter 之前设置镜像：`export HF_ENDPOINT=https://hf-mirror.com`。

## 文件说明

| 文件 | 说明 |
|------|------|
| [`vlm_multimodal.ipynb`](./vlm_multimodal.ipynb) | 主教程，按 Step1–Step7 讲解 |
| [`vlm_demo.py`](./vlm_demo.py) | 命令行演示：生成小票、图文推理、标签掩码 |

本章不需要准备图片，所有小票都由 PIL 生成，商家均为虚构。生成的图片和训练结果位于 `outputs/` 目录，该目录已被 Git 忽略。

## 运行方式

### Notebook

用 Jupyter 或 VS Code 打开 `vlm_multimodal.ipynb`，从头到尾依次运行即可。

### 命令行

```bash
# 离线：生成一张小票，并打印消息结构。只需要 Pillow
python vlm_demo.py --mode make-sample

# 查看训练时哪些 token 计算损失。只下载 processor，不下载权重
python vlm_demo.py --mode collator-demo

# 读取自动生成的小票，并与标准答案核对
python vlm_demo.py --mode infer
python vlm_demo.py --mode infer --model Qwen/Qwen2.5-VL-3B-Instruct

# 使用自己的图片，可以同时传入多张
python vlm_demo.py --mode infer --image a.png b.png --prompt "这两张图片有什么不同？"

# 加载 Notebook 中训练好的适配器
python vlm_demo.py --mode infer --adapter ./outputs/vlm_lora/adapter
```

完整参数见 `python vlm_demo.py --help`。

## 要点速查

### 消息格式

```python
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": pil_image},  # 也可以用 "url" 或 "path"
            {"type": "text", "text": "描述这张图片。"},
        ],
    }
]
```

推理时使用 `add_generation_prompt=True`；训练时在末尾加上 assistant 消息，并保持它为 `False`。

### LoRA 与量化

| 设置 | 实际效果 |
|------|------|
| `target_modules="all-linear"` | 除输出层外的**所有**线性层，**包括视觉编码器和投影层** |
| `target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]` | 按名称结尾匹配，SmolVLM 视觉编码器中的 `q_proj`、`k_proj`、`v_proj` **也会被选中** |
| 再加上 `exclude_modules=r".*\.(vision_model\|visual\|vision_tower)\..*"` | 只选中语言模型，本章采用这种写法 |
| `llm_int8_skip_modules=[...]` | `BitsAndBytesConfig` 中“不量化哪些模块”的参数，对 4-bit 同样有效 |

表格中的 `\|` 是 Markdown 转义，写代码时请使用 `|`。

其他量化配置大多把“不量化哪些模块”的参数叫作 `modules_to_not_convert`。如果把这个名称传给 `BitsAndBytesConfig`，它**不会报错，也不会生效**。

## 常见问题

**模型读错中文，或者只用英文回答**

默认的 SmolVLM-256M 以英文训练为主，这是正常现象。处理中文文档请换用 Qwen2.5-VL。

**模型像是没有看到问题**

检查 `content` 是否写成了列表。SmolVLM 早期版本的模板不支持字符串形式的 `content`，会悄悄丢掉文字，而且不报错。

**提示图像 token 与图像特征的数量不一致**

通常是输入被截断了。不要对 VLM 设置较小的 `max_length`；使用 `SFTTrainer` 时，请设置 `max_length=None`。需要缩短输入时，应当减小图片。

**训练时提示找不到 `messages`，或批次为空**

`Trainer` 默认会删除模型不认识的列。使用自定义整理器时，需要设置 `remove_unused_columns=False`。

**提示显存不足**

依次尝试：减小图片（见 Notebook 的 Step3）、减小批次、开启 `activation_checkpointing`、使用 QLoRA。

**小票上显示英文**

说明没有找到中文字体。Ubuntu 可以运行 `sudo apt install fonts-noto-cjk`，也可以用 `--font` 指定字体文件。

**有多张 GPU 时训练出错**

启动前设置 `CUDA_VISIBLE_DEVICES=0`，只使用一张卡。

## 参考资料

- [Image-text-to-text 任务指南](https://huggingface.co/docs/transformers/tasks/image_text_to_text)
- [多模态对话模板](https://huggingface.co/docs/transformers/chat_templating_multimodal)
- [PEFT LoRA 文档](https://huggingface.co/docs/peft/package_reference/lora)
- [SFTTrainer 官方文档](https://huggingface.co/docs/trl/sft_trainer)
- [对话模板：第 37 章](../../07-LLM%20Generation%20&%20Agents/37-chat_template/README.md)
- [TRL SFT：第 41 章](../../08-Post-Training%20%28TRL%29/41-trl_sft/README.md)
