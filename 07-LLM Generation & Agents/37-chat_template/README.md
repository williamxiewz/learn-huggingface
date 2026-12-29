# 37 Chat Template

弄懂对话模型的输入格式：用 `apply_chat_template` 代替手动拼接提示词，并学会为 SFT 训练编写带掩码的模板。

## 学习目标

- 理解手动拼接 `"Human: ... Assistant: ..."` 的问题，以及 Qwen、Llama、Mistral、Zephyr 的格式差异
- 掌握 `apply_chat_template` 的核心参数，分清推理与训练的用法
- 组织多轮对话，并用 `continue_final_message=True` 预填充回答
- 编写 Jinja2 模板，用 `{% generation %}` 标记和 `return_assistant_tokens_mask=True` 生成 SFT 标签
- 了解多模态消息的结构和 `processor.apply_chat_template`
- 用 `save_pretrained` 保存自定义模板

## 环境准备

**硬件**：仅需 CPU。本章只使用 tokenizer，不下载模型权重，Notebook 的下载量约 35 MB。

**软件**：Python 3.10 及以上，`transformers` 5.0 及以上，`jinja2` 3.1.6 及以上。

> ⚠️ 请为本章单独创建虚拟环境。仓库根目录的 `requirements.txt` 面向旧章节，固定了 `transformers==4.42.4`，与本章不兼容。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows：.venv\Scripts\activate

pip install -U transformers jinja2
pip install pillow               # 可选：运行 Step6 的 processor 示例
pip install jupyter              # 使用 VS Code 等自带环境时无需安装
```

不需要安装 PyTorch。没有安装时，Notebook 会自动用 NumPy 数组代替 PyTorch 张量。

无法直接访问 Hub 时，可以在启动 Python 或 Jupyter 之前设置镜像：`export HF_ENDPOINT=https://hf-mirror.com`。

## 文件说明

| 文件 | 说明 |
|------|------|
| [`chat_template.ipynb`](./chat_template.ipynb) | 主教程，按 Step1–Step7 讲解 |
| [`chat_template_demo.py`](./chat_template_demo.py) | 命令行演示：渲染、预填充与 assistant 掩码，支持完全离线运行 |

Notebook 保存的 tokenizer 位于 `outputs/` 目录，该目录已被 Git 忽略。

## 运行方式

### Notebook

用 Jupyter 或 VS Code 打开 `chat_template.ipynb`，从头到尾依次运行即可。

### 命令行演示

```bash
# 离线模式：只依赖 jinja2，不需要联网，也不需要安装 transformers
python chat_template_demo.py --offline-demo

# 在线模式：加载真实的 tokenizer，可以同时对比多个模型
python chat_template_demo.py --model Qwen/Qwen2.5-0.5B-Instruct
python chat_template_demo.py --model Qwen/Qwen3-0.6B HuggingFaceTB/SmolLM2-135M-Instruct

# 测试自己写的模板
python chat_template_demo.py --offline-demo --template-file my_template.jinja
```

## 参数速查

### 推理与训练

| 参数 | 推理 | 预填充 | SFT 训练 |
|------|------|-------|---------|
| 最后一条消息 | `user` | 未写完的 `assistant` | 完整的 `assistant` |
| `add_generation_prompt` | `True` | `False` | `False` |
| `continue_final_message` | `False` | `True` | `False` |
| `return_assistant_tokens_mask` | `False` | `False`（不能同时使用） | `True`，模板需包含 `{% generation %}` |
| `return_dict` | `True` | `True` | `True` |
| `return_tensors` | `"pt"` | `"pt"` | 通常不设置，由数据整理器组成批次 |
| 渲染结果的结尾 | `<\|im_start\|>assistant\n` | 预填充的文本 | `回答<\|im_end\|>\n` |

结尾一行以 ChatML 格式为例。

### tokenizer 与 processor 的默认值

| 参数 | `tokenizer.apply_chat_template` | `processor.apply_chat_template` |
|------|------|------|
| `tokenize` | `True` | `False` |
| `return_dict` | `True`（v4 中为 `False`） | `False` |

## 常见问题

**`assistant_masks` 全是 0**

模板中没有 `{% generation %}` 标记。transformers 只会给出警告，不会报错。许多模型的自带模板都没有这个标记，需要自己添加，方法见 Step5。

**模型答完后停不下来**

推理时，检查是否使用了模型自带的模板，以及 `add_generation_prompt=True`。如果是自己微调的模型，检查结束符（如 `<|im_end|>`）是否参与了损失计算。

**提示词开头出现两个 BOS**

先渲染成文本再分词时，漏掉了 `add_special_tokens=False`。建议直接使用 `tokenize=True`。

**提示 tokenizer 没有设置 `chat_template`**

通常说明加载的是基座模型。请换用 `Instruct` 或 `Chat` 版本，或者自行设置模板。

**传入的参数没有效果**

不认识的参数会直接传给模板，写错名称也不会报错。请用 `tokenize=False` 打印结果来确认。

## 参考资料

- [Chat Templates 官方文档](https://huggingface.co/docs/transformers/chat_templating)
- [编写自定义模板](https://huggingface.co/docs/transformers/chat_templating_writing)
- [多模态对话模板](https://huggingface.co/docs/transformers/chat_templating_multimodal)
- [Jinja2 模板语法](https://jinja.palletsprojects.com/en/stable/templates/)
