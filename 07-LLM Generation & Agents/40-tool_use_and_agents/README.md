# 40 工具调用与智能体

让模型学会使用工具：先手写完整的工具调用循环，再用 `smolagents` 搭建智能体。默认只用 CPU，不需要 Token，也不会下载模型权重。

## 学习目标

- 用类型标注和 Google 风格 docstring 定义工具，通过 `apply_chat_template(tools=...)` 告诉模型
- 手写完整循环：生成 → 解析（含思考过程）→ 校验并执行 → 回传结果 → 最终回答
- 用 `@tool` 装饰器和 `Tool` 子类定义 `smolagents` 工具
- 理解 `ToolCallingAgent` 与 `CodeAgent` 的区别，能按场景选择
- 接入本地模型 `TransformersModel` 与云端模型 `InferenceClientModel`
- 掌握智能体的基本安全措施

建议先学习 `37-chat_template`。

## 三种方式对比

| 对比项 | 原生工具调用 | `ToolCallingAgent` | `CodeAgent` |
|---|---|---|---|
| 所属库 | `transformers` | `smolagents` | `smolagents` |
| 模型输出 | JSON，格式由模型的模板决定 | JSON | Python 代码 |
| 解析、执行与循环 | 自己编写 | 框架完成 | 框架完成 |
| 多步逻辑 | 每步一轮对话 | 每步一轮对话 | 一段代码可包含循环、条件和变量 |
| 对模型的要求 | 训练过工具调用 | 训练过工具调用 | 编程能力较强 |
| 参数检查 | 自己编写 | 检查类型，不检查 `enum` | 不检查 |
| 主要风险 | 参数不合法 | 参数不合法 | 会执行模型写的任意代码 |
| 适合场景 | 学习原理、需要完全掌控 | 步骤固定、重视安全、对接现有系统 | 多步计算、数据处理，且有隔离环境 |

**如何选择**：先考虑 `ToolCallingAgent`；任务需要大量计算或批量处理，并且能在沙箱中运行时，再用 `CodeAgent`。

## 环境准备

最新版 `transformers` 要求 Python 3.11 及以上。请使用独立的虚拟环境，不要与旧章节的 `requirements.txt` 混用。

```bash
pip install -U transformers smolagents huggingface_hub
pip install -U torch accelerate   # 仅运行本地模型时需要
```

本章在 `transformers` 5.27.1、`smolagents` 1.26.2、`huggingface_hub` 2.8.0 上测试通过。

## 文件说明

| 文件 | 说明 |
|---|---|
| `tool_use_and_agents.ipynb` | 主教程，Step1–Step7。开头的两个开关控制是否运行真实模型 |
| `agent_demo.py` | 命令行脚本，支持离线、本地、API 三种模式 |

## 快速开始

```bash
# 离线模式：不加载模型、不联网，验证 Schema 生成、参数校验和调用循环，最后输出"自检通过"
python agent_demo.py --mode schema-demo

# 本地模式：默认使用 Qwen/Qwen3-1.7B，首次运行会下载约 3.8GB
python agent_demo.py --mode local                  # 手写循环
python agent_demo.py --mode local --runner tool    # ToolCallingAgent
python agent_demo.py --mode local --model Qwen/Qwen3-0.6B --thinking

# API 模式：不需要 GPU，按用量计费
hf auth login
python agent_demo.py --mode api --runner code --model <支持 Inference Providers 的模型>
```

`--runner` 可选 `native`（手写循环）、`tool`（`ToolCallingAgent`）和 `code`（`CodeAgent`）。

> 离线模式中的"模型输出"是预先写好的剧本，用来验证代码流程，不代表模型的真实能力。

## 小模型实测

任务："在东京住 3 晚，房费一共多少日元？折合人民币多少元？"（正确结果：36000 日元，1656 元）。每种组合只测试了一次，关闭思考，使用贪心解码，结果仅供参考。

| 模型 | 手写循环 | `ToolCallingAgent` | `CodeAgent` |
|---|---|---|---|
| `Qwen/Qwen3-0.6B` | ❌ 没有调用换算工具，直接编造人民币金额 | ✅ | ❌ 反复传入错误的货币代码 |
| `Qwen/Qwen3-1.7B` | ✅ | ✅ | ❌ 没有查看返回的货币，把日元当成美元换算 |

可以得到三点经验：

- **`CodeAgent` 需要更大的模型**，1.7B 及以下不够用，建议通过 API 使用大模型
- **工具的描述和设计很重要**。可选值和返回字典的键名要写进描述文字，因为 `CodeAgent` 的提示词中没有 `enum`；能由工具完成的计算不要交给模型
- **最终回答必须核对**。模型可能不调用工具，也可能给出看似合理的错误数字

## 安全须知

原则：**把模型的所有输出都当作不可信输入**。

- **`CodeAgent` 的本地执行器不是安全沙箱**。导入限制只能减少误操作，处理网页、邮件、用户文件等不可信内容时，应使用 `executor_type="docker"` 或 `"e2b"` 等隔离环境
- **按需授权导入**。不要使用 `additional_authorized_imports=["*"]`，也不要授权 `os`、`subprocess`、`shutil` 等模块
- **使用白名单**。只执行登记过的工具，不要用 `eval()` 或 `globals()` 按名称查找函数
- **在工具内部校验参数**。Schema 只是写给模型看的说明，不会强制生效
- **不可逆操作需要人工确认**。下单、发邮件、删除数据等，把确认逻辑写在工具内部，并默认拒绝
- **防范提示词注入**。`apply_chat_template(..., sanitize_control_tokens=True)` 能防止数据伪造对话边界，但挡不住普通文字形式的诱导
- **限制资源**。设置 `max_steps`、`max_new_tokens` 和超时时间
- **保护密钥**。Token 通过 `hf auth login` 或环境变量提供，不写进代码、提示词和工具的返回结果

## 常见问题

**1. `ToolCallingAgent` 使用本地模型时，反复提示 `The JSON blob you used is invalid`？**

`TransformersModel` 会把第一个 `{` 到最后一个 `}` 当成一段 JSON，模型一次输出多个 `<tool_call>` 时就会失败。本章的 `QwenTransformersModel` 重写了 `parse_tool_calls` 来解决。思考内容中的花括号也会造成干扰，可以用 `apply_chat_template_kwargs={"enable_thinking": False}` 关闭思考。

**2. 调用 `parse_response` 时提示没有 `response_template`？**

需要分词器自带该配置，不少模型还没有。可以像 Step3 那样，通过 `schema` 参数传入自己写的模板。

**3. `get_json_schema` 报 `TypeHintParsingException` 或 `DocstringParsingException`？**

前者是参数缺少类型标注，后者是 docstring 的 `Args:` 中缺少参数说明。

**4. 换成 Docker 等远程执行器后，工具报错"变量未定义"？**

工具的源码会被发送到隔离环境中运行，因此必须自包含：在函数内部导入依赖，不引用外部的全局变量。

**5. 国内下载模型很慢？**

可以从 ModelScope 下载同名模型，再用 `--model 本地目录` 加载。

## 参考资料

- [Transformers：Tool use](https://huggingface.co/docs/transformers/chat_extras)
- [Transformers：Response parsing](https://huggingface.co/docs/transformers/chat_response_parsing)
- [smolagents 文档](https://huggingface.co/docs/smolagents)
- [smolagents：安全执行代码](https://huggingface.co/docs/smolagents/tutorials/secure_code_execution)
