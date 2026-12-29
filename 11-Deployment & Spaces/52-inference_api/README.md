# 52 推理 API

没有显卡也能使用开源模型：通过 Hugging Face 的 Inference Providers 和 Inference Endpoints，调用云端的对话、图文、向量和文生图模型。

## 学习目标

- 安全地配置 `HF_TOKEN`，用 `InferenceClient` 发送请求
- 完成对话、流式输出、结构化输出和工具调用
- 用 `:fastest`、`:cheapest` 后缀或 `provider` 参数选择服务商
- 用 OpenAI SDK 调用同样的模型，方便迁移已有项目
- 调用图文、文本向量和文生图模型，并实现简单的语义搜索
- 用 `AsyncInferenceClient` 并发处理批量请求
- 判断何时需要 Inference Endpoints，并管理它的创建、暂停与恢复

建议先学习 `37-chat_template` 和 `40-tool_use_and_agents`。

## 三种方式对比

| 对比项 | 本地 GPU | Inference Providers | Inference Endpoints |
|------|------|------|------|
| 是否需要显卡 | 需要 | 不需要 | 不需要，云端机器由你独享 |
| 开始使用 | 下载模型、配置环境 | 有 Token 即可 | 选择硬件，等待部署 |
| 可用的模型 | 显存放得下的任意模型 | 服务商已经提供的模型 | Hub 上的大部分模型，包括私有模型 |
| 计费方式 | 硬件与电费 | 按用量 | 按运行时间，空闲时也收费 |
| 延迟 | 稳定，没有网络开销 | 受服务商负载影响 | 较稳定；缩容到零后有冷启动 |
| 扩容 | 自己购买硬件 | 由服务商负责 | 自动扩缩容，可以缩容到零 |
| 数据去向 | 留在本地 | 发送给第三方服务商 | 发送到专属端点，可以配置私有网络 |
| 适合场景 | 学习原理、训练、敏感数据 | 原型验证、请求量小或波动大 | 微调后的模型、生产环境、合规要求 |

**如何选择**：先用 Inference Providers 验证想法。需要私有模型、稳定延迟或独立环境时，再升级到 Inference Endpoints。如果数据不能离开本地，请使用本地 GPU，或参考 `53-serving_and_vllm` 自己搭建服务。

## 环境准备

本章只需要 CPU 和网络。Python 3.10 及以上，接口依据 `huggingface_hub` 2.8.0 编写。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows：.venv\Scripts\activate

pip install -U huggingface_hub openai Pillow
pip install -U numpy             # feature_extraction 需要
pip install jupyter              # 使用 VS Code 等自带环境时无需安装
```

然后登录，二选一：

```bash
hf auth login                    # 个人电脑：按提示登录一次
export HF_TOKEN=...              # 服务器或 CI：由密钥管理工具注入，不要写进脚本
```

## 文件说明

| 文件 | 说明 |
|------|------|
| [`inference_api.ipynb`](./inference_api.ipynb) | 主教程，按 Step1–Step7 讲解。没有 Token 时，会自动跳过需要登录的调用 |
| [`hf_api_client.py`](./hf_api_client.py) | 命令行客户端：对话、图文、向量，以及离线自检 |

文生图的结果保存在 `outputs/` 目录，该目录已被 Git 忽略。

## 快速开始

```bash
# 离线：不需要 Token、网络和第三方库，检查请求格式、余弦相似度和流式解析
python hf_api_client.py --mode mock
python hf_api_client.py --mode mock --provider novita --stream

# 以下命令会联网，并按用量计费
python hf_api_client.py --mode chat --prompt "什么是向量检索？" --stream
python hf_api_client.py --mode chat --model Qwen/Qwen2.5-7B-Instruct:cheapest
python hf_api_client.py --mode vlm --image photo.jpg --prompt "描述这张图片"
python hf_api_client.py --mode embed --prompt "忘记密码怎么办"
```

完整参数见 `python hf_api_client.py --help`。

> 离线模式中的模型输出和向量都是预先写好的，只用来检查代码流程，不代表模型的真实效果。

## 要点速查

### 选择服务商

| 写法 | 含义 |
|------|------|
| `Qwen/Qwen2.5-7B-Instruct` | 自动选择，默认优先速度，可以在[设置页面](https://huggingface.co/settings/inference-providers)修改 |
| `Qwen/Qwen2.5-7B-Instruct:fastest` | 选择输出速度最快的 |
| `Qwen/Qwen2.5-7B-Instruct:cheapest` | 选择价格最低的 |
| `Qwen/Qwen2.5-7B-Instruct:novita` | 指定服务商，等价于 `InferenceClient(provider="novita")` |

- 后缀**只适用于对话接口**，包括图文对话。向量、文生图等任务请使用 `provider` 参数。
- 后缀和 `provider` 不要同时使用，否则会得到错误的模型名。
- 在 `huggingface_hub` 2.8 中，`novita`、`together`、`fireworks-ai` 等服务商只支持对话。其他任务可选 `hf-inference`、`deepinfra`、`fal-ai`、`replicate` 和 `wavespeed`，各家支持的任务不同。

### 使用 OpenAI SDK

已有项目只需要修改地址、密钥和模型名：

```python
import os

from openai import OpenAI

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.environ["HF_TOKEN"],
)
response = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct:fastest",
    messages=[{"role": "user", "content": "你好！"}],
)
print(response.choices[0].message.content)
```

OpenAI SDK 不会读取 `hf auth login` 保存的凭证。如果没有设置环境变量，可以改用 `huggingface_hub.get_token()`。

### 调用专属端点

```python
from huggingface_hub import InferenceClient

client = InferenceClient(base_url="https://<endpoint-url>")
```

| 操作 | 方法 | 是否继续收费 |
|------|------|------|
| 查看 | `api.list_inference_endpoints()` | — |
| 创建 | `api.create_inference_endpoint(...)` | 部署后开始收费 |
| 缩容到零 | `endpoint.scale_to_zero()` | 否，收到请求后自动启动 |
| 暂停 | `endpoint.pause()` | 否，必须手动恢复 |
| 恢复 | `endpoint.resume()` | 是 |
| 删除 | `endpoint.delete()` | 否，无法撤销 |

其中 `api = HfApi()`。Notebook 中会创建或修改端点的代码由 `ENABLE_CLOUD_MUTATION` 控制，默认为 `False`。

## Token 安全

- **不要写进代码、Notebook 或命令行参数**。使用 `hf auth login`、环境变量，或者 Spaces 的 Secrets。
- **只授予必要的权限**。使用细粒度 Token，只勾选调用 Inference Providers；管理端点时再单独创建一个。
- **不要放在前端**。浏览器中的 Token 对所有人可见，应当由后端转发请求。
- **只连接可信的地址**。使用 `base_url` 时，Token 会发送到那个地址。
- **本章不要设置第三方镜像**。如果把 `HF_ENDPOINT` 指向镜像站，查询模型信息时，Token 也会发送给它。
- **怀疑泄露时立即吊销**，再到[账单页面](https://huggingface.co/settings/billing)检查用量。

## 控制费用

- 账号每月有少量免费额度，具体数值和超出后的规则以[官方说明](https://huggingface.co/docs/inference-providers/pricing)为准。
- 设置 `max_tokens`，并精简历史消息。服务端不会记住对话，每次都会对全部输入计费。
- 先用少量数据测试，再批量运行，并及时保存结果，避免重复请求。
- 端点设置 `min_replica=0`、`max_replica` 和 `scale_to_zero_timeout`，用完后暂停。

## 常见问题

**提示模型不受支持，或者找不到服务商**

服务商提供的模型经常变化，本章的默认模型也可能下架。运行 Notebook 的 Step1 查看当前的服务商，或在[模型列表](https://huggingface.co/models?inference_provider=all&sort=trending)中选择替代品。

**返回 401、402、403 或 429**

| 状态码 | 原因 | 处理方法 |
|------|------|------|
| 401 | Token 无效 | 重新登录 |
| 402 | 额度用完 | 查看账单页面 |
| 403 | Token 权限不足 | 添加调用 Inference Providers 的权限 |
| 429 | 请求过于频繁 | 降低并发，延长间隔后重试 |

**请求长时间没有响应，或者返回 504**

`InferenceClient` 默认不限制等待时间，请设置 `timeout`。生成长文本时，使用 `stream=True`。

**回答是空的**

推理模型会先输出思考过程，`max_tokens` 太小时，可能还没有开始回答就结束了。请增大 `max_tokens`。

**工具调用或 `response_format` 不起作用**

这取决于服务商是否支持。请更换服务商，并始终检查返回的内容。

**国内无法访问**

推理请求必须能够访问 `router.huggingface.co`，下载模型用的镜像站不能代替它。

## 参考资料

- [Inference Providers 文档](https://huggingface.co/docs/inference-providers)
- [`InferenceClient` 使用指南](https://huggingface.co/docs/huggingface_hub/guides/inference)
- [用 Python 管理 Inference Endpoints](https://huggingface.co/docs/huggingface_hub/guides/inference_endpoints)
- [Inference Endpoints 文档](https://huggingface.co/docs/inference-endpoints)
- [对话模板：第 37 章](../../07-LLM%20Generation%20&%20Agents/37-chat_template/README.md)
- [工具调用与智能体：第 40 章](../../07-LLM%20Generation%20&%20Agents/40-tool_use_and_agents/README.md)
