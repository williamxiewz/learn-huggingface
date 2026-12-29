# 53 模型服务化：transformers serve、vLLM 与 TEI

第 52 章调用别人部署好的模型，本章自己搭建服务：对话模型用 `transformers serve` 或 vLLM，向量模型用 TEI，再用同一套 OpenAI 客户端调用它们。

**没有 GPU 也能学习**：Notebook 和压测脚本默认使用内置的模拟服务，完全离线，不下载模型。

## 学习目标

学完本章，你将能够：

- 解释连续批处理、分页注意力和前缀缓存分别解决了什么问题
- 用 `transformers serve` 快速搭建本地服务，并了解它的限制
- 用 vLLM 部署高并发服务，加载多个 LoRA，并用 `--model-impl transformers` 运行新模型
- 用 TEI 提供向量和重排序接口，搭建 RAG 的检索部分
- 用 `openai.OpenAI` 完成对话、流式输出、工具调用和结构化输出
- 测量 TTFT、TPOT 和吞吐量，找到服务的容量上限

## 文件说明

| 文件 | 内容 |
|---|---|
| [`serving_and_vllm.ipynb`](./serving_and_vllm.ipynb) | 主教程，按 Step1–Step7 讲解 |
| [`load_test_client.py`](./load_test_client.py) | 并发压测脚本，只用标准库，内置 OpenAI 兼容的模拟服务 |

## 怎么选

| | `transformers serve` | vLLM | SGLang | TEI | TGI |
|---|---|---|---|---|---|
| 定位 | 轻量服务 | 高吞吐生产服务 | 高吞吐生产服务 | 向量与重排序 | ⚠️ **维护模式** |
| 适合 | 本地开发、评测、少量用户 | 大多数高并发场景 | 多轮对话、Agent 等共享前缀较多的场景 | RAG 检索 | 仅维护已有服务 |
| 模型支持 | Transformers 支持的生成模型 | 主流模型，其余可用 Transformers 后端 | 主流模型 | Embedding、Reranker、文本分类 | 不再重点更新 |
| 连续批处理 | 需要加 `--continuous-batching` | 默认开启 | 默认开启 | 自动合并请求 | 默认开启 |
| 多个 LoRA | 没有专门选项 | ✅ | ✅ | ❌ | ✅ |
| 工具调用 | ⚠️ 部分模型，忽略 `tool_choice` | ✅ | ✅ | ❌ | ✅ |
| 结构化输出 | ❌ 忽略 `response_format` | ✅ | ✅ | ❌ | ✅ |
| 密钥验证 | ❌ 需要反向代理 | `--api-key` | `--api-key` | `--api-key` | `--api-key` |
| 默认端口 | 8000 | 8000 | 30000 | 容器内为 80 | 容器内为 80 |

简单来说：

```
对话模型
├─ 自己开发、偶尔使用 ───────→ transformers serve
├─ 多人使用、上线 ───────────→ vLLM；共享前缀很多时，同时测试 SGLang
└─ 刚发布、vLLM 还未适配 ────→ vLLM + --model-impl transformers

向量或重排序模型 ────────────→ TEI
```

**关于 TGI**：Hugging Face 的 Text Generation Inference 已进入维护模式，只接受小的修复。官方建议改用 vLLM、SGLang 等引擎，轻量场景可以使用 `transformers serve`。

## 环境准备

客户端（Notebook）：

```bash
pip install -U openai jupyter
```

`load_test_client.py` 不需要安装任何依赖，Python 3.10 及以上即可运行。

服务端按需安装。`transformers` v5 和 vLLM 都与仓库根目录的 `requirements.txt` 不兼容，**请分别新建虚拟环境**：

```bash
pip install -U "transformers[serving]"   # 轻量服务
pip install -U vllm                      # 高吞吐服务，推荐 Linux + NVIDIA GPU
```

**验证情况**

- 本章的 Notebook 和脚本**尚未实际运行**，请先执行 `python load_test_client.py`，确认离线流程正常。
- `transformers serve` 的参数和行为已对照 5.27.1 源码核对。
- vLLM、SGLang、TEI 的命令按照它们公开的用法编写，没有实机测试。这些项目更新很快，参数请以所装版本的 `--help` 为准。

## 启动命令速查

### transformers serve

```bash
# 固定一个模型，并开启连续批处理
transformers serve Qwen/Qwen2.5-0.5B-Instruct --continuous-batching

# 按请求加载模型，空闲 300 秒后释放
transformers serve

# 4-bit 加载（需要 bitsandbytes）
transformers serve Qwen/Qwen2.5-7B-Instruct --quantization bnb-4bit
```

### vLLM

```bash
# 基本用法，开启密钥验证和工具调用。运行客户端的终端也要设置这个环境变量
export SERVING_API_KEY="换成你自己的密钥"
vllm serve Qwen/Qwen2.5-7B-Instruct --host 0.0.0.0 --port 8000 --max-model-len 8192 \
  --api-key "$SERVING_API_KEY" --enable-auto-tool-choice --tool-call-parser hermes

# 16 GB 显卡：使用 AWQ 4-bit 模型
vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --max-model-len 8192

# 两张卡做张量并行
vllm serve Qwen/Qwen2.5-7B-Instruct --tensor-parallel-size 2

# 加载 LoRA，请求时把 model 写成 my_lora
vllm serve Qwen/Qwen2.5-7B-Instruct --enable-lora --max-lora-rank 64 --lora-modules my_lora=./outputs/my_lora

# 使用 Transformers 中的模型代码
vllm serve 组织名/新模型 --model-impl transformers
```

使用 Docker：

```bash
docker run --gpus all --ipc=host -p 127.0.0.1:8000:8000 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  vllm/vllm-openai:latest --model Qwen/Qwen2.5-7B-Instruct --max-model-len 8192
```

`--ipc=host` 让容器使用主机的共享内存，多卡通信时需要。

### SGLang

```bash
python -m sglang.launch_server --model-path Qwen/Qwen2.5-7B-Instruct --host 0.0.0.0 --port 30000
```

### TEI

```bash
# 向量服务
docker run --gpus all -p 127.0.0.1:8080:80 -v "$PWD/data:/data" \
  ghcr.io/huggingface/text-embeddings-inference:latest --model-id BAAI/bge-m3

# 重排序服务：一个进程只能加载一个模型，所以需要另一个容器
docker run --gpus all -p 127.0.0.1:8081:80 -v "$PWD/data:/data" \
  ghcr.io/huggingface/text-embeddings-inference:latest --model-id BAAI/bge-reranker-v2-m3

# 测试
curl http://localhost:8080/v1/embeddings -H "Content-Type: application/json" \
  -d '{"model": "BAAI/bge-m3", "input": ["你好"]}'
curl http://localhost:8081/rerank -H "Content-Type: application/json" \
  -d '{"query": "忘记密码怎么办", "texts": ["通过手机验证码重置密码", "三到五天送达"]}'
```

没有 GPU 时，去掉 `--gpus all`，并把镜像标签换成 `cpu-latest`。

> 上面的 Docker 命令只允许本机访问。`latest` 适合学习，正式部署请固定版本号。

## 压测脚本

```bash
# 离线：启动模拟服务并压测
python load_test_client.py
python load_test_client.py --mode mock-bench --mock-slots 1        # 模拟没有连续批处理的服务

# 压测真实服务
python load_test_client.py --mode bench --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-7B-Instruct
python load_test_client.py --mode bench --concurrency 1 8 32 64 --max-tokens 256 --ignore-eos --json result.json

# 只查看请求内容，不发送
python load_test_client.py --mode bench --dry-run

# 只启动模拟服务，供 curl 或其他程序调用
python load_test_client.py --mode mock-server --port 8000
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--mode` | `mock-bench` | 也可以选 `bench`、`mock-server` |
| `--base-url` | `http://localhost:8000/v1` | 需要包含 `/v1` |
| `--model` | 自动读取 | 服务中有多个模型时必须指定 |
| `--api-key` | 环境变量 `SERVING_API_KEY` | 没有设置时使用 `EMPTY` |
| `--concurrency` | `1 8 32` | 要测试的并发数，可以写多个 |
| `--num-requests` | 并发数的 3 倍，至少 8 个 | 正式测试建议设为几百以上 |
| `--max-tokens` / `--input-chars` | `64` / `200` | 输出 token 上限与输入文字长度 |
| `--ignore-eos` | 关闭 | 固定输出长度。vLLM、SGLang 支持；`transformers serve` 会返回 422 |
| `--mock-slots` | `8` | 模拟服务最多同时处理多少个请求 |

**怎样看结果**：模拟服务默认每个请求需要 `50 + 63 × 10 = 680` 毫秒，因此单并发的理论吞吐量约为 94 tok/s，8 并发约为 750 tok/s。并发数增加到 32 时，吞吐量不会继续增长，TTFT 则会上升到约 2 秒，因为请求都在排队。实际数字会因系统计时误差而略低。

这些数字由参数推算得出，**不代表任何模型的真实性能**。

## 硬件要求

| 场景 | 建议 |
|---|---|
| Notebook、模拟服务 | 任意 CPU |
| `transformers serve` + 0.5B 模型 | CPU 或 Mac 可以运行，适合体验流程 |
| TEI | 小模型用 CPU 即可，请求量大时使用 GPU |
| vLLM + `Qwen2.5-7B-Instruct-AWQ` | 16 GB 显存 |
| vLLM + `Qwen2.5-7B-Instruct`（bf16） | 24 GB 显存，或两张 16 GB 显卡做张量并行 |

估算方法：

```
权重   ≈ 参数量 × 每个参数的字节数（bf16 为 2，4-bit 约为 0.5，另有少量额外占用）
KV Cache ≈ 2 × 层数 × KV 头数 × 每头维度 × 2 字节 × 所有请求的 token 总数
```

以 Qwen2.5-7B 为例，bf16 权重约 14.2 GiB，每个 token 的 KV Cache 约 56 KiB。一个占满 8192 token 的请求约需 0.44 GiB。

## 常见问题

**启动 vLLM 后，显存几乎占满了**

正常现象。vLLM 会提前把剩余显存分配给 KV Cache，用 `--gpu-memory-utilization` 控制比例。需要与其他程序共用显卡时，请调低它。

**提示显存不足，或者 KV Cache 放不下最大长度**

依次尝试：降低 `--max-model-len`、换用量化模型、使用多张卡。

**`transformers serve` 并发时很慢**

检查是否加了 `--continuous-batching`。没有开启时，请求会逐个处理。

**返回 400，提示 `Server is pinned to ...`，或者返回 404 找不到模型**

请求中的 `model` 必须与启动时的名字完全一致。可以访问 `/v1/models` 查看。

**`transformers serve` 返回 422**

请求中包含它不认识的参数，例如 `ignore_eos`、`top_k`。去掉后重试。

**结构化输出不符合要求**

`transformers serve` 会忽略 `response_format`，请改用 vLLM。无论使用哪种服务，客户端都应验证结果。

**流式输出一次性全部返回**

通常是反向代理缓冲了响应。Nginx 需要设置 `proxy_buffering off;`。

**连接本机服务时报 502 或超时**

可能是请求走了系统代理。先执行 `export NO_PROXY=localhost,127.0.0.1`，再运行程序。

## 安全提醒

- 不要把没有密钥的服务监听在 `0.0.0.0` 上或暴露到公网。
- vLLM 的 `--api-key` 只保护 `/v1` 开头的接口，其他接口需要在反向代理中限制。
- 运行时加载 LoRA（`VLLM_ALLOW_RUNTIME_LORA_UPDATING`）只应在可信的内网中开启。

完整的上线检查清单见 Notebook 的 Step7。

## 参考资料

- [Transformers：serve](https://huggingface.co/docs/transformers/serving)
- [vLLM 文档](https://docs.vllm.ai)
- [SGLang 文档](https://docs.sglang.ai)
- [Text Embeddings Inference](https://huggingface.co/docs/text-embeddings-inference)
- [Text Generation Inference](https://github.com/huggingface/text-generation-inference)（维护模式）
- [第 13 章：检索式对话](../../02-NLP%20Tasks/13-retrieval_chatbot/)
- [第 39 章：推理优化](../../07-LLM%20Generation%20%26%20Agents/39-inference_optimization/)
- [第 45 章：现代量化方案](../../09-Modern%20Quantization%20%26%20Scaling/45-modern_quantization/)
