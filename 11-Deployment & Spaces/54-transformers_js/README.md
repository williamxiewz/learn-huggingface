# 54 Transformers.js

不需要后端，也不需要 GPU 服务器：用 Transformers.js 直接在浏览器和 Node.js 中运行 Hugging Face 模型。

## 学习目标

- 了解 Transformers.js 的工作方式，以及它与 Python 版 `transformers` 的区别
- 根据设备选择 WebGPU 或 WASM，并搭配合适的 `dtype`
- 用 Web Worker 加载模型和推理，避免页面卡住，并显示下载进度
- 在浏览器中完成情感分析、语义搜索和流式文本生成
- 在 Node.js 中完成情感分析、语义搜索和零样本分类
- 把自己微调的 PyTorch 模型导出为量化的 ONNX，并在浏览器中使用

建议先学习 `02-pipeline`。会一点 JavaScript 更好，但不是必需的。

## 工作方式

```text
PyTorch 模型 ──导出──> ONNX 模型 ──下载──> 浏览器 / Node.js
                                             └─ Transformers.js：分词、前处理、后处理
                                                  └─ ONNX Runtime：执行模型计算
```

浏览器中有两种执行方式：WebGPU 使用显卡，WASM 使用 CPU。模型文件首次使用时下载，之后从浏览器缓存中读取。推理在用户的设备上完成，输入内容不会发送给服务器。

## 与 Python 版对比

| 对比项 | Python `transformers` | Transformers.js |
|------|------|------|
| 安装 | `pip install transformers` | `npm install @huggingface/transformers`，或从 CDN 导入 |
| 运行环境 | Python | 浏览器、Node.js 等 |
| 计算后端 | PyTorch | ONNX Runtime |
| 模型格式 | 主要是 `safetensors` | ONNX，放在仓库的 `onnx/` 目录 |
| 创建 pipeline | `pipeline("text-classification", model=...)` | `await pipeline('text-classification', '...')` |
| 选择设备 | `device="cuda"` | `device: 'webgpu'` 或 `'wasm'`；Node.js 用 `'cpu'` |
| 选择精度 | `dtype=torch.float16` | `dtype: 'fp16'`、`'q8'`、`'q4'` 等 |
| 传递参数 | 关键字参数 | 放在最后的对象里：`{ max_new_tokens: 256 }` |
| 流式输出 | `TextStreamer` | `TextStreamer`，通过 `callback_function` 接收文本 |
| 训练 | 支持 | 不支持，只能推理 |

同一个任务，两边的写法几乎一样：

```python
from transformers import pipeline

classifier = pipeline("sentiment-analysis")
print(classifier("I love this!"))
```

```js
import { pipeline } from '@huggingface/transformers';

const classifier = await pipeline('sentiment-analysis');
console.log(await classifier('I love this!'));
```

> **注意包名**：请使用 `@huggingface/transformers`。网上许多旧教程使用的 `@xenova/transformers` 是 v2 时期的包名，它不支持本章用到的 `device` 和 `dtype` 参数。模型名中的 `Xenova/...` 则是 Hub 上的用户名，这些模型仍然可以使用。

## 文件说明

| 文件 | 说明 |
|------|------|
| [`index.html`](./index.html) | 浏览器示例的界面：选择任务、检测 WebGPU、显示进度与结果 |
| [`worker.js`](./worker.js) | 推理线程：加载并缓存模型，执行推理，把结果发回页面 |
| [`node_demo.mjs`](./node_demo.mjs) | Node.js 命令行示例，带离线自检 |
| [`package.json`](./package.json) | Node.js 依赖与常用命令 |

浏览器示例从 CDN 加载 Transformers.js，不需要运行 `npm install`。

## 快速开始

以下命令都在本章目录中运行：

```bash
cd "11-Deployment & Spaces/54-transformers_js"
```

### 浏览器示例

```bash
python3 -m http.server 8000 --bind 127.0.0.1
```

然后用 Chrome、Edge 等浏览器打开 <http://localhost:8000>。不能直接双击 `index.html`，因为浏览器不允许 `file://` 页面加载模块形式的 Worker。

| 任务 | 模型 | 首次下载（WASM / WebGPU） |
|------|------|------|
| 情感分析（英文） | `Xenova/distilbert-base-uncased-finetuned-sst-2-english` | `q8` 约 70 MB / `fp32` 约 270 MB |
| 语义搜索（中文） | `Xenova/bge-small-zh-v1.5` | `q8` 约 25 MB / `fp32` 约 95 MB |
| 文本生成 | `onnx-community/Qwen2.5-0.5B-Instruct` | 都是 `q4`，约 800 MB |

选择“自动”时，前两个任务使用 WASM，文本生成优先使用 WebGPU。文本生成的下载量较大，请先确认网络和内存。

### Node.js 示例

需要 Node.js 20 或更高版本。

```bash
# 离线自检：不需要安装依赖，也不下载模型
node node_demo.mjs --self-test

# 真实推理：首次运行会下载模型
npm install && node node_demo.mjs
node node_demo.mjs --task embed --text "多久能收到货？"
node node_demo.mjs --task zeroshot --text "The team won the final." --labels "sports,politics,technology"
```

完整参数见 `node node_demo.mjs --help`。

> 自检只检查余弦相似度、排序、配置和参数解析，不代表模型能正常下载和推理。
>
> 仓库的 `.gitignore` 没有忽略 `node_modules/`，提交代码时请不要把它加进去。

## 要点速查

### WebGPU 与 WASM

| 对比项 | `webgpu` | `wasm` |
|------|------|------|
| 使用的硬件 | 显卡 | CPU |
| 兼容性 | 需要较新的浏览器和显卡驱动 | 几乎所有现代浏览器 |
| 适合的模型 | 文本生成、较大的模型、批量数据 | 小型分类和向量模型 |
| 推荐的 `dtype` | `q4`、`q4f16`、`fp16`、`fp32` | `q8`；文本生成用 `q4` |
| 首次推理 | 较慢，需要编译着色器 | 没有这项开销 |

WebGPU 不一定更快。处理短文本时，数据在 CPU 和显卡之间传输的开销，可能超过节省的计算时间。请在目标设备上实际测试。

判断能否使用 WebGPU，要检查是否真的拿到了 adapter：

```js
const adapter = await navigator.gpu?.requestAdapter();
const device = adapter ? 'webgpu' : 'wasm';
```

WebGPU 只能在安全的页面中使用，即 HTTPS 或 `localhost`。用局域网 IP 通过 HTTP 访问时，它不可用。

### 选择 `dtype`

| `dtype` | 对应文件 | 相对 `fp32` 的体积 | 说明 |
|------|------|------|------|
| `fp32` | `model.onnx` | 100% | 精度最高，兼容性最好 |
| `fp16` | `model_fp16.onnx` | 约 50% | 适合 WebGPU，需要显卡支持 `shader-f16` |
| `q8` | `model_quantized.onnx` | 约 25% | 适合 WASM，是 WASM 的默认值 |
| `q4` | `model_q4.onnx` | 因模型而异 | 适合文本生成，部分权重仍是 `fp32` |
| `q4f16` | `model_q4f16.onnx` | 通常小于 `q4` | 其余权重改用 `fp16`，同样需要 `shader-f16` |

- 只能选择仓库中已有的文件，请先查看模型的 `onnx/` 目录。
- 检查显卡是否支持 `fp16`：`adapter.features.has('shader-f16')`。
- 建议明确写出 `dtype`。不指定时，不同设备的默认值不同，下载量可能相差几倍。
- 量化会损失一些精度，上线前请用自己的数据验证。

### 为什么使用 Web Worker

页面的点击、滚动和绘制都在主线程上。如果在主线程推理，计算期间页面会失去响应。本章把工作分成两部分：

```text
index.html（主线程）                worker.js（推理线程）
  运行 ──── { type: 'run' } ─────────> 加载模型
  进度条 <─ { type: 'progress' } ───── progress_callback
  逐字显示 <─ { type: 'token' } ─────── TextStreamer
  结果 <─── { type: 'result' } ─────── 推理完成
```

- `worker.js` 用 `Map` 缓存 pipeline，再次运行同一任务时不需要重新加载。
- `progress_callback` 按文件报告进度，因此页面为每个文件显示一个进度条。
- “停止”按钮直接终止 Worker 并重新创建。已经下载完的文件仍在浏览器缓存中，没有下载完的需要重新下载。

### 查找可用的模型

在 Hub 上筛选 [`transformers.js`](https://huggingface.co/models?library=transformers.js) 标签即可。常见来源是 `onnx-community/...` 和 `Xenova/...`。

## 导出自己的模型

下面以 [`07-trainer`](../../01-Getting%20Started/07-trainer/classification_demo.ipynb) 的中文评论分类模型为例。

### 1. 保存模型和标签

训练完成后，在第 07 章的 Notebook 末尾运行：

```python
model.config.id2label = {0: "差评", 1: "好评"}
model.config.label2id = {"差评": 0, "好评": 1}
model.save_pretrained("./checkpoints/final")
tokenizer.save_pretrained("./checkpoints/final")
```

保存的目录中必须有 `tokenizer.json`，Transformers.js 需要用它来分词。

### 2. 导出为 ONNX

导出工具对 `transformers` 的版本有要求，请使用单独的虚拟环境。然后在本章目录中运行：

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows：.venv\Scripts\activate
pip install "optimum-onnx[onnxruntime]"

optimum-cli export onnx \
  --model "../../01-Getting Started/07-trainer/checkpoints/final" \
  --task text-classification \
  ./models/rbt3-review

# Transformers.js 从 onnx/ 子目录读取模型文件
mkdir -p models/rbt3-review/onnx
mv models/rbt3-review/model.onnx models/rbt3-review/onnx/
```

### 3. 量化为 `q8`

用 Python 运行：

```python
from onnxruntime.quantization import QuantType, quantize_dynamic

quantize_dynamic(
    "models/rbt3-review/onnx/model.onnx",
    "models/rbt3-review/onnx/model_quantized.onnx",  # 文件名必须与 dtype 对应
    weight_type=QuantType.QInt8,
)
```

最终的目录结构：

```text
models/rbt3-review/
├── config.json
├── tokenizer.json
├── tokenizer_config.json
└── onnx/
    ├── model.onnx              # dtype: 'fp32'
    └── model_quantized.onnx    # dtype: 'q8'
```

### 4. 验证并使用

先在 Node.js 中对比量化前后的结果：

```bash
node node_demo.mjs --model rbt3-review --models-dir ./models --dtype fp32 --text "房间干净，服务也很好"
node node_demo.mjs --model rbt3-review --models-dir ./models --dtype q8 --text "房间干净，服务也很好"
```

再修改 `worker.js` 中的两处，就能在浏览器中使用：

```js
env.allowLocalModels = true;     // 从 /models/ 目录查找模型
// ……
model: 'rbt3-review',            // TASKS.sentiment 中的模型名
```

正式使用时，可以把整个目录上传到 Hub，再把模型名改成 `<用户名>/rbt3-review`。上传方法见 [`34-huggingface_hub`](../../06-Hub%20&%20Foundation%20Plus/34-huggingface_hub/README.md)。

### 其他模型

| 模型 | 处理方法 |
|------|------|
| 第 03 部分的 LoRA 模型 | 先用 `merge_and_unload()` 合并到基础模型，再导出，参考 [`21-lora`](../../03-PEFT/21-lora/inference.ipynb) |
| 文本生成模型 | 导出时使用 `--task text-generation-with-past`，保留 KV Cache |
| 需要 `q4`、`fp16` 等多种精度 | 使用 Transformers.js 官方的转换脚本，它会生成所需的目录结构，用法见[官方说明](https://huggingface.co/docs/transformers.js/custom_usage) |
| 第 08 部分的大模型 | 先确认体积。浏览器中建议使用 1B 以内的模型，并优先查找 `onnx-community` 已经转换好的版本 |

不是所有模型结构都能导出，也不是所有 ONNX 模型都能被 Transformers.js 加载。动手之前，请先确认两边都支持该结构。

## 上线前的注意事项

- **不要在前端放 Token**。浏览器中的代码对所有人可见，只使用公开模型。
- **模型也是公开的**。用户可以下载到完整的模型文件，不要用这种方式发布保密模型。
- **提前说明下载量**。让用户主动点击后再下载，不要在打开页面时自动开始。
- **固定版本**。CDN 地址写完整版本号，例如 `@3.x.y`，避免自动更新。更高的主版本可能包含不兼容的改动，升级前请阅读[更新说明](https://github.com/huggingface/transformers.js/releases)。
- **准备备用方案**。低配手机可能内存不足，可以改用 [`52-inference_api`](../52-inference_api/README.md)，由后端调用云端模型。

这个示例是纯静态页面，可以直接部署到 Hugging Face 的 Static Space。

## 常见问题

**页面提示“推理线程启动失败”**

通常是无法访问 `cdn.jsdelivr.net`。请打开开发者工具的 Network 面板查看失败的请求。在 Windows 上，还要确认 `worker.js` 的 `Content-Type` 是 `text/javascript`。

**模型下载失败**

浏览器需要能够访问 `huggingface.co`。使用镜像时，在 `worker.js` 中设置 `env.remoteHost`。Node.js 示例会读取环境变量 `HF_ENDPOINT`。

**提示找不到 `model_xxx.onnx`**

仓库中没有这种精度的文件。请查看 `onnx/` 目录，换一个 `dtype`。

**WebGPU 报错，或者输出乱码**

先切换到 WASM，判断是不是显卡的问题。然后更新浏览器和显卡驱动，或者把 `q4f16`、`fp16` 换成 `q4`、`fp32`。

**WASM 很慢**

多线程需要页面处于跨源隔离状态，即服务器返回 COOP 和 COEP 响应头。`python3 -m http.server` 不会返回它们，所以本章的示例只使用单线程。

**Node.js 能使用 `device: 'wasm'` 吗**

不需要。Node.js 使用原生的 ONNX Runtime，请设置为 `'cpu'`。

**如何删除下载的模型**

浏览器：在开发者工具的 Application → Cache Storage 中删除 `transformers-cache`。Node.js：默认保存在 `node_modules/@huggingface/transformers/.cache/`，删除该目录即可。

## 参考资料

- [Transformers.js 文档](https://huggingface.co/docs/transformers.js)
- [WebGPU 使用指南](https://huggingface.co/docs/transformers.js/guides/webgpu)
- [`dtype` 与量化](https://huggingface.co/docs/transformers.js/guides/dtypes)
- [Optimum 的 ONNX 导出指南](https://huggingface.co/docs/optimum-onnx/onnx/usage_guides/export_a_model)
- [ONNX Runtime 量化文档](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
- [WebGPU 浏览器支持情况](https://caniuse.com/webgpu)
