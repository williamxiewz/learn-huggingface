# 45 现代量化

第 26、27 章用 bitsandbytes 做过 8-bit 和 4-bit 训练。本章系统梳理 Transformers v5 支持的主流量化方案，并回答一个实际问题：**我的硬件和需求，该用哪一个？**

## 学习目标

学完本章，你将能够：

- 估算模型权重、KV Cache 和 QLoRA 训练所需的显存
- 区分“加载时量化”与“预量化模型”两种范式
- 用 `BitsAndBytesConfig` 替换第 26、27 章的旧写法
- 用 `TorchAoConfig` 做 INT4 / INT8 量化，并配合 `torch.compile`
- 加载 AWQ、GPTQ 和 GGUF 模型，知道 GGUF 什么时候不省显存
- 判断显卡是否支持 FP8，并选择合适的 FP8 配置
- 跳过敏感层，保存、上传和还原量化模型

## 文件说明

| 文件 | 内容 |
|---|---|
| [`modern_quantization.ipynb`](./modern_quantization.ipynb) | 主教程，Step1–Step7 |
| [`quant_planner.py`](./quant_planner.py) | 显存估算与方案推荐工具，只依赖 Python 标准库，不需要 GPU |

运行 Notebook 时保存的模型位于 `outputs/` 目录，该目录已被 Git 忽略。

## 两种范式

| | 加载时量化 | 预量化模型 |
|---|---|---|
| 做法 | 下载原始权重，加载时压缩 | 下载已经量化好的权重 |
| 代码 | 传入 `quantization_config=` | 直接 `from_pretrained`，GGUF 需要 `gguf_file=` |
| 代表方案 | bitsandbytes、torchao、FP8、quanto、Metal | AWQ、GPTQ、GGUF |
| 优点 | 适用于任何模型，不需要校准数据 | 下载量小，AWQ / GPTQ 的 4-bit 精度通常更好 |
| 适合 | 快速试验、QLoRA 微调 | 部署上线、反复使用 |

两种范式可以互相转换：加载时量化的模型用 `save_pretrained` 保存后，就成了预量化模型。

## 量化方案决策表

| 方案 | 配置类 | 位数 | 校准数据 | LoRA / QLoRA 训练 | 推理速度 | 主要硬件 |
|---|---|---|---|---|---|---|
| bitsandbytes | `BitsAndBytesConfig` | 4、8 | 不需要 | ✅ **首选** | 较慢 | NVIDIA GPU |
| torchao | `TorchAoConfig` | 4、8、FP8 | 不需要 | ⚠️ 仅 8-bit | 快，支持编译 | NVIDIA GPU、CPU |
| AWQ | `AwqConfig` | 4 | 需要 | ⚠️ 可以，但不常用 | 快 | NVIDIA GPU |
| GPTQ | `GPTQConfig` | 2、3、4、8 | 需要 | ⚠️ 可以，但不常用 | 快 | NVIDIA GPU |
| GGUF | `GgufConfig` | 2–8 | 视文件而定 | ❌ 需要先还原 | 用 llama.cpp 时快 | CPU、Apple Silicon、GPU |
| FP8（细粒度） | `FineGrainedFP8Config` | FP8 | 不需要 | ✅ | 很快 | NVIDIA Ada、Hopper 及更新 |
| FP8（FBGEMM） | `FbgemmFp8Config` | FP8 | 不需要 | ❌ | 很快 | NVIDIA Hopper 及更新 |
| HQQ | `HqqConfig` | 1、2、3、4、8 | 不需要 | 见下方说明 | 取决于后端 | NVIDIA GPU |
| quanto | `QuantoConfig` | 2、4、8、FP8 | 不需要 | ⚠️ 可以，但不常用 | 一般 | GPU、MPS、CPU |
| Metal | `MetalConfig` | 2、4、8 | 不需要 | ❌ | 快 | Apple Silicon |

速度是定性比较，实际结果取决于模型、batch 和硬件，请自行测试。

> ⚠️ **HQQ 的现状**：在 `transformers` 5.27.1 中，用 `HqqConfig` 做加载时量化会抛出 `NotImplementedError`。替代方法是使用 torchao 内置的 HQQ 算法，或直接使用 `hqq` 库，见 Notebook 的 Step3。

### 快速选择

| 场景 | 推荐 |
|---|---|
| 显存足够 | 不量化，使用 `bfloat16` |
| 在 NVIDIA 显卡上微调 | bitsandbytes NF4 + QLoRA |
| H100 / RTX 40 系列上推理 | `FineGrainedFP8Config` |
| 较旧的 NVIDIA 显卡上推理 | 现成的 AWQ / GPTQ 模型，或 torchao |
| Mac 上推理 | `MetalConfig`，或用 llama.cpp / Ollama 运行 GGUF |
| CPU 上推理 | torchao INT8，或用 llama.cpp 运行 GGUF |

## 硬件兼容性

✅ 支持　⚠️ 可用但有限制　❌ 不支持

| 方案 | Turing（RTX 20） | Ampere（RTX 30、A100） | Ada（RTX 40） | Hopper（H100） | Apple Silicon | CPU |
|---|---|---|---|---|---|---|
| bitsandbytes | ⚠️ 计算精度用 `float16` | ✅ | ✅ | ✅ | ⚠️ 不推荐 | ⚠️ 较慢 |
| torchao INT8 | ✅ | ✅ | ✅ | ✅ | ⚠️ 未验证 | ✅ |
| torchao INT4 | ⚠️ 不原生支持 `bfloat16` | ✅ | ✅ | ✅ | ⚠️ 未验证 | ⚠️ 需要专用排列格式 |
| AWQ / GPTQ | ✅ | ✅ | ✅ | ✅ | ⚠️ 不推荐 | ⚠️ 较慢 |
| `FineGrainedFP8Config` | ❌ | ❌ | ✅ | ✅ | ❌ | ❌ |
| `FbgemmFp8Config` | ❌ | ❌ | ❌ | ✅ | ❌ | ❌ |
| quanto | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| `MetalConfig` | ❌ | ❌ | ❌ | ❌ | ✅ | ❌ |
| GGUF（Transformers） | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ |
| GGUF（llama.cpp / Ollama） | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

- **GGUF（Transformers）** 可以在所有设备上加载，但多数架构会还原成浮点权重，**不省显存**。5.27.1 中只有 `qwen35`、`qwen35moe`、`lfm2` 三种架构能保持量化，并且需要当前设备有对应的内核。
- 在不支持 FP8 的设备上加载 **FineGrained FP8 预量化模型**不会报错，而是自动还原成 `bfloat16`，显存占用翻倍。

## 环境准备

本章使用 `transformers` v5 的接口，与仓库根目录 `requirements.txt` 的 4.42.4 环境不兼容，**请新建虚拟环境**。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows：.venv\Scripts\activate

# 基础依赖
pip install -U torch "transformers[kernels]" accelerate
pip install -U pandas jupyter                 # 运行 Notebook

# 按需安装
pip install -U torchao                        # Step3：NVIDIA GPU 或 CPU
pip install -U gguf                           # Step5：任何设备
pip install -U bitsandbytes peft              # Step2：NVIDIA GPU
pip install -U gptqmodel optimum              # Step4：NVIDIA GPU
```

- NVIDIA 显卡用户请先按 [PyTorch 官网](https://pytorch.org/get-started/locally/) 的说明安装对应 CUDA 版本的 `torch`。
- `transformers` 5.27.1 要求的最低版本：`bitsandbytes` 0.46.1、`torchao` 0.15.0、`gguf` 0.10.0、`kernels` 0.19.1（且低于 0.20）。
- `torchao` 与 `torch` 的版本需要对应，导入报错时请先升级两者。
- 过去使用的 `autoawq` 和 `auto-gptq` 已停止维护，v5 统一使用 `gptqmodel`。
- 主要模型为 `Qwen/Qwen2.5-0.5B-Instruct`（约 1GB）。运行全部步骤会另外下载它的 AWQ、GPTQ 和 GGUF 版本。

> **验证范围**：Transformers 的接口和行为依据 5.27.1 源码核对。**Notebook 和脚本尚未实际运行**，`torchao`、`bitsandbytes`、`gptqmodel` 自身的参数未对照源码核对。遇到问题请以官方文档为准。

## 使用 `quant_planner.py`

```bash
# 默认：7B 模型，Ampere 显卡，推理
python quant_planner.py

# 14B 模型在 H100 上使用 32K 上下文
python quant_planner.py --model-size 14b --hardware cuda-hopper --context 32768

# 24GB 显存能否用 QLoRA 微调 7B
python quant_planner.py --model-size 7b --goal qlora --vram 24

# 任意参数量，单位为十亿
python quant_planner.py --params 32 --vram 24

# 读取模型的 config.json，按真实结构计算，最准确
python quant_planner.py --config config.json --model-id your-name/your-model
```

工具会输出各精度的显存估算、推荐方案，以及可以直接使用的 `from_pretrained(...)` 代码。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model-size` | `7b` | 内置结构：`0.6b`、`7b`、`14b`、`70b` |
| `--params` | — | 任意参数量（十亿），结构按相近模型推算 |
| `--config` | — | HF 模型的 `config.json`，三种模型来源只能选一种 |
| `--hardware` | `cuda-ampere` | `cuda-hopper`、`cuda-ampere`、`mps`、`cpu` |
| `--goal` | `inference` | `inference` 或 `qlora` |
| `--vram` | — | 可用显存（GB）。提供后会选择放得下的方案中精度最高的一个 |
| `--context` / `--batch-size` | `8192` / `1` | 推理的上下文长度与并发数 |
| `--train-seq-len` / `--train-batch-size` / `--lora-rank` | `2048` / `1` / `16` | 训练设置 |

- RTX 40 系列（Ada）没有单独的选项：做 QLoRA 选 `cuda-ampere`；想用 FP8 推理选 `cuda-hopper`，但不要使用备选中的 `FbgemmFp8Config`。
- 只支持普通的稠密模型，不支持 MoE 和 MLA 结构。
- 训练显存是粗略估算，假设开启梯度检查点并使用 AdamW。

## 显存速查表

按公式计算，单位 GB（1024³ 字节）。词嵌入和 `lm_head` 按半精度计算，不含运行余量。

| 模型 | FP32 | BF16 | FP8 / INT8 | 4-bit（NF4） | 2-bit | KV Cache（32K 上下文） |
|---|---|---|---|---|---|---|
| 0.6B（Qwen3） | 2.22 | 1.11 | 0.70 | 0.50 | 0.42 | 3.50 |
| 7B（Qwen2.5） | 28.37 | 14.18 | 8.11 | 5.17 | 3.93 | 1.75 |
| 14B（Qwen3） | 55.01 | 27.51 | 15.20 | 9.25 | 6.74 | 5.00 |
| 70B（Llama 3.3） | 262.83 | 131.41 | 67.66 | 36.81 | 23.84 | 10.00 |

KV Cache 按半精度、batch 为 1 计算，与上下文长度和 batch 成正比。**权重量化不会缩小 KV Cache。**

## 旧写法与 v5 写法

| 旧写法 | v5 写法 |
|---|---|
| `torch_dtype=torch.bfloat16` | `dtype=torch.bfloat16` |
| `load_in_4bit=True` 直接传给 `from_pretrained` | `quantization_config=BitsAndBytesConfig(load_in_4bit=True)` |
| `TorchAoConfig("int4_weight_only")` | `TorchAoConfig(Int4WeightOnlyConfig())`，**旧写法会报错** |
| `TorchAoConfig("int8_weight_only")` | `TorchAoConfig(Int8WeightOnlyConfig())` |
| `autoawq`、`auto-gptq` | `gptqmodel` |

## 常见问题

**1. 传入 `modules_to_not_convert` 后，效果反而变差？**

不传时，Transformers 会自动跳过 `lm_head`。传入自己的列表后，默认列表会被替换（AWQ 除外），`lm_head` 也被量化了。请把 `"lm_head"` 写回列表。

**2. 用 torchao 时，跳过的层没有生效？**

torchao 使用以 `.weight` 结尾的参数名匹配，只写 `"down_proj"` 不起作用。请写成 `r".*\.down_proj"`，或完整的 `"model.layers.0"`。

**3. torchao INT4 提示缺少 `fbgemm-gpu-genai`？**

默认的排列格式依赖它。在 CUDA 上设置 `int4_packing_format="tile_packed_to_4d"`，就不需要额外安装。

**4. 加载 GGUF 后，内存占用比文件大好几倍？**

权重已经还原成浮点数，见上面的硬件兼容性说明。只想省内存地对话，请使用 llama.cpp 或 Ollama。

**5. 从 GGUF 加载的模型无法保存？**

加载时传入 `quantization_config=GgufConfig(dequantize=True)`，把它变成普通模型后再保存。

**6. `model.dequantize()` 抛出 `NotImplementedError`？**

本章介绍的方案中，只有 bitsandbytes 实现了这个方法。FineGrained FP8、Metal 和 GGUF 可以在加载时通过 `dequantize=True` 还原。

**7. `AwqConfig` 传给普通模型后报错？**

Transformers 只能加载 AWQ 模型，不能做 AWQ 量化。请使用 `gptqmodel` 或 `llm-compressor` 量化。

## 参考资料

- [Transformers 量化总览](https://huggingface.co/docs/transformers/quantization/overview)
- [bitsandbytes](https://huggingface.co/docs/transformers/quantization/bitsandbytes)
- [torchao](https://huggingface.co/docs/transformers/quantization/torchao)
- [AWQ](https://huggingface.co/docs/transformers/quantization/awq) 与 [GPTQ](https://huggingface.co/docs/transformers/quantization/gptq)
- [GGUF](https://huggingface.co/docs/transformers/gguf)
- [细粒度 FP8](https://huggingface.co/docs/transformers/quantization/finegrained_fp8)
- [推理优化：第 39 章](../../07-LLM%20Generation%20&%20Agents/39-inference_optimization/README.md)
