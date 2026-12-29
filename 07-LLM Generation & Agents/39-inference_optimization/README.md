# 39 推理优化

第 38 章介绍了如何控制模型的生成行为。本章关注性能：**同一个模型，怎样生成得更快、占用更少显存？** 内容包括 KV Cache、注意力后端、`torch.compile`，以及 Hub Kernels 与 Liger Kernel。

## 学习目标

学完本章，你将能够：

- 区分 prefill 与 decode 两个阶段，正确测量 TTFT、tokens/sec 和峰值内存
- 理解 KV Cache 的原理，估算它的内存占用，并根据场景选择缓存策略
- 在 `eager`、`sdpa`、`flash_attention_2`、`flex_attention` 之间做出选择
- 用 `StaticCache` 配合 `torch.compile` 加速生成，并判断编译是否划算
- 用 `KernelConfig` 加载预编译算子，用 `use_liger_kernel=True` 降低训练显存
- 了解连续批处理与分页注意力，为第 53 章的模型服务打基础

## 文件说明

| 文件 | 内容 |
|---|---|
| `inference_optimization.ipynb` | 主教程，Step1–Step7 逐步讲解并实测 |
| `benchmark_inference.py` | 可独立运行的基准测试脚本，支持命令行参数 |

## 环境准备

本章使用 `transformers` v5 的接口，与仓库根目录 `requirements.txt` 的 4.42.4 环境不兼容，**请新建虚拟环境**。

```bash
# 建议使用 Python 3.11 或更高版本
pip install -U torch "transformers[kernels]" accelerate psutil
pip install -U pandas jupyter ipywidgets      # 运行 Notebook

# 可选：按需安装
pip install -U hqq                            # KV Cache 量化后端
pip install -U liger-kernel                   # 仅限 Linux + NVIDIA GPU，用于加速训练
```

NVIDIA 显卡用户请先按 [PyTorch 官网](https://pytorch.org/get-started/locally/) 的说明安装对应 CUDA 版本的 `torch`。

- **模型**：`Qwen/Qwen3-0.6B`（约 1.5GB），首次运行时自动下载
- **FlashAttention**：不必自己编译 `flash-attn`。安装 `kernels` 后，指定 `flash_attention_2` 会自动使用 Hub 上的预编译版本
- **已验证版本**：Python 3.12、`transformers` 5.27.1、`torch` 2.16.0、`accelerate` 1.16.0、`kernels` 0.19.3、`hqq` 0.2.8.post2
- **验证范围**：在 Apple Silicon 的 MPS 与 CPU 上，用随机权重模型完整跑通了 Notebook 和脚本，没有使用真实权重测试生成质量。**CUDA 专属部分（FlashAttention、缓存卸载、CUDA Graph、Liger 内核与训练）依据官方文档和源码编写，尚未实机验证**

## 运行脚本

```bash
python benchmark_inference.py                            # 默认：eager / sdpa × 关闭 / 开启 KV Cache
python benchmark_inference.py --smoke-test               # 微型随机模型，完全离线，快速检查流程
python benchmark_inference.py --random-init              # 真实结构 + 随机权重，不下载权重也能测速
python benchmark_inference.py --static-cache --compile   # 增加 StaticCache 与 torch.compile
python benchmark_inference.py --attn sdpa flash_attention_2 --use-cache on --prompt-tokens 2048
```

常用参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model` | `Qwen/Qwen3-0.6B` | Hub 模型名或本地目录 |
| `--device` / `--dtype` | `auto` | 自动选择设备（CUDA → MPS → CPU）与精度 |
| `--attn` | `eager sdpa` | 要对比的注意力后端，可再加 `flash_attention_2`，不可用时自动跳过 |
| `--use-cache` | `both` | `on`、`off` 或两者都测 |
| `--static-cache` | 关闭 | 增加 `StaticCache`（不编译） |
| `--compile` | 关闭 | 增加 `StaticCache` + `torch.compile`，CPU 上跳过 |
| `--compile-mode` | `reduce-overhead` | 也可以选 `default`、`max-autotune` |
| `--prompt-tokens` / `--new-tokens` | `256` / `64` | 提示词长度与生成长度 |
| `--warmup` / `--runs` | `2` / `3` | 预热次数与测量次数，结果取中位数 |
| `--json` | 不保存 | 把结果保存为 JSON 文件 |

速度取决于模型结构和张量形状，与权重数值基本无关，所以 `--random-init` 也能得到有参考价值的速度，只是生成的文字没有意义。CPU 上关闭缓存会很慢，建议加上 `--new-tokens 8 --warmup 1 --runs 1`。

### 参考结果

Apple M4 Pro（MPS、`float16`）、Qwen3-0.6B 结构 + 随机权重，结果取多轮中位数，仅供参考。

缓存与编译（`sdpa`，提示词 256 token，生成 64 token）：

| 配置 | TTFT | decode 速度 |
|---|---|---|
| 关闭缓存 | 52 ms | 17.5 tok/s |
| `DynamicCache` | 53 ms | 124 tok/s |
| `StaticCache`（不编译） | 60 ms | 126 tok/s |
| `StaticCache` + `torch.compile` | 61 ms | 167 tok/s |

注意力后端（`DynamicCache`，提示词 1024 token，生成 32 token）：

| 后端 | TTFT | decode 速度 |
|---|---|---|
| `eager` | 259 ms | 80 tok/s |
| `sdpa` | 185 ms | 110 tok/s |

- 开启缓存后，decode 快了约 7 倍，TTFT 基本不变，因为 prefill 阶段的计算量相同。
- 编译只作用于 decode 阶段，所以 TTFT 没有改善。首次运行需要编译，多次实测从 2.5 秒到 60 秒不等。
- 系统繁忙时，同一配置的结果可能相差一倍。测速前请关闭其他占用 GPU 的程序，并增大 `--runs`。

## KV Cache 策略对比

| 策略 | `cache_implementation` | 内存 | 速度 | `torch.compile` | 适合场景 |
|---|---|---|---|---|---|
| 不用缓存 | 设置 `use_cache=False` | 最低 | 很慢，越长越慢 | — | 仅用于对比或调试 |
| `DynamicCache` | 默认（`"dynamic"`） | 中，随长度增长 | 快 | ❌ | 大多数情况 |
| `StaticCache` | `"static"` | 高，按最大长度预分配 | 编译后最快（NVIDIA GPU） | ✅ 自动编译 | 长期运行、长度相近的请求 |
| 动态 + 卸载 | `"offloaded"` | 显存低，占用内存 | 较慢 | ❌ | 显存不足，仅支持 CUDA |
| 静态 + 卸载 | `"offloaded_static"` | 显存低，占用内存 | 较慢 | 见下方说明 | 同上 |
| `QuantizedCache` | `"quantized"` | 低 | 较慢 | ❌ | 长上下文且显存不足 |

说明：

- v5 中没有单独的 `OffloadedCache` 类，卸载是 `DynamicCache` 和 `StaticCache` 的选项：`offloading=True`。
- 官方文档标注静态缓存同时支持卸载和编译，但两者组合的效果本章没有实测，使用前请自行验证。
- `QuantizedCache` 只支持全部为全注意力层的模型，不支持滑动窗口注意力。

量化后端：

| 后端 | 位数 | 额外依赖 | 推荐参数 |
|---|---|---|---|
| `quanto`（默认） | 2、4 | `optimum-quanto`；在 Mac 上还需要 `ninja` | `axis_key=0, axis_value=0` |
| `hqq` | 1、2、3、4、8 | `hqq` | `axis_key=1, axis_value=1` |
| `fp8` | 8（浮点） | 无 | 不接受 `nbits` 等参数 |

内存估算公式：`2 × 层数 × KV 头数 × 每头维度 × 序列长度 × batch × 每个数的字节数`。以 Qwen3-0.6B 半精度为例，每个 token 约占 112KB，32K 上下文约需 3.5GB，已超过模型权重。

## 注意力后端对比

| 后端 | 速度 | 显存 | 要求 | 适合场景 |
|---|---|---|---|---|
| `eager` | 慢 | 高，保存完整注意力矩阵 | 无 | 调试、查看注意力权重 |
| `sdpa`（默认） | 快 | 低 | 无，PyTorch 内置 | 大多数情况 |
| `flash_attention_2` | 快 | 低 | 受支持的 GPU（主要是 NVIDIA）+ 半精度 | 长文本、长短不一的批量数据 |
| `flex_attention` | 取决于注意力模式 | 取决于注意力模式 | 主要面向 CUDA | 自定义稀疏、滑动窗口等注意力 |

- `sdpa` 在 NVIDIA GPU 上会自动选择 FlashAttention 等底层实现，所以它与 `flash_attention_2` 的差距往往不大。
- 较新的显卡还可以使用 `flash_attention_3` 和 `flash_attention_4`（后者仍为测试版）。
- Apple Silicon 可以尝试 `attn_implementation="kernels-community/metal-flash-sdpa"`，但不一定比 `sdpa` 快，请先实测。
- `flex_attention` 在 MPS 上可以运行，但本章实测明显慢于 `sdpa`，不建议使用。

## 硬件兼容性

✅ 支持　⚠️ 可用但有限制　❌ 不支持

| 功能 | NVIDIA GPU | Apple Silicon（MPS） | CPU |
|---|---|---|---|
| 半精度 | ✅ 推荐 `bfloat16` | ✅ 本章用 `float16` | ⚠️ 取决于 CPU，默认用 `float32` |
| `DynamicCache` / `StaticCache` | ✅ | ✅ | ✅ |
| 缓存卸载 | ✅ | ❌ 报错 | ❌ 报错 |
| 缓存量化 `hqq` / `fp8` | ✅ | ✅ | ✅ |
| `eager` / `sdpa` | ✅ | ✅ | ✅ |
| `flash_attention_2` | ✅ | ❌ | ❌ |
| `generate()` 自动编译 | ✅ | ⚠️ 没有 CUDA Graph | ❌ 不会触发 |
| 手动 `torch.compile` | ✅ | ⚠️ 没有 CUDA Graph | ⚠️ 需要 C++ 编译器，可能变慢 |
| Hub Kernels | ✅ | ⚠️ 可用内核较少 | ⚠️ 保留 PyTorch 原始实现 |
| Liger Kernel | ✅ Linux | ❌ 无法安装 | ❌ |
| 连续批处理 | ✅ | ⚠️ 建议 `torch` ≥ 2.14 | ⚠️ 能运行，但较慢 |

Windows 用户想使用 Liger Kernel，建议通过 WSL2 安装，因为 Triton 只提供 Linux 安装包。

## 旧写法与 v5 写法

| 旧写法 | v5 写法 |
|---|---|
| `torch_dtype=torch.bfloat16` | `dtype=torch.bfloat16` |
| 不指定精度时按 `float32` 加载 | 默认 `"auto"`，沿用权重保存时的精度 |
| `past_key_values=cache` | `cache=cache` |
| `outputs.past_key_values` | `outputs.cache` |
| `use_flash_attention_2=True` | `attn_implementation="flash_attention_2"` |
| `cache_implementation="sliding_window"` / `"hybrid"` | `"static"`，自动识别层结构 |

`cache` 这个参数名是在 v5 的后续版本中引入的。如果提示不认识该参数，请先升级 `transformers`。

## 常见问题

**1. 为什么第一次生成特别慢？**

首次运行包含内存分配、内核加载，开启编译后还包含编译时间。测速前一定要预热，使用 `reduce-overhead` 模式时至少预热 2 次。

**2. 开启 `StaticCache` 后反而变慢？**

`StaticCache` 本身没有明显的加速效果，它的作用是固定张量形状，让编译生效。如果没有触发编译（例如在 CPU 上），或者预留长度远大于实际长度，就可能变慢。

**3. 每次请求都重新编译？**

通常是输入形状变了。请固定 batch 大小，并用 `max_cache_len` 按最长的情况设置缓存长度。

**4. 提示 `skipping cudagraphs due to no Graph Trees backend`？**

`reduce-overhead` 依赖 CUDA Graph，在 MPS 上会自动跳过这项优化，其余编译优化仍然有效，可以忽略这条提示。

**5. 使用 `KernelConfig` 时提示 `Cannot find a build variant for this system`？**

该内核没有适配当前平台的预编译版本。手动指定的内核不会自动回退，请像 Notebook 中那样先判断设备，或者去掉 `kernel_config`，只使用 `use_kernels=True`。

**6. 没有设置 `use_kernels`，速度却和以前不同？**

在 `transformers` 5.27.1 中，安装了 `kernels` 就会默认启用 Hub 内核。对比实验请显式设置 `use_kernels=False`，也可以用环境变量 `USE_HUB_KERNELS=0` 全局关闭。

**7. 不同后端或缓存策略生成的文字不完全一样？**

不同实现的浮点误差略有差异，贪心解码也可能在某一步选中不同的 token。只要内容合理，就属于正常现象；量化缓存的差异会更大一些。

## 参考资料

- [KV Cache 策略](https://huggingface.co/docs/transformers/kv_cache)
- [注意力后端](https://huggingface.co/docs/transformers/attention_interface)
- [torch.compile 推理加速](https://huggingface.co/docs/transformers/perf_torch_compile)
- [加载 Hub Kernels](https://huggingface.co/docs/transformers/kernel_doc/loading_kernels)
- [连续批处理](https://huggingface.co/docs/transformers/continuous_batching)
- [Liger Kernel](https://github.com/linkedin/Liger-Kernel)
