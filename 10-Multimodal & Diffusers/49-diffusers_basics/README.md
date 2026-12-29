# 49 Diffusers 基础

本章用 Hugging Face 的 `diffusers` 画图：文生图、图生图和局部重绘。

扩散模型的思路是：**从一张纯噪声开始，一步步去掉噪声，最后得到图片。** 理解了这个循环，步数、引导强度、调度器这些参数就都有了着落。

## 学习目标

- 说清文本编码器、去噪网络、调度器和 VAE 的分工
- 用 `AutoPipelineForText2Image` 生成图片，并用随机种子复现结果
- 理解 `num_inference_steps`、`guidance_scale` 和 `negative_prompt`，知道蒸馏模型为什么要关闭 CFG
- 不重新下载模型，更换调度器
- 用 `strength` 控制图生图的改动幅度，用遮罩完成局部重绘
- 在 8–12GB 显存或 Mac 上运行模型
- 了解 FLUX.1、SD 3.5、Z-Image 等 DiT 模型的区别

## 扩散模型架构

```text
 提示词                                 随机种子
   │                                      │
   ▼                                      ▼
┌──────────────┐                  ┌────────────────┐
│  文本编码器   │                  │ 潜空间随机噪声  │
│ CLIP / T5    │                  └───────┬────────┘
└──────┬───────┘                          │
       │ 文本向量                          ▼
       │            ┌───────── 循环 N 步（num_inference_steps）─────────┐
       │            │                                                   │
       └───────────►│  去噪网络（UNet / DiT）── 预测 ──► 调度器更新潜变量 │
                    │          ▲                              │         │
                    │          └──────────────────────────────┘         │
                    └─────────────────────────┬─────────────────────────┘
                                              │ 干净的潜变量
                                              ▼
                                     ┌────────────────┐
                                     │   VAE 解码器    │ ──► 图片
                                     └────────────────┘
```

| 组件 | 在 Pipeline 中 | 作用 |
|---|---|---|
| 文本编码器 | `pipe.text_encoder`、`text_encoder_2` 等 | 把提示词变成向量 |
| 去噪网络 | `pipe.unet` 或 `pipe.transformer` | 预测噪声，占绝大部分计算量 |
| 调度器 | `pipe.scheduler` | 决定每一步去掉多少噪声，没有可训练的参数，可以随时更换 |
| VAE | `pipe.vae` | 在像素和潜空间之间转换 |

图生图的区别只在起点：先用 VAE 把原图编码到潜空间，再加入一部分噪声（由 `strength` 决定），然后从中间开始去噪。

## 模型对比

| 模型 | 去噪网络 | 推荐尺寸 | 步数 | `guidance_scale` | 半精度权重 | 许可证 |
|---|---|---|---|---|---|---|
| SD 1.5 | UNet，约 0.9B | 512 | 20–30 | 7.5 | 约 2 GB | CreativeML OpenRAIL-M |
| SDXL | UNet，约 2.6B | 1024 | 25–40 | 5–7 | 约 7 GB | OpenRAIL++-M |
| SDXL-Turbo | UNet，约 2.6B | 512 | **1–4** | **0.0** | 约 7 GB | Stability AI 许可，商用前请确认 |
| SD 3.5 Medium | DiT，约 2.5B | 1024 | 约 40 | 4.5 | 约 16 GB，不加载 T5 约 7 GB | Stability AI Community |
| FLUX.1-schnell | DiT，约 12B | 1024 | **1–4** | **0.0** | 约 34 GB | Apache 2.0 |
| FLUX.1-dev | DiT，约 12B | 1024 | 28–50 | 3.5（不是 CFG） | 约 34 GB | 非商业 |
| Z-Image-Turbo | DiT，约 6B | 1024 | 9 | **0.0** | 约 20 GB | Apache 2.0 |

- “半精度权重”按所有组件的参数量估算，不含安全检查器和运行时的临时占用。开启 CPU 卸载后，显存只需要放下最大的一个组件。
- SD 3.5 和 FLUX.1 可能需要先在模型页面同意条款，再运行 `hf auth login`。许可证以模型页面为准。
- 对应的模型 ID：`stable-diffusion-v1-5/stable-diffusion-v1-5`、`stabilityai/stable-diffusion-xl-base-1.0`、`stabilityai/sdxl-turbo`、`stabilityai/stable-diffusion-3.5-medium`、`black-forest-labs/FLUX.1-schnell`、`black-forest-labs/FLUX.1-dev`、`Tongyi-MAI/Z-Image-Turbo`。

**怎么选**：学习参数用 SD 1.5；8–12GB 显存用 SDXL 或 SDXL-Turbo；需要中文提示词用 Z-Image-Turbo；显存充足并追求质量，用 FLUX.1 或 SD 3.5。

## 环境准备

> 请新建虚拟环境，不要与根目录 `requirements.txt` 的旧版环境混用。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows：.venv\Scripts\activate

pip install -U torch             # NVIDIA 用户请先到 PyTorch 官网选择对应的安装命令
pip install -U diffusers transformers accelerate safetensors Pillow
pip install -U pandas jupyter    # 运行 Notebook

# 可选：运行 FLUX.1 的 4-bit 量化示例（NVIDIA 显卡）
pip install -U bitsandbytes sentencepiece protobuf
```

**硬件**：主线使用 SD 1.5，8GB 显存即可。Apple Silicon 可以运行。CPU 也能运行，但很慢。

国内网络可以在运行前设置镜像：`export HF_ENDPOINT=https://hf-mirror.com`。

> **验证范围**：本章面向 `diffusers` 0.44 及以上版本（已对照 `diffusers v0.44.0` 官方文档确认：`0.44` 已支持与 `transformers` v5 一致的 `dtype=` 参数，同时兼容历史 `torch_dtype=` 写法；本章示例为兼容旧版暂保留 `torch_dtype=` 并在加载后校验精度）。Notebook 与脚本尚未在真实 GPU 上跑全量生成，建议先运行下面的离线演示。

## 文件说明

| 文件 | 说明 |
|---|---|
| [`diffusers_basics.ipynb`](./diffusers_basics.ipynb) | 主教程，按 Step1–Step7 讲解 |
| [`generate_image.py`](./generate_image.py) | 命令行脚本：离线演示、文生图、图生图、局部重绘。Notebook 也会导入其中的图像工具 |

生成的图片保存在 `outputs/` 目录，该目录已被 Git 忽略。

## 快速开始

以下命令都在本章目录中运行。

```bash
# 1. 离线演示：只需要 Pillow，不下载模型
python generate_image.py --mode grid-demo

# 2. 文生图：生成 4 张图，种子为 42–45，并拼成对比图
python generate_image.py --mode t2i --prompt "a red fox in a snowy forest, watercolor" --num-images 4

# 3. 图生图
python generate_image.py --mode i2i --input photo.jpg --prompt "an oil painting" --strength 0.6

# 4. 局部重绘：使用第 1 步生成的示例图和遮罩
python generate_image.py --mode i2i --input outputs/init_image.png --mask outputs/mask_image.png \
    --prompt "a hot air balloon in the sky" --strength 0.9

# 5. 在较小的显存上运行 SDXL
python generate_image.py --mode t2i --model stabilityai/stable-diffusion-xl-base-1.0 --cpu-offload --vae-tiling
```

离线演示会生成示例图、遮罩和三张对比图，分别说明 `strength`、随机种子和局部重绘。它们由 Pillow 合成，只用来说明概念，**不是模型的生成结果**。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--mode` | `grid-demo` | `t2i`、`i2i` 或 `grid-demo` |
| `--model` | SD 1.5 | Hub 模型 ID 或本地目录 |
| `--steps` / `--guidance-scale` | 按模型选择 | 上表中的模型有内置的推荐值 |
| `--width` / `--height` | 按模型选择 | 必须是 16 的倍数 |
| `--seed` / `--num-images` | `42` / `1` | 生成多张时，种子依次加 1 |
| `--input` / `--mask` / `--strength` | — / — / `0.6` | 仅用于 `i2i`，提供遮罩后切换为局部重绘 |
| `--device` / `--dtype` | `auto` | 自动选择 CUDA、MPS 或 CPU，以及对应的精度 |
| `--cpu-offload` | 关闭 | 可以写成 `--cpu-offload sequential`，仅限 NVIDIA 显卡 |
| `--vae-tiling` / `--attention-slicing` | 关闭 | 降低内存峰值 |

生成参数会写入 PNG 的元数据，读取方法：`Image.open("图片.png").text["parameters"]`。

## 显存优化速查表

| 方法 | 节省 | 速度影响 | 什么时候用 |
|---|---|---|---|
| 半精度 `torch_dtype=torch.bfloat16` | 权重减半 | 更快 | GPU 上始终使用 |
| `pipe.vae.enable_slicing()` | 批量解码的峰值 | 很小 | 一次生成多张图 |
| `pipe.vae.enable_tiling()` | 大图解码的峰值 | 较小 | 高分辨率，或在解码时显存不足 |
| `pipe.enable_model_cpu_offload()` | 只需放下最大的组件 | 稍慢 | **显存不足时的首选** |
| 4-bit 量化 | 被量化的权重降到约四分之一 | 视硬件而定 | 在 8–16GB 显存上运行 FLUX.1 |
| `pipe.enable_sequential_cpu_offload()` | 最多 | **非常慢** | 其他方法都不够时 |
| `pipe.enable_attention_slicing()` | 注意力计算的峰值 | 变慢 | 内存较小的 Mac |

按硬件选择：

| 硬件 | 建议 |
|---|---|
| 8GB NVIDIA | SD 1.5 直接运行；SDXL 开启 CPU 卸载和 VAE 分块 |
| 12GB NVIDIA | SDXL 直接运行；SD 3.5 Medium 开启 CPU 卸载；FLUX.1 使用 4-bit 量化加 CPU 卸载 |
| 16GB NVIDIA | Z-Image-Turbo 开启 CPU 卸载 |
| Apple Silicon | 使用半精度和较小的模型；内存不足时开启注意力切片和 VAE 分块 |

- 使用 CPU 卸载时，不要再调用 `pipe.to("cuda")`。
- Mac 的 CPU 和 GPU 共用内存，CPU 卸载几乎没有帮助。脚本在 Mac 上会忽略 `--cpu-offload`。

## 容易混淆的写法

| 不推荐或错误 | 推荐 |
|---|---|
| 在老版本 `diffusers` 误传 `dtype=` 导致静默回退到 FP32 | `diffusers 0.44+` 支持 `dtype=`，旧版使用 `torch_dtype=`；加载后检查 `pipe.unet.dtype` 或 `pipe.transformer.dtype` 最可靠 |
| `runwayml/stable-diffusion-v1-5`（原仓库已下线） | `stable-diffusion-v1-5/stable-diffusion-v1-5` |
| 直接新建调度器：`EulerDiscreteScheduler()` | `EulerDiscreteScheduler.from_config(pipe.scheduler.config)` |
| 蒸馏模型沿用 `guidance_scale=7.5` | `guidance_scale=0.0`，1–4 步 |
| `pipe.enable_vae_slicing()` | `pipe.vae.enable_slicing()` |
| 多次调用共用一个 `Generator` | 每次调用都新建，并重新设置种子 |

## 常见问题

**生成的图片全黑**

有两种常见原因。一是 SD 1.5 的安全检查器拦截了结果，终端会有提示，请修改提示词或换一个种子。二是 `float16` 计算溢出，请添加 `--dtype float32` 或 `--dtype bfloat16` 再试。

**显存不足（CUDA out of memory）**

依次尝试 `--cpu-offload`、`--vae-tiling`、减小图片尺寸。如果错误出现在最后一步，通常是 VAE 解码造成的，优先使用 `--vae-tiling`。

**加载时提示找不到 `fp16` 文件**

该模型没有单独的半精度文件。在脚本中添加 `--variant none`，在代码中去掉 `variant="fp16"`。

**负面提示词没有效果**

`guidance_scale` 小于或等于 1 时不会启用 CFG，负面提示词也就无效。FLUX.1-dev 默认同样无效，需要在代码中设置 `true_cfg_scale`（大于 1）。

**相同的种子，结果却不同**

检查是否每次都新建了 `Generator`，以及尺寸、步数和调度器是否一致。不同的硬件和精度也会带来细微差异。

**图生图提示步数不足**

实际步数约为 `steps × strength`，结果必须不小于 1。例如 1 步加 `strength=0.5` 无法运行，可以改为 2 步。

**画面出现重复的主体**

图片尺寸偏离了模型的训练尺寸。SD 1.5 请使用 512 左右，SDXL 请使用 1024 左右。

**怎样使用 `diffusers` 命令行**

先运行 `diffusers --help`，查看当前版本是否提供 `diffusers run`，再用 `diffusers run --help` 查看参数。旧版本的命令是 `diffusers-cli`。

## 参考资料

- [Diffusers 文档](https://huggingface.co/docs/diffusers)
- [AutoPipeline](https://huggingface.co/docs/diffusers/tutorials/autopipeline)
- [调度器](https://huggingface.co/docs/diffusers/api/schedulers/overview)
- [图生图](https://huggingface.co/docs/diffusers/using-diffusers/img2img)与[局部重绘](https://huggingface.co/docs/diffusers/using-diffusers/inpaint)
- [减少内存占用](https://huggingface.co/docs/diffusers/optimization/memory)
- [在 Apple Silicon 上运行](https://huggingface.co/docs/diffusers/optimization/mps)
- [FLUX](https://huggingface.co/docs/diffusers/api/pipelines/flux) 与 [Stable Diffusion 3](https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/stable_diffusion_3)
- [现代量化：第 45 章](../../09-Modern%20Quantization%20&%20Scaling/45-modern_quantization/README.md)
