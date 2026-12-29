# 50 扩散模型 LoRA 微调

用自己的图片训练一个几 MB 到几十 MB 的 LoRA，让 Stable Diffusion 学会新的画风或主体。

## 学习目标

- 理解扩散模型的训练目标，以及它与语言模型的区别
- 用 `metadata.jsonl` 准备图片和描述，并用 `imagefolder` 加载
- 区分文生图 LoRA 与 DreamBooth-LoRA，了解触发词和先验保持
- 把 LoRA 注入 UNet 或 DiT，并用 `accelerate` 编写训练循环
- 只保存 LoRA 权重，并完成加载、调节、组合、融合和卸载
- 掌握降低显存占用的方法，了解 SDXL 与 FLUX 的差异

## 语言模型 LoRA 与扩散模型 LoRA

| | 语言模型 LoRA | 扩散模型 LoRA |
|---|---|---|
| 训练数据 | 文本 | 图片 + 描述 |
| 训练目标 | 预测下一个 token | 预测噪声（SD 1.5 / SDXL）或速度（SD 3.5 / FLUX） |
| 损失函数 | 交叉熵 | 均方误差 `F.mse_loss(model_pred, target)` |
| 计算位置 | token 序列 | VAE 压缩后的 latent |
| 注入位置 | `q_proj`、`v_proj` 等 | UNet 或 DiT 的 `to_q`、`to_k`、`to_v`、`to_out.0` |
| 冻结的部分 | 基座模型 | 去噪网络的原有权重、VAE、文本编码器 |
| 添加方式 | `get_peft_model(model, config)` | `unet.add_adapter(config)` |
| 判断效果 | 验证集 loss、任务评测 | 用固定的提示词和种子出图 |

## 选择训练方式

| | 文生图 LoRA | DreamBooth-LoRA |
|---|---|---|
| 适合 | 画风 | 特定的主体，如宠物、商品 |
| 图片数量 | 约 20 张以上 | 约 5–20 张 |
| 描述 | 每张图片各写一句 | 所有图片共用一句，如 `a photo of sks dog` |
| 脚本参数 | `--data-dir` | `--data-dir` 和 `--instance-prompt` |
| 先验保持 | 一般不需要 | 主体影响到同类事物时开启 |

- **触发词**（如 `sks`）应当是模型几乎没有见过的词，用来代表新的画风或主体。
- **先验保持**会同时训练一批同类的普通图片，避免模型把所有的狗都画成你的狗。
- 表中的图片数量是经验值，图片的质量和多样性更重要。

## 数据格式

```text
my_images/
├── 001.png
├── 002.png
└── metadata.jsonl
```

```json
{"file_name": "001.png", "text": "a watercolor painting of a lighthouse"}
{"file_name": "002.png", "text": "a watercolor painting of a mountain village"}
```

使用 `--instance-prompt` 时，不需要 `metadata.jsonl`。

训练图片应当是自己拥有或已获授权的。训练真人照片前，请先征得本人同意。

## 环境准备

> 请新建虚拟环境，不要与根目录 `requirements.txt` 的旧版环境混用。

**软件**：Python 3.11 及以上，`diffusers` 0.44 及以上，`peft` 0.22 及以上，`accelerate` 1.16 及以上。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows：.venv\Scripts\activate

pip install -U torch             # NVIDIA 用户请先到 PyTorch 官网选择对应的安装命令
pip install -U diffusers peft accelerate transformers datasets safetensors Pillow
pip install -U jupyter           # 运行 Notebook
```

国内网络可以在运行前设置镜像：`export HF_ENDPOINT=https://hf-mirror.com`。

> **验证范围**：编写本章时没有可用的运行环境，Notebook 和脚本**尚未实际运行**，接口也没有对照 `diffusers` 0.44 的源码核对。建议先运行 `python train_diffusion_lora.py --dry-run`，它会检查从读取数据到重新加载 LoRA 的完整流程。

## 文件说明

| 文件 | 说明 |
|---|---|
| [`diffusers_lora.ipynb`](./diffusers_lora.ipynb) | 主教程，按 Step1–Step7 讲解。默认使用微型模型，CPU 即可运行 |
| [`train_diffusion_lora.py`](./train_diffusion_lora.py) | 命令行训练脚本，支持 SD 1.5、SDXL、先验保持和多卡训练 |

示例图片由 PIL 生成，不需要下载数据集。所有结果保存在 `outputs/` 目录，该目录已被 Git 忽略。

## 快速开始

以下命令都在本章目录中运行。

```bash
# 1. 离线生成 6 张示例图片和 metadata.jsonl
python train_diffusion_lora.py --prepare-sample-data

# 2. 离线检查：不下载模型，在 CPU 上用微型模型训练 3 步，再保存并重新加载
python train_diffusion_lora.py --dry-run
python train_diffusion_lora.py --dry-run --model-type sdxl

# 3. 用示例图片训练 SD 1.5，结束后生成对比图
python train_diffusion_lora.py --sample-prompt "a cat in sks flat illustration style"

# 4. 使用自己的图片训练画风
python train_diffusion_lora.py --data-dir my_images --max-steps 1000

# 5. 训练 SDXL。--variant fp16 可以减少下载量
python train_diffusion_lora.py --model-type sdxl --variant fp16 --data-dir my_images

# 6. DreamBooth-LoRA，并开启先验保持
python train_diffusion_lora.py --data-dir my_dog --instance-prompt "a photo of sks dog" \
    --class-data-dir class_dog --class-prompt "a photo of a dog"
```

第 6 步的普通图片需要提前准备，生成方法见 Notebook 的 Step2。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model-type` / `--model` | `sd` / 自动选择 | 模型类型，以及 Hub 模型 ID 或本地目录 |
| `--resolution` | `sd` 为 512，`sdxl` 为 1024 | 必须是 64 的倍数 |
| `--rank` | `8` | 越大，表达能力越强，文件也越大 |
| `--lr` / `--max-steps` | `1e-4` / `500` | 学习率和参数更新步数 |
| `--batch-size` / `--grad-accum` | `1` / `1` | 两者相乘是单张显卡的有效批次大小 |
| `--mixed-precision` | `auto` | 优先使用 `bf16`；CPU 和 MPS 固定使用 `float32` |
| `--no-gradient-checkpointing` | — | 关闭梯度检查点，速度更快，显存占用更高 |
| `--output-dir` | `./outputs/diffusion_lora` | 重复训练会覆盖其中的同名文件 |

完整参数见 `python train_diffusion_lora.py --help`。

## 显存与文件大小

| 模型 | 训练分辨率 | 建议显存 | LoRA 文件（rank 8，float32） |
|---|---|---|---|
| SD 1.5 | 512 | 8 GB | 约 6 MB |
| SDXL | 1024 | 16 GB | 约 46 MB |
| FLUX.1 | 512–1024 | 24 GB 及以上，通常还需要量化 | — |

显存是开启下列优化后的粗略估计，并非实测结果。

| 方法 | 作用 | 代价 |
|---|---|---|
| 缓存 latent 和文本向量 | 训练时不需要保留 VAE 和文本编码器 | 不能实时做随机裁剪或翻转 |
| `bf16` 混合精度 | 基座权重减半，速度更快 | 需要显卡支持，不支持时使用 `fp16` |
| 梯度检查点 | 大幅减少中间结果的占用 | 训练变慢 |
| 减小批次，使用梯度累积 | 降低每一步的占用 | 达到相同更新步数的时间更长 |
| 降低分辨率 | 减少 latent 的大小 | 细节变差，SDXL 不建议低于 768 |

脚本始终缓存 latent 和文本向量，并默认开启混合精度（需要 CUDA）和梯度检查点。降低 `rank` 对显存的影响很小。

## 使用训练好的 LoRA

```python
import torch
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16
).to("cuda")
pipe.load_lora_weights(
    "outputs/diffusion_lora", weight_name="pytorch_lora_weights.safetensors", adapter_name="style_a"
)
pipe.set_adapters("style_a", adapter_weights=0.8)
image = pipe("a cat in sks flat illustration style").images[0]
```

| 操作 | 写法 |
|---|---|
| 只调整这一次的强度 | `pipe(prompt, cross_attention_kwargs={"scale": 0.8})` |
| 组合多个 LoRA | `pipe.set_adapters(["style_a", "style_b"], adapter_weights=[0.7, 0.5])` |
| 融合到基座 | `pipe.fuse_lora()`，用 `pipe.unfuse_lora()` 还原 |
| 全部卸载 | `pipe.unload_lora_weights()` |

FLUX 和 SD 3.5 使用 `joint_attention_kwargs` 代替 `cross_attention_kwargs`。

## 常见问题

**加上 LoRA 后没有变化**

检查提示词中是否有触发词，再尝试增加训练步数。仍然没有变化时，确认加载的基座与训练时一致。

**不管写什么提示词，都会画出训练图片的内容**

这是过拟合。减少训练步数、增加图片的多样性，或把 LoRA 权重降到 0.6 左右。

**loss 一直波动，没有明显下降**

这是正常现象。每一步的噪声强度都是随机的，loss 也会随之变化。请以实际出图为准。

**loss 变成 NaN**

使用 `fp16` 时较常见。优先换用 `bf16`，或降低学习率。

**训练时正常，加载后强弱不一致**

检查 `lora_alpha` 是否等于 `r`。本章保存的文件不包含 `lora_alpha`，加载时会默认两者相等。

**提示找不到 `fp16` 文件**

部分模型没有提供单独的半精度文件，去掉 `--variant fp16` 即可。

**能用中文写描述吗**

SD 1.5 和 SDXL 的文本编码器主要用英文训练，请使用英文，并控制在 77 个 token 以内。

**怎样训练 FLUX**

使用官方的 [`train_dreambooth_lora_flux.py`](https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/train_dreambooth_lora_flux.py)，命令示例见 Notebook 的 Step7。

## 参考资料

- [Diffusers LoRA 训练指南](https://huggingface.co/docs/diffusers/training/lora)
- [DreamBooth 训练指南](https://huggingface.co/docs/diffusers/training/dreambooth)
- [加载和组合 LoRA](https://huggingface.co/docs/diffusers/tutorials/using_peft_for_inference)
- [创建图片数据集](https://huggingface.co/docs/datasets/image_dataset)
- [Diffusers 基础：第 49 章](../49-diffusers_basics/README.md)
- [语言模型 LoRA：第 21 章](../../03-PEFT/21-lora/chatbot_lora.ipynb)
