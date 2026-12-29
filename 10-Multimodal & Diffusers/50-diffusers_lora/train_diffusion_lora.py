"""扩散模型 LoRA 微调：支持 SD 1.5 与 SDXL（可独立运行）

两种训练方式：
    文生图 LoRA      每张图片都有自己的描述，写在 metadata.jsonl 中，适合学习画风
    DreamBooth-LoRA  所有图片共用一句包含触发词的描述，适合学习某个主体

用法示例：
    python train_diffusion_lora.py --prepare-sample-data    # 离线生成 6 张示例图片
    python train_diffusion_lora.py --dry-run                # 离线检查：用微型模型在 CPU 上走完整个流程
    python train_diffusion_lora.py --dry-run --model-type sdxl
    python train_diffusion_lora.py --sample-prompt "a cat in sks flat illustration style"
    python train_diffusion_lora.py --model-type sdxl --variant fp16
    python train_diffusion_lora.py --data-dir my_dog --instance-prompt "a photo of sks dog"
    accelerate launch train_diffusion_lora.py --data-dir my_images    # 多卡训练
"""

import argparse
import gc
import json
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from datasets import load_dataset
from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    DiffusionPipeline,
    StableDiffusionPipeline,
    StableDiffusionXLPipeline,
    UNet2DConditionModel,
)
from diffusers.training_utils import cast_training_params
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from PIL import Image, ImageDraw, ImageOps
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

DEFAULT_MODELS = {
    "sd": "stable-diffusion-v1-5/stable-diffusion-v1-5",
    "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
}
DEFAULT_RESOLUTIONS = {"sd": 512, "sdxl": 1024}
DEFAULT_DATA_DIR = "./outputs/sample_data"
WEIGHT_NAME = "pytorch_lora_weights.safetensors"
DTYPES = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

# 注意力层的四个投影。UNet 和 DiT 使用相同的命名
LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]

# 完整模型的 UNet 结构，dry-run 用它统计参数量，不需要下载任何文件
FULL_UNETS = {
    "sd": {"sample_size": 64, "cross_attention_dim": 768},
    "sdxl": {
        "sample_size": 128,
        "block_out_channels": (320, 640, 1280),
        "down_block_types": ("DownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D"),
        "up_block_types": ("CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "UpBlock2D"),
        "transformer_layers_per_block": (1, 2, 10),
        "attention_head_dim": (5, 10, 20),
        "cross_attention_dim": 2048,
        "use_linear_projection": True,
        "addition_embed_type": "text_time",
        "addition_time_embed_dim": 256,
        "projection_class_embeddings_input_dim": 2816,  # 6 × 256 + 1280
    },
}

# 微型 UNet：模块名称与完整模型一致，但只有很少的参数，CPU 上几秒就能运行
TINY_DIM = 32
TINY_UNET = {
    "sample_size": 8,
    "layers_per_block": 1,
    "block_out_channels": (32, 64),
    "down_block_types": ("DownBlock2D", "CrossAttnDownBlock2D"),
    "up_block_types": ("CrossAttnUpBlock2D", "UpBlock2D"),
    "cross_attention_dim": TINY_DIM,
}
TINY_SDXL_EXTRA = {
    "attention_head_dim": (2, 4),
    "use_linear_projection": True,
    "addition_embed_type": "text_time",
    "addition_time_embed_dim": 8,
    "projection_class_embeddings_input_dim": 6 * 8 + TINY_DIM,
}

# 示例图片：每一项是（主体，图形列表），图形按顺序绘制
OUTLINE = "#1f2a44"
SCENES = [
    ("a red house", [
        ("rectangle", (156, 240, 356, 420), "#e4572e"),
        ("polygon", [(126, 240), (256, 120), (386, 240)], "#2e86ab"),
        ("rectangle", (230, 320, 282, 420), "#f3a712"),
    ]),
    ("a green tree", [
        ("rectangle", (232, 310, 280, 430), "#8d5a3b"),
        ("ellipse", (146, 100, 366, 330), "#3a9d5d"),
    ]),
    ("a yellow sun over the sea", [
        ("ellipse", (176, 90, 336, 250), "#f3a712"),
        ("rectangle", (40, 300, 472, 440), "#2e86ab"),
    ]),
    ("a sailing boat", [
        ("polygon", [(250, 90), (250, 300), (110, 300)], "#ffffff"),
        ("polygon", [(270, 140), (270, 300), (380, 300)], "#e4572e"),
        ("polygon", [(100, 330), (412, 330), (350, 420), (160, 420)], "#8d5a3b"),
    ]),
    ("an orange fish", [
        ("polygon", [(340, 256), (440, 170), (440, 342)], "#e4572e"),
        ("ellipse", (90, 160, 370, 352), "#f08a24"),
        ("ellipse", (140, 220, 170, 250), "#ffffff"),
    ]),
    ("a purple flower", [
        ("rectangle", (246, 280, 266, 440), "#3a9d5d"),
        ("ellipse", (206, 90, 306, 190), "#8e5ea2"),
        ("ellipse", (206, 210, 306, 310), "#8e5ea2"),
        ("ellipse", (146, 150, 246, 250), "#8e5ea2"),
        ("ellipse", (266, 150, 366, 250), "#8e5ea2"),
        ("ellipse", (216, 160, 296, 240), "#f3a712"),
    ]),
]


# ------------------------------------------------------------
# 一、数据：图片 + metadata.jsonl
# ------------------------------------------------------------
def prepare_sample_data(data_dir):
    """生成 6 张扁平插画风格的图片。重复运行得到相同的内容，也不会覆盖其他数据。"""
    data_dir = Path(data_dir)
    metadata_path = data_dir / "metadata.jsonl"
    rows = [
        {"file_name": f"{index:03d}.png", "text": f"{subject} in sks flat illustration style"}
        for index, (subject, _) in enumerate(SCENES, start=1)
    ]
    metadata = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)

    if data_dir.exists() and any(data_dir.iterdir()):
        is_ours = metadata_path.exists() and metadata_path.read_text(encoding="utf-8") == metadata
        if not is_ours:
            raise SystemExit(f"{data_dir} 中已有其他文件，为避免覆盖，请换一个 --data-dir")
        if all((data_dir / row["file_name"]).exists() for row in rows):
            print(f"[数据] 示例数据已存在：{data_dir}")
            return

    data_dir.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(metadata, encoding="utf-8")
    for row, (_, shapes) in zip(rows, SCENES):
        image = Image.new("RGB", (512, 512), "#fbf1dc")
        draw = ImageDraw.Draw(image)
        for method, points, color in shapes:
            getattr(draw, method)(points, fill=color, outline=OUTLINE, width=8)
        image.save(data_dir / row["file_name"])
        print(f"[数据] {row['file_name']}  {row['text']}")
    print(f"[数据] 已保存到 {data_dir}")


def load_images(data_dir, shared_prompt=None):
    """读取图片文件夹。指定 shared_prompt 时，所有图片共用这一句描述。"""
    if not Path(data_dir).is_dir():
        raise SystemExit(f"找不到数据目录：{data_dir}")
    dataset = load_dataset("imagefolder", data_dir=str(data_dir), split="train")
    if shared_prompt is None and "text" not in dataset.column_names:
        raise SystemExit("没有找到 text 列。请提供 metadata.jsonl，或用 --instance-prompt 指定统一的描述")
    return dataset


def preprocess_image(image, resolution):
    """缩放并居中裁剪，像素归一化到 [-1, 1]；同时返回 SDXL 需要的尺寸信息。"""
    image = ImageOps.exif_transpose(image).convert("RGB")  # 手机照片的方向常记录在 EXIF 中
    width, height = image.size
    scale = resolution / min(width, height)
    top = max(0, round((height * scale - resolution) / 2))
    left = max(0, round((width * scale - resolution) / 2))

    image = ImageOps.fit(image, (resolution, resolution), Image.Resampling.LANCZOS)
    pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 127.5 - 1.0
    # 原始尺寸、裁剪位置、目标尺寸，都按（高, 宽）排列
    time_ids = torch.tensor([height, width, top, left, resolution, resolution], dtype=torch.float32)
    return pixels, time_ids


# ------------------------------------------------------------
# 二、编码器：只在缓存阶段使用，用完就释放
# ------------------------------------------------------------
def load_encoders(args, device, dtype):
    """返回 VAE 和 encode_prompt 函数。"""
    # VAE 使用 float32：SDXL 自带的 VAE 在 fp16 下容易溢出，得到 NaN
    vae = AutoencoderKL.from_pretrained(args.model, subfolder="vae", variant=args.variant)
    vae = vae.to(device, dtype=torch.float32).eval()

    is_sdxl = args.model_type == "sdxl"
    specs = [("tokenizer", "text_encoder", CLIPTextModel)]
    if is_sdxl:
        specs.append(("tokenizer_2", "text_encoder_2", CLIPTextModelWithProjection))
    encoders = []
    for tokenizer_name, encoder_name, encoder_cls in specs:
        tokenizer = CLIPTokenizer.from_pretrained(args.model, subfolder=tokenizer_name)
        encoder = encoder_cls.from_pretrained(args.model, subfolder=encoder_name, variant=args.variant)
        encoders.append((tokenizer, encoder.to(device, dtype=dtype).eval()))

    def encode_prompt(prompt):
        hidden_states, pooled = [], None
        for tokenizer, encoder in encoders:
            input_ids = tokenizer(
                prompt,
                padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True,  # CLIP 最多 77 个 token，超出的部分会被丢弃
                return_tensors="pt",
            ).input_ids.to(device)
            if is_sdxl:
                # SDXL 使用两个编码器的倒数第二层，并拼接在一起
                output = encoder(input_ids, output_hidden_states=True)
                hidden_states.append(output.hidden_states[-2])
                pooled = getattr(output, "text_embeds", None)  # 只有第二个编码器才有
            else:
                hidden_states.append(encoder(input_ids).last_hidden_state)
        embeds = torch.cat(hidden_states, dim=-1)[0]
        return embeds, pooled[0] if is_sdxl else None

    return vae, encode_prompt


def build_tiny_encoders(model_type):
    """微型 VAE（随机权重），以及由描述内容决定的假文本向量。"""
    vae = AutoencoderKL(
        block_out_channels=(32,) * 4,  # 4 个阶段，与真实模型一样把边长缩小 8 倍
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
        latent_channels=4,
    ).eval()

    def encode_prompt(prompt):
        generator = torch.Generator().manual_seed(zlib.crc32(prompt.encode("utf-8")))
        embeds = torch.randn(77, TINY_DIM, generator=generator)
        pooled = torch.randn(TINY_DIM, generator=generator) if model_type == "sdxl" else None
        return embeds, pooled

    return vae, encode_prompt


@torch.no_grad()
def build_cache(dataset, vae, encode_prompt, resolution, weight, shared_prompt=None):
    """每张图片和每句描述只编码一次，结果保存在内存中。"""
    prompt_cache, examples = {}, []
    for row in dataset:
        prompt = shared_prompt if shared_prompt is not None else row["text"]
        if prompt not in prompt_cache:
            prompt_cache[prompt] = encode_prompt(prompt)
        embeds, pooled = prompt_cache[prompt]

        pixels, time_ids = preprocess_image(row["image"], resolution)
        distribution = vae.encode(pixels.unsqueeze(0).to(vae.device, vae.dtype)).latent_dist
        # 缓存均值和标准差，训练时再采样，保留 VAE 本来的随机性
        example = {
            "mean": distribution.mean[0].float().cpu(),
            "std": distribution.std[0].float().cpu(),
            "embeds": embeds.float().cpu(),
            "weight": torch.tensor(weight),
        }
        if pooled is not None:  # SDXL 的额外条件
            example["pooled"] = pooled.float().cpu()
            example["time_ids"] = time_ids
        examples.append(example)
    return examples


def pair_examples(instances, priors):
    """没有先验图片时每组 1 张；否则每组由 1 张训练图片和 1 张先验图片组成。"""
    if not priors:
        return [(example,) for example in instances]
    size = max(len(instances), len(priors))
    return [(instances[i % len(instances)], priors[i % len(priors)]) for i in range(size)]


def collate(pairs):
    examples = [example for group in zip(*pairs) for example in group]
    batch = {key: torch.stack([example[key] for example in examples]) for key in examples[0]}
    batch["weight"] = batch["weight"] / len(pairs)  # 之后求和，就得到“训练损失均值 + 权重 × 先验损失均值”
    return batch


# ------------------------------------------------------------
# 三、模型：冻结 UNet，只训练 LoRA
# ------------------------------------------------------------
def build_lora_config(rank):
    # 保存的文件中没有 alpha，加载时会默认 alpha = rank，所以训练时两者也保持相等
    return LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian", target_modules=LORA_TARGETS)


def build_tiny_unet(model_type):
    """固定随机种子，每次创建都得到相同的基座权重。"""
    extra = TINY_SDXL_EXTRA if model_type == "sdxl" else {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        return UNet2DConditionModel(**TINY_UNET, **extra)


def count_parameters(model):
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return trainable, total


def report_full_architecture(args):
    """在 meta 设备上搭建完整的 UNet：只有结构，不分配内存，也不下载权重。"""
    with torch.device("meta"):
        unet = UNet2DConditionModel(**FULL_UNETS[args.model_type])
        unet.requires_grad_(False)
        unet.add_adapter(build_lora_config(args.rank))
    trainable, total = count_parameters(unet)
    layers = sum(name.endswith("lora_A.default") for name, _ in unet.named_modules())
    print(f"[结构] {args.model_type} 完整 UNet：基座参数 {total - trainable:,}，在 {layers} 个线性层上添加 LoRA")
    print(f"[结构] rank={args.rank} 时可训练参数 {trainable:,}，文件约 {trainable * 4 / 1e6:.1f} MB（float32）")


# ------------------------------------------------------------
# 四、训练
# ------------------------------------------------------------
def compute_loss(unet, scheduler, batch, scaling_factor, dtype):
    # 1. 从缓存的分布中采样 latent，并缩放到扩散模型习惯的数值范围
    latents = (batch["mean"] + batch["std"] * torch.randn_like(batch["mean"])) * scaling_factor

    # 2. 随机选择时间步，按对应的强度加入噪声
    noise = torch.randn_like(latents)
    timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (len(latents),), device=latents.device)
    noisy_latents = scheduler.add_noise(latents, noise, timesteps)

    # 3. 预测目标由基座模型决定
    prediction_type = scheduler.config.prediction_type
    if prediction_type == "epsilon":
        target = noise
    elif prediction_type == "v_prediction":
        target = scheduler.get_velocity(latents, noise, timesteps)
    else:
        raise ValueError(f"不支持的预测类型：{prediction_type}")

    # 4. UNet 根据加噪后的 latent、时间步和文字描述进行预测
    conditions = None
    if "pooled" in batch:
        conditions = {"text_embeds": batch["pooled"].to(dtype), "time_ids": batch["time_ids"]}
    prediction = unet(
        noisy_latents.to(dtype),
        timesteps,
        encoder_hidden_states=batch["embeds"].to(dtype),
        added_cond_kwargs=conditions,
    ).sample

    # 5. 均方误差，用 float32 计算更稳定
    loss = F.mse_loss(prediction.float(), target.float(), reduction="none").mean(dim=(1, 2, 3))
    return (loss * batch["weight"]).sum()


def train(args, accelerator, unet, scheduler, pairs, scaling_factor):
    trainable_params = [param for param in unet.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-2)
    loader = DataLoader(pairs, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    unet, optimizer, loader = accelerator.prepare(unet, optimizer, loader)

    dtype = DTYPES[accelerator.mixed_precision]
    unet.train()
    step, losses = 0, []
    while step < args.max_steps:
        for batch in loader:
            with accelerator.accumulate(unet):
                loss = compute_loss(unet, scheduler, batch, scaling_factor, dtype)
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                optimizer.zero_grad()
            losses.append(loss.detach().item())

            if accelerator.sync_gradients:  # 完成一次参数更新
                step += 1
                if step % args.logging_steps == 0 or step == args.max_steps:
                    accelerator.print(f"[训练] {step:>5} / {args.max_steps}  平均 loss = {np.mean(losses):.4f}")
                    losses.clear()
                if step >= args.max_steps:
                    break
    accelerator.wait_for_everyone()
    return accelerator.unwrap_model(unet)


def save_lora(unet, output_dir, model_type):
    """只取出 LoRA 权重，转换成 diffusers 的命名后保存。"""
    pipeline_cls = StableDiffusionXLPipeline if model_type == "sdxl" else StableDiffusionPipeline
    lora_layers = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    pipeline_cls.save_lora_weights(
        save_directory=str(output_dir), unet_lora_layers=lora_layers, safe_serialization=True
    )
    path = Path(output_dir) / WEIGHT_NAME
    print(f"[保存] {path}（{path.stat().st_size / 1e6:.2f} MB）")
    return path


# ------------------------------------------------------------
# 五、检查与出图
# ------------------------------------------------------------
@torch.no_grad()
def check_reload(trained_unet, path, example, model_type):
    """把保存的 LoRA 加载到全新的基座上，输出应与训练后的模型一致。"""
    inputs = {
        "sample": example["mean"].unsqueeze(0),
        "timestep": torch.tensor([500]),
        "encoder_hidden_states": example["embeds"].unsqueeze(0),
    }
    if "pooled" in example:
        inputs["added_cond_kwargs"] = {
            "text_embeds": example["pooled"].unsqueeze(0),
            "time_ids": example["time_ids"].unsqueeze(0),
        }
    fresh_unet = build_tiny_unet(model_type).eval()
    base = fresh_unet(**inputs).sample
    fresh_unet.load_lora_adapter(load_file(path), prefix="unet")
    reloaded = fresh_unet(**inputs).sample
    trained = trained_unet.eval()(**inputs).sample

    change = (reloaded - base).abs().mean().item()  # LoRA 带来的变化
    error = (reloaded - trained).abs().mean().item()  # 保存和加载带来的误差
    print(f"[检查] LoRA 使输出平均改变 {change:.2e}，重新加载后的误差 {error:.2e}")
    if change == 0:
        raise RuntimeError("加载 LoRA 后输出没有变化，请检查权重名称")
    if error > 0.01 * change:
        raise RuntimeError("重新加载后的输出与训练时不一致")


def generate_samples(args, device, dtype):
    """使用相同的随机种子，对比不使用和使用 LoRA 的结果。"""
    pipe = DiffusionPipeline.from_pretrained(args.model, variant=args.variant, torch_dtype=dtype).to(device)
    pipe.load_lora_weights(args.output_dir, weight_name=WEIGHT_NAME, adapter_name="trained")
    for name in ("base", "lora"):
        if name == "base":
            pipe.disable_lora()
        else:
            pipe.enable_lora()
        image = pipe(
            args.sample_prompt,
            height=args.resolution,
            width=args.resolution,
            num_inference_steps=30,
            generator=torch.Generator("cpu").manual_seed(args.seed),
        ).images[0]
        path = Path(args.output_dir) / f"sample_{name}.png"
        image.save(path)
        print(f"[出图] {path}")


# ------------------------------------------------------------
# 六、主流程
# ------------------------------------------------------------
def choose_precision(args):
    if args.cpu or args.dry_run or not torch.cuda.is_available():
        return "no"  # CPU 和 MPS 使用 float32，兼容性最好
    if args.mixed_precision != "auto":
        return args.mixed_precision
    return "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"


def parse_args():
    parser = argparse.ArgumentParser(description="扩散模型 LoRA 微调（SD 1.5 / SDXL）")
    # 运行方式
    parser.add_argument("--prepare-sample-data", action="store_true", help="只生成示例数据，然后退出")
    parser.add_argument("--dry-run", action="store_true", help="用微型模型在 CPU 上检查整个流程，不下载任何模型")
    parser.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    # 模型
    parser.add_argument("--model-type", choices=["sd", "sdxl"], default="sd")
    parser.add_argument("--model", default=None, help="Hub 模型名或本地目录，默认由 --model-type 决定")
    parser.add_argument("--variant", default=None, help="权重版本，例如 fp16，可以减少下载量")
    # 数据
    parser.add_argument("--data-dir", default=None, help=f"图片目录；不指定时使用示例数据 {DEFAULT_DATA_DIR}")
    parser.add_argument("--resolution", type=int, default=None, help="训练分辨率，默认 sd 为 512，sdxl 为 1024")
    parser.add_argument("--instance-prompt", default=None, help="DreamBooth：所有图片共用的描述，应包含触发词")
    parser.add_argument("--class-data-dir", default=None, help="先验保持：同类普通图片的目录")
    parser.add_argument("--class-prompt", default=None, help="先验保持：同类图片的描述，不包含触发词")
    parser.add_argument("--prior-loss-weight", type=float, default=1.0, help="先验损失的权重")
    # 训练
    parser.add_argument("--rank", type=int, default=8, help="LoRA 的秩")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-steps", type=int, default=500, help="参数更新步数")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mixed-precision", choices=["auto", "no", "fp16", "bf16"], default="auto")
    parser.add_argument("--logging-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    # 输出
    parser.add_argument("--output-dir", default="./outputs/diffusion_lora")
    parser.add_argument("--sample-prompt", default=None, help="训练后用这句提示词生成对比图")
    args = parser.parse_args()

    args.model = args.model or DEFAULT_MODELS[args.model_type]
    args.resolution = args.resolution or DEFAULT_RESOLUTIONS[args.model_type]
    if args.resolution <= 0 or args.resolution % 64:
        parser.error("--resolution 需要是 64 的正整数倍")
    if min(args.rank, args.max_steps, args.batch_size, args.grad_accum, args.logging_steps) < 1:
        parser.error("--rank、--max-steps、--batch-size、--grad-accum、--logging-steps 都必须大于 0")
    if bool(args.class_data_dir) != bool(args.class_prompt):
        parser.error("--class-data-dir 和 --class-prompt 需要同时指定")
    if args.dry_run:
        args.resolution, args.max_steps, args.logging_steps = 64, 3, 1
        args.lr = 1e-2  # 只训练 3 步，用较大的学习率让 LoRA 的作用更明显，方便检查
        args.output_dir = str(Path(args.output_dir) / "dry_run")  # 避免覆盖真正训练的结果
    return args


def main():
    args = parse_args()
    if args.prepare_sample_data:
        prepare_sample_data(args.data_dir or DEFAULT_DATA_DIR)
        return

    precision = choose_precision(args)
    accelerator = Accelerator(
        mixed_precision=precision,
        gradient_accumulation_steps=args.grad_accum,
        cpu=args.cpu or args.dry_run,
    )
    set_seed(args.seed, device_specific=True)  # 多卡时，每张卡使用不同的噪声
    device, dtype = accelerator.device, DTYPES[precision]
    accelerator.print(f"[设备] {device}，混合精度：{precision}")

    # 1. 数据。多卡时由主进程先处理，其他进程直接读取缓存
    with accelerator.main_process_first():
        if args.data_dir is None:
            prepare_sample_data(DEFAULT_DATA_DIR)
        dataset = load_images(args.data_dir or DEFAULT_DATA_DIR, args.instance_prompt)
        class_dataset = load_images(args.class_data_dir, args.class_prompt) if args.class_data_dir else None
    accelerator.print(f"[数据] {len(dataset)} 张训练图片，第一条描述：{args.instance_prompt or dataset[0]['text']}")

    # 2. 缓存 latent 和文本向量，然后释放 VAE 与文本编码器
    if args.dry_run:
        vae, encode_prompt = build_tiny_encoders(args.model_type)
    else:
        vae, encode_prompt = load_encoders(args, device, dtype)
    instances = build_cache(dataset, vae, encode_prompt, args.resolution, 1.0, args.instance_prompt)
    priors = []
    if class_dataset is not None:
        priors = build_cache(
            class_dataset, vae, encode_prompt, args.resolution, args.prior_loss_weight, args.class_prompt
        )
    scaling_factor = vae.config.scaling_factor
    shapes = {key: tuple(value.shape) for key, value in instances[0].items()}
    accelerator.print(f"[缓存] 训练 {len(instances)} 条，先验 {len(priors)} 条，单条形状：{shapes}")
    del vae, encode_prompt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. UNet：先冻结全部参数，再添加 LoRA
    if args.dry_run:
        report_full_architecture(args)
        unet = build_tiny_unet(args.model_type)
        scheduler = DDPMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear")
    else:
        unet = UNet2DConditionModel.from_pretrained(
            args.model, subfolder="unet", variant=args.variant, torch_dtype=dtype
        )
        scheduler = DDPMScheduler.from_pretrained(args.model, subfolder="scheduler")
    unet.requires_grad_(False)
    unet.to(device, dtype=dtype)
    unet.add_adapter(build_lora_config(args.rank))
    if precision != "no":
        cast_training_params(unet, dtype=torch.float32)  # 基座用半精度，LoRA 用 float32 更新更稳定
    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()
    trainable, total = count_parameters(unet)
    name = "微型 UNet" if args.dry_run else "UNet"
    accelerator.print(f"[模型] {name} 可训练参数 {trainable:,} / {total:,}（{trainable / total:.2%}）")

    # 4. 训练并保存
    unet = train(args, accelerator, unet, scheduler, pair_examples(instances, priors), scaling_factor)
    if accelerator.is_main_process:
        path = save_lora(unet, args.output_dir, args.model_type)
        if args.dry_run:
            check_reload(unet, path, instances[0], args.model_type)
            print("[完成] 流程检查通过。微型模型是随机权重，loss 没有参考意义")
        elif args.sample_prompt:
            del unet
            accelerator.free_memory()
            generate_samples(args, device, dtype)
    accelerator.end_training()


if __name__ == "__main__":
    main()
