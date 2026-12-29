"""扩散模型画图：文生图、图生图、局部重绘，以及不需要模型的离线演示。

默认的 grid-demo 模式只依赖 Pillow，不联网，也不下载模型。

用法示例：
    # 离线演示（默认）：生成示例图、遮罩和对比图，并检查这些工具函数
    python generate_image.py --mode grid-demo

    # 文生图：默认使用 Stable Diffusion 1.5
    python generate_image.py --mode t2i --prompt "a red fox in a snowy forest, watercolor" --seed 42

    # 图生图：strength 越大，改动越大
    python generate_image.py --mode i2i --input photo.jpg --prompt "an oil painting" --strength 0.6

    # 局部重绘：在 i2i 模式下提供遮罩，白色区域会被重画
    python generate_image.py --mode i2i --input outputs/init_image.png --mask outputs/mask_image.png \
        --prompt "a hot air balloon in the sky" --strength 0.9

    # 显存不足：把暂时不用的组件放回内存
    python generate_image.py --mode t2i --model stabilityai/stable-diffusion-xl-base-1.0 --cpu-offload --vae-tiling
"""

import argparse
import inspect
import json
import random
import time
from pathlib import Path

try:
    from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps
    from PIL.PngImagePlugin import PngInfo
except ImportError as e:
    raise SystemExit("缺少依赖 Pillow，请先安装：pip install -U Pillow") from e

DEFAULT_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DEFAULT_PROMPTS = {
    "t2i": "a red fox in a snowy forest, watercolor painting, soft morning light",
    "i2i": "a watercolor landscape with mountains and a setting sun, highly detailed",
}

# 常见模型的推荐设置：模型 ID 包含左侧关键词时生效，从上到下匹配第一个。
# 命令行参数的优先级更高；没有匹配到的模型使用 pipeline 自己的默认值。
PRESETS = [
    ("sd-turbo", {"size": 512, "steps": 4, "guidance": 0.0, "variant": "fp16"}),
    ("sdxl-turbo", {"size": 512, "steps": 4, "guidance": 0.0, "variant": "fp16"}),
    ("stable-diffusion-xl", {"size": 1024, "steps": 30, "guidance": 5.0, "variant": "fp16"}),
    ("stable-diffusion-v1-5", {"size": 512, "steps": 25, "guidance": 7.5, "variant": "fp16"}),
    ("stable-diffusion-3.5-large-turbo", {"size": 1024, "steps": 4, "guidance": 0.0, "dit": True}),
    ("stable-diffusion-3.5", {"size": 1024, "steps": 40, "guidance": 4.5, "dit": True}),
    # FLUX.1-schnell 的提示词长度上限是 256 个 token
    ("flux.1-schnell", {"size": 1024, "steps": 4, "guidance": 0.0, "dit": True, "extra": {"max_sequence_length": 256}}),
    ("flux.1-dev", {"size": 1024, "steps": 28, "guidance": 3.5, "dit": True}),
    # 官方示例写 9 步，实际执行 8 次去噪
    ("z-image-turbo", {"size": 1024, "steps": 9, "guidance": 0.0, "dit": True}),
]

SUN_BOX = (0.66, 0.12, 0.86, 0.32)  # 示例图中太阳的位置，按边长的比例表示


# ------------------------------------------------------------
# 图像工具：只依赖 Pillow，Notebook 也会导入这些函数
# ------------------------------------------------------------
def load_font(size=16):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow 10.1 之前不支持 size 参数
        return ImageFont.load_default()


def make_init_image(size=512):
    """画一张简单的风景图，作为图生图和局部重绘的输入。"""
    image = Image.new("RGB", (size, size), (88, 140, 90))  # 草地
    draw = ImageDraw.Draw(image)
    horizon = int(size * 0.62)

    # 天空：从上到下的渐变
    top, bottom = (70, 130, 200), (250, 215, 170)
    for y in range(horizon):
        t = y / horizon
        color = tuple(round(a + (b - a) * t) for a, b in zip(top, bottom))
        draw.line((0, y, size, y), fill=color)

    draw.polygon([(0, horizon), (int(size * 0.28), int(size * 0.28)), (int(size * 0.58), horizon)], fill=(105, 115, 140))
    draw.polygon([(int(size * 0.35), horizon), (int(size * 0.6), int(size * 0.4)), (size, horizon)], fill=(80, 92, 118))
    draw.ellipse(tuple(int(size * v) for v in SUN_BOX), fill=(255, 225, 90))
    return image


def make_mask(size=512, box=SUN_BOX, margin=0.03):
    """生成局部重绘的遮罩：白色 = 重画，黑色 = 保留。默认盖住示例图中的太阳。"""
    mask = Image.new("L", (size, size), 0)
    left, top, right, bottom = box
    region = (left - margin, top - margin, right + margin, bottom + margin)
    ImageDraw.Draw(mask).ellipse(tuple(int(size * v) for v in region), fill=255)
    return mask


def make_noise(size=512, seed=42):
    """用固定的随机种子生成彩色噪声，相同种子的结果完全相同。"""
    return Image.frombytes("RGB", (size, size), random.Random(seed).randbytes(size * size * 3))


def overlay_mask(image, mask):
    """把遮罩区域染成半透明红色，便于检查位置是否正确。"""
    red = Image.new("RGB", image.size, "red")
    return Image.composite(Image.blend(image, red, 0.5), image, mask)


def paste_back(original, generated, mask, feather=8):
    """只取生成图中的遮罩区域，贴回原图。边缘羽化，过渡更自然。"""
    soft_mask = mask.filter(ImageFilter.GaussianBlur(feather))
    return Image.composite(generated, original, soft_mask)


def make_contact_sheet(images, labels, cols=4, cell=256, title=None):
    """把多张图片拼成带标签的对比图。默认字体不支持中文，标签请使用英文。"""
    if not images or len(images) != len(labels):
        raise ValueError("images 不能为空，并且要和 labels 的数量相同")
    cols = min(cols, len(images))
    rows = (len(images) + cols - 1) // cols
    gap, label_height = 12, 28
    title_height = 40 if title else 0

    width = cols * cell + (cols + 1) * gap
    height = title_height + rows * (cell + label_height) + (rows + 1) * gap
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    if title:
        draw.text((gap, gap), title, fill="black", font=load_font(20))

    font = load_font(16)
    for index, (image, label) in enumerate(zip(images, labels)):
        x = gap + index % cols * (cell + gap)
        y = title_height + gap + index // cols * (cell + label_height + gap)
        thumbnail = ImageOps.contain(image.convert("RGB"), (cell, cell))  # 保持宽高比
        sheet.paste(thumbnail, (x + (cell - thumbnail.width) // 2, y + (cell - thumbnail.height) // 2))
        draw.text((x + 2, y + cell + 5), str(label), fill="black", font=font)
    return sheet


# ------------------------------------------------------------
# 离线演示
# ------------------------------------------------------------
def run_grid_demo(output_dir, seed):
    """不使用模型。对比图只用来说明参数的含义，并不是扩散模型的生成结果。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []

    def check(name, passed):
        results.append(bool(passed))
        print(f"[{'通过' if passed else '失败'}] {name}")

    size, feather = 512, 8
    init_image, mask = make_init_image(size), make_mask(size)
    noise = make_noise(size, seed)
    init_image.save(output_dir / "init_image.png")
    mask.save(output_dir / "mask_image.png")

    # 1. strength：图生图先给原图加噪，strength 越大，保留的原图信息越少
    strengths = [0.0, 0.3, 0.6, 0.9]
    strength_sheet = make_contact_sheet(
        [Image.blend(init_image, noise, value) for value in strengths],
        [f"strength = {value}" for value in strengths],
        title="Image-to-image: noise added to the input (illustration)",
    )
    strength_sheet.save(output_dir / "demo_strength.png")

    # 2. seed：种子决定初始噪声，第一张和最后一张应当完全相同
    seeds = [seed, seed + 1, seed + 2, seed]
    seed_images = [make_noise(32, value).resize((256, 256), Image.Resampling.NEAREST) for value in seeds]
    make_contact_sheet(
        seed_images, [f"seed = {value}" for value in seeds], title="Same seed, same initial noise (illustration)"
    ).save(output_dir / "demo_seed.png")

    # 3. 局部重绘：用纯色图片代替模型的输出，演示遮罩和贴回原图
    fake_output = Image.new("RGB", (size, size), (235, 90, 60))
    pasted = paste_back(init_image, fake_output, mask, feather)
    make_contact_sheet(
        [init_image, mask, overlay_mask(init_image, mask), pasted],
        ["input", "mask (white = repaint)", "mask overlay", "pasted back"],
        title="Inpainting: mask and paste back (illustration)",
    ).save(output_dir / "demo_inpaint.png")

    check("相同种子得到相同噪声", seed_images[0].tobytes() == seed_images[-1].tobytes())
    check("不同种子得到不同噪声", seed_images[0].tobytes() != seed_images[1].tobytes())
    check("遮罩只包含黑白两种颜色", {color for _, color in mask.getcolors()} == {0, 255})
    check("对比图尺寸正确", strength_sheet.size == (4 * 256 + 5 * 12, 40 + 256 + 28 + 2 * 12))

    # 贴回后，变化只应出现在遮罩及其羽化边缘内
    changed = ImageChops.difference(init_image, pasted).getbbox()
    allowed = mask.getbbox()
    pad = 4 * feather
    check(
        "遮罩以外的像素保持不变",
        changed is not None
        and changed[0] >= allowed[0] - pad
        and changed[1] >= allowed[1] - pad
        and changed[2] <= allowed[2] + pad
        and changed[3] <= allowed[3] + pad,
    )

    print(f"\n{sum(results)}/{len(results)} 项通过，文件保存在：{output_dir}")
    if not all(results):
        raise SystemExit(1)


# ------------------------------------------------------------
# 加载模型
# ------------------------------------------------------------
def get_preset(model_id):
    name = model_id.lower()
    return next((preset for keyword, preset in PRESETS if keyword in name), {})


def pick_device(torch, device):
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def pick_dtype(torch, name, device, is_dit):
    if name != "auto":
        return getattr(torch, name)
    if device.startswith("cuda"):
        return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    if device == "mps":
        return torch.bfloat16 if is_dit else torch.float16  # FLUX、SD 3.5 等 DiT 模型推荐 bfloat16
    return torch.float32


def load_pipeline(args, task, preset):
    try:
        import torch
        from diffusers import AutoPipelineForImage2Image, AutoPipelineForInpainting, AutoPipelineForText2Image
    except ImportError as e:
        raise SystemExit(
            f"导入失败：{e}\n请先安装：pip install -U torch diffusers transformers accelerate safetensors"
        ) from e

    pipeline_class = {
        "t2i": AutoPipelineForText2Image,
        "i2i": AutoPipelineForImage2Image,
        "inpaint": AutoPipelineForInpainting,
    }[task]
    device = pick_device(torch, args.device)
    dtype = pick_dtype(torch, args.dtype, device, preset.get("dit", False))

    # 有半精度文件时只下载半精度，下载量减半。本地目录不一定有这种文件，因此不自动指定
    variant = args.variant
    if variant is None and not Path(args.model).is_dir():
        variant = preset.get("variant")
    options = {"variant": variant} if variant and variant != "none" else {}

    print(f"任务：{task}\n模型：{args.model}\n设备：{device}（{dtype}）")
    try:
        pipe = pipeline_class.from_pretrained(args.model, torch_dtype=dtype, **options)
    except (OSError, ValueError) as e:
        raise SystemExit(
            f"加载模型失败：{e}\n\n可以依次检查：\n"
            "1. 模型 ID 是否正确；受限模型需要先在模型页面同意条款，再运行 hf auth login\n"
            "2. 模型没有 fp16 文件时，请添加 --variant none\n"
            "3. 当前任务是否支持该模型；较新的模型需要升级 diffusers\n"
            "4. 无法访问 Hub 时，可以设置环境变量 HF_ENDPOINT=https://hf-mirror.com"
        ) from e

    # 不认识的参数可能只触发警告，所以加载后要确认精度真的生效了
    denoiser = getattr(pipe, "transformer", None)
    if denoiser is None:
        denoiser = getattr(pipe, "unet", None)
    if denoiser is not None and denoiser.dtype != dtype:
        print(f"加载后的精度是 {denoiser.dtype}，正在转换为 {dtype}")
        pipe.to(dtype=dtype)

    apply_memory_options(pipe, args, device)
    return pipe, device, torch


def apply_memory_options(pipe, args, device):
    if args.cpu_offload and device.startswith("cuda"):
        # 卸载功能会自己移动模型，不要再调用 pipe.to("cuda")
        if args.cpu_offload == "sequential":
            pipe.enable_sequential_cpu_offload(device=device)
        else:
            pipe.enable_model_cpu_offload(device=device)
        print(f"已开启 CPU 卸载：{args.cpu_offload}")
    else:
        if args.cpu_offload:
            print("--cpu-offload 只对 NVIDIA 显卡生效：Mac 的 CPU 与 GPU 共用内存，卸载几乎不省内存。已忽略。")
        pipe.to(device)

    if args.attention_slicing:
        pipe.enable_attention_slicing()
    if args.vae_tiling:
        vae = getattr(pipe, "vae", None)
        for method in ("enable_slicing", "enable_tiling"):
            if hasattr(vae, method):
                getattr(vae, method)()


# ------------------------------------------------------------
# 生成图片
# ------------------------------------------------------------
def round_to_16(value):
    """宽高取 16 的倍数，SD 和 FLUX 都能使用。"""
    return max(16, round(value / 16) * 16)


def open_image(path, mode):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert(mode)  # 修正手机照片的旋转方向


def prepare_inputs(args, size):
    """读取输入图和遮罩，并缩放到相同的尺寸。"""
    if args.input:
        image = open_image(args.input, "RGB")
    else:
        print("未指定 --input，使用合成的风景图。")
        image = make_init_image()
    mask = open_image(args.mask, "L") if args.mask else None
    if mask is not None and mask.size != image.size:
        raise SystemExit(f"遮罩尺寸 {mask.size} 与输入图尺寸 {image.size} 不同")

    if args.width and args.height:
        target = (args.width, args.height)  # 宽高比不同时居中裁剪
    else:
        scale = size / max(image.size)  # 保持宽高比，长边缩放到模型的推荐尺寸
        target = tuple(round_to_16(side * scale) for side in image.size)

    image = ImageOps.fit(image, target, Image.Resampling.LANCZOS)
    if mask is not None:
        mask = ImageOps.fit(mask, target, Image.Resampling.NEAREST)
    return image, mask


def generate(args):
    preset = get_preset(args.model)
    task = "t2i" if args.mode == "t2i" else "inpaint" if args.mask else "i2i"
    size = preset.get("size", 1024)
    steps = args.steps if args.steps is not None else preset.get("steps")
    guidance = args.guidance_scale if args.guidance_scale is not None else preset.get("guidance")

    inputs = {
        "prompt": args.prompt or DEFAULT_PROMPTS[args.mode],
        "negative_prompt": args.negative_prompt,
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        **preset.get("extra", {}),
    }
    image = mask = None
    if task == "t2i":
        inputs.update(width=args.width or preset.get("size"), height=args.height or preset.get("size"))
    else:
        # 图生图实际执行的步数约为 steps × strength，不足 1 步时会报错
        if steps is not None and int(steps * args.strength) < 1:
            raise SystemExit(f"steps × strength = {steps * args.strength:.2f}，不足 1 步。请增大 --steps 或 --strength")
        image, mask = prepare_inputs(args, size)
        inputs.update(image=image, mask_image=mask, strength=args.strength, width=image.width, height=image.height)

    if args.negative_prompt and guidance is not None and guidance <= 1:
        print("提示：guidance_scale ≤ 1 时没有启用 CFG，negative_prompt 不起作用。")

    pipe, device, torch = load_pipeline(args, task, preset)

    # 不同 pipeline 支持的参数不同，只传入它认识的参数
    accepted = inspect.signature(type(pipe).__call__).parameters
    inputs = {key: value for key, value in inputs.items() if value is not None}
    if "negative_prompt" in inputs and "negative_prompt" not in accepted:
        print("提示：该模型不支持 negative_prompt，已忽略。")
    inputs = {key: value for key, value in inputs.items() if key in accepted}
    settings = {key: value for key, value in inputs.items() if not isinstance(value, Image.Image)}
    print("参数：" + json.dumps(settings, ensure_ascii=False))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)

    images, labels = [], []
    # 逐张生成：比一次生成多张更省显存，并且每张图都能用自己的种子单独复现
    for seed in range(args.seed, args.seed + args.num_images):
        # 随机数固定在 CPU 上生成，换设备后初始噪声仍然相同
        generator = torch.Generator(device="cpu").manual_seed(seed)
        start = time.perf_counter()
        output = pipe(**inputs, generator=generator)
        result = output.images[0]
        if any(getattr(output, "nsfw_content_detected", None) or []):
            print("提示：安全检查器拦截了这张图，结果会是全黑图片。请修改提示词或换一个种子。")
        if mask is not None:
            result = paste_back(image, result.resize(image.size), mask)

        # 把生成参数写入 PNG 的元数据，方便以后复现
        metadata = PngInfo()
        metadata.add_text("parameters", json.dumps({"model": args.model, "seed": seed, **settings}))
        path = args.output_dir / f"{task}_seed{seed}.png"
        result.save(path, pnginfo=metadata)
        print(f"种子 {seed}：{time.perf_counter() - start:.1f} 秒，已保存 {path}")
        images.append(result)
        labels.append(f"seed = {seed}")

    if image is not None:
        images.insert(0, image)
        labels.insert(0, "input")
    if len(images) > 1:
        path = args.output_dir / f"{task}_grid.png"
        make_contact_sheet(images, labels, cell=384).save(path)
        print(f"对比图：{path}")
    if device.startswith("cuda"):
        print(f"显存峰值：{torch.cuda.max_memory_allocated(device) / 1024**3:.1f} GB")


# ------------------------------------------------------------
# 命令行
# ------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="扩散模型画图：文生图、图生图、局部重绘、离线演示")
    parser.add_argument(
        "--mode",
        type=lambda value: "grid-demo" if value == "demo-grid" else value,  # 两种写法都接受
        choices=["t2i", "i2i", "grid-demo"],
        default="grid-demo",
        help="运行模式，默认 grid-demo（不下载模型）",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Hub 模型 ID 或本地目录，默认 {DEFAULT_MODEL}")
    parser.add_argument("--prompt", help="提示词，多数模型建议使用英文")
    parser.add_argument("--negative-prompt", help="不希望出现的内容，只在启用 CFG 时有效")
    parser.add_argument("--input", help="i2i：输入图片的本地路径，不传则使用合成图片")
    parser.add_argument("--mask", help="i2i：遮罩图片的本地路径，白色区域会被重画。提供后切换为局部重绘")
    parser.add_argument("--strength", type=float, default=0.6, help="i2i：改动幅度，取值 (0, 1]，默认 0.6")
    parser.add_argument("--steps", type=int, help="去噪步数，默认按模型选择")
    parser.add_argument("--guidance-scale", type=float, help="提示词引导强度，默认按模型选择；蒸馏模型应为 0")
    parser.add_argument("--width", type=int, help="图片宽度，16 的倍数，默认按模型选择")
    parser.add_argument("--height", type=int, help="图片高度，16 的倍数，默认按模型选择")
    parser.add_argument("--seed", type=int, default=42, help="随机种子，默认 42")
    parser.add_argument("--num-images", type=int, default=1, help="生成几张图，种子依次加 1，默认 1")
    parser.add_argument("--device", default="auto", help="auto / cpu / mps / cuda / cuda:0，默认 auto")
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto", help="计算精度")
    parser.add_argument("--variant", help="权重文件的版本，例如 fp16；none 表示不指定。默认按模型选择")
    parser.add_argument(
        "--cpu-offload",
        nargs="?",
        const="model",
        choices=["model", "sequential"],
        help="CPU 卸载，仅限 NVIDIA 显卡。不写取值时为 model；sequential 最省显存，但非常慢",
    )
    parser.add_argument("--attention-slicing", action="store_true", help="分片计算注意力，适合内存较小的 Mac")
    parser.add_argument("--vae-tiling", action="store_true", help="开启 VAE 切片与分块，降低解码时的显存峰值")
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs", help="图片保存目录"
    )
    args = parser.parse_args()

    if not 0 < args.strength <= 1:
        parser.error("--strength 必须大于 0，并且不超过 1")
    if args.num_images < 1 or (args.steps is not None and args.steps < 1):
        parser.error("--num-images 和 --steps 必须大于 0")
    for name in ("width", "height"):
        value = getattr(args, name)
        if value is not None and (value <= 0 or value % 16):
            parser.error(f"--{name} 必须是 16 的正整数倍")
    if args.mode == "i2i":
        if (args.width is None) != (args.height is None):
            parser.error("i2i 模式下，--width 和 --height 需要同时提供")
        if args.mask and not args.input:
            parser.error("使用 --mask 时，需要同时提供 --input")
        for path in (args.input, args.mask):
            if path and not Path(path).is_file():
                parser.error(f"找不到文件：{path}")
    return args


def main():
    args = parse_args()
    if args.mode == "grid-demo":
        run_grid_demo(args.output_dir, args.seed)
    else:
        generate(args)


if __name__ == "__main__":
    main()
