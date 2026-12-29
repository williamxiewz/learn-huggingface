"""视觉与语音演示：图像/音频读写自检、图像分类、零样本分类、语音识别。

默认的 offline-check 模式只用 CPU，不联网，也不下载模型。

用法示例：
    # 离线自检（默认）：生成测试图片和 WAV，检查读写、画框与重采样
    python multimodal_io_demo.py --mode offline-check

    # 图像分类：--input 可以是本地路径或 URL，不传则使用合成图片
    python multimodal_io_demo.py --mode image-cls --input cat.jpg

    # 零样本分类：自己指定候选标签
    python multimodal_io_demo.py --mode zero-shot --input cat.jpg --labels "a cat" "a dog"

    # 语音识别：中文转写，并输出时间戳
    python multimodal_io_demo.py --mode asr --input speech.wav --language chinese --timestamps
"""

import argparse
from math import gcd
from pathlib import Path

try:
    import numpy as np
    import soundfile as sf
    from PIL import Image, ImageColor, ImageDraw, ImageFont
    from scipy.io import wavfile
    from scipy.signal import resample_poly
except ImportError as e:
    raise SystemExit(f"缺少依赖 {e.name}，请先安装：pip install -U numpy Pillow scipy soundfile") from e

TARGET_SR = 16_000  # Whisper 等多数语音模型要求的采样率
DEFAULT_MODELS = {
    "image-cls": "google/vit-base-patch16-224",
    "zero-shot": "openai/clip-vit-base-patch32",
    "asr": "openai/whisper-small",
}
PALETTE = ["crimson", "royalblue", "seagreen", "darkorange", "purple", "teal"]


# ------------------------------------------------------------
# 图像工具
# ------------------------------------------------------------
def make_test_image():
    """画一张测试图片，返回 (图片, 标注)。标注格式与 object-detection pipeline 的输出一致。"""
    image = Image.new("RGB", (480, 360), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((30, 40, 170, 180), fill="red")
    draw.rectangle((200, 120, 320, 240), fill="blue")
    draw.polygon([(340, 320), (460, 320), (400, 200)], fill="green")

    boxes = {
        "red circle": (30, 40, 170, 180),
        "blue square": (200, 120, 320, 240),
        "green triangle": (340, 200, 460, 320),
    }
    annotations = [
        {"score": 1.0, "label": label, "box": dict(zip(("xmin", "ymin", "xmax", "ymax"), box))}
        for label, box in boxes.items()
    ]
    return image, annotations


def assign_colors(detections):
    """相同标签使用相同颜色。"""
    labels = dict.fromkeys(item["label"] for item in detections)  # 去重并保持顺序
    return {label: PALETTE[i % len(PALETTE)] for i, label in enumerate(labels)}


def load_font(size=14):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow 10.1 之前不支持 size 参数
        return ImageFont.load_default()


def draw_boxes(image, detections):
    """在图片副本上画出检测框，不修改原图。默认字体不支持中文，标签请使用英文。"""
    canvas = image.convert("RGB")
    if canvas is image:
        canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    font = load_font()
    colors = assign_colors(detections)

    for item in detections:
        box, color = item["box"], colors[item["label"]]
        draw.rectangle((box["xmin"], box["ymin"], box["xmax"], box["ymax"]), outline=color, width=3)

        # 标签放在框的上方；如果超出图片顶部，就贴着顶部显示
        text = f"{item['label']} {item['score']:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        x, y = box["xmin"], max(0, box["ymin"] - (bottom - top) - 6)
        draw.rectangle((x, y, x + right - left + 6, y + bottom - top + 6), fill=color)
        draw.text((x + 3 - left, y + 3 - top), text, fill="white", font=font)
    return canvas


# ------------------------------------------------------------
# 音频工具
# ------------------------------------------------------------
def make_sine_wave(frequency=440.0, seconds=2.0, sampling_rate=TARGET_SR):
    """生成正弦波：单声道、float32、取值在 [-1, 1] 内。"""
    t = np.arange(int(seconds * sampling_rate)) / sampling_rate
    audio = 0.3 * np.sin(2 * np.pi * frequency * t)
    # 首尾各做 10 毫秒淡入淡出，避免播放时出现“咔哒”声
    fade = np.linspace(0, 1, int(0.01 * sampling_rate))
    audio[: len(fade)] *= fade
    audio[-len(fade) :] *= fade[::-1]
    return audio.astype(np.float32)


def save_wav(path, audio, sampling_rate):
    """把 [-1, 1] 的浮点波形保存为 16 位 PCM，这是兼容性最好的 WAV 格式。"""
    audio = np.clip(np.asarray(audio, dtype=np.float32).squeeze(), -1.0, 1.0)
    wavfile.write(path, sampling_rate, (audio * 32767).astype(np.int16))


def resample(audio, source_sr, target_sr):
    if source_sr == target_sr:
        return audio
    factor = gcd(source_sr, target_sr)
    return resample_poly(audio, target_sr // factor, source_sr // factor).astype(np.float32)


def load_audio(path, target_sr=TARGET_SR):
    """读取音频，转为单声道并重采样。不依赖 ffmpeg，支持 WAV、FLAC、OGG、MP3。"""
    audio, source_sr = sf.read(path, dtype="float32", always_2d=True)  # 形状：(采样点数, 声道数)
    return resample(audio.mean(axis=1), source_sr, target_sr)


def dominant_frequency(audio, sampling_rate):
    """用傅里叶变换找出能量最强的频率。"""
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
    return float(np.fft.rfftfreq(len(audio), 1 / sampling_rate)[spectrum.argmax()])


# ------------------------------------------------------------
# 离线自检
# ------------------------------------------------------------
def run_offline_check(output_dir):
    results = []

    def check(name, passed, detail=""):
        results.append(bool(passed))
        print(f"[{'通过' if passed else '失败'}] {name}" + (f"：{detail}" if detail else ""))

    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n--- 图像 ---")
    image, annotations = make_test_image()
    image_path = output_dir / "test_image.png"
    image.save(image_path)
    with Image.open(image_path) as opened:
        reloaded = opened.convert("RGB")
    check("PNG 读写一致", reloaded.tobytes() == image.tobytes(), f"尺寸 {reloaded.size}，模式 {reloaded.mode}")

    before = image.tobytes()
    drawn = draw_boxes(image, annotations)
    drawn.save(output_dir / "test_image_boxes.png")
    colors = assign_colors(annotations)
    corners_ok = all(
        drawn.getpixel((item["box"]["xmin"], item["box"]["ymax"])) == ImageColor.getrgb(colors[item["label"]])
        for item in annotations
    )
    check("检测框画在正确位置", corners_ok, f"共 {len(annotations)} 个框")
    check("画框不修改原图", image.tobytes() == before)

    print("\n--- 音频 ---")
    wave = make_sine_wave()
    wav_path = output_dir / "test_tone_16k.wav"
    save_wav(wav_path, wave, TARGET_SR)
    info = sf.info(wav_path)
    check(
        "WAV 格式正确",
        info.samplerate == TARGET_SR and info.channels == 1 and info.frames == len(wave),
        f"{info.samplerate} Hz，{info.channels} 声道，{info.duration:.2f} 秒",
    )
    error = float(np.abs(load_audio(wav_path) - wave).max())
    check("WAV 读写误差很小", error < 1e-3, f"最大误差 {error:.6f}")

    # 模拟常见情况：录音是 44.1 kHz，模型需要 16 kHz
    hi_path = output_dir / "test_tone_44k.wav"
    save_wav(hi_path, make_sine_wave(sampling_rate=44_100), 44_100)
    resampled = load_audio(hi_path)
    frequency = dominant_frequency(resampled, TARGET_SR)
    check(
        "重采样后时长和音高不变",
        abs(len(resampled) / TARGET_SR - 2.0) < 0.01 and abs(frequency - 440) < 2,
        f"44100 Hz → {TARGET_SR} Hz，主频 {frequency:.1f} Hz",
    )

    print(f"\n{sum(results)}/{len(results)} 项通过，文件保存在：{output_dir}")
    if not all(results):
        raise SystemExit(1)


# ------------------------------------------------------------
# 需要下载模型的模式
# ------------------------------------------------------------
def build_pipeline(task, model_id, device):
    try:
        import torch
        from transformers import pipeline
    except ImportError as e:
        raise SystemExit("该模式需要 torch 和 transformers，请先安装：pip install -U torch torchvision transformers") from e

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    # 本章的模型都比较小，只在 NVIDIA 显卡上使用半精度，其他设备用最稳妥的 float32
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    print(f"任务：{task}\n模型：{model_id}\n设备：{device}（{dtype}）")

    try:
        return pipeline(task, model=model_id, device=device, dtype=dtype)
    except OSError as e:
        raise SystemExit(
            f"加载模型失败：{e}\n\n请检查模型 ID 和网络。无法访问 Hub 时，"
            "可以设置环境变量 HF_ENDPOINT=https://hf-mirror.com"
        ) from e


def get_image(source):
    if source is None:
        print("未指定 --input，使用合成图片。")
        return make_test_image()[0]
    from transformers.image_utils import load_image

    return load_image(source)  # 支持本地路径和 URL，并统一转换为 RGB


def print_scores(results):
    print()
    for item in results:
        print(f"  {item['score']:.4f}  {item['label']}")


def run_image_cls(args):
    classifier = build_pipeline("image-classification", args.model, args.device)
    image = get_image(args.input)
    print_scores(classifier(image, top_k=args.top_k))


def run_zero_shot(args):
    classifier = build_pipeline("zero-shot-image-classification", args.model, args.device)
    image = get_image(args.input)
    # 标签本身已经是完整描述，所以模板只保留占位符
    print_scores(classifier(image, candidate_labels=args.labels, hypothesis_template="{}"))


def run_asr(args):
    if args.input is None:
        print("未指定 --input，使用正弦波。其中没有人声，识别结果没有意义，只用来检查流程。")
        audio = make_sine_wave()
    else:
        try:
            audio = load_audio(args.input)
        except sf.SoundFileError as e:  # 例如 M4A，soundfile 不支持
            raise SystemExit(
                f"无法读取音频：{e}\n可以先用 ffmpeg 转换：ffmpeg -i 输入文件 -ar 16000 -ac 1 speech.wav"
            ) from e
    print(f"音频时长：{len(audio) / TARGET_SR:.1f} 秒")

    transcriber = build_pipeline("automatic-speech-recognition", args.model, args.device)
    # auto 表示由模型自动判断语种；只支持英文的 *.en 模型也必须使用 auto
    generate_kwargs = {} if args.language == "auto" else {"language": args.language, "task": "transcribe"}
    # 超过 30 秒的音频必须开启时间戳，Whisper 才能分段处理
    timestamps = args.timestamps or len(audio) > 30 * TARGET_SR
    result = transcriber(
        {"raw": audio, "sampling_rate": TARGET_SR},
        return_timestamps=timestamps,
        generate_kwargs=generate_kwargs,
    )

    print(f"\n识别结果：{result['text'].strip()}")
    if args.timestamps:
        for chunk in result["chunks"]:
            start, end = chunk["timestamp"]
            # 音频在句子中间结束时，最后一段的结束时间可能是 None
            end_text = "结尾" if end is None else f"{end:.2f}s"
            print(f"  [{start:.2f}s → {end_text}] {chunk['text'].strip()}")


# ------------------------------------------------------------
# 命令行
# ------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="视觉与语音演示：离线自检、图像分类、零样本分类、语音识别")
    parser.add_argument(
        "--mode",
        choices=["offline-check", "image-cls", "zero-shot", "asr"],
        default="offline-check",
        help="运行模式，默认 offline-check（不下载模型）",
    )
    parser.add_argument("--input", help="图片路径或 URL；asr 模式为本地音频路径。不传则使用合成数据")
    parser.add_argument("--model", help="Hub 模型 ID 或本地目录，默认按模式选择")
    parser.add_argument("--device", default="auto", help="auto / cpu / mps / cuda / cuda:0，默认 auto")
    parser.add_argument("--top-k", type=int, default=5, help="image-cls：显示前几个类别")
    parser.add_argument(
        "--labels",
        nargs="+",
        default=["a red circle, a blue square and a green triangle", "a photo of a cat", "a photo of a city"],
        help="zero-shot：候选描述，建议使用英文",
    )
    parser.add_argument("--language", default="chinese", help="asr：语种，例如 chinese、english，auto 为自动检测")
    parser.add_argument("--timestamps", action="store_true", help="asr：输出每段文字的时间戳")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs",
        help="offline-check：文件保存目录",
    )
    args = parser.parse_args()

    is_url = args.input is not None and args.input.startswith(("http://", "https://"))
    if args.input and is_url and args.mode == "asr":
        parser.error("asr 模式只支持本地音频文件，请先下载")
    if args.input and not is_url and args.mode != "offline-check" and not Path(args.input).is_file():
        parser.error(f"找不到文件：{args.input}")
    args.model = args.model or DEFAULT_MODELS.get(args.mode)
    return args


def main():
    args = parse_args()
    if args.mode == "offline-check":
        run_offline_check(args.output_dir)
    elif args.mode == "image-cls":
        run_image_cls(args)
    elif args.mode == "zero-shot":
        run_zero_shot(args)
    else:
        run_asr(args)


if __name__ == "__main__":
    main()
