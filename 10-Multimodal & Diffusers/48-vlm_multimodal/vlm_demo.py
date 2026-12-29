"""视觉语言模型（VLM）命令行演示（可独立运行）

三种模式：
    make-sample    用 PIL 生成一张虚构小票，并打印多模态消息的结构。只依赖 Pillow，完全离线
    infer          加载模型，对图片提问；不指定图片时使用自动生成的小票
    collator-demo  演示训练时的标签掩码。只下载 processor，不下载模型权重

用法示例：
    python vlm_demo.py --mode make-sample
    python vlm_demo.py --mode collator-demo
    python vlm_demo.py --mode infer
    python vlm_demo.py --mode infer --image a.png b.png --prompt "这两张图片有什么不同？"
    python vlm_demo.py --mode infer --model Qwen/Qwen2.5-VL-3B-Instruct
    python vlm_demo.py --mode infer --adapter ./outputs/vlm_lora/adapter
"""

import argparse
import json
import random
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# torch、transformers 和 peft 只在需要时导入，因此 make-sample 模式不要求安装它们

DEFAULT_MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"
EXTRACT_PROMPT = "读取这张小票，只输出 JSON，字段为 merchant、number、date、total。"
COMPARE_PROMPT = "比较这些图片，说出它们的主要区别。"

# 只写文件名，Pillow 会到系统字体目录中查找
CJK_FONTS = (
    "Hiragino Sans GB.ttc", "STHeiti Medium.ttc", "Arial Unicode.ttf",  # macOS
    "msyh.ttc", "simhei.ttf", "simsun.ttc",  # Windows
    "NotoSansCJK-Regular.ttc", "NotoSansSC-Regular.otf", "wqy-zenhei.ttc", "wqy-microhei.ttc",  # Linux
)

# 每一项都是（中文，英文）。找不到中文字体时改用英文，避免画出方块。商家均为虚构
MERCHANTS = [("青禾咖啡", "Qinghe Cafe"), ("山月书店", "Shanyue Books"),
             ("云朵面包", "Cloud Bakery"), ("南风茶舍", "Nanfeng Tea")]
ITEMS = [("拿铁", "Latte", 22), ("美式", "Americano", 18), ("红茶", "Black Tea", 15),
         ("可颂", "Croissant", 12), ("笔记本", "Notebook", 26), ("明信片", "Postcard", 8)]
LABELS = {
    "title": ("销售小票", "RECEIPT"),
    "number": ("单号：", "No. "),
    "date": ("日期：", "Date: "),
    "total": ("合计", "Total"),
    "footer": ("谢谢惠顾", "Thank you"),
}


# ------------------------------------------------------------
# 一、合成小票：图片和标准答案由同一个随机种子生成
# ------------------------------------------------------------
@lru_cache
def find_cjk_font(custom=None):
    """返回可用的中文字体；都找不到时返回 None。"""
    for name in (custom,) if custom else CJK_FONTS:
        try:
            ImageFont.truetype(name, 20)
        except OSError:
            continue
        return name
    if custom:
        raise SystemExit(f"无法打开字体：{custom}")
    return None


def make_receipt(seed=0, font_name=None):
    """返回一张 640×480 的小票图片，以及其中四个字段的标准答案。"""
    rng = random.Random(seed)
    cjk_font = find_cjk_font(font_name)
    lang = 0 if cjk_font else 1

    def font(size):
        return ImageFont.truetype(cjk_font, size) if cjk_font else ImageFont.load_default(size)

    items = [(item, rng.randint(1, 3)) for item in rng.sample(ITEMS, rng.randint(2, 3))]
    fields = {
        "merchant": rng.choice(MERCHANTS)[lang],
        "number": f"A{rng.randint(1000, 9999)}",
        "date": f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
        "total": f"{sum(item[2] * count for item, count in items)}.00",
    }

    image = Image.new("RGB", (640, 480), "white")
    draw = ImageDraw.Draw(image)
    # anchor：ma 表示水平居中，ra 表示右对齐
    draw.text((320, 20), fields["merchant"], fill="black", font=font(40), anchor="ma")
    draw.text((320, 74), LABELS["title"][lang], fill="black", font=font(24), anchor="ma")
    draw.text((60, 118), LABELS["number"][lang] + fields["number"], fill="black", font=font(26))
    draw.text((60, 154), LABELS["date"][lang] + fields["date"], fill="black", font=font(26))
    draw.line((60, 198, 580, 198), fill="black", width=2)
    for row, (item, count) in enumerate(items):
        y = 212 + row * 40
        draw.text((60, y), f"{item[lang]} x{count}", fill="black", font=font(26))
        draw.text((580, y), f"{item[2] * count}.00", fill="black", font=font(26), anchor="ra")
    draw.line((60, 340, 580, 340), fill="black", width=2)
    draw.text((60, 356), LABELS["total"][lang], fill="black", font=font(34))
    draw.text((580, 356), fields["total"], fill="black", font=font(34), anchor="ra")
    draw.text((320, 428), LABELS["footer"][lang], fill="gray", font=font(22), anchor="ma")
    return image, fields


# ------------------------------------------------------------
# 二、多模态消息
# ------------------------------------------------------------
def build_messages(images, prompt, answer=None):
    """content 始终写成列表；部分模型的模板会悄悄丢掉字符串形式的 content。"""
    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]
    if answer is not None:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return messages


def format_messages(messages):
    """把消息转成便于阅读的 JSON，图片对象用文字说明代替。"""

    def describe(value):
        if isinstance(value, Image.Image):
            return f"<PIL.Image {value.mode} {value.width}x{value.height}>"
        raise TypeError(f"无法显示的类型：{type(value).__name__}")

    return json.dumps(messages, ensure_ascii=False, indent=2, default=describe)


def parse_json(text):
    """从回答中取出第一个 JSON 对象；没有或格式错误时返回 None。"""
    start = text.find("{")
    if start == -1:
        return None
    try:
        result, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    return result


# ------------------------------------------------------------
# 三、processor 与数据整理器
# ------------------------------------------------------------
def load_processor(name):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(name)
    # 限制图片大小，减少图像 token。两类模型中 size 的含义不同
    image_processor = processor.image_processor
    kind = type(image_processor).__name__
    if kind.startswith(("Idefics3", "SmolVLM")):
        image_processor.size = {"longest_edge": 1024}  # 最长边的像素数
    elif kind.startswith("Qwen2VL"):
        image_processor.size = {"shortest_edge": 56 * 56, "longest_edge": 1024 * 28 * 28}  # 总像素数的上下限
    return processor


class VLMDataCollator:
    """把消息整理成训练批次，只对最后一条 assistant 回答计算损失。"""

    def __init__(self, processor):
        self.processor = processor
        self.tokenizer = processor.tokenizer

    def get_answer_ids(self, messages):
        """对比“完整对话”和“只有提问”的文本，多出来的部分就是回答（包含结束符）。"""
        if messages[-1]["role"] != "assistant":
            raise ValueError("训练样本的最后一条消息必须是 assistant 的回答")
        full = self.processor.apply_chat_template(messages, tokenize=False)
        prompt = self.processor.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
        full_ids = self.tokenizer(full, add_special_tokens=False)["input_ids"]
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        start = 0
        for left, right in zip(full_ids, prompt_ids):
            if left != right:
                break
            start += 1
        return full_ids[start:]

    def __call__(self, examples):
        conversations = [example["messages"] for example in examples]
        batch = self.processor.apply_chat_template(
            conversations,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            # 不要截断：图像 token 一旦缺失，就无法与图像特征一一对应
            processor_kwargs={"padding": True, "padding_side": "right"},
        )
        input_ids, attention_mask = batch["input_ids"], batch["attention_mask"]

        labels = input_ids.clone()
        labels[attention_mask == 0] = -100  # 1. 补齐的位置
        labels[labels == self.processor.image_token_id] = -100  # 2. 图像占位符
        for row, messages in enumerate(conversations):  # 3. 提问部分
            answer_ids = self.get_answer_ids(messages)
            end = int(attention_mask[row].sum())
            start = end - len(answer_ids)
            if input_ids[row, start:end].tolist() != answer_ids:
                raise ValueError("无法在输入中定位回答，请检查对话模板")
            labels[row, :start] = -100

        batch["labels"] = labels
        return dict(batch)


# ------------------------------------------------------------
# 四、三种模式
# ------------------------------------------------------------
def run_make_sample(args):
    image, fields = make_receipt(args.seed, args.font)
    if find_cjk_font(args.font) is None:
        print("[提示] 没有找到中文字体，已改用英文内容；可以用 --font 指定字体文件")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"receipt_{args.seed}.png"
    image.save(path)
    print(f"[图片] {path}（{image.width}x{image.height}）")

    answer = json.dumps(fields, ensure_ascii=False)
    prompt = args.prompt or EXTRACT_PROMPT
    print("\n[推理] 最后一条消息是 user：")
    print(format_messages(build_messages([image], prompt)))
    print("\n[训练] 在后面加上 assistant 的标准答案：")
    print(format_messages(build_messages([image], prompt, answer)))


def run_collator_demo(args):
    processor = load_processor(args.model)
    prompt = args.prompt or EXTRACT_PROMPT
    examples = []
    for seed in (args.seed, args.seed + 1):
        image, fields = make_receipt(seed, args.font)
        examples.append({"messages": build_messages([image], prompt, json.dumps(fields, ensure_ascii=False))})

    batch = VLMDataCollator(processor)(examples)
    print("[批次] 各个张量的形状：")
    for name, value in batch.items():
        print(f"  {name:<22}{tuple(value.shape)}")

    for row, (ids, mask, labels) in enumerate(zip(batch["input_ids"], batch["attention_mask"], batch["labels"])):
        trained = labels[labels != -100]
        print(f"\n[样本 {row}] 共 {len(ids)} 个位置")
        print(f"  补齐          {int((mask == 0).sum())}")
        print(f"  图像占位符    {int((ids == processor.image_token_id).sum())}")
        print(f"  计算损失      {len(trained)}")
        print(f"  计算损失的文本：{processor.tokenizer.decode(trained.tolist())!r}")


def run_infer(args):
    import torch
    from transformers import AutoModelForImageTextToText

    if args.cpu:
        device, dtype = "cpu", torch.float32
    elif torch.cuda.is_available():
        use_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        device, dtype = "cuda", torch.bfloat16 if use_bf16 else torch.float16
    elif torch.backends.mps.is_available():
        device, dtype = "mps", torch.float32
    else:
        device, dtype = "cpu", torch.float32
    print(f"[设备] {device}，{dtype}")

    fields = None
    if args.image:
        images = [Image.open(path).convert("RGB") for path in args.image]
    else:
        print("[图片] 没有指定 --image，使用自动生成的小票")
        image, fields = make_receipt(args.seed, args.font)
        images = [image]
    prompt = args.prompt or (EXTRACT_PROMPT if len(images) == 1 else COMPARE_PROMPT)

    # 适配器目录中保存了训练时使用的 processor，优先使用它
    processor = load_processor(args.adapter or args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=dtype)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model = model.to(device).eval()

    inputs = processor.apply_chat_template(
        build_messages(images, prompt),
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device, dtype=dtype)  # dtype 只影响浮点张量，不会改变 input_ids
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    prompt_length = inputs["input_ids"].shape[1]
    reply = processor.decode(outputs[0][prompt_length:], skip_special_tokens=True).strip()

    print(f"[输入] {len(images)} 张图片，共 {prompt_length} 个 token")
    print(f"[提问] {prompt}")
    print(f"[回答] {reply}")
    if fields is not None and args.prompt is None:
        result = parse_json(reply)
        print(f"[答案] {json.dumps(fields, ensure_ascii=False)}")
        if result is None:
            print("[核对] 回答中没有可用的 JSON")
        else:
            correct = sum(str(result.get(key)) == value for key, value in fields.items())
            print(f"[核对] {correct} / {len(fields)} 个字段正确")


def parse_args():
    parser = argparse.ArgumentParser(description="视觉语言模型演示：合成小票、图文推理与标签掩码")
    parser.add_argument("--mode", choices=["make-sample", "infer", "collator-demo"], default="make-sample")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hub 模型名或本地模型目录")
    parser.add_argument("--adapter", default=None, help="LoRA 适配器目录，仅用于 infer")
    parser.add_argument("--image", nargs="+", default=None, help="一张或多张图片的路径，仅用于 infer")
    parser.add_argument("--prompt", default=None, help="自定义提问")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0, help="小票内容的随机种子")
    parser.add_argument("--font", default=None, help="中文字体文件，默认自动查找")
    parser.add_argument("--output-dir", default="./outputs/vlm_demo", help="make-sample 的保存目录")
    parser.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    return parser.parse_args()


def main():
    args = parse_args()
    modes = {"make-sample": run_make_sample, "infer": run_infer, "collator-demo": run_collator_demo}
    modes[args.mode](args)


if __name__ == "__main__":
    main()
