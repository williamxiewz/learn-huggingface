"""流式对话命令行工具：用 TextIteratorStreamer 实现逐字输出（可独立运行）

用法示例：
    python streaming_chat_cli.py --prompt "用三句话介绍一下长城"      # 单轮：回答完即退出
    python streaming_chat_cli.py                                      # 多轮：进入交互式对话
    python streaming_chat_cli.py --prompt "1+1=？" --temperature 0    # 温度为 0 时使用贪心解码
    python streaming_chat_cli.py --model Qwen/Qwen3-0.6B              # 换成其他对话模型

交互模式下：输入 /clear 清空历史，输入 /exit 退出；生成过程中按 Ctrl+C 可以打断当前回答。
"""

import argparse
import sys
import time
from threading import Event, Thread

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
    set_seed,
)

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


# ------------------------------------------------------------
# 一、命令行参数
# ------------------------------------------------------------
def non_negative_float(text):
    value = float(text)
    if not 0 <= value < float("inf"):
        raise argparse.ArgumentTypeError("必须是大于等于 0 的有限数")
    return value


def probability(text):
    value = float(text)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError("必须在 (0, 1] 之间")
    return value


def positive_int(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("必须是正整数")
    return value


def parse_args():
    parser = argparse.ArgumentParser(description="流式对话命令行工具")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hub 模型 ID 或本地目录（默认：%(default)s）")
    parser.add_argument("--prompt", help="用户问题；不提供则进入多轮对话")
    parser.add_argument("--system", default="你是一个乐于助人的中文助手。", help="系统提示词，传入空字符串则不使用")
    parser.add_argument("--temperature", type=non_negative_float, default=0.7, help="采样温度，0 表示贪心解码（默认：%(default)s）")
    parser.add_argument("--top-p", type=probability, default=0.9, help="核采样阈值（默认：%(default)s）")
    parser.add_argument("--max-new-tokens", type=positive_int, default=512, help="最多生成的 token 数（默认：%(default)s）")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto", help="运行设备（默认：自动选择）")
    parser.add_argument("--seed", type=int, help="随机种子，用于复现采样结果")
    return parser.parse_args()


# ------------------------------------------------------------
# 二、设备选择与模型加载
# ------------------------------------------------------------
def pick_device(name="auto"):
    """按 CUDA → MPS → CPU 的顺序选择设备。"""
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(device):
    """GPU 用半精度省显存；CPU 用 float32，兼容性最好。"""
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float16 if device == "mps" else torch.float32


def load_model(model_id, device):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.chat_template is None:
        raise ValueError(f"{model_id} 没有对话模板，请换用 Instruct / Chat 类模型")
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=pick_dtype(device)).to(device)
    return tokenizer, model.eval()


# ------------------------------------------------------------
# 三、流式生成
# ------------------------------------------------------------
class StopOnEvent(StoppingCriteria):
    """外部把 event 置位后，在下一个 token 处停止生成。"""

    def __init__(self, event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        # 返回形状为 (batch_size,) 的布尔张量，每条序列对应一个值
        return torch.full((input_ids.shape[0],), self.event.is_set(), dtype=torch.bool, device=input_ids.device)


def build_generation_config(args):
    """未设置的字段（如 eos_token_id、top_k）会自动沿用模型自带的 generation_config。"""
    if args.temperature == 0:
        # 贪心解码用不到采样参数，这里显式写成默认值，避免沿用模型配置后出现无关警告
        return GenerationConfig(
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
            top_k=50,
            max_new_tokens=args.max_new_tokens,
        )
    return GenerationConfig(
        do_sample=True,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
    )


def stream_chat(model, tokenizer, messages, generation_config):
    """生成器：逐段产出模型的回答。调用方提前退出时，后台的生成也会随之停止。"""
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    # skip_prompt：不重复输出提示词；skip_special_tokens：去掉 <|im_end|> 等特殊标记
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    stop_event = Event()
    errors = []

    def worker():
        try:
            model.generate(
                **inputs,
                generation_config=generation_config,
                streamer=streamer,
                stopping_criteria=StoppingCriteriaList([StopOnEvent(stop_event)]),
            )
        except Exception as e:
            # 子线程的异常不会自动传到主线程，先记下来；
            # 同时必须手动结束流，否则主线程会一直等待下一段文本
            errors.append(e)
            streamer.end()

    thread = Thread(target=worker, daemon=True)
    thread.start()
    try:
        for text in streamer:
            if text:  # 流式输出会产生空字符串，跳过即可
                yield text
    finally:
        # 无论正常结束、Ctrl+C 还是调用方提前关闭，都会执行到这里
        stop_event.set()
        thread.join()
    if errors:
        raise errors[0]


def answer(model, tokenizer, messages, generation_config):
    """把回答实时打印到终端，返回 (完整回答, 是否被打断)。"""
    pieces = []
    interrupted = False
    first_token_time = None
    start = time.perf_counter()

    stream = stream_chat(model, tokenizer, messages, generation_config)
    try:
        for text in stream:
            if first_token_time is None:
                first_token_time = time.perf_counter() - start
            pieces.append(text)
            print(text, end="", flush=True)  # flush=True 才能立刻显示，否则会积攒在缓冲区
    except KeyboardInterrupt:
        interrupted = True
    finally:
        stream.close()
    total = time.perf_counter() - start
    print(flush=True)

    reply = "".join(pieces)
    if first_token_time is not None:
        num_tokens = len(tokenizer(reply, add_special_tokens=False)["input_ids"])
        # 统计信息写到 stderr，这样把回答重定向到文件时不会混入
        print(
            f"[首段延迟 {first_token_time:.2f}s | 约 {num_tokens} tokens | {num_tokens / total:.1f} tokens/s]",
            file=sys.stderr,
        )
    if interrupted:
        print("[已打断]", file=sys.stderr)
    return reply, interrupted


# ------------------------------------------------------------
# 四、主流程
# ------------------------------------------------------------
def chat_loop(model, tokenizer, history, generation_config):
    """多轮对话：每一轮都把完整历史交给模型。"""
    system_messages = list(history)
    print("开始对话（/clear 清空历史，/exit 退出，生成时按 Ctrl+C 打断）")
    while True:
        try:
            user_input = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not user_input:
            continue
        if user_input == "/exit":
            return
        if user_input == "/clear":
            history = list(system_messages)
            print("历史已清空")
            continue

        history.append({"role": "user", "content": user_input})
        print("助手：", end="", flush=True)
        reply, _ = answer(model, tokenizer, history, generation_config)
        if reply:
            history.append({"role": "assistant", "content": reply})
        else:
            history.pop()  # 没有任何输出时撤回这一轮，避免历史中出现连续两条 user 消息


def main():
    args = parse_args()
    if args.seed is not None:
        set_seed(args.seed)

    device = pick_device(args.device)
    print(f"正在加载 {args.model}（设备：{device}）……", file=sys.stderr)
    tokenizer, model = load_model(args.model, device)

    messages = [{"role": "system", "content": args.system}] if args.system else []
    generation_config = build_generation_config(args)

    if args.prompt is None:
        chat_loop(model, tokenizer, messages, generation_config)
        return 0

    messages.append({"role": "user", "content": args.prompt})
    _, interrupted = answer(model, tokenizer, messages, generation_config)
    return 130 if interrupted else 0


if __name__ == "__main__":
    sys.exit(main())
