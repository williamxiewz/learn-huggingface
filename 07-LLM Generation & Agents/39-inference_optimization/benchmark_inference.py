"""推理基准测试：对比注意力后端、KV Cache 与 torch.compile（可独立运行）

测量三类指标：
    TTFT        首个 token 的等待时间（Time To First Token），主要反映 prefill 阶段
    decode 速度  首个 token 之后，每秒生成多少个 token
    峰值内存     CUDA / MPS 为张量占用峰值，CPU 为进程常驻内存（RSS）的采样峰值

用法示例：
    python benchmark_inference.py                             # 默认：eager / sdpa × 关闭 / 开启 KV Cache
    python benchmark_inference.py --smoke-test                # 微型随机模型，无需联网，快速检查流程
    python benchmark_inference.py --random-init               # 真实结构 + 随机权重，不下载权重也能测速
    python benchmark_inference.py --static-cache --compile    # 增加 StaticCache 与 torch.compile
    python benchmark_inference.py --attn sdpa flash_attention_2 --use-cache on   # 需要 NVIDIA GPU
"""

import argparse
import gc
import json
import statistics
import threading
import time

import psutil
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, CompileConfig, GenerationConfig, Qwen3Config
from transformers.generation.streamers import BaseStreamer

MB = 1024**2
DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


# ------------------------------------------------------------
# 一、设备与精度
# ------------------------------------------------------------
def pick_device(requested):
    """auto 按 CUDA → MPS → CPU 的顺序选择；手动指定但不可用时直接报错。"""
    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available(), "cpu": True}
    if requested == "auto":
        return next(name for name, ok in available.items() if ok)
    if not available[requested]:
        raise SystemExit(f"当前环境不支持 {requested}，请改用 --device auto")
    return requested


def pick_dtype(requested, device):
    """GPU 优先用 bfloat16；MPS 用 float16；CPU 用兼容性最好的 float32。"""
    if requested != "auto":
        return DTYPES[requested]
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    return torch.float16 if device == "mps" else torch.float32


# ------------------------------------------------------------
# 二、计时与内存统计
# ------------------------------------------------------------
class TimingStreamer(BaseStreamer):
    """记录每个新 token 到达的时刻。

    generate() 会先推送一次提示词，之后每生成一个 token 推送一次。
    token 推送前已经从设备拷回内存，说明计算确实完成了，因此不需要再手动同步设备。
    """

    def __init__(self):
        self.timestamps = []
        self.prompt_seen = False

    def put(self, value):
        if self.prompt_seen:
            self.timestamps.append(time.perf_counter())
        self.prompt_seen = True

    def end(self):
        pass


class PeakMemory:
    """统计 with 代码块内的峰值内存（单位 MB），包含模型权重。"""

    def __init__(self, device):
        self.device = device
        self.peak_mb = 0.0

    def __enter__(self):
        if self.device == "cpu":
            # CPU 没有现成的峰值统计，用后台线程每 5 毫秒采样一次，可能漏掉极短的尖峰
            self.process = psutil.Process()
            self.peak_mb = self.process.memory_info().rss / MB
            self.stop_event = threading.Event()
            self.thread = threading.Thread(target=self._sample, daemon=True)
            self.thread.start()
        else:
            torch.accelerator.reset_peak_memory_stats()
        return self

    def _sample(self):
        while not self.stop_event.wait(0.005):
            self.peak_mb = max(self.peak_mb, self.process.memory_info().rss / MB)

    def __exit__(self, *exc_info):
        if self.device == "cpu":
            self.stop_event.set()
            self.thread.join()
        else:
            self.peak_mb = torch.accelerator.max_memory_allocated() / MB


def release_memory(device):
    gc.collect()
    if device != "cpu":
        torch.accelerator.empty_cache()


# ------------------------------------------------------------
# 三、加载模型与运行测试
# ------------------------------------------------------------
def load_model(args, attn, device, dtype):
    if args.smoke_test or args.random_init:
        if args.smoke_test:
            config = Qwen3Config(
                vocab_size=2000,
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=32,
            )
        else:
            config = AutoConfig.from_pretrained(args.model)  # 只下载几 KB 的配置文件
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(config, dtype=dtype, attn_implementation=attn).to(device)
    else:
        # 安装了 kernels 时，v5 可能默认启用 Hub 内核；这里关闭它，保证对比的是 PyTorch 原生实现
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=dtype, attn_implementation=attn, use_kernels=False
        ).to(device)
    # 换成空白的生成配置：不设置 eos，保证每次都生成固定数量的 token，速度才可比
    model.generation_config = GenerationConfig(pad_token_id=0)
    return model.eval()


def build_settings(args, device):
    """返回 [(名称, generate 参数)]，每一项对应结果表中的一行。"""
    settings = []
    if args.use_cache in ("off", "both"):
        settings.append(("no-cache", {"use_cache": False}))
    if args.use_cache in ("on", "both"):
        settings.append(("Dynamic", {"use_cache": True}))
    if args.static_cache:
        # 在 CUDA / MPS 上，StaticCache 会触发 generate() 自动编译；关闭编译才能单独观察缓存的影响
        settings.append(("Static", {"cache_implementation": "static", "disable_compile": True}))
    if args.compile:
        if device == "cpu":
            print("[跳过] generate() 在 CPU 上不会自动编译，已忽略 --compile")
        else:
            settings.append(
                (
                    "Static+compile",
                    {"cache_implementation": "static", "compile_config": CompileConfig(mode=args.compile_mode)},
                )
            )
    return settings


def generate_once(model, inputs, new_tokens, options):
    """生成一次，返回 (TTFT 秒, decode tok/s, 总耗时秒)。"""
    streamer = TimingStreamer()
    start = time.perf_counter()
    model.generate(**inputs, max_new_tokens=new_tokens, do_sample=False, streamer=streamer, **options)
    stamps = streamer.timestamps
    # n 个 token 之间只有 n-1 个间隔，首个 token 的时间已计入 TTFT
    return stamps[0] - start, (len(stamps) - 1) / (stamps[-1] - stamps[0]), stamps[-1] - start


def run_setting(model, inputs, options, args, device):
    release_memory(device)
    # 预热：首次运行包含内存分配、内核加载以及（可能的）编译，不能计入稳态成绩
    warmup = [generate_once(model, inputs, args.new_tokens, options)[2] for _ in range(args.warmup)]
    with PeakMemory(device) as memory:
        results = [generate_once(model, inputs, args.new_tokens, options) for _ in range(args.runs)]
    return {
        "first_run_s": warmup[0] if warmup else None,
        "ttft_ms": statistics.median(item[0] for item in results) * 1000,
        "decode_tok_s": statistics.median(item[1] for item in results),
        "total_s": statistics.median(item[2] for item in results),
        "peak_mb": memory.peak_mb,
    }


def benchmark(args):
    device = pick_device(args.device)
    dtype = pick_dtype(args.dtype, device)
    settings = build_settings(args, device)
    if not settings:
        raise SystemExit("没有可运行的配置，请检查 --use-cache、--static-cache 与 --compile")

    source = "微型随机模型" if args.smoke_test else args.model + ("（随机权重）" if args.random_init else "")
    print(f"transformers {transformers.__version__} | torch {torch.__version__}")
    print(f"设备 {device} | 精度 {str(dtype).removeprefix('torch.')} | 模型 {source}")
    print(f"提示词 {args.prompt_tokens} token | 生成 {args.new_tokens} token | 预热 {args.warmup} 次 | 测量 {args.runs} 次\n")

    rows = []
    for attn in args.attn:
        # 每种注意力后端都重新加载模型，避免上一轮的编译结果和缓存影响下一轮
        try:
            model = load_model(args, attn, device, dtype)
        except (ImportError, ValueError) as error:
            # 典型情况：没有 NVIDIA GPU 或没有安装 flash-attn。模型名写错等其他错误会正常抛出
            print(f"[跳过] {attn} 不可用：{str(error).splitlines()[0]}")
            continue

        # 速度只与形状有关，与内容无关，所以用随机 token 精确控制提示词长度
        generator = torch.Generator().manual_seed(0)
        vocab_size = model.config.get_text_config().vocab_size
        input_ids = torch.randint(0, vocab_size, (1, args.prompt_tokens), generator=generator).to(device)
        inputs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}

        for name, options in settings:
            print(f"[运行] {attn} / {name} ...", flush=True)
            rows.append({"attn": attn, "cache": name, **run_setting(model, inputs, options, args, device)})
        del model
        release_memory(device)
    return rows


def print_table(rows):
    # 英文表头便于对齐；含义见文件开头的说明，first_run 为首次运行（含编译）的总耗时
    header = f"{'attn':<20}{'cache':<18}{'TTFT(ms)':>10}{'tok/s':>10}{'total(s)':>10}{'first_run(s)':>14}{'peak(MB)':>11}"
    print("\n" + header + "\n" + "-" * len(header))
    for row in rows:
        first_run = "-" if row["first_run_s"] is None else f"{row['first_run_s']:.2f}"
        print(
            f"{row['attn']:<20}{row['cache']:<18}{row['ttft_ms']:>10.1f}{row['decode_tok_s']:>10.1f}"
            f"{row['total_s']:>10.2f}{first_run:>14}{row['peak_mb']:>11.0f}"
        )


def parse_args():
    parser = argparse.ArgumentParser(description="对比注意力后端、KV Cache 与 torch.compile 的推理性能")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B", help="Hub 模型名或本地目录")
    parser.add_argument("--random-init", action="store_true", help="只下载配置，用随机权重测速（不下载模型权重）")
    parser.add_argument("--smoke-test", action="store_true", help="使用内置的微型随机模型，完全离线，只检查流程")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--dtype", choices=["auto", *DTYPES], default="auto")
    parser.add_argument(
        "--attn",
        nargs="+",
        choices=["eager", "sdpa", "flash_attention_2"],
        default=["eager", "sdpa"],
        help="要对比的注意力后端，不可用的会自动跳过",
    )
    parser.add_argument("--use-cache", choices=["both", "on", "off"], default="both", help="是否开启 KV Cache")
    parser.add_argument("--static-cache", action="store_true", help="增加 StaticCache（不编译）")
    parser.add_argument("--compile", action="store_true", help="增加 StaticCache + torch.compile（CPU 上跳过）")
    parser.add_argument(
        "--compile-mode", choices=["default", "reduce-overhead", "max-autotune"], default="reduce-overhead"
    )
    parser.add_argument("--prompt-tokens", type=int, default=256, help="提示词长度")
    parser.add_argument("--new-tokens", type=int, default=64, help="生成长度，至少为 2")
    parser.add_argument("--warmup", type=int, default=2, help="预热次数，使用 --compile 时至少为 2")
    parser.add_argument("--runs", type=int, default=3, help="测量次数，结果取中位数")
    parser.add_argument("--json", metavar="PATH", help="把结果保存为 JSON 文件")
    args = parser.parse_args()

    if args.prompt_tokens < 1 or args.new_tokens < 2 or args.runs < 1 or args.warmup < 0:
        parser.error("要求 --prompt-tokens ≥ 1、--new-tokens ≥ 2、--runs ≥ 1、--warmup ≥ 0")
    if args.compile and args.warmup < 2:
        # reduce-overhead 模式在前两次运行中分别完成编译和 CUDA Graph 录制
        parser.error("使用 --compile 时，--warmup 至少为 2，否则编译时间会混入测量结果")
    return args


def main():
    args = parse_args()
    rows = benchmark(args)
    if not rows:
        raise SystemExit("所有配置都被跳过，没有结果")
    print_table(rows)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as file:
            json.dump(rows, file, ensure_ascii=False, indent=2)
        print(f"\n结果已保存到 {args.json}")


if __name__ == "__main__":
    main()
