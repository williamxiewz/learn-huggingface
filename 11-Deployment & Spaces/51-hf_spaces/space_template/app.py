"""Gradio 5 Space 模板：流式聊天，加上两个可供智能体调用的工具。

运行方式：
    python app.py            # 只启动网页
    python app.py --mcp      # 同时启动 MCP 服务，等价于设置 GRADIO_MCP_SERVER=true
    python app.py --share    # 生成临时公网链接，方便演示

环境变量（在 Space 的 Settings 页面中配置）：
    HF_TOKEN             Secret，用于调用云端模型；不设置时使用离线回复
    MODEL_ID             Variable，云端模型的名称
    GRADIO_MCP_SERVER    Variable，设为 true 时启动 MCP 服务
"""

import argparse
import os
import re
import time
from types import SimpleNamespace

# spaces 要在 torch 之前导入。本地通常没有安装它，此时用一个什么也不做的装饰器代替
try:
    import spaces
except ImportError:

    def _noop_gpu(func=None, **kwargs):
        """同时支持 @spaces.GPU 和 @spaces.GPU(duration=...) 两种写法。"""
        if callable(func):
            return func
        return lambda inner: inner

    spaces = SimpleNamespace(GPU=_noop_gpu)

import gradio as gr
from huggingface_hub import InferenceClient

HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
MODEL_ID = os.getenv("MODEL_ID", "openai/gpt-oss-20b")

# 公开的 Space 谁都能访问，而云端推理消耗的是你的额度，所以要限制单次用量
MAX_MESSAGE_CHARS = 2000
MAX_HISTORY_MESSAGES = 6
MAX_NEW_TOKENS = 1024

MAX_TEXT_CHARS = 20000
BYTES_PER_PARAM = {"fp32": 4, "bf16": 2, "fp16": 2, "int8": 1, "int4": 0.5}

client = InferenceClient(model=MODEL_ID, token=HF_TOKEN, timeout=60) if HF_TOKEN else None


# ------------------------------------------------------------
# 一、聊天：有 Token 时调用云端模型，否则使用离线回复
# ------------------------------------------------------------
OFFLINE_ANSWERS = [
    (("mcp", "智能体", "agent"), "用 `python app.py --mcp` 启动后，“文本统计”和“权重估算”就会成为 MCP 工具，供智能体调用。"),
    (("token", "secret", "密钥"), "请在 Space 的 Settings 页面添加名为 `HF_TOKEN` 的 Secret，不要把它写进代码。"),
    (("gpu", "显卡"), "需要 GPU 的函数加上 `@spaces.GPU` 装饰器，就能在 ZeroGPU 上按需使用显卡。"),
    (("部署", "发布", "deploy"), "先运行 `python deploy_space.py --validate-only` 检查文件，确认无误后再用 `--deploy` 发布。"),
]


def offline_reply(message):
    """根据关键词选择回复，并模拟流式输出。"""
    lowered = message.lower()
    answer = f"收到你的消息：{message}\n\n可以试着问我 MCP、Secret、GPU 或部署。"
    for keywords, text in OFFLINE_ANSWERS:
        if any(keyword in lowered for keyword in keywords):
            answer = text
            break

    answer = "**[离线模式]** " + answer
    for start in range(0, len(answer), 3):
        yield answer[: start + 3]
        time.sleep(0.02)


def online_reply(message, history):
    """调用云端模型，并转发流式结果。"""
    messages = [{"role": "system", "content": "你是一个友好的助手，请用简洁的中文回答。"}]
    for item in history[-MAX_HISTORY_MESSAGES:]:
        # Gradio 的历史消息还带有 metadata 等字段，这里只保留模型需要的两项
        if isinstance(item["content"], str):
            messages.append({"role": item["role"], "content": item["content"]})
    messages.append({"role": "user", "content": message})

    answer = ""
    for chunk in client.chat_completion(messages, max_tokens=MAX_NEW_TOKENS, stream=True):
        if chunk.choices and chunk.choices[0].delta.content:
            answer += chunk.choices[0].delta.content
            yield answer
    if not answer:
        yield "模型没有返回内容，请换个问法再试一次。"


def respond(message, history):
    """聊天函数。每次 yield 的都是目前为止的完整回答，而不是新增的部分。"""
    message = message.strip()
    if not message:
        yield "请输入内容。"
        return
    if len(message) > MAX_MESSAGE_CHARS:
        yield f"消息过长，请控制在 {MAX_MESSAGE_CHARS} 个字符以内。"
        return
    if client is None:
        yield from offline_reply(message)
        return

    try:
        yield from online_reply(message, history)
    except Exception as error:
        # 详细原因只写入 Space 日志，不展示给访客
        print(f"[推理失败] {type(error).__name__}: {error}", flush=True)
        yield "调用云端模型失败，请稍后再试。Space 的所有者可以在运行日志中查看原因。"


# ------------------------------------------------------------
# 二、工具：类型标注和 docstring 会成为 MCP 工具的说明
# ------------------------------------------------------------
def text_stats(text: str) -> dict:
    """统计文本的字符数、汉字数、英文单词数和预计阅读时间。

    Args:
        text: 需要统计的文本，支持中英文混排，最多 20000 个字符。

    Returns:
        统计结果字典，其中 reading_minutes 的单位是分钟。
    """
    if not text or not text.strip():
        raise gr.Error("文本不能为空")
    if len(text) > MAX_TEXT_CHARS:
        raise gr.Error(f"文本过长，最多 {MAX_TEXT_CHARS} 个字符")

    chinese_chars = len(re.findall(r"[一-龥]", text))
    english_words = len(re.findall(r"[A-Za-z]+(?:['-][A-Za-z]+)*", text))
    # 按每分钟阅读 400 个汉字或 200 个英文单词粗略估算
    minutes = chinese_chars / 400 + english_words / 200
    return {
        "characters": len(text),
        "chinese_characters": chinese_chars,
        "english_words": english_words,
        "reading_minutes": round(minutes, 2),
    }


def estimate_weights(params_billion: float, precision: str = "bf16") -> dict:
    """根据参数量和精度，估算加载大模型权重需要多少内存或显存。

    Args:
        params_billion: 参数量，单位是十亿。例如 8B 模型填 8，0.6B 模型填 0.6。
        precision: 权重精度，可选 fp32、bf16、fp16、int8、int4。

    Returns:
        估算结果字典，单位是 GB。suggested_gb 额外预留了 20%，长上下文和大批量需要更多。
    """
    if params_billion is None or not 0 < params_billion <= 10000:
        raise gr.Error("参数量必须大于 0，且不超过 10000（十亿）")
    if precision not in BYTES_PER_PARAM:
        raise gr.Error(f"不支持的精度，可选：{'、'.join(BYTES_PER_PARAM)}")

    # 十亿个参数 × 每个参数的字节数，正好等于 GB 数
    weights_gb = params_billion * BYTES_PER_PARAM[precision]
    return {
        "precision": precision,
        "weights_gb": round(weights_gb, 2),
        "suggested_gb": round(weights_gb * 1.2, 2),
    }


# ------------------------------------------------------------
# 三、ZeroGPU：只有装饰过的函数在运行期间才能使用 GPU
# ------------------------------------------------------------
@spaces.GPU(duration=15)
def check_device() -> str:
    """查看当前可用的计算设备。"""
    try:
        import torch
    except ImportError:
        return "没有安装 torch。需要使用 GPU 时，请把它加入 requirements.txt。"
    if torch.cuda.is_available():
        return f"可以使用 GPU：{torch.cuda.get_device_name(0)}"
    return "没有可用的 NVIDIA GPU，当前使用 CPU。"


# ------------------------------------------------------------
# 四、界面
# ------------------------------------------------------------
def build_demo():
    mode = f"云端模型 `{MODEL_ID}`" if client else "离线模式（没有设置 `HF_TOKEN`）"

    with gr.Blocks(title="我的第一个 Space") as demo:
        gr.Markdown(f"# 🚀 我的第一个 Space\n\n当前聊天方式：{mode}")

        with gr.Tab("聊天"):
            gr.ChatInterface(
                respond,
                type="messages",
                examples=["怎么开启 MCP？", "Token 应该放在哪里？", "怎么使用 GPU？"],
                cache_examples=False,  # 在 Spaces 上默认为 True，启动时会把每个示例都运行一遍
                concurrency_limit=4,
                api_name=False,  # 不出现在 API 页面和 MCP 工具列表中
            )

        with gr.Tab("文本统计"):
            text = gr.Textbox(label="文本", lines=6, placeholder="在这里粘贴一段文字")
            stats_button = gr.Button("开始统计", variant="primary")
            stats_result = gr.JSON(label="统计结果")
            stats_button.click(text_stats, text, stats_result, api_name="text_stats")

        with gr.Tab("权重估算"):
            params = gr.Number(label="参数量（十亿）", value=8)
            precision = gr.Dropdown(list(BYTES_PER_PARAM), value="bf16", label="精度")
            memory_button = gr.Button("开始估算", variant="primary")
            memory_result = gr.JSON(label="估算结果")
            memory_button.click(
                estimate_weights, [params, precision], memory_result, api_name="estimate_weights"
            )

        with gr.Tab("运行设备"):
            device_button = gr.Button("检查设备")
            device_result = gr.Textbox(label="检查结果", interactive=False)
            device_button.click(check_device, None, device_result, show_api=False)

    return demo


# 放在模块顶层，这样 `gradio app.py` 的热重载和其他脚本的导入都能找到 demo
demo = build_demo()


def parse_args():
    parser = argparse.ArgumentParser(description="Gradio 5 Space 模板")
    parser.add_argument("--mcp", action="store_true", help="同时启动 MCP 服务")
    parser.add_argument("--share", action="store_true", help="生成临时公网链接，任何拿到链接的人都能访问")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    # 传入 None 时，Gradio 会读取环境变量 GRADIO_MCP_SERVER 和 GRADIO_SHARE
    demo.launch(mcp_server=args.mcp or None, share=args.share or None)
