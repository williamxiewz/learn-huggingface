"""Hugging Face 推理 API 命令行客户端（可独立运行）

四种模式：
    mock     完全离线：检查请求格式、余弦相似度和流式解析。只用标准库，不需要 Token
    chat     文本对话
    vlm      图文对话；不指定图片时，使用自动生成的左红右蓝图片
    embed    文本向量与语义搜索

除 mock 外，其他模式都会联网，并按用量计费。运行前请先登录：
    hf auth login          # 或者设置环境变量 HF_TOKEN

用法示例：
    python hf_api_client.py --mode mock
    python hf_api_client.py --mode mock --provider novita --stream
    python hf_api_client.py --mode chat --prompt "什么是向量检索？" --stream
    python hf_api_client.py --mode chat --model Qwen/Qwen2.5-7B-Instruct:cheapest
    python hf_api_client.py --mode vlm --image photo.jpg --prompt "描述这张图片"
    python hf_api_client.py --mode embed --prompt "忘记密码怎么办"
"""

import argparse
import base64
import json
import math
import mimetypes
import struct
import zlib
from pathlib import Path
from types import SimpleNamespace

# huggingface_hub 只在需要联网时导入，因此 mock 模式不要求安装它

ROUTER_URL = "https://router.huggingface.co"
DEFAULT_MODELS = {
    "chat": "Qwen/Qwen2.5-7B-Instruct",
    "vlm": "Qwen/Qwen3-VL-8B-Instruct",
    "embed": "BAAI/bge-m3",
}
DEFAULT_PROMPTS = {
    "chat": "用两句话解释什么是大语言模型。",
    "vlm": "这张图片左右两边分别是什么颜色？",
    "embed": "忘记密码怎么办？",
}
DOCUMENTS = [
    "在登录页点击“找回密码”，通过手机验证码重新设置。",
    "订单发货后，一般三到五天送达。",
    "收到商品七天内可以申请无理由退货。",
    "电子发票会在付款后发送到你的邮箱。",
]


# ------------------------------------------------------------
# 一、构造请求：mock 模式和真实调用使用同一套函数
# ------------------------------------------------------------
def make_sample_png(size=224):
    """只用标准库生成一张左红右蓝的 PNG 图片。"""

    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    half = size // 2
    # 每行开头的 0 表示不使用滤波，后面依次是各像素的 RGB 值
    row = b"\x00" + b"\xff\x00\x00" * half + b"\x00\x00\xff" * (size - half)
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)  # 8 位 RGB
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(row * size))
        + chunk(b"IEND", b"")
    )


def to_data_uri(data, mime_type):
    return f"data:{mime_type};base64,{base64.b64encode(data).decode('ascii')}"


def to_image_url(image=None):
    """网络地址原样返回；本地图片转成 data URI；没有指定时使用示例图片。"""
    if image is None:
        return to_data_uri(make_sample_png(), "image/png")
    if image.startswith(("http://", "https://", "data:")):
        return image
    path = Path(image)
    if not path.is_file():
        raise SystemExit(f"找不到图片：{image}")
    mime_type = mimetypes.guess_type(path.name)[0]
    if mime_type is None or not mime_type.startswith("image/"):
        raise SystemExit(f"无法识别图片格式：{image}")
    return to_data_uri(path.read_bytes(), mime_type)


def build_chat_messages(prompt):
    return [
        {"role": "system", "content": "你是一个乐于助人的助手，请用简洁的中文回答。"},
        {"role": "user", "content": prompt},
    ]


def build_vlm_messages(prompt, image_url):
    return [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def build_chat_request(model, messages, max_tokens=512, stream=False):
    """返回 client.chat.completions.create 的参数。"""
    request = {"model": model, "messages": messages, "max_tokens": max_tokens, "stream": stream}
    if stream:
        # 让服务端在最后多返回一个数据块，说明 token 用量
        request["stream_options"] = {"include_usage": True}
    return request


def resolve_chat_route(model, provider="auto"):
    """说明 InferenceClient 会把对话请求发到哪里，以及请求中的 model 字段是什么。"""
    if provider == "hf-inference":
        return f"{ROUTER_URL}/hf-inference/models/{model}/v1/chat/completions", model
    if provider != "auto":
        model = f"{model}:{provider}"  # 指定服务商，等价于在模型名后加上后缀
    return f"{ROUTER_URL}/v1/chat/completions", model


# ------------------------------------------------------------
# 二、处理结果
# ------------------------------------------------------------
def parse_sse(lines):
    """解析流式响应：每行以 data: 开头，以 [DONE] 结束。联网时由客户端自动完成。"""
    for line in lines:
        line = line.strip()
        if not line.startswith("data:"):
            continue  # 跳过空行和注释
        data = line.removeprefix("data:").strip()
        if data == "[DONE]":
            return
        yield json.loads(data, object_hook=lambda item: SimpleNamespace(**item))


def print_stream(chunks):
    """逐块打印回答，返回完整文本和 token 用量。"""
    pieces, usage = [], None
    for chunk in chunks:
        usage = getattr(chunk, "usage", None) or usage
        if not chunk.choices:  # 只包含用量的数据块，choices 是空列表
            continue
        text = getattr(chunk.choices[0].delta, "content", None)
        if text:
            print(text, end="", flush=True)
            pieces.append(text)
    print()
    return "".join(pieces), usage


def print_usage(usage):
    if usage is not None:
        print(f"[用量] 输入 {usage.prompt_tokens} + 输出 {usage.completion_tokens} = {usage.total_tokens} 个 token")


def cosine_similarity(left, right):
    """余弦相似度 = 点积 / 两个向量长度的乘积，取值范围是 -1 到 1。"""
    if len(left) != len(right):
        raise ValueError(f"向量维度不同：{len(left)} 和 {len(right)}")
    norm = math.hypot(*left) * math.hypot(*right)
    if norm == 0:
        raise ValueError("零向量没有方向，无法计算余弦相似度")
    return sum(a * b for a, b in zip(left, right)) / norm


def rank_documents(query_vector, document_vectors, documents):
    """按相似度从高到低排列文档。"""
    scores = [cosine_similarity(query_vector, vector) for vector in document_vectors]
    return sorted(zip(scores, documents), key=lambda item: item[0], reverse=True)


# ------------------------------------------------------------
# 三、离线自检
# ------------------------------------------------------------
def shorten(value, limit=60):
    """打印前截短图片数据，避免刷屏。"""
    if isinstance(value, dict):
        return {key: shorten(item, limit) for key, item in value.items()}
    if isinstance(value, list):
        return [shorten(item, limit) for item in value]
    if isinstance(value, str) and value.startswith("data:") and len(value) > limit:
        return f"{value[:limit]}...（共 {len(value)} 个字符）"
    return value


def print_request(url, payload):
    print(f"POST {url}")
    print(json.dumps(shorten(payload), ensure_ascii=False, indent=2))


def check(condition, name):
    if not condition:
        raise SystemExit(f"[失败] {name}")
    print(f"[通过] {name}")


def run_mock(args):
    provider = args.provider or "auto"
    print("离线模式：不读取 Token，也不访问网络。下面的模型输出和向量都是预先写好的。")

    print("\n=== 1. 对话请求 ===")
    model = args.model or DEFAULT_MODELS["chat"]
    url, routed_model = resolve_chat_route(model, provider)
    messages = build_chat_messages(args.prompt or DEFAULT_PROMPTS["chat"])
    request = build_chat_request(routed_model, messages, args.max_tokens, args.stream)
    print_request(url, request)
    check(json.loads(json.dumps(request)) == request, "请求可以转换成 JSON，内容不变")
    check(("stream_options" in request) == args.stream, "只有流式请求才包含 stream_options")
    check(resolve_chat_route("org/model:cheapest")[1] == "org/model:cheapest", "路由后缀原样保留")
    check(resolve_chat_route("org/model", "novita")[1] == "org/model:novita", "指定的服务商会加到模型名后面")

    print("\n=== 2. 图文请求 ===")
    image_url = to_image_url(args.image)
    messages = build_vlm_messages(DEFAULT_PROMPTS["vlm"], image_url)
    url, routed_model = resolve_chat_route(DEFAULT_MODELS["vlm"])
    print_request(url, build_chat_request(routed_model, messages, args.max_tokens))
    sample = make_sample_png()
    header, _, encoded = to_data_uri(sample, "image/png").partition(",")
    check(header == "data:image/png;base64", "data URI 的开头正确")
    check(base64.b64decode(encoded, validate=True) == sample, "图片编码后可以完整还原")

    print("\n=== 3. 向量请求与余弦相似度 ===")
    embed_url = f"{ROUTER_URL}/hf-inference/models/{DEFAULT_MODELS['embed']}/pipeline/feature-extraction"
    print_request(embed_url, {"inputs": [DEFAULT_PROMPTS["embed"], *DOCUMENTS]})
    check(math.isclose(cosine_similarity([1, 2], [1, 2]), 1), "相同的向量，相似度为 1")
    check(math.isclose(cosine_similarity([1, 2], [10, 20]), 1), "只改变长度，相似度不变")
    check(math.isclose(cosine_similarity([1, 0], [0, 1]), 0, abs_tol=1e-9), "垂直的向量，相似度为 0")
    check(math.isclose(cosine_similarity([1, 2], [-1, -2]), -1), "方向相反的向量，相似度为 -1")
    toy_query = [0.9, 0.1, 0.1]
    toy_vectors = [[0.8, 0.2, 0.1], [0.1, 0.9, 0.1], [0.1, 0.6, 0.5], [0.2, 0.1, 0.9]]
    ranking = rank_documents(toy_query, toy_vectors, DOCUMENTS)
    for score, document in ranking:
        print(f"  {score:.4f}  {document}")
    check(ranking[0][1] == DOCUMENTS[0], "最相关的文档排在第一位")

    print("\n=== 4. 流式输出 ===")
    expected = "你好，这是一段流式输出。"
    events = [{"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]}]
    events += [{"choices": [{"index": 0, "delta": {"content": char}}]} for char in expected]
    events.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    events.append({"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32}})
    lines = [": 注释行会被忽略", ""]
    for event in events:
        lines += [f"data: {json.dumps(event, ensure_ascii=False)}", ""]
    lines.append("data: [DONE]")
    text, usage = print_stream(parse_sse(lines))
    print_usage(usage)
    check(text == expected, "拼接后的文本完整")
    check(usage is not None and usage.total_tokens == 32, "能够读取最后返回的用量")

    print("\n自检通过")


# ------------------------------------------------------------
# 四、联网调用
# ------------------------------------------------------------
def create_client(args, provider):
    try:
        from huggingface_hub import InferenceClient, get_token
    except ImportError:
        raise SystemExit("请先安装：pip install -U huggingface_hub numpy") from None

    if get_token() is None:
        raise SystemExit("没有找到 Token。请运行 hf auth login，或设置环境变量 HF_TOKEN；离线体验请使用 --mode mock")
    # 不传入 token 参数，由客户端自动读取环境变量或本地凭证
    return InferenceClient(provider=provider, timeout=args.timeout)


def run_conversation(args, messages):
    provider = args.provider or "auto"
    model = args.model or DEFAULT_MODELS[args.mode]
    client = create_client(args, provider)
    print(f"[模型] {model}（provider={provider}）")

    request = build_chat_request(model, messages, args.max_tokens, args.stream)
    output = client.chat.completions.create(**request)
    if args.stream:
        text, usage = print_stream(output)
    else:
        text, usage = output.choices[0].message.content, output.usage
        print(text or "")
    if not text:
        print("[提示] 没有收到正文。如果使用的是推理模型，请增大 --max-tokens")
    print_usage(usage)


def run_chat(args):
    run_conversation(args, build_chat_messages(args.prompt or DEFAULT_PROMPTS["chat"]))


def run_vlm(args):
    if args.image is None:
        print("[图片] 没有指定 --image，使用自动生成的左红右蓝图片")
    run_conversation(args, build_vlm_messages(args.prompt or DEFAULT_PROMPTS["vlm"], to_image_url(args.image)))


def run_embed(args):
    provider = args.provider or "hf-inference"
    model = args.model or DEFAULT_MODELS["embed"]
    query = args.prompt or DEFAULT_PROMPTS["embed"]
    client = create_client(args, provider)
    print(f"[模型] {model}（provider={provider}）")

    # 把查询和文档放在一次请求中，减少网络往返
    vectors = client.feature_extraction([query, *DOCUMENTS], model=model)
    if vectors.ndim != 2:
        raise SystemExit(f"返回的形状是 {vectors.shape}，不是每句话一个向量，请换用句向量模型")
    print(f"[向量] {vectors.shape[0]} 条文本，每条 {vectors.shape[1]} 维")

    query_vector, *document_vectors = vectors.tolist()
    print(f"[查询] {query}")
    for score, document in rank_documents(query_vector, document_vectors, DOCUMENTS):
        print(f"  {score:.4f}  {document}")


HTTP_HINTS = {
    400: "请求不被接受，可能是服务商不支持该模型或某个参数",
    401: "Token 无效或已过期，请重新运行 hf auth login",
    402: "额度已用完，请查看 https://huggingface.co/settings/billing",
    403: "Token 权限不足，需要允许调用 Inference Providers",
    404: "找不到模型，或者没有服务商提供它",
    429: "请求过于频繁，请稍后重试",
}


def run_online(run, args):
    """执行联网模式，把常见错误转换成易懂的提示。"""
    try:
        from huggingface_hub.errors import HfHubHTTPError, InferenceTimeoutError
    except ImportError:
        raise SystemExit("请先安装：pip install -U huggingface_hub numpy") from None

    try:
        run(args)
    except InferenceTimeoutError:
        raise SystemExit("请求超时，请稍后重试，或增大 --timeout") from None
    except HfHubHTTPError as error:
        hint = HTTP_HINTS.get(error.response.status_code, "服务暂时不可用，请稍后重试或更换服务商")
        raise SystemExit(f"请求失败：{hint}\n{error}") from None
    except ValueError as error:  # 例如服务商不支持该任务
        raise SystemExit(f"无法发送请求：{error}") from None


# ------------------------------------------------------------
# 五、命令行入口
# ------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Hugging Face 推理 API 客户端：对话、图文、向量与离线自检")
    parser.add_argument("--mode", choices=["chat", "embed", "vlm", "mock"], default="mock")
    parser.add_argument("--mock", dest="mode", action="store_const", const="mock", help="等价于 --mode mock")
    parser.add_argument("--model", default=None, help="模型名；对话和图文模式可以加上 :fastest 或 :cheapest 后缀")
    parser.add_argument("--provider", default=None, help="服务商。默认 auto；embed 模式默认 hf-inference")
    parser.add_argument("--stream", action="store_true", help="流式输出，用于 chat 和 vlm")
    parser.add_argument("--prompt", default=None, help="提问；embed 模式中表示搜索内容")
    parser.add_argument("--image", default=None, help="图片的本地路径或网络地址，用于 vlm")
    parser.add_argument("--max-tokens", type=int, default=512, help="最多生成多少个 token")
    parser.add_argument("--timeout", type=float, default=120, help="请求超时时间，单位为秒")
    args = parser.parse_args()

    if args.model and ":" in args.model:
        if args.mode == "embed":
            parser.error("路由后缀只适用于对话接口，embed 模式请改用 --provider")
        if args.provider not in (None, "auto"):
            parser.error("模型名已经包含后缀，不能再指定 --provider")
    return args


def main():
    args = parse_args()
    if args.mode == "mock":
        run_mock(args)
    else:
        modes = {"chat": run_chat, "vlm": run_vlm, "embed": run_embed}
        run_online(modes[args.mode], args)


if __name__ == "__main__":
    main()
