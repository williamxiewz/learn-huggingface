"""OpenAI 兼容服务的并发压测工具（可独立运行，只用 Python 标准库）

三种模式：
    mock-bench    在本机启动一个模拟服务并压测它。完全离线，不需要 GPU，也不下载模型
    bench         压测真实服务：transformers serve、vLLM、SGLang 等
    mock-server   只启动模拟服务，供 curl 或 openai SDK 调用，按 Ctrl+C 停止

测量的指标：
    TTFT    从发出请求到收到第一段内容的时间（Time To First Token），包含排队时间
    TPOT    首个 token 之后，平均每个 token 的间隔（Time Per Output Token）
    E2E     单个请求的总耗时
    QPS     每秒完成的请求数
    tok/s   所有请求合计，每秒生成的 token 数

用法示例：
    python load_test_client.py                                        # 默认就是 mock-bench
    python load_test_client.py --mode mock-bench --mock-slots 1       # 模拟没有连续批处理的服务
    python load_test_client.py --mode bench --dry-run                 # 只查看请求内容，不发送
    python load_test_client.py --mode bench --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-7B-Instruct
    python load_test_client.py --mode mock-server --port 8000
"""

import argparse
import functools
import http.client
import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

# 服务设置了密钥时，从环境变量读取；没有设置时，填任意内容即可，习惯上写 EMPTY
DEFAULT_API_KEY = os.environ.get("SERVING_API_KEY") or "EMPTY"
MOCK_MODEL = "mock-model"
MOCK_ANSWER = "你好，我是离线模拟服务，不是真正的语言模型。这段文字会逐字返回，用来演示流式输出和性能测试。"
FILLER = "模型服务需要同时处理许多长短不一的请求，调度方式会直接影响延迟和吞吐量。"


# ------------------------------------------------------------
# 一、模拟服务：接口格式与 OpenAI 相同，回答是预先写好的
# ------------------------------------------------------------
def sample_from_schema(schema):
    """按照 JSON Schema 拼出一个示例值，用于模拟工具参数和结构化输出。"""
    if schema.get("examples"):
        return schema["examples"][0]
    if schema.get("enum"):
        return schema["enum"][0]
    kind = schema.get("type")
    if kind == "object":
        return {name: sample_from_schema(child) for name, child in schema.get("properties", {}).items()}
    if kind == "array":
        return [sample_from_schema(schema.get("items", {}))]
    if kind in ("integer", "number"):
        return schema.get("minimum", 0)
    if kind == "boolean":
        return True
    return "示例文本"


def plan_reply(body):
    """决定模拟服务的回答，返回 (文本, 工具名, finish_reason)。

    调用工具时，文本是 JSON 格式的参数；其他情况下，工具名为 None。
    """
    messages = body["messages"]
    tools = body.get("tools") or []
    response_format = body.get("response_format") or {}

    if messages[-1]["role"] == "tool":
        text, tool_name = f"根据工具返回的结果：{messages[-1]['content']}", None
    elif tools and body.get("tool_choice") != "none":
        function = tools[0]["function"]  # 模拟服务总是调用第一个工具
        text = json.dumps(sample_from_schema(function.get("parameters", {"type": "object"})), ensure_ascii=False)
        return text, function["name"], "tool_calls"
    elif response_format.get("type") == "json_schema":
        text = json.dumps(sample_from_schema(response_format["json_schema"]["schema"]), ensure_ascii=False)
        tool_name = None
    else:
        text, tool_name = MOCK_ANSWER, None

    limit = body.get("max_completion_tokens") or body.get("max_tokens")
    if limit and body.get("ignore_eos"):
        text = (text * (limit // len(text) + 1))[:limit]  # 与 vLLM 相同：忽略结束符，固定生成 limit 个 token
        return text, tool_name, "length"
    if limit and len(text) > limit:
        return text[:limit], tool_name, "length"
    return text, tool_name, "stop"


def text_features(text):
    """把文本拆成相邻的两个字。模拟服务用它代替真正的语义理解。"""
    text = "".join(char for char in text.lower() if char.isalnum())
    return {text[i : i + 2] for i in range(len(text) - 1)} or {text}


def mock_embedding(text, dimensions=256):
    """相同的字越多，向量越接近。只反映字面重合，不理解语义。"""
    vector = [0.0] * dimensions
    for feature in text_features(text):
        vector[zlib.crc32(feature.encode("utf-8")) % dimensions] += 1.0
    norm = math.hypot(*vector)
    return [value / norm for value in vector]


def mock_rerank(query, texts):
    """返回格式与 TEI 的 /rerank 相同：按分数从高到低排列。"""
    wanted = text_features(query)
    scores = [len(wanted & text_features(text)) / len(wanted) for text in texts]
    results = [{"index": index, "score": round(score, 4)} for index, score in enumerate(scores)]
    return sorted(results, key=lambda item: item["score"], reverse=True)


@dataclass
class MockSettings:
    slots: int = 8  # 最多同时处理多少个请求，超过后排队
    prefill_ms: float = 50.0  # 处理提示词的时间
    token_ms: float = 10.0  # 每个 token 的生成时间


class MockHandler(BaseHTTPRequestHandler):
    # 每个 token 都是很小的数据包，关闭 Nagle 算法才能立即发出，否则会影响计时
    disable_nagle_algorithm = True

    def log_message(self, *args):
        pass  # 不打印访问日志，避免干扰压测结果

    def do_GET(self):
        if self.path == "/health":
            self.send_json({"status": "ok"})
        elif self.path == "/v1/models":
            self.send_json({"object": "list", "data": [{"id": MOCK_MODEL, "object": "model", "owned_by": "mock"}]})
        else:
            self.send_json({"error": {"message": f"没有这个接口：{self.path}"}}, status=404)

    def do_POST(self):
        routes = {
            "/v1/chat/completions": self.handle_chat,
            "/v1/embeddings": self.handle_embeddings,
            "/rerank": self.handle_rerank,
        }
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        route = routes.get(self.path)
        if route is None:
            self.send_json({"error": {"message": f"没有这个接口：{self.path}"}}, status=404)
            return
        try:
            route(json.loads(raw))
        except (BrokenPipeError, ConnectionResetError):
            pass  # 客户端提前断开，停止生成即可
        except (KeyError, IndexError, TypeError, ValueError) as error:
            self.send_json({"error": {"message": f"请求格式不正确：{error!r}"}}, status=400)

    def send_json(self, content, status=200):
        data = json.dumps(content, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_event(self, content):
        """发送一条 SSE 消息：以 data: 开头，以空行结束。"""
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        self.wfile.write(f"data: {content}\n\n".encode("utf-8"))

    def handle_chat(self, body):
        settings = self.server.settings
        text, tool_name, finish_reason = plan_reply(body)
        prompt_tokens = sum(len(str(message.get("content") or "")) for message in body["messages"])
        usage = {
            "prompt_tokens": prompt_tokens,  # 模拟服务把一个字当作一个 token
            "completion_tokens": len(text),
            "total_tokens": prompt_tokens + len(text),
        }
        base = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "created": int(time.time()),
            "model": body.get("model", MOCK_MODEL),
        }

        if not body.get("stream"):
            with self.server.slots:
                time.sleep((settings.prefill_ms + settings.token_ms * (len(text) - 1)) / 1000)
            message = {"role": "assistant", "content": text}
            if tool_name:
                call = {"id": "call_0", "type": "function", "function": {"name": tool_name, "arguments": text}}
                message = {"role": "assistant", "content": None, "tool_calls": [call]}
            choice = {"index": 0, "message": message, "finish_reason": finish_reason}
            self.send_json({**base, "object": "chat.completion", "choices": [choice], "usage": usage})
            return

        def chunk(delta, reason=None):
            choice = {"index": 0, "delta": delta, "finish_reason": reason}
            return {**base, "object": "chat.completion.chunk", "choices": [choice]}

        with self.server.slots:  # 没有空位时在这里排队
            time.sleep(settings.prefill_ms / 1000)
            # 默认使用 HTTP/1.0：不声明长度，发送完毕后关闭连接
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.send_event(chunk({"role": "assistant", "content": ""}))
            if tool_name:
                function = {"name": tool_name, "arguments": ""}
                self.send_event(
                    chunk({"tool_calls": [{"index": 0, "id": "call_0", "type": "function", "function": function}]})
                )
            for position, char in enumerate(text):
                if position > 0:
                    time.sleep(settings.token_ms / 1000)
                if tool_name:
                    self.send_event(chunk({"tool_calls": [{"index": 0, "function": {"arguments": char}}]}))
                else:
                    self.send_event(chunk({"content": char}))

        self.send_event(chunk({}, finish_reason))
        if (body.get("stream_options") or {}).get("include_usage"):
            self.send_event({**base, "object": "chat.completion.chunk", "choices": [], "usage": usage})
        self.send_event("[DONE]")

    def handle_embeddings(self, body):
        texts = [body["input"]] if isinstance(body["input"], str) else body["input"]
        data = [
            {"object": "embedding", "index": index, "embedding": mock_embedding(text)}
            for index, text in enumerate(texts)
        ]
        tokens = sum(len(text) for text in texts)
        usage = {"prompt_tokens": tokens, "total_tokens": tokens}
        self.send_json({"object": "list", "model": body.get("model", MOCK_MODEL), "data": data, "usage": usage})

    def handle_rerank(self, body):
        self.send_json(mock_rerank(body["query"], body["texts"]))


class MockServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 256  # 默认只有 5，并发较高时会拒绝连接

    def __init__(self, settings, port=0):
        super().__init__(("127.0.0.1", port), MockHandler)  # port=0 表示由系统分配空闲端口
        self.settings = settings
        self.slots = threading.BoundedSemaphore(settings.slots)

    @property
    def root_url(self):
        return f"http://127.0.0.1:{self.server_address[1]}"

    @property
    def base_url(self):
        return f"{self.root_url}/v1"

    def stop(self):
        self.shutdown()
        self.server_close()


def start_mock_server(slots=8, prefill_ms=50.0, token_ms=10.0, port=0):
    """在后台线程中启动模拟服务，用完后调用 server.stop()。"""
    server = MockServer(MockSettings(slots, prefill_ms, token_ms), port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


# ------------------------------------------------------------
# 二、发送单个请求并计时
# ------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def get_opener(is_local):
    """访问本机时不走系统代理。缓存 opener，避免把重复创建的时间算进 TTFT。"""
    handlers = [urllib.request.ProxyHandler({})] if is_local else []
    return urllib.request.build_opener(*handlers)


def open_url(url, payload=None, api_key=DEFAULT_API_KEY, timeout=120):
    """payload 为 None 时发送 GET 请求，否则发送 JSON 格式的 POST 请求。"""
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    request = urllib.request.Request(url, data=data, headers=headers)
    is_local = urlsplit(url).hostname in ("localhost", "127.0.0.1", "::1")
    return get_opener(is_local).open(request, timeout=timeout)


def iter_sse(lines):
    """从响应中逐行取出 data: 后面的内容，跳过空行和注释。"""
    for raw in lines:
        line = raw.decode("utf-8").strip()
        if line.startswith("data:"):
            yield line.removeprefix("data:").strip()


@dataclass
class RequestResult:
    error: str | None = None
    ttft: float | None = None  # 以下时间的单位都是秒
    tpot: float | None = None
    latency: float | None = None
    output_tokens: int = 0
    estimated: bool = False  # 服务没有返回 usage 时，用数据块数量代替 token 数


def read_stream(response, start):
    """读取流式响应，边读边记录时间。"""
    first = last = tokens = None
    chunks, finished = 0, False
    for data in iter_sse(response):
        now = time.perf_counter()
        if data == "[DONE]":
            finished = True
            break
        event = json.loads(data)
        if event.get("error"):  # 状态码已经是 200，生成途中的错误只能放在数据里
            raise RuntimeError(f"生成途中出错：{event['error']}")
        if event.get("usage"):
            tokens = event["usage"].get("completion_tokens")
        for choice in event.get("choices") or []:
            delta = choice.get("delta") or {}
            # 推理模型先返回思考内容，不同服务使用的字段名不同
            if any(delta.get(key) for key in ("content", "reasoning", "reasoning_content", "tool_calls")):
                first = now if first is None else first
                last = now
                chunks += 1
            if choice.get("finish_reason"):
                finished = True
    end = time.perf_counter()

    # transformers serve 不发送 [DONE]，所以收到 finish_reason 也算正常结束
    if not finished:
        raise RuntimeError("连接在生成结束前断开")
    if first is None:
        raise RuntimeError("没有收到任何内容")

    result = RequestResult(ttft=first - start, latency=end - start)
    result.output_tokens, result.estimated = (tokens, False) if tokens else (chunks, True)
    if chunks > 1 and result.output_tokens > 1:
        # n 个 token 之间只有 n-1 个间隔
        result.tpot = (last - first) / (result.output_tokens - 1)
    return result


def run_request(base_url, payload, api_key=DEFAULT_API_KEY, timeout=120):
    """发送一个流式请求。失败时不抛出异常，而是把原因写入 error，保证压测继续进行。"""
    start = time.perf_counter()
    try:
        with open_url(f"{base_url}/chat/completions", payload, api_key, timeout) as response:
            return read_stream(response, start)
    except urllib.error.HTTPError as error:
        detail = error.read(300).decode("utf-8", errors="replace")
        return RequestResult(error=f"HTTP {error.code}：{detail}")
    except (OSError, http.client.HTTPException, ValueError, RuntimeError) as error:
        return RequestResult(error=f"{type(error).__name__}：{error}")


# ------------------------------------------------------------
# 三、并发压测与统计
# ------------------------------------------------------------
def build_payload(model, request_id, max_tokens=64, input_chars=200, ignore_eos=False):
    """每个请求的开头都不同，避免命中前缀缓存，使 TTFT 偏低。"""
    question = "请根据以上内容，用中文详细说明怎样提高模型服务的吞吐量。"
    background = (FILLER * (input_chars // len(FILLER) + 1))[:input_chars]
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": f"[{request_id}] {background}\n{question}"}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},  # 在最后返回准确的 token 数
    }
    if ignore_eos:
        payload["ignore_eos"] = True  # vLLM / SGLang 的扩展参数，不属于 OpenAI 标准
    return payload


def percentile(values, percent):
    """最近秩百分位数：percent=95 表示 95% 的请求不超过这个值。"""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(percent / 100 * len(ordered)) - 1)]


def summarize(results, concurrency, duration):
    succeeded = [item for item in results if item.error is None]
    output_tokens = sum(item.output_tokens for item in succeeded)
    ttfts = [item.ttft for item in succeeded]
    tpots = [item.tpot for item in succeeded if item.tpot is not None]
    latencies = [item.latency for item in succeeded]
    return {
        "concurrency": concurrency,
        "succeeded": len(succeeded),
        "total": len(results),
        "qps": len(succeeded) / duration,
        "output_tok_s": output_tokens / duration,
        "ttft_p50_s": percentile(ttfts, 50),
        "ttft_p95_s": percentile(ttfts, 95),
        "tpot_p50_s": percentile(tpots, 50),
        "e2e_p95_s": percentile(latencies, 95),
        "estimated_tokens": any(item.estimated for item in succeeded),
        "errors": sorted({item.error for item in results if item.error}),
    }


def run_load(base_url, model, concurrency, num_requests=None, api_key=DEFAULT_API_KEY, timeout=120, **payload_options):
    """保持 concurrency 个请求同时进行：一个完成后，立即发送下一个。"""
    num_requests = num_requests or max(8, concurrency * 3)
    run_id = uuid.uuid4().hex[:8]

    def send(index):
        payload = build_payload(model, f"{run_id}-{index}", **payload_options)
        return run_request(base_url, payload, api_key, timeout)

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(send, range(num_requests)))
    return summarize(results, concurrency, time.perf_counter() - start)


def print_table(rows):
    def show(seconds, digits=0):
        return "-" if seconds is None else f"{seconds * 1000:.{digits}f}"

    # 英文表头便于对齐，含义见文件开头的说明；时间单位为毫秒
    header = (
        f"{'concurrency':>11}{'ok/total':>11}{'QPS':>9}{'tok/s':>10}"
        f"{'TTFT p50':>11}{'TTFT p95':>11}{'TPOT p50':>11}{'E2E p95':>11}"
    )
    print(header + "\n" + "-" * len(header))
    for row in rows:
        finished = f"{row['succeeded']}/{row['total']}"
        print(
            f"{row['concurrency']:>11}{finished:>11}{row['qps']:>9.2f}{row['output_tok_s']:>10.1f}"
            f"{show(row['ttft_p50_s']):>11}{show(row['ttft_p95_s']):>11}"
            f"{show(row['tpot_p50_s'], 1):>11}{show(row['e2e_p95_s']):>11}"
        )
    if any(row["estimated_tokens"] for row in rows):
        print("[提示] 部分响应没有返回 usage，token 数用数据块数量估算")
    for row in rows:
        for error in row["errors"][:3]:
            print(f"[失败] 并发 {row['concurrency']}：{error}")


# ------------------------------------------------------------
# 四、命令行入口
# ------------------------------------------------------------
def detect_model(base_url, api_key, timeout):
    """没有指定 --model 时，从 /v1/models 读取。"""
    try:
        with open_url(f"{base_url}/models", api_key=api_key, timeout=timeout) as response:
            names = [item["id"] for item in json.load(response)["data"]]
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"无法读取 {base_url}/models：{error}\n请确认服务已启动，并且地址以 /v1 结尾") from None
    if len(names) != 1:
        raise SystemExit(f"请用 --model 指定模型，服务返回了 {len(names)} 个：{', '.join(names[:10])}")
    return names[0]


def run_benchmark(args, base_url, model):
    options = {
        "max_tokens": args.max_tokens,
        "input_chars": args.input_chars,
        "ignore_eos": args.ignore_eos,
    }
    for index in range(args.warmup):
        # 首次请求可能包含模型加载和编译，不计入结果；同时检查服务是否可用
        payload = build_payload(model, f"warmup-{uuid.uuid4().hex[:8]}-{index}", **options)
        result = run_request(base_url, payload, args.api_key, args.timeout)
        if result.error:
            raise SystemExit(f"预热请求失败：{result.error}")

    print(f"服务 {base_url} | 模型 {model}")
    print(f"输入约 {args.input_chars} 字 | 最多生成 {args.max_tokens} token | 预热 {args.warmup} 次\n")
    rows = []
    for concurrency in args.concurrency:
        print(f"[运行] 并发 {concurrency} ...", flush=True)
        rows.append(
            run_load(base_url, model, concurrency, args.num_requests, args.api_key, args.timeout, **options)
        )
    print()
    print_table(rows)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as file:
            json.dump(rows, file, ensure_ascii=False, indent=2)
        print(f"\n结果已保存到 {args.json}")
    if not any(row["succeeded"] for row in rows):
        raise SystemExit("所有请求都失败了")


def run_mock_bench(args):
    server = start_mock_server(args.mock_slots, args.mock_prefill_ms, args.mock_token_ms)
    print("离线模式：下面的数字来自模拟服务，只用于理解指标，不代表任何模型的真实性能。")
    print(
        f"模拟服务最多同时处理 {args.mock_slots} 个请求，"
        f"prefill {args.mock_prefill_ms:g} ms，每个 token {args.mock_token_ms:g} ms"
    )
    try:
        run_benchmark(args, server.base_url, args.model or MOCK_MODEL)
    finally:
        server.stop()


def run_mock_server(args):
    try:
        server = MockServer(MockSettings(args.mock_slots, args.mock_prefill_ms, args.mock_token_ms), args.port)
    except OSError as error:
        raise SystemExit(f"无法使用端口 {args.port}：{error}。请用 --port 更换端口") from None
    print(f"模拟服务已启动：{server.base_url}（按 Ctrl+C 停止）")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        server.server_close()


def parse_args():
    parser = argparse.ArgumentParser(description="OpenAI 兼容服务的并发压测工具")
    parser.add_argument("--mode", choices=["mock-bench", "bench", "mock-server"], default="mock-bench")
    parser.add_argument("--base-url", default="http://localhost:8000/v1", help="服务地址，需要包含 /v1")
    parser.add_argument("--model", default=None, help="模型名；不指定时从 /v1/models 读取")
    parser.add_argument("--api-key", default=DEFAULT_API_KEY, help="默认读取环境变量 SERVING_API_KEY")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32], help="要测试的并发数，可以写多个")
    parser.add_argument("--num-requests", type=int, default=None, help="每档并发的请求总数，默认为并发数的 3 倍，至少 8 个")
    parser.add_argument("--max-tokens", type=int, default=64, help="每个请求最多生成多少个 token")
    parser.add_argument("--input-chars", type=int, default=200, help="输入的背景文字长度")
    parser.add_argument("--ignore-eos", action="store_true", help="固定生成长度，仅支持 vLLM、SGLang 等服务")
    parser.add_argument("--warmup", type=int, default=1, help="预热请求数")
    parser.add_argument("--timeout", type=float, default=120, help="网络超时时间，单位为秒")
    parser.add_argument("--json", metavar="PATH", help="把结果保存为 JSON 文件")
    parser.add_argument("--dry-run", action="store_true", help="只打印请求内容，不发送")
    parser.add_argument("--port", type=int, default=8000, help="mock-server 使用的端口")
    parser.add_argument("--mock-slots", type=int, default=8, help="模拟服务最多同时处理多少个请求")
    parser.add_argument("--mock-prefill-ms", type=float, default=50, help="模拟服务处理提示词的时间")
    parser.add_argument("--mock-token-ms", type=float, default=10, help="模拟服务生成每个 token 的时间")
    args = parser.parse_args()

    if min(args.concurrency) < 1 or args.max_tokens < 1 or args.mock_slots < 1:
        parser.error("--concurrency、--max-tokens 和 --mock-slots 至少为 1")
    if args.num_requests is not None and args.num_requests < 1:
        parser.error("--num-requests 至少为 1")
    if args.input_chars < 0 or args.warmup < 0 or args.mock_prefill_ms < 0 or args.mock_token_ms < 0:
        parser.error("长度、次数和时间不能是负数")
    if args.timeout <= 0:
        parser.error("--timeout 必须大于 0")
    if not args.base_url.startswith(("http://", "https://")):
        parser.error("--base-url 需要以 http:// 或 https:// 开头")
    args.base_url = args.base_url.rstrip("/")
    if args.mode == "mock-bench":
        args.ignore_eos = True  # 固定生成长度，不同并发数之间才能比较
    return args


def main():
    args = parse_args()
    if args.dry_run:
        payload = build_payload(args.model or "<模型名>", "demo-0", args.max_tokens, args.input_chars, args.ignore_eos)
        print(f"POST {args.base_url}/chat/completions")
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif args.mode == "mock-bench":
        run_mock_bench(args)
    elif args.mode == "mock-server":
        run_mock_server(args)
    else:
        model = args.model or detect_model(args.base_url, args.api_key, args.timeout)
        run_benchmark(args, args.base_url, model)


if __name__ == "__main__":
    main()
