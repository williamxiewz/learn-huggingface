"""工具调用与智能体演示：原生工具调用循环、ToolCallingAgent、CodeAgent。

用法示例：
    # 离线模式（默认）：不加载模型、不联网，验证工具 Schema、参数校验和完整的调用循环
    python agent_demo.py --mode schema-demo

    # 本地模式：首次运行会下载模型权重（约 3.8GB），CPU 也能运行，但较慢
    python agent_demo.py --mode local
    python agent_demo.py --mode local --runner tool
    python agent_demo.py --mode local --model Qwen/Qwen3-0.6B
    python agent_demo.py --mode local --question "纽约住 2 晚多少美元？"

    # API 模式：不需要 GPU，需要先执行 hf auth login 或设置环境变量 HF_TOKEN
    python agent_demo.py --mode api --runner code --model <支持 Inference Providers 的模型>
"""

import argparse
import json
import math
import re
import uuid
from typing import Literal

try:
    from transformers.utils import get_json_schema
except ImportError as e:
    raise SystemExit("缺少依赖，请先安装：pip install -U transformers jinja2") from e

# 0.6B 能完成单次调用，但两步任务经常出错；1.7B 是实测能跑通本例的较小选择
DEFAULT_LOCAL_MODEL = "Qwen/Qwen3-1.7B"
DEFAULT_QUESTION = "我要在东京住 3 晚酒店，房费一共多少日元？折合人民币多少元？"
SYSTEM_PROMPT = (
    "你是差旅助手。酒店价格必须用 get_hotel_price 查询，货币换算必须用 convert_currency 计算，不要自己估算。"
)
# 用于每轮只调用一个工具的场景，CodeAgent 不需要
SEQUENTIAL_HINT = "一次只调用一个工具，拿到结果后再决定下一步。"

# ------------------------------------------------------------
# 一、工具：普通的 Python 函数
# ------------------------------------------------------------
# 教学用的固定数据，不是真实价格和实时汇率。
# 可选值和返回值的键名都写进了描述：CodeAgent 的提示词中没有 enum，也没有 Returns 部分
HOTEL_PRICES = {"东京": (12000, "JPY"), "纽约": (220, "USD"), "巴黎": (180, "EUR"), "上海": (600, "CNY")}
RATES_TO_CNY = {"CNY": 1.0, "USD": 7.1, "EUR": 8.2, "JPY": 0.046}


def get_hotel_price(city: Literal["东京", "纽约", "巴黎", "上海"], nights: int) -> dict:
    """查询在某个城市住若干晚酒店的总价。返回字典，键为 city、nights、total_price（总价）、currency（货币代码）。

    Args:
        city: 城市的中文名称，可选：东京、纽约、巴黎、上海。
        nights: 入住晚数，1 到 30 之间的整数。

    Returns:
        包含城市、晚数、总价和货币代码的字典。
    """
    # 不能只依赖 Schema：它只是给模型看的说明，CodeAgent 直接调用函数时不会检查类型和取值
    if city not in HOTEL_PRICES:
        raise ValueError(f"没有 {city} 的数据，可选城市：{'、'.join(HOTEL_PRICES)}")
    if not isinstance(nights, int) or not 1 <= nights <= 30:
        raise ValueError("nights 必须是 1 到 30 之间的整数")
    price, currency = HOTEL_PRICES[city]
    # 乘法由工具完成：小模型经常算错，能用代码确定的计算就不要交给模型
    return {"city": city, "nights": nights, "total_price": price * nights, "currency": currency}


def convert_currency(
    amount: float,
    source: Literal["CNY", "USD", "EUR", "JPY"],
    target: Literal["CNY", "USD", "EUR", "JPY"],
) -> float:
    """按固定汇率换算货币。

    Args:
        amount: 要换算的金额，必须大于 0。
        source: 原货币代码，可选：CNY、USD、EUR、JPY。
        target: 目标货币代码，可选：CNY、USD、EUR、JPY。

    Returns:
        换算后的金额，保留两位小数。
    """
    for code in (source, target):
        if code not in RATES_TO_CNY:
            raise ValueError(f"不支持的货币：{code}，可选：{'、'.join(RATES_TO_CNY)}")
    # json.loads 会接受 NaN 和 Infinity，因此要单独检查
    if not math.isfinite(amount) or amount <= 0:
        raise ValueError("amount 必须是大于 0 的有限数值")
    return round(amount * RATES_TO_CNY[source] / RATES_TO_CNY[target], 2)


# 白名单：模型只能调用这里登记过的函数
TOOLS = {f.__name__: f for f in (get_hotel_price, convert_currency)}


# ------------------------------------------------------------
# 二、校验参数并安全执行
# ------------------------------------------------------------
JSON_TYPES = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "object": dict,
    "array": list,
}


def validate_arguments(arguments, parameters):
    """按 JSON Schema 做基本校验，返回错误列表。生产环境可改用 jsonschema 或 pydantic。"""
    if not isinstance(arguments, dict):
        return ["arguments 必须是 JSON 对象"]
    properties = parameters.get("properties", {})
    errors = [f"缺少必填参数 {k}" for k in parameters.get("required", []) if k not in arguments]
    for key, value in arguments.items():
        if key not in properties:
            errors.append(f"未知参数 {key}")
            continue
        spec = properties[key]
        if value is None and spec.get("nullable"):
            continue
        expected = spec.get("type")
        python_type = JSON_TYPES.get(expected) if isinstance(expected, str) else None
        # Python 中 bool 是 int 的子类，要单独排除，否则 True 会被当成数字 1
        if python_type and (
            not isinstance(value, python_type) or (isinstance(value, bool) and expected != "boolean")
        ):
            errors.append(f"参数 {key} 的类型应为 {expected}")
        elif "enum" in spec and value not in spec["enum"]:
            errors.append(f"参数 {key} 的取值应为 {spec['enum']} 之一")
    return errors


def dispatch(call, tools=TOOLS):
    """执行一次工具调用，始终返回 JSON 字符串。

    出错时也不抛异常，而是把错误信息交给模型，让它有机会修正参数后重试。
    """
    name, arguments = call["function"]["name"], call["function"]["arguments"]
    if name not in tools:
        return json.dumps({"error": f"未知工具 {name}，可用工具：{list(tools)}"}, ensure_ascii=False)
    errors = validate_arguments(arguments, get_json_schema(tools[name])["function"]["parameters"])
    if errors:
        return json.dumps({"error": "；".join(errors)}, ensure_ascii=False)
    try:
        return json.dumps({"result": tools[name](**arguments)}, ensure_ascii=False)
    except ValueError as e:  # 工具主动报告的参数问题，可以原样告诉模型
        return json.dumps({"error": str(e)}, ensure_ascii=False)
    except Exception as e:  # 意外错误只返回类型，避免把内部路径、密钥等细节泄露给模型
        return json.dumps({"error": f"工具执行失败（{type(e).__name__}）"}, ensure_ascii=False)


# ------------------------------------------------------------
# 三、解析模型输出（适用于 Qwen 等使用 <tool_call> 标签的模型）
# ------------------------------------------------------------
def parse_assistant(text):
    """把模型输出的文本解析为 assistant 消息，返回 (消息, 错误列表)。"""
    text = re.sub(r"<\|im_end\|>|<\|endoftext\|>", "", text)
    message, errors = {"role": "assistant"}, []

    # 1. 分离思考过程。有的模板会预先写好 <think>，此时输出中只有 </think>
    if "</think>" in text:
        reasoning, text = text.split("</think>", 1)
        message["reasoning_content"] = reasoning.replace("<think>", "", 1).strip()
    elif text.lstrip().startswith("<think>"):
        errors.append("思考内容没有以 </think> 结束")
        message["reasoning_content"] = text.replace("<think>", "", 1).strip()
        text = ""

    # 2. 提取工具调用，可能有多个。(?:</tool_call>|$) 用来兼容被截断的输出
    calls = []
    for block in re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", text, flags=re.DOTALL):
        try:
            data = json.loads(block)
            name, arguments = data["name"], data.get("arguments", {})
            if isinstance(arguments, str):  # 有的模型会把参数再编码成一层字符串
                arguments = json.loads(arguments)
            if not isinstance(name, str):
                raise TypeError("name 必须是字符串")
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as e:
            errors.append(f"工具调用格式有误（{type(e).__name__}）：{block.strip()[:80]}")
            continue
        call_id = f"call_{uuid.uuid4().hex[:8]}"  # 在整段对话中保持唯一，便于把结果和调用对应起来
        calls.append({"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}})
    if calls:
        message["tool_calls"] = calls

    # 3. 剩下的就是给用户看的正文
    message["content"] = re.sub(r"<tool_call>.*?(?:</tool_call>|$)", "", text, flags=re.DOTALL).strip()
    return message, errors


# ------------------------------------------------------------
# 四、完整的工具调用循环
# ------------------------------------------------------------
def run_tool_loop(generate, question, tools=TOOLS, max_rounds=6, parallel=False):
    """generate 接收 messages，返回模型输出的文本。返回 (最终回答, 完整消息列表)。

    parallel=False 时每轮只执行第一个调用。小模型常把有先后依赖的调用放在同一轮，
    此时后面的参数只能靠猜，逐个执行更可靠；互不依赖的查询则适合设为 True。
    """
    system = SYSTEM_PROMPT if parallel else SYSTEM_PROMPT + SEQUENTIAL_HINT
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    print(f"用户：{question}")

    for round_id in range(1, max_rounds + 1):  # 必须限制轮数，防止模型反复调用工具
        message, errors = parse_assistant(generate(messages))
        if not parallel and "tool_calls" in message:
            message["tool_calls"] = message["tool_calls"][:1]  # 历史记录要与实际执行的保持一致
        messages.append(message)
        print(f"\n--- 第 {round_id} 轮 ---")
        if message.get("reasoning_content"):
            print(f"思考：{message['reasoning_content'][:200]}")

        for call in message.get("tool_calls", []):
            result = dispatch(call, tools)
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "name": call["function"]["name"], "content": result}
            )
            print(f"调用：{call['function']['name']}({json.dumps(call['function']['arguments'], ensure_ascii=False)})")
            print(f"结果：{result}")

        if errors:
            print("解析出错：" + "；".join(errors))
            messages.append({"role": "user", "content": "上次输出有误：" + "；".join(errors) + "。请重新输出。"})
        elif "tool_calls" not in message:  # 没有工具调用，说明已经给出最终回答
            print(f"回答：{message['content']}")
            return message["content"], messages

    print(f"\n达到最大轮数 {max_rounds}，已停止")
    return None, messages


# ------------------------------------------------------------
# 五、离线演示
# ------------------------------------------------------------
# 按 Qwen 的格式简化而来，仅用于演示。实际使用时请以模型自带的模板为准
OFFLINE_TEMPLATE = r"""
{%- if tools %}
    {{- '<|im_start|>system\n' + messages[0].content + '\n\n# Tools\n<tools>' }}
    {%- for tool in tools %}{{- '\n' + (tool | tojson) }}{%- endfor %}
    {{- '\n</tools><|im_end|>\n' }}
{%- endif %}
{%- for m in messages %}
    {%- if m.role == 'tool' %}
        {{- '<|im_start|>user\n<tool_response>\n' + m.content + '\n</tool_response><|im_end|>\n' }}
    {%- elif m.role != 'system' %}
        {{- '<|im_start|>' + m.role + '\n' + m.content }}
        {%- for c in m.tool_calls or [] %}
            {{- ('\n' if m.content or not loop.first else '') + '<tool_call>\n' + ({'name': c.function.name, 'arguments': c.function.arguments} | tojson) + '\n</tool_call>' }}
        {%- endfor %}
        {{- '<|im_end|>\n' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}
"""


def build_offline_tokenizer():
    """构造只用于渲染模板的分词器：不需要下载，但调用的是真实的 apply_chat_template。"""
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        chat_template=OFFLINE_TEMPLATE,
    )


def scripted_generate(messages):
    """按固定剧本扮演模型，只为验证循环是否正确。金额取自工具返回的结果，而不是写死的。"""
    results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
    if len(results) == 0:
        # 故意写错城市名，观察错误信息如何回传给模型
        return '<tool_call>\n{"name": "get_hotel_price", "arguments": {"city": "Tokyo", "nights": 3}}\n</tool_call><|im_end|>'
    if len(results) == 1:
        return (
            "<think>\n城市名应该用中文。\n</think>\n\n"
            '<tool_call>\n{"name": "get_hotel_price", "arguments": {"city": "东京", "nights": 3}}\n</tool_call><|im_end|>'
        )
    hotel = results[1]["result"]
    total = hotel["total_price"]
    if len(results) == 2:
        arguments = {"amount": total, "source": hotel["currency"], "target": "CNY"}
        call = json.dumps({"name": "convert_currency", "arguments": arguments}, ensure_ascii=False)
        return f"<tool_call>\n{call}\n</tool_call><|im_end|>"
    return f"3 晚房费共 {total} 日元，折合人民币 {results[2]['result']} 元。<|im_end|>"


def section(title):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def run_schema_demo():
    schemas = [get_json_schema(f) for f in TOOLS.values()]
    section("1. 由类型标注和 docstring 自动生成的工具 Schema")
    print(json.dumps(schemas[1], ensure_ascii=False, indent=2))

    section("2. 参数校验与安全执行")
    cases = [
        ("convert_currency", {"amount": 100, "source": "USD", "target": "CNY"}),
        ("convert_currency", {"amount": "100", "source": "USD", "target": "CNY"}),
        ("convert_currency", {"amount": -5, "source": "USD", "target": "CNY"}),
        ("convert_currency", {"amount": 100, "source": "BTC"}),
        ("delete_all_files", {}),
    ]
    for name, arguments in cases:
        print(f"{name}({json.dumps(arguments, ensure_ascii=False)})")
        print(f"  -> {dispatch({'function': {'name': name, 'arguments': arguments}})}")

    section("3. 完整的工具调用循环（用固定剧本代替模型）")
    answer, messages = run_tool_loop(scripted_generate, DEFAULT_QUESTION)

    section("4. apply_chat_template(tools=...) 渲染出的完整对话")
    print(
        build_offline_tokenizer().apply_chat_template(
            messages, tools=list(TOOLS.values()), add_generation_prompt=False, tokenize=False
        )
    )

    # 自检：任何一项不符合预期，脚本都会以非 0 状态退出
    ok = [
        [s["function"]["name"] for s in schemas] == list(TOOLS),
        schemas[1]["function"]["parameters"]["required"] == ["amount", "source", "target"],
        [json.loads(m["content"]).keys() == {"result"} for m in messages if m["role"] == "tool"]
        == [False, True, True],
        answer is not None and "36000" in answer and "1656.0" in answer,
    ]
    section("5. smolagents（用固定剧本代替模型）")
    ok.append(run_scripted_agents())
    if not all(ok):
        raise SystemExit("\n自检失败，请检查上面的输出")
    print("\n自检通过")


# ------------------------------------------------------------
# 六、smolagents 智能体
# ------------------------------------------------------------
def build_agent(kind, model, max_steps=6):
    from smolagents import CodeAgent, ToolCallingAgent, tool

    # tool() 与 @tool 装饰器等价，可以直接复用已有的函数
    tools = [tool(f) for f in TOOLS.values()]
    options = {"tools": tools, "model": model, "max_steps": max_steps}
    if kind == "tool":
        return ToolCallingAgent(**options, instructions=SYSTEM_PROMPT + SEQUENTIAL_HINT)
    # 不额外授权任何导入，只能使用 math、re 等默认允许的模块。
    # 注意：默认的本地执行器不是安全沙箱，处理不可信输入时应改用 executor_type="docker" 等隔离环境
    return CodeAgent(
        **options,
        instructions=SYSTEM_PROMPT + "除列出的工具外，没有其他工具可用（例如没有 web_search）。",
        additional_authorized_imports=[],
    )


def build_local_agent_model(model_id, **kwargs):
    """创建 smolagents 的本地模型，并补上对多个 <tool_call> 的解析。"""
    from smolagents.models import ChatMessageToolCall, ChatMessageToolCallFunction, TransformersModel

    class QwenTransformersModel(TransformersModel):
        # 默认实现把第一个 { 到最后一个 } 当成一段 JSON，模型一次输出多个调用时就会解析失败
        def parse_tool_calls(self, message):
            calls = parse_assistant(message.content or "")[0].get("tool_calls")
            if not calls:
                return super().parse_tool_calls(message)
            call = calls[0]  # 与 run_tool_loop 一致，每轮只执行第一个
            message.tool_calls = [
                ChatMessageToolCall(
                    id=call["id"], type="function", function=ChatMessageToolCallFunction(**call["function"])
                )
            ]
            return message

    return QwenTransformersModel(model_id=model_id, **kwargs)


def run_scripted_agents():
    """用固定剧本驱动两种智能体，返回结果是否符合预期。未安装 smolagents 时跳过。"""
    try:
        from smolagents import ChatMessage, MessageRole, Model
    except ImportError:
        print("未安装 smolagents，跳过。安装命令：pip install -U smolagents")
        return True

    class ScriptedModel(Model):
        """依次返回预先写好的输出，不是真正的模型。"""

        def __init__(self, outputs):
            super().__init__(model_id="scripted")
            self.outputs = iter(outputs)

        def generate(self, messages, **kwargs):
            return ChatMessage(role=MessageRole.ASSISTANT, content=next(self.outputs))

    scripts = {
        "tool": [
            '{"name": "get_hotel_price", "arguments": {"city": "东京", "nights": 3}}',
            '{"name": "convert_currency", "arguments": {"amount": 36000, "source": "JPY", "target": "CNY"}}',
            '{"name": "final_answer", "arguments": {"answer": "共 36000 日元，折合人民币 1656.0 元"}}',
        ],
        # 同样的任务，CodeAgent 一步就能完成：前一个工具的结果通过变量直接传给下一个工具
        "code": [
            "先查总价，再换算成人民币。\n<code>\n"
            'hotel = get_hotel_price(city="东京", nights=3)\n'
            'cny = convert_currency(amount=hotel["total_price"], source=hotel["currency"], target="CNY")\n'
            'final_answer(f"共 {hotel[\'total_price\']} 日元，折合人民币 {cny} 元")\n</code>'
        ],
    }
    ok = True
    for kind, outputs in scripts.items():
        answer = build_agent(kind, ScriptedModel(outputs)).run(DEFAULT_QUESTION)
        print(f"[{kind}] 步数 {len(outputs)}，最终回答：{answer}")
        ok = ok and "36000" in str(answer) and "1656.0" in str(answer)
    return ok


# ------------------------------------------------------------
# 七、真实模型
# ------------------------------------------------------------
def pick_device(device):
    import torch

    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def run_local(args):
    try:
        import torch  # noqa: F401
    except ImportError as e:
        raise SystemExit("本地模式需要 PyTorch：pip install -U torch accelerate") from e

    model_id, device = args.model or DEFAULT_LOCAL_MODEL, pick_device(args.device)
    print(f"模型：{model_id}，设备：{device}")

    if args.runner != "native":
        model = build_local_agent_model(
            model_id,
            device_map=device,
            torch_dtype="auto",
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            # 思考内容里可能出现花括号，会干扰 smolagents 从文本中提取 JSON
            apply_chat_template_kwargs={"enable_thinking": args.thinking},
        )
        print("最终回答：", build_agent(args.runner, model, args.max_steps).run(args.question))
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto").to(device)

    def generate(messages):
        inputs = tokenizer.apply_chat_template(
            messages,
            tools=list(TOOLS.values()),
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            sanitize_control_tokens=True,  # 用户输入和工具结果中的 <|im_end|> 等只当作普通文本
            enable_thinking=args.thinking,  # 模板不认识这个变量时会自动忽略
        ).to(device)
        output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        return tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=False)

    run_tool_loop(generate, args.question, max_rounds=args.max_steps, parallel=args.parallel)


def run_api(args):
    from huggingface_hub import get_token
    from smolagents import InferenceClientModel

    if args.runner == "native":
        raise SystemExit("API 模式请使用 --runner tool 或 --runner code")
    if get_token() is None:
        raise SystemExit("没有找到 Token，请先执行 hf auth login，或设置环境变量 HF_TOKEN")

    # 不指定 --model 时，使用 smolagents 的默认模型
    options = {"model_id": args.model} if args.model else {}
    model = InferenceClientModel(max_tokens=args.max_new_tokens, token=get_token(), **options)
    print(f"模型：{model.model_id}")
    print("最终回答：", build_agent(args.runner, model, args.max_steps).run(args.question))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mode", choices=["schema-demo", "local", "api"], default="schema-demo", help="运行模式")
    parser.add_argument(
        "--runner",
        choices=["native", "tool", "code"],
        help="native：手写循环；tool：ToolCallingAgent；code：CodeAgent。local 默认 native，api 默认 tool",
    )
    parser.add_argument("--model", help=f"Hub 模型 ID 或本地路径，local 默认 {DEFAULT_LOCAL_MODEL}")
    parser.add_argument("--question", default=DEFAULT_QUESTION, help="要提的问题")
    parser.add_argument("--device", default="auto", help="auto、cpu、cuda 或 mps，仅 local 模式使用")
    parser.add_argument("--max-new-tokens", type=int, default=1024, help="每轮最多生成的 token 数")
    parser.add_argument("--max-steps", type=int, default=6, help="最多执行多少轮")
    parser.add_argument("--thinking", action="store_true", help="开启 Qwen3 等模型的思考模式，仅 local 模式使用")
    parser.add_argument("--parallel", action="store_true", help="允许一轮执行多个工具调用，仅 native 使用")
    args = parser.parse_args()

    if args.mode == "schema-demo":
        run_schema_demo()
        return
    args.runner = args.runner or ("native" if args.mode == "local" else "tool")
    run_local(args) if args.mode == "local" else run_api(args)


if __name__ == "__main__":
    main()
