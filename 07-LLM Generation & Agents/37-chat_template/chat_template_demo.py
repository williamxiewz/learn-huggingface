"""Chat Template 演示：渲染提示词、预填充回答、生成 SFT 的 assistant 掩码。

全程只用 CPU，不会下载模型权重。

用法示例：
    # 离线模式（默认）：只依赖 jinja2，不需要联网，也不需要安装 transformers
    python chat_template_demo.py --offline-demo

    # 在线模式：加载真实的 tokenizer，可以同时对比多个模型
    python chat_template_demo.py --model Qwen/Qwen2.5-0.5B-Instruct
    python chat_template_demo.py --model Qwen/Qwen3-0.6B HuggingFaceTB/SmolLM2-135M-Instruct

    # 使用自己写的 Jinja 模板，两种模式都支持
    python chat_template_demo.py --offline-demo --template-file my_template.jinja
"""

import argparse
import json
import re
from pathlib import Path

try:
    import jinja2
    import jinja2.ext
    from jinja2.sandbox import ImmutableSandboxedEnvironment
except ImportError as e:
    raise SystemExit("缺少 jinja2，请先安装：pip install -U jinja2") from e

IGNORE_INDEX = -100  # PyTorch 交叉熵损失默认忽略的标签值

# ------------------------------------------------------------
# 示例对话
# ------------------------------------------------------------
# 最后一条是 user：等待模型回答，用于推理
INFERENCE_MESSAGES = [
    {"role": "system", "content": "你是一个简洁的助手。"},
    {"role": "user", "content": "你好"},
    {"role": "assistant", "content": "你好！有什么可以帮你？"},
    {"role": "user", "content": "1+1等于几？"},
]
# 最后一条是 assistant：对话完整，用于训练
TRAINING_MESSAGES = [*INFERENCE_MESSAGES, {"role": "assistant", "content": "等于2。"}]
# 最后一条是写了一半的 assistant：让模型接着往下写
PREFILL_MESSAGES = [*INFERENCE_MESSAGES, {"role": "assistant", "content": '{"answer": '}]

# ------------------------------------------------------------
# 模板
# ------------------------------------------------------------
CHATML_TEMPLATE = r"""
{%- for message in messages -%}
    {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n' -}}
{%- endif -%}
"""

LLAMA3_TEMPLATE = r"""
{{- bos_token -}}
{%- for message in messages -%}
    {{- '<|start_header_id|>' + message.role + '<|end_header_id|>\n\n' + message.content + '<|eot_id|>' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|start_header_id|>assistant<|end_header_id|>\n\n' -}}
{%- endif -%}
"""

# Mistral 没有 system 角色，系统提示会并入最后一条 user 消息
MISTRAL_TEMPLATE = r"""
{%- set system = '' -%}
{%- if messages[0].role == 'system' -%}
    {%- set system = messages[0].content + '\n\n' -%}
    {%- set messages = messages[1:] -%}
{%- endif -%}
{{- bos_token -}}
{%- for message in messages -%}
    {%- if message.role == 'user' -%}
        {{- '[INST] ' + (system if loop.last else '') + message.content + '[/INST]' -}}
    {%- else -%}
        {{- ' ' + message.content + eos_token -}}
    {%- endif -%}
{%- endfor -%}
"""

ZEPHYR_TEMPLATE = r"""
{%- for message in messages -%}
    {{- '<|' + message.role + '|>\n' + message.content + eos_token + '\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|assistant|>\n' -}}
{%- endif -%}
"""

# 为讲解而简化的模板，去掉了工具调用、日期等内容。实际使用时请以模型自带的模板为准
OFFLINE_TEMPLATES = {
    "ChatML（Qwen / SmolLM2）": (CHATML_TEMPLATE, {}),
    "Llama 3": (LLAMA3_TEMPLATE, {"bos_token": "<|begin_of_text|>"}),
    "Mistral": (MISTRAL_TEMPLATE, {"bos_token": "<s>", "eos_token": "</s>"}),
    "Zephyr": (ZEPHYR_TEMPLATE, {"eos_token": "</s>"}),
}

# 训练模板：用 {% generation %} 标出需要计算损失的部分。
# 结束符 <|im_end|> 必须放在标记内，否则模型学不会在答完后停下来
SFT_TEMPLATE = r"""
{%- for message in messages -%}
    {%- if message.role not in ['system', 'user', 'assistant'] -%}
        {{- raise_exception('不支持的角色：' + message.role) -}}
    {%- endif -%}
    {{- '<|im_start|>' + message.role + '\n' -}}
    {%- if message.role == 'assistant' -%}
        {%- generation -%}
            {{- message.content + '<|im_end|>' -}}
        {%- endgeneration -%}
    {%- else -%}
        {{- message.content + '<|im_end|>' -}}
    {%- endif -%}
    {{- '\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n' -}}
{%- endif -%}
"""


# ------------------------------------------------------------
# 离线渲染器：用 jinja2 模拟 apply_chat_template 的核心行为
# ------------------------------------------------------------
# 借用三个 Unicode 私有区字符作为内部记号，渲染完成后会全部移除
GEN_START, GEN_END, CONTINUE_MARK = "\ue000", "\ue001", "\ue002"


class GenerationTag(jinja2.ext.Extension):
    """让 Jinja 认识 {% generation %}，它不是 Jinja 的标准语法。"""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_wrap"), [], [], body).set_lineno(lineno)

    def _wrap(self, caller):
        return GEN_START + caller() + GEN_END


def raise_exception(message):
    raise jinja2.TemplateError(message)


def build_environment():
    # 模板可能来自网络，所以和 transformers 一样在沙箱中执行
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[GenerationTag, jinja2.ext.loopcontrols]
    )
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda x, indent=None: json.dumps(x, ensure_ascii=False, indent=indent)
    return env


def offline_render(messages, template, add_generation_prompt=False, continue_final_message=False, **special_tokens):
    """渲染对话，返回 (文本, assistant 片段的字符区间列表)。"""
    if add_generation_prompt and continue_final_message:
        raise ValueError("add_generation_prompt 与 continue_final_message 不能同时开启")
    if any(mark in m["content"] for m in messages for mark in (GEN_START, GEN_END, CONTINUE_MARK)):
        raise ValueError("消息中包含本脚本内部使用的私有区字符")

    if continue_final_message:
        # 在最后一条消息末尾做记号，渲染后从这里截断，丢掉后面的结束符
        last = messages[-1]
        messages = [*messages[:-1], {**last, "content": last["content"] + CONTINUE_MARK}]

    rendered = build_environment().from_string(template).render(
        messages=messages, add_generation_prompt=add_generation_prompt, **special_tokens
    )
    if continue_final_message:
        if CONTINUE_MARK not in rendered:
            raise ValueError("模板没有输出最后一条消息，无法续写")
        rendered = rendered[: rendered.rindex(CONTINUE_MARK)]

    # 移除记号，同时记录每个 assistant 片段在最终文本中的位置
    chars, spans, start = [], [], None
    for ch in rendered:
        if ch == GEN_START:
            start = len(chars)
        elif ch == GEN_END:
            spans.append((start, len(chars)))
            start = None
        else:
            chars.append(ch)
    return "".join(chars), spans


def toy_tokenize(text):
    """玩具分词器：特殊标记和英文单词各算一个 token，其余每个字符算一个。"""
    pattern = r"<\|[^|<>]+\|>|</?s>|[A-Za-z0-9_]+|."
    return [(m.group(), m.start(), m.end()) for m in re.finditer(pattern, text, flags=re.DOTALL)]


# ------------------------------------------------------------
# 输出
# ------------------------------------------------------------
def title(text):
    print(f"\n{'=' * 64}\n{text}\n{'=' * 64}")


def show(label, text):
    print(f"\n[{label}]\n{text!r}")


def show_mask(pieces, mask):
    """把掩码相同的连续 token 合并成一行显示。pieces 是每个 token 对应的文本。"""
    start = 0
    for i in range(1, len(mask) + 1):
        if i == len(mask) or mask[i] != mask[start]:
            label = "计算损失" if mask[start] else "忽略    "
            print(f"  {label} | {i - start:>3} 个 token | {''.join(pieces[start:i])!r}")
            start = i
    print(f"  合计：{sum(mask)} / {len(mask)} 个 token 计算损失")


# ------------------------------------------------------------
# 两种运行模式
# ------------------------------------------------------------
def run_offline(custom_template=None):
    if custom_template:
        templates = {"自定义模板": (custom_template, {"bos_token": "", "eos_token": "<|im_end|>"})}
    else:
        templates = OFFLINE_TEMPLATES

    title("1. 同一段对话，不同模板的渲染结果（推理）")
    for name, (template, special) in templates.items():
        show(name, offline_render(INFERENCE_MESSAGES, template, add_generation_prompt=True, **special)[0])

    template, special = next(iter(templates.values()))
    title("2. 三种结尾方式")
    text, _ = offline_render(INFERENCE_MESSAGES, template, add_generation_prompt=True, **special)
    show("推理：add_generation_prompt=True", text)
    text, _ = offline_render(TRAINING_MESSAGES, template, **special)
    show("训练：add_generation_prompt=False", text)
    text, _ = offline_render(PREFILL_MESSAGES, template, continue_final_message=True, **special)
    show("预填充：continue_final_message=True", text)

    title("3. assistant 掩码与 SFT 标签")
    text, spans = offline_render(TRAINING_MESSAGES, custom_template or SFT_TEMPLATE, **special)
    if not spans:
        print("模板中没有生效的 {% generation %} 标记，无法得到掩码。")
        return
    tokens = toy_tokenize(text)
    # 只要 token 与任一 assistant 片段重叠，就参与损失计算
    mask = [int(any(start < e and end > s for s, e in spans)) for _, start, end in tokens]
    show_mask([piece for piece, _, _ in tokens], mask)

    # 真实训练中保存的是 token id，这里为了直观，直接显示文本
    labels = [piece if m else IGNORE_INDEX for (piece, _, _), m in zip(tokens, mask)]
    print("\n最后 12 个标签：", labels[-12:])
    print("\n说明：离线模式使用玩具分词器，token 数量与真实模型不同。")


def run_live(model_id, custom_template=None):
    try:
        from transformers import AutoTokenizer
    except ImportError as e:
        raise SystemExit("在线模式需要 transformers，请先安装：pip install -U transformers") from e

    title(f"模型：{model_id}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
    except Exception as e:  # 网络、代理、模型 ID 错误的异常类型各不相同，统一给出提示
        raise SystemExit(
            f"加载 {model_id} 失败：{e}\n\n"
            "请检查模型 ID 和网络。无法访问 Hub 时，可以设置环境变量 HF_ENDPOINT=https://hf-mirror.com，\n"
            "或者改用离线模式：python chat_template_demo.py --offline-demo"
        ) from e

    if custom_template:
        tokenizer.chat_template = custom_template
    if not tokenizer.chat_template:
        print("这个 tokenizer 没有自带对话模板，通常说明它是基座模型。可以用 --template-file 指定模板。")
        return

    # (名称, 对话, 参数)
    cases = [
        ("推理：add_generation_prompt=True", INFERENCE_MESSAGES, {"add_generation_prompt": True}),
        ("训练：add_generation_prompt=False", TRAINING_MESSAGES, {"add_generation_prompt": False}),
        ("预填充：continue_final_message=True", PREFILL_MESSAGES, {"continue_final_message": True}),
    ]
    for label, messages, kwargs in cases:
        try:
            show(label, tokenizer.apply_chat_template(messages, tokenize=False, **kwargs))
        except (ValueError, jinja2.TemplateError) as e:
            # 有些模板不支持 system 角色，或要求 user / assistant 严格交替
            print(f"\n[{label}]\n模板拒绝了这段对话：{e}")

    print("\n[assistant 掩码]")
    has_marker = re.search(r"\{%-?\s*generation\s*-?%\}", str(tokenizer.chat_template))
    if has_marker:
        template = None  # 使用 tokenizer 当前的模板
    elif custom_template:
        print("自定义模板中没有 {% generation %} 标记，无法得到掩码。")
        return
    elif {"<|im_start|>", "<|im_end|>"} <= tokenizer.get_vocab().keys():
        print("自带模板没有 {% generation %} 标记，改用本脚本的 ChatML 训练模板。")
        template = SFT_TEMPLATE
    else:
        print("自带模板没有 {% generation %} 标记，且该模型不使用 ChatML 格式，跳过。")
        return

    encoded = tokenizer.apply_chat_template(
        TRAINING_MESSAGES, chat_template=template, return_dict=True, return_assistant_tokens_mask=True
    )
    ids, mask = encoded["input_ids"], encoded["assistant_masks"]

    # 一个汉字可能被拆成多个 token，逐个解码会乱码，因此按连续片段解码
    pieces, start = [""] * len(ids), 0
    for i in range(1, len(ids) + 1):
        if i == len(ids) or mask[i] != mask[start]:
            pieces[start] = tokenizer.decode(ids[start:i])
            start = i
    show_mask(pieces, mask)

    labels = [token_id if m else IGNORE_INDEX for token_id, m in zip(ids, mask)]
    print("\n最后 12 个标签：", labels[-12:])


def parse_args():
    parser = argparse.ArgumentParser(
        description="Chat Template 演示：渲染、预填充与 assistant 掩码（仅需 CPU）",
        epilog="不带参数运行时，默认使用离线模式。",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline-demo", action="store_true", help="离线模式，只依赖 jinja2")
    mode.add_argument("--model", nargs="+", metavar="ID", help="在线模式：一个或多个 Hub 模型 ID，也可以是本地目录")
    parser.add_argument("--template-file", type=Path, help="自定义 Jinja 模板文件，用来替换默认模板")
    return parser.parse_args()


def main():
    args = parse_args()
    custom_template = None
    if args.template_file:
        if not args.template_file.is_file():
            raise SystemExit(f"找不到模板文件：{args.template_file}")
        custom_template = args.template_file.read_text(encoding="utf-8")

    try:
        if args.model:
            for model_id in args.model:
                run_live(model_id, custom_template)
        else:
            run_offline(custom_template)
    except jinja2.TemplateError as e:
        raise SystemExit(f"模板出错：{type(e).__name__}: {e}") from e


if __name__ == "__main__":
    main()
