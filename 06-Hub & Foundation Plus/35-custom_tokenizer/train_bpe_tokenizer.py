"""从零训练一个中文领域 BPE 分词器，并封装为 Transformers 可直接加载的格式。

用法示例：
    # 默认：自动查找仓库自带的酒店评论数据，找不到时使用内置语料
    python train_bpe_tokenizer.py

    # 只用内置语料（完全离线，适合快速体验）
    python train_bpe_tokenizer.py --builtin

    # 使用自己的语料：txt 每行一条文本，csv 需要指定文本列
    python train_bpe_tokenizer.py --corpus-file my_corpus.txt --vocab-size 16000
    python train_bpe_tokenizer.py --corpus-file my_corpus.csv --text-column content

    # 与 Hub 上的通用分词器对比（首次运行需要联网下载）
    python train_bpe_tokenizer.py --baseline bert-base-chinese Qwen/Qwen3-0.6B
"""

import argparse
import csv
import random
import time
from pathlib import Path

import tokenizers

try:
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers
except ImportError as e:
    raise SystemExit(
        f"当前 tokenizers 版本为 {tokenizers.__version__}，不包含训练功能（v1.0 暂时移除了 trainers）。\n"
        '请安装 0.23.x：pip install -U "tokenizers>=0.23.1,<0.24" transformers'
    ) from e

from transformers import AutoTokenizer, PreTrainedTokenizerFast

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_CORPUS = Path("01-Getting Started/04-model/ChnSentiCorp_htl_all.csv")

EOS_TOKEN = "<|endoftext|>"
PAD_TOKEN = "<|pad|>"
CHAT_TOKENS = ["<|im_start|>", "<|im_end|>"]
SPECIAL_TOKENS = [EOS_TOKEN, PAD_TOKEN, *CHAT_TOKENS]

# 内置语料：以酒店评论为主，保证脚本在任何环境下都能运行
BUILTIN_CORPUS = [
    "酒店位置很好，离地铁站很近，出行非常方便。",
    "酒店前台服务态度很好，办理入住很快。",
    "酒店前台服务态度一般，办理入住等了很久。",
    "房间很干净，床很舒服，隔音效果也不错。",
    "房间很小，隔音效果很差，晚上睡不好。",
    "早餐品种丰富，味道不错，性价比很高。",
    "早餐品种太少，味道一般，性价比不高。",
    "房间设施比较陈旧，卫生间有异味。",
    "卫生间很干净，热水很足，淋浴很舒服。",
    "地理位置优越，交通便利，周围有很多餐馆。",
    "地理位置比较偏，交通不方便，打车也不容易。",
    "服务员很热情，主动帮忙拿行李。",
    "服务员态度冷淡，打电话到前台也没人接。",
    "无线网络信号很好，上网速度很快。",
    "无线网络信号很差，上网速度很慢。",
    "退房手续很快，前台还帮忙叫了出租车。",
    "退房手续太慢，前台只有一个服务员。",
    "豪华大床房很宽敞，窗外可以看到江景。",
    "标准间比较小，但是很干净，价格也便宜。",
    "商务大床房适合出差，房间里有办公桌。",
    "总体来说性价比很高，下次还会入住。",
    "总体来说比较失望，下次不会入住了。",
    "酒店环境很好，大堂很气派，服务也很周到。",
    "酒店环境一般，大堂很小，装修比较陈旧。",
    "空调声音很大，晚上睡不好，希望酒店改进。",
    "空调效果很好，房间温度很舒服。",
    "酒店提供免费停车场，自驾出行非常方便。",
    "酒店停车场收费，而且车位很少，不太方便。",
    "房间没有窗户，空气不流通，感觉很压抑。",
    "免费升级到豪华大床房，非常满意。",
    "预订的是标准间，前台免费升级了房型。",
    "预订的房型没有了，前台态度还很不好。",
    "离火车站很近，步行五分钟就到了。",
    "离机场有点远，不过酒店提供免费接机服务。",
    "周围有很多餐馆，吃饭很方便。",
    "周围比较吵，隔音效果一般，睡眠浅的客人要注意。",
    "床单有污渍，卫生情况让人失望。",
    "卫生情况很好，每天都有服务员打扫房间。",
    "儿童乐园很好玩，适合带孩子入住。",
    "游泳池和健身房都是免费的，设施比较新。",
    "酒店的自助早餐很丰富，孩子很喜欢。",
    "酒店的自助早餐一般，去晚了就没有什么吃的了。",
    "前台要求交押金，退房的时候查房很慢。",
    "前台可以寄存行李，服务很周到。",
    "第二次入住这家酒店，感觉和以前一样好。",
    "第一次入住这家酒店，总体感觉不错。",
    "价格有点贵，但是地理位置确实很好。",
    "价格便宜，适合短期出差，性价比不错。",
    "房间很大，床很舒服，窗外风景也很好。",
    "电视频道很少，遥控器还不好用。",
    "酒店已经给客人道歉，并且免费提供了早餐。",
    "希望酒店改进服务，提高服务员的服务态度。",
    "客房服务很及时，打电话以后很快就送来了毛巾。",
    "今天天气很好，我们一起去公园散步。",
    "学习一门新的语言需要时间和耐心。",
    "这本书的内容很有意思，值得推荐。",
    "人工智能正在改变人们的生活方式。",
    "分词器会把文本切分成模型可以处理的单元。",
    "模型的训练需要大量的数据和计算资源。",
    "这个城市的交通很便利，生活也很方便。",
]

# 酒店领域的测试句，不会加入训练
DOMAIN_SENTENCES = [
    "酒店前台办理入住很快，服务态度也很好。",
    "豪华大床房的隔音效果不错，性价比很高。",
    "早餐品种太少，卫生间还有异味，下次不会入住了。",
    "地理位置优越，离地铁站步行五分钟，出行非常方便。",
    "无线网络信号很差，希望酒店尽快改进。",
]

# 其他领域的测试句，用来观察领域分词器的代价
GENERAL_SENTENCES = [
    "量子计算机利用叠加态和纠缠态来完成并行运算。",
    "患者应遵医嘱服用抗生素，避免产生耐药性。",
    "合同双方发生争议时，应当首先通过协商解决。",
    "央行宣布下调存款准备金率，以支持实体经济发展。",
    "唐代诗人李白的作品想象丰富，风格豪放飘逸。",
]


def parse_args():
    parser = argparse.ArgumentParser(description="训练中文领域 BPE 分词器（仅需 CPU）")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--corpus-file", type=Path, help="自定义语料，支持 .txt（每行一条）与 .csv")
    source.add_argument("--builtin", action="store_true", help="强制使用脚本内置语料")
    parser.add_argument("--text-column", default="review", help="csv 语料的文本列名，默认 review")
    parser.add_argument("--vocab-size", type=int, default=8000, help="目标词表大小，默认 8000")
    parser.add_argument("--min-frequency", type=int, default=2, help="合并所需的最低词频，默认 2")
    parser.add_argument("--eval-ratio", type=float, default=0.1, help="留出多少比例的语料用于评测，默认 0.1")
    parser.add_argument("--seed", type=int, default=42, help="划分数据的随机种子")
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "outputs" / "hotel_bpe_tokenizer")
    parser.add_argument("--baseline", nargs="*", default=[], help="用于对比的分词器，Hub 模型 ID 或本地路径")
    args = parser.parse_args()

    # 256 个字节是 ByteLevel BPE 的初始词表，词表不能比它更小
    min_vocab = 256 + len(SPECIAL_TOKENS)
    if args.vocab_size < min_vocab:
        parser.error(f"--vocab-size 不能小于 {min_vocab}（256 个字节 + {len(SPECIAL_TOKENS)} 个特殊 token）")
    if not 0 < args.eval_ratio < 1:
        parser.error("--eval-ratio 需要在 0 和 1 之间")
    if args.corpus_file and not args.corpus_file.is_file():
        parser.error(f"找不到语料文件：{args.corpus_file}")
    return args


def read_corpus(path, text_column):
    """读取 txt 或 csv 语料，返回字符串列表。"""
    # utf-8-sig 可以同时兼容带 BOM 与不带 BOM 的文件
    with path.open(encoding="utf-8-sig", newline="") as f:
        if path.suffix.lower() != ".csv":
            return [line.strip() for line in f]
        reader = csv.DictReader(f)
        if text_column not in (reader.fieldnames or []):
            raise SystemExit(f"csv 中没有 {text_column} 列，可选列：{reader.fieldnames}")
        return [(row[text_column] or "").strip() for row in reader]


def load_corpus(args):
    """按 指定文件 -> 仓库数据 -> 内置语料 的顺序选择语料。"""
    if args.corpus_file:
        texts, source = read_corpus(args.corpus_file, args.text_column), str(args.corpus_file)
    else:
        repo_file = next((p / REPO_CORPUS for p in SCRIPT_DIR.parents if (p / REPO_CORPUS).is_file()), None)
        if repo_file and not args.builtin:
            texts, source = read_corpus(repo_file, "review"), f"仓库数据 {REPO_CORPUS.name}"
        else:
            texts, source = list(BUILTIN_CORPUS), "内置语料"

    # 去空、去重：重复文本若同时落入训练集和评测集，会让评测结果虚高
    texts = list(dict.fromkeys(t for t in texts if t))
    if len(texts) < 2:
        raise SystemExit("有效语料不足 2 条，无法划分训练集与评测集")
    return texts, source


def split_corpus(texts, eval_ratio, seed):
    """打乱后划分训练集与评测集。"""
    texts = texts[:]
    random.Random(seed).shuffle(texts)
    n_eval = min(max(1, int(len(texts) * eval_ratio)), len(texts) - 1)
    return texts[n_eval:], texts[:n_eval]


def batch_iterator(texts, batch_size=1000):
    """按批产出文本，语料很大时可改为边读文件边产出。"""
    for i in range(0, len(texts), batch_size):
        yield texts[i : i + batch_size]


def train_bpe(texts, vocab_size, min_frequency):
    """组装四个阶段与解码器，然后训练。"""
    # 字节级 BPE 能表示任意字符，不需要设置 unk_token
    tokenizer = Tokenizer(models.BPE())
    # NFC 只统一字符的编码形式，不会改动全角标点
    tokenizer.normalizer = normalizers.NFC()
    # add_prefix_space 默认为 True，会在句首补一个空格，中文场景需要关闭
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    # 这里的 ByteLevel 只修正 offsets，不会添加特殊 token
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=True)
    # 把字节还原为文字
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        # 预先放入全部 256 个字节，保证没见过的字也能编码
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(batch_iterator(texts), trainer=trainer, length=len(texts))
    return tokenizer


def wrap_and_save(tokenizer, output_dir):
    """封装为 PreTrainedTokenizerFast 并保存，再用 AutoTokenizer 重新加载。"""
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        eos_token=EOS_TOKEN,
        pad_token=PAD_TOKEN,
        extra_special_tokens=CHAT_TOKENS,
    )
    fast_tokenizer.save_pretrained(output_dir)
    return AutoTokenizer.from_pretrained(output_dir)


def count_tokens(tokenizer, texts):
    """统计总 token 数，不计特殊 token。verbose=False 用于关闭超长提示。"""
    return sum(len(ids) for ids in tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"])


def show_encode_decode(tokenizer, sentences):
    print("\n===== 编码与解码 =====")
    print("说明：切分中的 � 表示该 token 只包含某个汉字的部分字节，拼在一起解码即可还原\n")
    for text in sentences:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        decoded = tokenizer.decode(ids)
        print(f"原文：{text}")
        print(f"切分：{' | '.join(tokenizer.decode([i]) for i in ids)}")
        print(f"ids ：{ids}")
        print(f"还原：{'一致' if decoded == text else '不一致 -> ' + decoded}\n")


def show_benchmark(rows, datasets):
    """rows: [(名称, 词表大小, 计数函数)]；datasets: {数据名: 文本列表}"""
    for name, texts in datasets.items():
        n_chars = sum(map(len, texts))
        print(f"\n===== 压缩率：{name}（{len(texts)} 条，{n_chars} 字符）=====")
        print("tokens | token/字符 | 字符/token | 词表大小 | 分词器")
        for label, vocab, counter in rows:
            n = counter(texts)
            print(f"{n:>6} | {n / n_chars:>10.3f} | {n_chars / n:>10.3f} | {vocab:>8} | {label}")


def main():
    args = parse_args()

    texts, source = load_corpus(args)
    train_texts, eval_texts = split_corpus(texts, args.eval_ratio, args.seed)
    print(f"tokenizers {tokenizers.__version__}")
    print(f"语料来源：{source}，训练 {len(train_texts)} 条，评测 {len(eval_texts)} 条")

    start = time.perf_counter()
    raw_tokenizer = train_bpe(train_texts, args.vocab_size, args.min_frequency)
    print(f"训练完成：词表 {raw_tokenizer.get_vocab_size()}，用时 {time.perf_counter() - start:.2f} 秒")
    if raw_tokenizer.get_vocab_size() < args.vocab_size:
        print("提示：语料较少，满足最低词频的合并已用完，因此没有达到目标词表大小")

    tokenizer = wrap_and_save(raw_tokenizer, args.output_dir)
    print(f"已保存并重新加载：{args.output_dir}")

    # 使用自定义语料时，酒店例句不再适用，改为展示留出的语料
    show_encode_decode(tokenizer, eval_texts[:3] if args.corpus_file else DOMAIN_SENTENCES[:3])

    rows = [
        ("UTF-8 字节（未做任何合并）", 256, lambda ts: sum(len(t.encode("utf-8")) for t in ts)),
        ("本次训练的 BPE", len(tokenizer), lambda ts: count_tokens(tokenizer, ts)),
    ]
    for name in args.baseline:
        try:
            baseline = AutoTokenizer.from_pretrained(name)
        except Exception as e:  # 网络或模型 ID 有问题时跳过，不影响其余结果
            print(f"跳过 {name}：{type(e).__name__}")
            continue
        rows.append((name, len(baseline), lambda ts, tok=baseline: count_tokens(tok, ts)))

    datasets = {"留出的语料": eval_texts}
    if not args.corpus_file:
        datasets["酒店领域例句"] = DOMAIN_SENTENCES
    datasets["其他领域例句"] = GENERAL_SENTENCES
    show_benchmark(rows, datasets)


if __name__ == "__main__":
    main()
