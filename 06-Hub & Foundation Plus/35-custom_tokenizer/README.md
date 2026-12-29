# 35 训练自定义分词器

用自己的语料，从零训练一个中文分词器，并封装成 `transformers` 可以直接加载的格式。全程只需 CPU，训练只要几秒。

## 学习目标

- 理解分词器的四个阶段：规范化 → 预切分 → 模型 → 后处理，以及负责还原文本的解码器
- 用 `tokenizers` 从零训练字节级 BPE，并与 WordPiece 对比
- 用 `PreTrainedTokenizerFast` 封装，通过 `save_pretrained` 和 `AutoTokenizer.from_pretrained` 保存与加载
- 用 `train_new_from_iterator` 快速训练领域分词器
- 用压缩率评估分词器，并理解领域分词器的代价

建议先学习 `01-Getting Started/03-tokenizer`。

## 什么时候需要自己训练

| 场景 | 建议 |
|------|------|
| 从零预训练模型 | ✅ 适合。分词器可以完全按语料定制 |
| 领域术语多，常被切得很碎（医疗、法律、代码等） | ✅ 适合，前提是同时重新预训练模型 |
| 通用分词器处理中文的效率低，一个汉字要占多个 token | ⚠️ 先试试对中文友好的分词器，如 Qwen |
| 只是微调现有模型 | ❌ 不建议。应保留原分词器 |
| 只缺少几十个领域词 | ❌ 不必重新训练。用 `add_tokens()` 加 `resize_token_embeddings()` 后再微调 |

> **重要**：分词器与模型权重是绑定的。更换分词器后，token 与 id 的对应关系全部改变，原模型的词嵌入不再适用。

## BPE、WordPiece 与 Unigram 对比

| 对比项 | BPE | WordPiece | Unigram |
|-------|-----|-----------|---------|
| 训练思路 | 从小到大，反复合并最高频的相邻组合 | 从小到大，经典做法是按得分选择合并（见表下说明） | 从大到小，由大词表开始，逐步删去影响最小的子词 |
| 编码方式 | 按训练时的先后顺序依次合并 | 从左到右，最长匹配优先 | 选择整体概率最高的切分 |
| 子词标记 | 字节级 BPE 用 `Ġ` 表示空格 | 用 `##` 表示不在开头 | 通常用 `▁` 表示空格 |
| 遇到没见过的字 | 字节级 BPE 会拆成字节，不产生 `[UNK]` | 整个片段变成 `[UNK]` | 通常输出 `<unk>`，也可配置为退回字节 |
| 代表模型 | GPT-2、Llama 3、Qwen | BERT、DistilBERT | T5、ALBERT、XLNet |
| 对应的类 | `models.BPE`、`BpeTrainer` | `models.WordPiece`、`WordPieceTrainer` | `models.Unigram`、`UnigramTrainer` |

说明：`tokenizers` 库中的 `WordPieceTrainer` 实际按 BPE 的频率规则进行合并，与 BERT 论文时期的打分方式不同，但编码时仍使用最长匹配。

**中文场景推荐字节级 BPE**：能表示任意字符，可以完整还原原文，还能把"办理入住"这类高频短语合并为一个 token。

## 环境准备

需要 Python 3.11 及以上，不需要安装 PyTorch。请使用独立的虚拟环境，不要与旧章节的 `requirements.txt` 混用。

```bash
pip install -U "tokenizers>=0.23.1,<0.24" "transformers>=5"
```

> **为什么不用 `tokenizers` v1.0？**
>
> v1.0 重写了 Python API，**暂时移除了训练功能**，执行 `from tokenizers import trainers` 会直接报错。[官方路线图](https://huggingface.co/docs/tokenizers/v1.0.0/en/roadmap)将其列为计划恢复的功能，并建议先用 0.23 训练，再由 v1.0 加载保存的 `tokenizer.json`。
>
> 另外，本章测试所用的 `transformers` 5.27.1 也要求 `tokenizers<0.24`。因此执行 `pip install -U tokenizers transformers` 时，得到的同样是 0.23.x。

本章在 `tokenizers` 0.23.3 与 `transformers` 5.27.1 上测试通过。

## 文件说明

| 文件 | 内容 |
|------|------|
| `custom_tokenizer.ipynb` | 分步教程，共 7 步，从架构讲解到压缩率评估 |
| `train_bpe_tokenizer.py` | 可独立运行的训练脚本，支持自定义语料 |
| `outputs/` | 运行后生成的分词器，已被 `.gitignore` 忽略 |

语料默认使用仓库自带的 `ChnSentiCorp_htl_all.csv`（酒店评论）。找不到该文件时，会自动改用内置的小语料。

## 使用脚本

```bash
# 默认配置，不需要联网
python train_bpe_tokenizer.py

# 使用自己的语料：txt 每行一条，csv 需指定文本列
python train_bpe_tokenizer.py --corpus-file my_corpus.txt --vocab-size 16000
python train_bpe_tokenizer.py --corpus-file my_corpus.csv --text-column content

# 与通用分词器对比，首次运行需要联网
python train_bpe_tokenizer.py --baseline bert-base-chinese openai-community/gpt2 Qwen/Qwen3-0.6B
```

访问 Hub 不畅时，可以先设置镜像：`export HF_ENDPOINT=https://hf-mirror.com`

## 参考结果

下表为脚本默认配置加 `--baseline` 的实测结果，数值是**字符/token**，越高越省 token。

| 分词器 | 词表大小 | 留出的酒店评论（776 条） | 其他领域例句（5 条） |
|-------|---------|------------------------|-------------------|
| **本章训练的 BPE** | 8,000 | **1.676** | 1.059 |
| Qwen3-0.6B | 151,669 | 1.532 | **1.621** |
| bert-base-chinese | 21,128 | 1.022 | 1.000 |
| GPT-2 | 50,257 | 0.487 | 0.465 |

在酒店评论上，8,000 词表的领域分词器比 Qwen3 少用约 9% 的 token；换到其他领域后，则明显不如 Qwen3。**领域分词器是用通用性换取领域内的效率。** 其他领域只测试了 5 个句子，数值仅用于说明趋势。

## 常见问题

- **打印 token 时看到 `éħĴåºĹ` 这样的乱码？** 这是字节级 BPE 的内部表示，属于正常现象。用 `tokenizer.decode([id])` 查看可读文本。
- **单个 token 解码后显示 `�`？** 该 token 只包含某个汉字的部分字节，与相邻 token 一起解码即可还原。
- **词表没有达到设定的大小？** 语料太少，满足 `min_frequency` 的组合已经用完。请增加语料，或降低 `min_frequency`。
- **内置语料的压缩率不理想？** 内置语料只有 60 句，仅用于演示流程，不代表实际效果。
