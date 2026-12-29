# 进化路线图 🗺️

<div align="center">

**从 Transformers 纯文本教程，到完整的 Hugging Face 生态实战指南**

[项目概览](#-项目概览) • [版本对照](#-版本基线与最新官方文档对照) • [现有章节](#-第一部分现有章节盘点与升级计划) • [新增章节](#-第二部分新增章节规划) • [执行计划](#-第三部分执行阶段与检查清单)

[← 返回 README](./README.md)

</div>

---

## 🎯 项目概览

本仓库最初是一套基于 **Transformers v4.42**（2024 年）的纯文本教程，`01`–`33` 章覆盖基础 API、NLP 任务、PEFT、量化训练和分布式训练。这些内容仍是理解 Hugging Face 的扎实基础，但生态已经发生了很大变化：

- **API 变化**：Transformers 进入 v5，一批旧参数和旧 Pipeline 被移除
- **范式变化**：大模型开发的重心转向 Chat Template、工具调用、后训练（SFT / DPO / GRPO）与推理服务
- **范围变化**：多模态、扩散模型、Hub 协作与 Spaces 部署已成为生态的核心组成部分

本路线图的目标，是在**保留经典章节**的前提下完成两件事：

1. **升级旧章节**：让 `01`–`33` 章能在新版本上运行
2. **补齐新章节**：新增 23 个章节，覆盖 Hub、智能体、后训练、现代量化、多模态、扩散模型与部署

### 图例说明

| 标记 | 含义 |
|-----|------|
| ✅ 已有 / 已完成 | 内容完整或已完成升级改造 |
| 🔧 待升级 | 初始盘点时标记需适配新版 API（详见下方 Phase 3 检查清单，现已全部完成） |
| 🔧 待修名 | 初始盘点时存在拼写错误（`30-distributed data parallel` 已完成重命名） |
| ⭐⭐⭐ | P0 核心章节，优先完成 |
| ⭐⭐ | P1 进阶章节 |
| ⭐ | 可选扩展 |

---

## 📌 版本基线与最新官方文档对照

> 最新版本号统计于 2026 年 12 月，实际以各库官方文档为准。

| 依赖库 | 当前仓库版本 | 最新官方文档 | 升级时重点关注 |
|--------|------------|------------|--------------|
| `transformers` | `4.42.4` | [`v5.27.0`](https://huggingface.co/docs/transformers) | 移除 `load_in_8bit` / `load_in_4bit` 直传参数、`Trainer` 的 `tokenizer` 参数及部分旧 Pipeline |
| `peft` | `0.11.1` | [`v0.22.0`](https://huggingface.co/docs/peft) | 新增更多微调方法，LoRA 配置项更丰富 |
| `datasets` | `2.20.0` | [`v5.2.0`](https://huggingface.co/docs/datasets) | 不再支持 Python 加载脚本（如 `load_script.py`） |
| `accelerate` | `0.32.1` | [`v1.16.0`](https://huggingface.co/docs/accelerate) | 1.x 稳定 API，支持 FSDP2 |
| `trl` | 尚未覆盖 | [`v1.21.0`](https://huggingface.co/docs/trl) | 后训练核心库，将在 `08-Post-Training (TRL)` 中引入 |

**环境建议**：最新版 `transformers` 要求 Python 3.11 及以上。请为旧章节和新章节**分别创建虚拟环境**，旧章节使用 [`requirements.txt`](./requirements.txt)，避免版本冲突。

---

## 📚 第一部分：现有章节盘点与升级计划

共 34 个章节：主线 33 章（`01`–`33`），外加 `Others/01-hyp_tune`。

### 🧩 通用升级项

以下改动涉及多个章节，建议统一处理：

| 旧写法 | 新写法 | 涉及章节 |
|-------|-------|---------|
| `evaluation_strategy` | `eval_strategy` | 07、28、29、30、33、Others/01 |
| `Trainer(tokenizer=...)` | `Trainer(processing_class=...)` | 07–12、14–22、25–30、33、Others/01 |
| `load_in_8bit=True` / `load_in_4bit=True` | `quantization_config=BitsAndBytesConfig(...)` | 26、27 |
| `"Human: ... Assistant: "` 手动拼接 | `tokenizer.apply_chat_template()` | 16–22、25–27 |
| `D:/Pretrained_models/...` | Hub 模型 ID 或可配置路径 | 24–27 |
| `/gemini/code/...` | Hub 模型 ID 或命令行参数 | 30–33 |

### 📁 01-Getting Started（基础入门）

| 章节目录 | 内容 | 状态 | 升级说明 |
|---------|------|------|---------|
| `01-introduction` | 环境配置、快速入门 | 🔧 待升级 | Gradio 示例使用的 `question-answering` Pipeline 已在 v5 中移除，需更换任务 |
| `02-pipeline` | Pipeline 高层 API | 🔧 待升级 | 替换已移除的 `question-answering` 示例，补充 `text-generation` 对话用法 |
| `03-tokenizer` | 文本预处理与编码 | 🔧 待升级 | 补充 `apply_chat_template()`，为 `37-chat_template` 做铺垫 |
| `04-model` | 模型加载与推理 | ✅ 已有 | 可补充 `dtype`、`device_map` 与注意力实现的说明 |
| `05-datasets` | 数据集加载与处理 | 🔧 待升级 | 补充 `streaming=True` 流式加载；注明 `load_script.py` 方式已被新版 `datasets` 弃用并移除 |
| `06-evaluate` | 模型评估与指标 | ✅ 已有 | 可补充大模型评测的说明，并指向 `44-llm_evaluation` |
| `07-trainer` | 训练循环封装 | 🔧 待升级 | 将已弃用的 `evaluation_strategy` 迁移为 `eval_strategy`，`Trainer` 的 `tokenizer` 参数改为 `processing_class` |

### 🎯 02-NLP Tasks（实战任务）

| 章节目录 | 内容 | 状态 | 升级说明 |
|---------|------|------|---------|
| `08-transformers_solution` | 解决方案总览 | 🔧 待升级 | `Trainer` 的 `tokenizer` 参数改为 `processing_class` |
| `09-token_classification` | 命名实体识别（NER） | 🔧 待升级 | 同上 |
| `10-question_answering` | 机器阅读理解（含滑动窗口） | 🔧 待升级 | 同上；`question-answering` Pipeline 已移除，需改为手动解码答案 |
| `11-multiple_choice` | 多项选择（C3 数据集） | 🔧 待升级 | `Trainer` 的 `tokenizer` 参数改为 `processing_class` |
| `12-sentence_similarity` | 文本相似度匹配 | 🔧 待升级 | 同上；可补充 `sentence-transformers` 对比 |
| `13-retrieval_chatbot` | 检索式对话（FAQ） | ✅ 已有 | 可补充新一代向量模型，并延伸到 RAG |
| `14-language_model` | 因果/掩码语言模型 | 🔧 待升级 | `Trainer` 的 `tokenizer` 参数改为 `processing_class` |
| `15-text_summarization` | 文本摘要（T5/GLM） | 🔧 待升级 | 同上；`text2text-generation` Pipeline 已移除，需改用 `model.generate()` |
| `16-generative_chatbot` | 生成式对话（Alpaca 格式） | 🔧 待升级 | 用标准 Chat Template 替换手动字符串拼接 |

### ⚡ 03-PEFT（参数高效微调）

| 章节目录 | 内容 | 状态 | 升级说明 |
|---------|------|------|---------|
| `17-bitfit` | 仅微调偏置项 | 🔧 待升级 | 适配 Chat Template 与 `processing_class` |
| `18-prompt_tuning` | 软提示学习 | 🔧 待升级 | 同上 |
| `19-p_tuning` | 连续提示优化 | 🔧 待升级 | 同上 |
| `20-prefix_tuning` | 前缀调优 | 🔧 待升级 | 同上；需验证与新版 KV Cache 的兼容性 |
| `21-lora` | 低秩适配（推荐） | 🔧 待升级 | 同上；可补充 `target_modules="all-linear"` 与 DoRA |
| `22-ia3` | 激活值缩放 | 🔧 待升级 | 适配 Chat Template 与 `processing_class` |
| `23-peft` | 多适配器管理 | ✅ 已有 | 可补充适配器合并与 `push_to_hub` 示例 |

### 🔬 04-Kbit Training（量化训练）

| 章节目录 | 内容 | 状态 | 升级说明 |
|---------|------|------|---------|
| `24-llm_download` | 大模型下载与加载 | 🔧 待升级 | 移除硬编码的 Windows 路径 `D:/Pretrained_models/...`；在现有 ModelScope 示例之外，补充 `huggingface_hub` 下载示例 |
| `25-16bits_training` | FP16 半精度训练 | 🔧 待升级 | 移除硬编码的 Windows 路径，补充 `huggingface_hub` 下载示例 |
| `26-8bits_training` | INT8 量化训练 | 🔧 待升级 | 将直传的 `load_in_8bit` 迁移到 `BitsAndBytesConfig`；移除硬编码路径 |
| `27-4bits_training` | QLoRA 4-bit 训练 | 🔧 待升级 | 将直传的 `load_in_4bit` 及 `bnb_4bit_*` 参数迁移到 `BitsAndBytesConfig`；移除硬编码路径 |

### 🚄 05-Distributed Training（分布式训练）

| 章节目录 | 内容 | 状态 | 升级说明 |
|---------|------|------|---------|
| `28-remote ssh` | 远程训练与 DP | 🔧 待升级 | `evaluation_strategy` 改为 `eval_strategy`，`Trainer` 的 `tokenizer` 参数改为 `processing_class` |
| `29-data parallel` | 数据并行 | 🔧 待升级 | 同上；注明 DP 仅作教学用途，实际训练推荐 DDP |
| `30-distributed data parrallel` | 分布式数据并行 | 🔧 待修名 | 目录名拼写错误：`parrallel` → `parallel`；移除 `/gemini/code/model` 路径，并迁移 `eval_strategy` 与 `processing_class` |
| `31-accelerate ddp` | Accelerate 封装 | 🔧 待升级 | 移除硬编码的 `/gemini/code/model` 路径 |
| `32-accelerate advanced` | Accelerate 高级配置 | 🔧 待升级 | 移除硬编码的模型路径与断点路径 |
| `33-accelerate_deepspeed` | ZeRO-2/3 优化 | 🔧 待升级 | 移除硬编码的 `/gemini/code/model` 路径；迁移 `eval_strategy` 与 `processing_class` |

### 🔧 Others（补充技能）

| 章节目录 | 内容 | 状态 | 升级说明 |
|---------|------|------|---------|
| `01-hyp_tune` | Optuna 超参数搜索 | 🔧 待升级 | 迁移 `eval_strategy` 与 `processing_class`；从搜索空间中移除 v5 已不支持的 `adamw_hf` 优化器 |

---

## 🚀 第二部分：新增章节规划

共 23 个新章节：P0 核心 12 个、P1 进阶 8 个、可选扩展 3 个。

> 硬件建议按小参数量模型（约 0.5B–4B）估算，实际需求取决于模型大小、精度与批大小。

### 🌐 06-Hub & Foundation Plus（Hub 与基础进阶）

| 章节目录 | 内容说明 | 核心库 | 优先级 | 硬件建议 |
|---------|---------|-------|-------|---------|
| `34-huggingface_hub` | 学会使用 Hub：登录、用 `hf_hub_download` / `snapshot_download` 下载、用 `push_to_hub` 上传，编写 Model Card，管理仓库与版本 | `huggingface_hub`、`cli` | ⭐⭐⭐ | CPU |
| `35-custom_tokenizer` | 用自己的语料，从零训练 BPE / WordPiece 分词器 | `tokenizers` | ⭐⭐ | CPU |
| `36-trainer_advanced` | 定制训练流程：继承 `Trainer` 自定义 `compute_loss`、编写 `TrainerCallback`、轻量级实验追踪 | `transformers`、`trackio` | ⭐⭐ | GPU 8GB+ |

### 🤖 07-LLM Generation & Agents（大模型生成与智能体）

| 章节目录 | 内容说明 | 核心库 | 优先级 | 硬件建议 |
|---------|---------|-------|-------|---------|
| `37-chat_template` | 弄懂对话模型的输入格式：`apply_chat_template`、自定义 Jinja 模板、多模态对话模板 | `transformers` | ⭐⭐⭐ | CPU |
| `38-generation_and_streaming` | 控制模型怎么“说话”：采样、束搜索、重复惩罚、辅助/投机解码，并用 `TextIteratorStreamer` 逐字输出 | `transformers` | ⭐⭐⭐ | GPU 8GB+ |
| `39-inference_optimization` | 让推理更快更省显存：KV Cache 策略、FlashAttention / SDPA、`torch.compile`、Hub `kernels` | `transformers`、`kernels` | ⭐⭐ | GPU 16GB+ |
| `40-tool_use_and_agents` | 让模型会用工具：Function Calling / Tool Use、推理过程与响应解析，用 `smolagents` 搭建实用智能体 | `transformers`、`smolagents` | ⭐⭐⭐ | GPU 8GB+，或调用推理 API |

### 🎓 08-Post-Training (TRL)（后训练）

| 章节目录 | 内容说明 | 核心库 | 优先级 | 硬件建议 |
|---------|---------|-------|-------|---------|
| `41-trl_sft` | 现代监督微调：使用 `SFTTrainer`，掌握序列打包（Packing）与长上下文训练 | `trl`、`peft` | ⭐⭐⭐ | GPU 16GB+ |
| `42-trl_dpo_orpo` | 让回答更符合人类偏好：DPO / ORPO 偏好对齐 | `trl` | ⭐⭐⭐ | GPU 16GB+ |
| `43-trl_grpo` | 用强化学习训练推理能力：GRPO 与自定义奖励函数 | `trl` | ⭐⭐⭐ | GPU 24GB+ |
| `44-llm_evaluation` | 给大模型“考试”：自动化基准评测 | `lighteval` | ⭐⭐ | GPU 16GB+ |

> 📎 ORPO 目前位于 TRL 的实验性（Experimental）模块，接口可能变动，编写时请固定 `trl` 版本。

### 🔬 09-Modern Quantization & Scaling（现代量化与扩展）

| 章节目录 | 内容说明 | 核心库 | 优先级 | 硬件建议 |
|---------|---------|-------|-------|---------|
| `45-modern_quantization` | 对比主流量化方案：AWQ、GPTQ、GGUF、FP8、torchao 的量化、加载与保存 | `transformers`、`torchao` | ⭐⭐⭐ | GPU 16GB+（FP8 需硬件支持） |
| `46-fsdp2_and_parallelism` | 突破单卡限制：FSDP2 分布式训练，以及多卡推理（`device_map="auto"`、张量并行） | `accelerate`、`transformers` | ⭐⭐ | 2 张及以上 GPU |

### 🎨 10-Multimodal & Diffusers（多模态与扩散模型）

| 章节目录 | 内容说明 | 核心库 | 优先级 | 硬件建议 |
|---------|---------|-------|-------|---------|
| `47-vision_and_audio` | 让模型能看会听：`AutoProcessor`、图像分类/目标检测、Whisper 语音识别、语音合成（TTS） | `transformers`、`timm` | ⭐⭐⭐ | GPU 8GB+ |
| `48-vlm_multimodal` | 视觉语言模型：图文对话（`image-text-to-text`）、文档理解，以及 LoRA 微调 | `transformers`、`peft` | ⭐⭐⭐ | GPU 16GB+ |
| `49-diffusers_basics` | 用扩散模型画图：文生图、图生图推理 | `diffusers` | ⭐⭐ | GPU 12GB+ |
| `50-diffusers_lora` | 训练专属画风：风格/主体 LoRA 微调 | `diffusers`、`peft` | ⭐⭐ | GPU 16GB+ |

### 🚢 11-Deployment & Spaces（部署与应用）

| 章节目录 | 内容说明 | 核心库 | 优先级 | 硬件建议 |
|---------|---------|-------|-------|---------|
| `51-hf_spaces` | 把作品分享给所有人：将 Gradio 应用部署到公开的 HF Spaces（含 MCP Spaces） | `gradio`、`huggingface_hub` | ⭐⭐⭐ | CPU |
| `52-inference_api` | 没有显卡也能用大模型：通过 `InferenceClient` 调用 Inference Providers / Endpoints 上的开源模型 | `huggingface_hub` | ⭐⭐⭐ | CPU（需联网与 HF Token） |
| `53-serving_and_vllm` | 搭建自己的模型服务：用 `transformers serve` / vLLM / TGI / TEI 提供兼容 OpenAI 的接口 | `transformers`、`vllm` | ⭐⭐ | GPU 16GB+（推荐 Linux） |
| `54-transformers_js` | 无需后端，直接在浏览器里运行模型 | `transformers.js` | ⭐ | CPU（支持 WebGPU 的浏览器更佳） |

> 📎 TGI 已进入维护模式，官方推荐 vLLM、SGLang 等引擎。`53` 章以 `transformers serve` 与 vLLM 为主，TGI 仅作了解。

### 🔧 Others（可选扩展）

| 章节目录 | 内容说明 | 核心库 | 优先级 | 硬件建议 |
|---------|---------|-------|-------|---------|
| `02-autotrain` | 不写代码也能微调：AutoTrain 零代码训练 | `autotrain` | ⭐ | GPU 16GB+ 或云端 |
| `03-lerobot_intro` | 开源机器人与具身智能入门 | `lerobot` | ⭐ | GPU 8GB+（可用仿真环境，无需真机） |

> 📎 AutoTrain 官方已停止维护。`02-autotrain` 动工前需重新评估，可考虑改为介绍 TRL 命令行工具。

---

## ✅ 第三部分：执行阶段与检查清单

### 🧱 Phase 0：工程基础

- [x] 编写 `ROADMAP.md`，明确升级方向
- [x] 新增 `requirements.txt`，统一依赖版本
- [x] 新增 `.gitignore`，排除缓存与训练产物
- [x] 新增 `LICENSE`（Apache 2.0）
- [x] 完善 `README.md`：修正仓库链接、文件名与统计数据

### 🌟 Phase 1：P0 核心章节（12 个 ⭐⭐⭐）

**Hub 与生成**

- [x] `34-huggingface_hub`：Hub 下载、上传与版本管理
- [x] `37-chat_template`：对话模板
- [x] `38-generation_and_streaming`：解码策略与流式输出
- [x] `40-tool_use_and_agents`：工具调用与智能体

**后训练与量化**

- [x] `41-trl_sft`：监督微调
- [x] `42-trl_dpo_orpo`：偏好对齐
- [x] `43-trl_grpo`：强化学习推理训练
- [x] `45-modern_quantization`：现代量化方案

**多模态与部署**

- [x] `47-vision_and_audio`：视觉与语音
- [x] `48-vlm_multimodal`：视觉语言模型
- [x] `51-hf_spaces`：Spaces 部署
- [x] `52-inference_api`：推理 API

### 📈 Phase 2：P1 进阶章节（8 个 ⭐⭐）

- [x] `35-custom_tokenizer`：训练自定义分词器
- [x] `36-trainer_advanced`：Trainer 高级定制
- [x] `39-inference_optimization`：推理优化
- [x] `44-llm_evaluation`：大模型评测
- [x] `46-fsdp2_and_parallelism`：FSDP2 与多卡并行
- [x] `49-diffusers_basics`：扩散模型推理
- [x] `50-diffusers_lora`：扩散模型 LoRA 微调
- [x] `53-serving_and_vllm`：模型服务化

### 🔄 Phase 3：旧章节升级与可选扩展

**旧章节升级**

- [x] `03-tokenizer`：补充 `apply_chat_template()`
- [x] `05-datasets`：补充 `streaming=True`，注明 `load_script.py` 已弃用
- [x] 07、28–30、33、Others/01：`evaluation_strategy` → `eval_strategy`
- [x] 07–12、14–22、25–30、33、Others/01：`Trainer` 的 `tokenizer` 参数 → `processing_class`
- [x] `01`、`02`、`10`、`15`：替换 v5 中已移除的 Pipeline
- [x] 16–22、25–27：手动拼接提示词 → Chat Template
- [x] 24–27：移除 `D:/Pretrained_models/...`，补充 `huggingface_hub` 下载示例
- [x] 26、27：量化参数迁移到 `BitsAndBytesConfig`
- [x] 30–33：移除 `/gemini/code/...` 硬编码路径
- [x] `30-distributed data parrallel`：目录重命名为 `30-distributed data parallel`

**可选扩展（3 个 ⭐）**

- [x] `54-transformers_js`：浏览器端推理
- [x] `Others/02-autotrain`：零代码/低代码微调（AutoTrain 停更说明与 TRL CLI 迁移指南）
- [x] `Others/03-lerobot_intro`：机器人入门

---

## 🤝 参与共建

欢迎认领任意未完成的章节！

1. 在 [Issue](https://github.com/williamxiewz/learn-huggingface/issues) 中说明想要认领的章节编号
2. 按照规划的目录名创建章节，文档与注释统一使用简体中文
3. 在 Notebook 开头注明依赖版本与硬件要求，避免硬编码本地路径
4. 提交 Pull Request，并勾选本文件中对应的条目

更多说明请参考 [README 贡献指南](./README.md#-贡献指南)。
