# 47 视觉与语音

前面的章节都在处理文本，本章让模型“能看会听”：图像分类、目标检测、图文匹配、语音识别和语音合成。

好消息是，流程和文本任务几乎一样：**预处理 → 模型 → 后处理**。主要的变化是把 `Tokenizer` 换成了图像或音频的预处理器。

## 学习目标

- 说清 `AutoTokenizer`、`AutoImageProcessor`、`AutoFeatureExtractor`、`AutoProcessor` 的分工
- 用 ViT 完成图像分类，并通过 `timm` 和 `AutoBackbone` 使用更多视觉模型
- 用 DETR 检测物体，并用 `PIL.ImageDraw` 画出检测框
- 用 CLIP 完成零样本分类，理解图文匹配的原理
- 用 Whisper 转写中文语音，并输出时间戳
- 把文字合成为语音，保存为 `.wav` 文件
- 用 `datasets.Image` 和 `datasets.Audio` 准备微调数据

## 文本、视觉、音频对照

| 对比项 | 文本 | 视觉 | 音频 |
|---|---|---|---|
| 原始输入 | 字符串 | 像素（高 × 宽 × 3） | 波形（一维数组）+ 采样率 |
| 预处理器 | `AutoTokenizer` | `AutoImageProcessor` | `AutoFeatureExtractor` |
| 主要操作 | 切分、转为 id、填充 | 缩放、归一化 | 填充或截断、归一化、提取频谱 |
| 模型输入 | `input_ids` | `pixel_values` | `input_features`（频谱）或 `input_values`（波形） |
| 典型模型类 | `AutoModelForSequenceClassification` | `AutoModelForImageClassification`、`AutoModelForObjectDetection` | `AutoModelForSpeechSeq2Seq`、`AutoModelForTextToWaveform` |
| `datasets` 类型 | `Value("string")` | `Image()` | `Audio(sampling_rate=16000)` |
| 最常见的错误 | 分词器与模型不匹配 | 忘记转成 RGB | 采样率不匹配 |

**`AutoProcessor` 是统一入口**：模型需要多种预处理时，它会把它们组合起来。例如 CLIP 是“图像处理器 + 分词器”，Whisper 是“特征提取器 + 分词器”。

## 推荐模型

| 任务 | 模型 | 下载量 | pipeline 任务名 | 说明 |
|---|---|---|---|---|
| 图像分类 | `google/vit-base-patch16-224` | 约 350 MB | `image-classification` | ImageNet 1000 类 |
| 图像分类 | `timm/mobilenetv3_small_100.lamb_in1k` | 约 10 MB | `image-classification` | 非常轻量，需要 `timm` |
| 目标检测 | `facebook/detr-resnet-50` | 约 170 MB | `object-detection` | COCO 常见物体，需要 `timm` |
| 零样本检测 | `google/owlvit-base-patch32` | 约 600 MB | `zero-shot-object-detection` | 用文字指定要找的物体（可选） |
| 零样本分类 | `openai/clip-vit-base-patch32` | 约 600 MB | `zero-shot-image-classification` | 建议使用英文标签 |
| 语音识别 | `openai/whisper-small` | 约 1 GB | `automatic-speech-recognition` | 支持中文；可换成更小的 `openai/whisper-tiny` |
| 语音合成 | `facebook/mms-tts-eng` | 约 150 MB | `text-to-audio` | 英文，速度快，**仅限非商业用途** |
| 语音合成 | `microsoft/speecht5_tts` | 约 600 MB | `text-to-audio` | 英文，需要提供说话人向量 |
| 语音合成 | `suno/bark-small` | 约 1.7 GB | `text-to-audio` | 支持中文，速度较慢 |

下载量为近似值。用于正式项目前，请在模型页面确认许可证。

## 环境准备

**硬件**：建议使用 8 GB 以上显存的 GPU。CPU 和 Apple Silicon 也能运行，只是速度较慢。

> 本章使用 `transformers` v5 的接口，与根目录 `requirements.txt` 的 4.42.4 环境不兼容，请新建虚拟环境。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows：.venv\Scripts\activate

pip install -U torch torchvision  # NVIDIA 用户请先到 PyTorch 官网选择对应的安装命令
pip install -U transformers datasets timm Pillow scipy soundfile
pip install -U pandas jupyter     # 运行 Notebook

# 可选：用 datasets.Audio 解码音频
pip install -U "datasets[audio]"
```

系统依赖：

| 依赖 | 用途 | 是否必需 |
|---|---|---|
| `Pillow` | 读写图片、画检测框 | 必需，建议 10.1 及以上 |
| `soundfile` | 读取 WAV、FLAC、OGG、MP3 | 必需，常见平台的安装包已自带底层库 |
| `ffmpeg` | 直接把音频**文件路径**传给 ASR pipeline；为 `torchcodec` 提供解码能力 | 可选 |

安装 `ffmpeg`：macOS 用 `brew install ffmpeg`，Ubuntu 用 `sudo apt install ffmpeg`。本章先用 `soundfile` 把音频读成数组，再交给模型，因此主流程不需要 `ffmpeg`。

国内网络可以在运行前设置镜像：`export HF_ENDPOINT=https://hf-mirror.com`。

**验证范围**：本章依据 `transformers` 5.27.1 和 `datasets` 5.2.0 的源码核对了主要接口，但 Notebook 和脚本**尚未实际运行**。建议先执行下面的离线自检。

## 文件说明

| 文件 | 说明 |
|---|---|
| [`vision_and_audio.ipynb`](./vision_and_audio.ipynb) | 主教程，按 Step1–Step7 讲解 |
| [`multimodal_io_demo.py`](./multimodal_io_demo.py) | 命令行脚本：离线自检、图像分类、零样本分类、语音识别 |

生成的图片和音频保存在 `outputs/` 目录，该目录已被 Git 忽略。

## 快速开始

以下命令都在本章目录中运行。

```bash
# 1. 离线自检：不联网、不下载模型，只需要 CPU
python multimodal_io_demo.py --mode offline-check

# 2. 图像分类
python multimodal_io_demo.py --mode image-cls --input cat.jpg

# 3. 零样本分类：自己指定候选描述
python multimodal_io_demo.py --mode zero-shot --input cat.jpg --labels "a photo of a cat" "a photo of a dog"

# 4. 中文语音识别
python multimodal_io_demo.py --mode asr --input speech.wav --language chinese --timestamps
```

请把 `cat.jpg` 和 `speech.wav` 换成自己的文件。不传 `--input` 时，脚本会使用合成的几何图形或正弦波。它们只适合检查流程：ViT 没有学过“红色圆形”这样的类别，正弦波里也没有人声。

没有中文录音时，macOS 用户可以用系统自带的语音合成：

```bash
say -v Tingting -o speech.wav --data-format=LEI16@16000 "今天天气真不错，我们一起去公园散步吧。"
```

如果提示找不到该声音，请用 `say -v '?' | grep zh_CN` 查看可用的中文声音。

## 旧写法与新写法

| 旧写法 | 新写法 |
|---|---|
| `torch_dtype=torch.float16` | `dtype=torch.float16` |
| `ViTFeatureExtractor` 等图像特征提取器 | `AutoImageProcessor` |
| `AutoImageProcessor.from_pretrained(..., use_fast=True)` | `backend="torchvision"`（已安装 `torchvision` 时默认使用） |
| `clip.get_image_features(...)` 直接得到张量 | 返回输出对象，向量在 `.pooler_output` 中 |
| Whisper 的 `forced_decoder_ids` | `generate(language="chinese", task="transcribe")` |
| `datasets.Audio` 用 `soundfile` / `librosa` 解码 | 用 `torchcodec` 解码，仍支持 `audio["array"]` |

## 常见问题

**Whisper 的中文结果是繁体，或没有标点**

可以用一句带标点的简体中文作为提示，写法见 Notebook 的 Step5。也可以用 OpenCC 等工具转换。

**没有人说话，Whisper 却输出了文字**

这是 Whisper 的“幻觉”，在静音、噪声和纯音乐上很常见。处理长录音时，建议先用语音活动检测（VAD）去掉无声片段。

**识别结果完全不对**

先检查采样率。直接传入 NumPy 数组时，pipeline 会认为它已经是 16 kHz，不做检查。请使用 `{"raw": audio, "sampling_rate": sr}` 的形式。

**提示 `ffmpeg was not found`**

把文件路径直接传给 ASR pipeline 时需要 `ffmpeg`。可以安装它，或像本章这样先读成数组。

**读取 `datasets.Audio` 列时报错**

请安装 `datasets[audio]`。如果提示 `torchcodec` 加载失败，通常是没有安装 FFmpeg，或 `torchcodec` 与 `torch` 的版本不匹配。

**检测框上的中文显示为方块**

Pillow 的默认字体不支持中文。请用 `ImageFont.truetype("中文字体路径", 14)` 加载中文字体。

**显存不足**

每次只加载一个模型，或换成 `openai/whisper-tiny` 等更小的模型。

## 参考资料

- [图像处理器](https://huggingface.co/docs/transformers/main_classes/image_processor)
- [图像分类](https://huggingface.co/docs/transformers/tasks/image_classification)
- [目标检测](https://huggingface.co/docs/transformers/tasks/object_detection)
- [CLIP](https://huggingface.co/docs/transformers/model_doc/clip)
- [Whisper](https://huggingface.co/docs/transformers/model_doc/whisper)
- [语音合成](https://huggingface.co/docs/transformers/tasks/text-to-speech)
- [timm 文档](https://huggingface.co/docs/timm)
- [datasets：处理图像](https://huggingface.co/docs/datasets/image_process)与[处理音频](https://huggingface.co/docs/datasets/audio_process)
