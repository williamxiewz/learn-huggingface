# LeRobot 入门：开源机器人与具身智能

写给熟悉 NLP 和大模型的开发者：不需要真实的机器人，就能理解机器人数据集、动作分块与视觉语言动作模型。

## 学习目标

- 把语言模型中的概念对应到机器人策略
- 说清 LeRobotDataset 的组成，并查看 `lerobot/pusht` 中的观测与动作
- 理解归一化统计量的作用，以及为什么推理时必须使用同一份
- 解释动作分块如何改善单步行为克隆，并用离线实验观察效果
- 用 `lerobot-train` 和 `lerobot-eval` 在仿真环境中训练和评估
- 了解 ACT、Diffusion Policy、SmolVLA 和 Pi0 的区别
- 了解从遥操作、录制数据到真机评估的完整流程

## 概念对照

| 语言模型 / VLM | LeRobot | 主要区别 |
|------|------|------|
| 提示词与图片 | 观测 `observation.*` | 每执行一次动作，观测都会改变 |
| 输出 token | 动作 `action` | 通常是连续数值，不是离散词表 |
| 一段对话 | 一个回合 `episode` | 按固定帧率记录，每帧都有时间戳 |
| SFT | 行为克隆 | 都是模仿示范的监督学习 |
| Tokenizer / Processor | 预处理与后处理 | 核心工作是归一化与还原 |
| 一次生成多个 token | 动作分块 | 一次预测未来 `K` 步动作 |
| VLM | VLA | 在 VLM 的基础上增加动作输出 |
| 基准测试得分 | 任务成功率 | 必须在仿真或真机中实际执行 |
| `datasets`、`transformers` 与 Hub | `LeRobotDataset`、策略与 Hub | 同样通过 `repo_id` 下载和分享 |

## 策略选择

| 策略 | 核心思路 | 语言指令 | 适合场景 |
|------|------|------|------|
| **ACT** | Transformer + CVAE，一次输出整个动作块 | 不支持 | 单一任务，训练和推理都较快，**真机入门首选** |
| **Diffusion Policy** | 从噪声逐步去噪，得到动作序列 | 不支持 | 示范中有多种正确走法，例如 PushT |
| **VQ-BeT** | 把动作离散成编码，再用 Transformer 预测 | 不支持 | 想了解“动作 token 化”的思路 |
| **TD-MPC** | 学习环境模型，再规划动作，属于强化学习 | 不支持 | 有奖励信号的仿真任务 |
| **SmolVLA** | SmolVLM + 流匹配动作专家，约 4.5 亿参数 | 支持 | 用消费级显卡微调 VLA |
| **Pi0** | PaliGemma + 流匹配动作专家，约 33 亿参数 | 支持 | 多任务、泛化要求高，显存充足 |

各版本支持的策略不同，请以官方文档为准。商用前，请在模型页面查看许可证。

## 数据集结构

```text
meta/info.json                                       帧率、字段类型、文件路径模板
meta/stats.json                                      min、max、mean、std 等统计量
meta/tasks.parquet                                   任务的文字描述
meta/episodes/...                                    每个回合的长度与位置
data/chunk-000/file-000.parquet                      状态、动作与时间戳，每行一帧
videos/observation.image/chunk-000/file-000.mp4      相机画面
```

以上是 v3.0 格式，多个回合共用一个文件。`lerobot/pusht` 中的主要字段：

| 字段 | 形状 | 含义 |
|------|------|------|
| `observation.image` | (3, 96, 96) | 俯视画面，读取后的数值范围是 0 到 1 |
| `observation.state` | (2,) | 推杆的当前位置，单位是像素 |
| `action` | (2,) | 推杆的**目标位置**，不是移动量 |
| `episode_index` | 标量 | 第几个回合 |
| `frame_index` | 标量 | 在当前回合中是第几帧 |
| `timestamp` | 标量 | 距离回合开始的秒数 |

## 环境准备

**硬件**：

| 任务 | 建议 |
|------|------|
| 离线脚本、Notebook 的 Step1–Step3 | 任意 CPU |
| 训练 ACT、Diffusion Policy | 8 GB 及以上显存；Apple Silicon 可以尝试，但较慢 |
| 微调 SmolVLA | 建议 16 GB 及以上显存，不足时减小批次 |

表中数值是粗略估计，实际占用与批次大小、图片尺寸和相机数量有关。

**软件**：本章内容面向 LeRobot v0.7 及以上版本，建议使用 Python 3.12 及以上。`action_chunking_demo.py` 只需要 Python 3.10 及以上，不依赖任何第三方库。

> ⚠️ 请为本章单独创建虚拟环境。仓库根目录的 `requirements.txt` 面向旧章节，与 LeRobot 的依赖不兼容。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows：.venv\Scripts\activate

pip install -U "lerobot[pusht]" matplotlib
pip install jupyter              # 使用 VS Code 等自带环境时无需安装

pip install -U "lerobot[smolvla]"  # 可选：微调 SmolVLA
pip install -U "lerobot[aloha]"    # 可选：ALOHA 仿真环境，依赖 MuJoCo
```

LeRobot 把许多依赖拆成了可选项。如果训练时提示缺少某个库，请按照报错信息安装，或查看[官方安装说明](https://huggingface.co/docs/lerobot/installation)。

LeRobot 更新较快，运行前请先确认命令和参数：

```bash
lerobot-train --help
lerobot-eval --help
lerobot --help                   # 仅适用于提供统一入口的版本
```

Notebook 的 Step4 会列出当前环境中的全部 LeRobot 命令。

## 文件说明

| 文件 | 说明 |
|------|------|
| [`lerobot_intro.ipynb`](./lerobot_intro.ipynb) | 主教程，按 Step1–Step6 讲解。无法使用 LeRobot 时，自动改用离线数据 |
| [`action_chunking_demo.py`](./action_chunking_demo.py) | 离线演示：数据集结构、归一化、动作块与闭环评估，只用标准库 |

生成的数据和训练结果位于 `outputs/` 目录，该目录已被 Git 忽略。

## 快速开始

### 离线演示

```bash
# 生成示范数据，查看结构，再比较单步预测与动作分块
python action_chunking_demo.py

# 只看数据集结构、归一化和动作块
python action_chunking_demo.py --mode dataset

# 预测 16 步，只执行前 8 步
python action_chunking_demo.py --mode rollout --chunk-size 16 --n-action-steps 8

# 比较不同的动作块长度
python action_chunking_demo.py --mode sweep
```

完整参数见 `python action_chunking_demo.py --help`。

> 离线演示使用最近邻检索代替神经网络，任务也是为讲解原理而设计的。它的成功率不代表 ACT 或 Diffusion Policy 的真实表现。

### 训练与仿真评估

```bash
lerobot-train \
  --policy.type=diffusion \
  --policy.push_to_hub=false \
  --dataset.repo_id=lerobot/pusht \
  --env.type=pusht \
  --batch_size=64 \
  --steps=100000 \
  --output_dir=outputs/train/diffusion_pusht \
  --wandb.enable=false

lerobot-eval \
  --policy.path=outputs/train/diffusion_pusht/checkpoints/last/pretrained_model \
  --env.type=pusht \
  --eval.n_episodes=50 \
  --eval.batch_size=10 \
  --output_dir=outputs/eval/diffusion_pusht
```

正式训练之前，建议先加上 `--steps=20 --batch_size=8`，并换一个输出目录，检查流程是否正常。

## 为什么要预测一段动作

| 问题 | 单步行为克隆 | 动作分块 |
|------|------|------|
| 误差累积 | 每一步都要决策，偏差有更多机会累积 | 决策次数减少到约 `1/K` |
| 示范中的停顿 | 只看当前帧，分不清该等待还是出发 | 动作块覆盖停顿之后的动作 |
| 多种正确走法 | 取平均会得到错误的动作 | **仅靠分块不够**，还需要 CVAE、扩散或流匹配 |

`K` 并不是越大越好：预测得越远越困难，执行期间也无法对变化作出反应。常见做法是预测较长的动作块，只执行前一部分，然后重新预测。

## 走向真实机器人

```mermaid
flowchart LR
    A["遥操作"] --> B["录制数据集"]
    B --> C["上传到 Hub"]
    C --> D["训练策略"]
    D --> E["真机评估"]
    E -->|"补录失败场景"| B
```

LeRobot 支持 SO-100、SO-101、Koch 和 ALOHA 等开源机械臂。新手建议从 SO-101 开始，它成本较低，社区资料也最多。具体命令、录制建议和安全事项见 Notebook 的 Step6。

## 常见问题

**`LeRobotDataset` 导入失败**

较早的教程使用 `lerobot.common.datasets`，这个路径已经移除。请使用 `lerobot.datasets`，Notebook 中的 `import_lerobot_dataset()` 兼容两种新写法。

**读取视频时报错**

通常是视频解码库 `torchcodec` 或 FFmpeg 没有正确安装，请参考官方安装说明。

**提示数据集格式版本不兼容**

数据集可能仍是旧的 v2.1 格式。报错信息中会给出转换命令，也可以换用已经转换好的版本。

**提示输出目录已经存在**

LeRobot 默认不会覆盖已有的训练结果。请更换 `--output_dir`，或参考 `--resume` 参数继续训练。

**训练损失很低，但成功率也很低**

损失只衡量与示范动作的差距。请观看评估视频，再检查动作块长度、归一化统计量，以及示范是否覆盖了失败的场景。

**离线演示的合成数据能用 `LeRobotDataset` 加载吗**

不能。它只模仿目录结构，表格使用 JSONL，也没有视频。

## 参考资料

- [LeRobot 官方文档](https://huggingface.co/docs/lerobot)
- [LeRobot GitHub 仓库](https://github.com/huggingface/lerobot)
- [`lerobot/pusht` 数据集](https://huggingface.co/datasets/lerobot/pusht)
- [ACT 论文](https://arxiv.org/abs/2304.13705)
- [Diffusion Policy 论文](https://arxiv.org/abs/2303.04137)
- [SmolVLA 论文](https://arxiv.org/abs/2506.01844)
- [视觉语言模型：第 48 章](../../10-Multimodal%20&%20Diffusers/48-vlm_multimodal/README.md)
- [扩散模型：第 49 章](../../10-Multimodal%20&%20Diffusers/49-diffusers_basics/README.md)
