# 36 Trainer 高级定制

第 07 章介绍了 `Trainer` 的标准用法。本章以**不平衡的中文情感分类**（好评:差评 = 10:1）为例，学习如何定制训练流程，并用 `trackio` 记录和对比实验。

## 学习目标

学完本章，你将能够：

- 继承 `Trainer`，重写 `compute_loss`，实现类别加权交叉熵和 Focal Loss
- 理解 `num_items_in_batch` 的作用，避免梯度累积时损失被放大
- 重写 `create_optimizer`，为预训练主干和分类头设置不同的学习率
- 编写 `TrainerCallback`，通过 `TrainerState` 读取进度，通过 `TrainerControl` 控制训练
- 搭配 `EarlyStoppingCallback` 提前停止训练
- 用 `trackio` 在本机记录、查看和对比实验

## 文件说明

| 文件 | 内容 |
|---|---|
| `trainer_advanced.ipynb` | 主教程，Step1–Step7 逐步讲解，并对比普通损失与加权损失 |
| `custom_trainer_demo.py` | 可独立运行的完整脚本，支持命令行参数 |

## 环境准备

本章使用 `transformers` v5 的接口，与仓库根目录 `requirements.txt` 的 4.42.4 环境不兼容，**请新建虚拟环境**。

```bash
# 建议使用 Python 3.11 或更高版本
pip install -U torch transformers datasets accelerate evaluate trackio
pip install -U scikit-learn jupyter ipywidgets   # 计算 F1、召回率，以及运行 Notebook
```

NVIDIA 显卡用户请先按 [PyTorch 官网](https://pytorch.org/get-started/locally/) 的说明安装对应 CUDA 版本的 `torch`。

- **硬件**：CPU、Apple Silicon（MPS）或 8GB 显存的 GPU 均可，`Trainer` 会自动选择设备
- **模型**：`hfl/rbt3`（3 层中文 RoBERTa，约 150MB），首次运行时自动下载
- **数据**：优先使用仓库第 07 章自带的 ChnSentiCorp，找不到时从 Hub 下载，再失败则使用合成数据
- **已验证版本**：Python 3.12、`transformers` 5.27.1、`trackio` 0.47.1、`datasets` 5.2.0、`accelerate` 1.16.0、`torch` 2.16.0（MPS 与 CPU；CUDA 和多卡未实测）

## 运行脚本

```bash
python custom_trainer_demo.py                          # 默认：加权交叉熵，3 个 epoch
python custom_trainer_demo.py --max-steps 20           # 只跑 20 步，快速检查流程
python custom_trainer_demo.py --loss ce                # 普通交叉熵，作为对比基线
python custom_trainer_demo.py --loss focal --gamma 2   # Focal Loss
python custom_trainer_demo.py --target-f1 0.75         # 指标达标后提前停止
python custom_trainer_demo.py --use-trackio            # 开启实验记录
```

常用参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--epochs` | `3` | 训练轮数 |
| `--max-steps` | `-1` | 最大更新步数，大于 0 时覆盖 `--epochs` |
| `--model-name` | `hfl/rbt3` | Hub 模型名或本地目录 |
| `--use-trackio` | 关闭 | 用 Trackio 记录实验 |
| `--lr` / `--head-lr` | `3e-5` / `3e-4` | 主干 / 分类头学习率 |
| `--synthetic` | 关闭 | 使用合成数据，无需下载数据集 |
| `--cpu` | 关闭 | 强制使用 CPU |

运行 `python custom_trainer_demo.py --help` 可查看全部参数。

### 参考结果

默认参数、随机种子 42、Apple Silicon 上的单次结果，仅供参考：

| 损失 | accuracy | macro F1 | 差评精确率 | 差评召回率 |
|---|---|---|---|---|
| 普通交叉熵 | 0.925 | 0.724 | 0.65 | 0.39 |
| 加权交叉熵 | 0.903 | 0.756 | 0.48 | 0.70 |

加权后能找出更多差评，但也会误判更多好评。这是取舍，应根据业务需要选择。

## 继承 Trainer 还是编写 TrainerCallback？

判断方法：**要改变“怎么算”，就继承 `Trainer`；只是“在某个时机看一看、发个信号”，就写回调。**

| 需求 | 推荐做法 | 说明 |
|---|---|---|
| 只换损失函数 | 传入 `compute_loss_func` | 最简单，不需要子类 |
| 损失需要额外的配置或模型输出 | 继承，重写 `compute_loss` | 如 Focal Loss、知识蒸馏、多任务损失 |
| 分层学习率、自定义参数组 | 继承，重写 `create_optimizer` | 学习率调度器会自动适配各参数组 |
| 自定义采样或数据加载 | 继承，重写 `get_train_dataloader` | 如对少数类过采样 |
| 改变评估时的前向计算 | 继承，重写 `prediction_step` | |
| 记录学习率、梯度范数、耗时 | 回调 | 只读取状态，不影响训练结果 |
| 指标达标或不再提升时停止 | 回调 | 设置 `control.should_training_stop = True` |
| 在特定时机触发评估、保存或日志 | 回调 | 设置 `should_evaluate`、`should_save`、`should_log` |
| 发送通知、对接外部系统 | 回调 | 可以在不同的 `Trainer` 之间复用 |

两者可以组合使用，本章的示例就是如此。

## 实验追踪工具对比

| | Trackio | TensorBoard | Weights & Biases |
|---|---|---|---|
| 数据位置 | 默认在本机，可选同步到 HF Space | 本地日志文件 | 默认上传到云端，也支持离线和私有部署 |
| 是否需要账号 | 本机使用不需要 | 不需要 | 云端版需要 |
| 接口风格 | `init` / `log` / `finish`，与 wandb 兼容 | `SummaryWriter` | `init` / `log` / `finish` |
| 分享方式 | HF Space | 自行部署 | 网页链接与报告 |
| 适合场景 | 个人学习、小团队、HF 生态 | 本地查看曲线、计算图 | 团队协作、大规模实验管理 |
| `report_to` | `"trackio"` | `"tensorboard"` | `"wandb"` |

Trackio 的基本用法：

```python
import trackio

trackio.init(project="my-project", name="run-1", config={"lr": 3e-5})
trackio.log({"loss": 0.5})
trackio.finish()
```

```bash
trackio show --project learn-hf-trainer-advanced   # 打开本地网页面板
```

设置 `trackio_space_id="用户名/空间名"` 可以把面板托管到 Hugging Face Space，此时**实验数据会上传到 Hub**。不希望公开时，请同时设置 `hub_private_repo=True`。

## v4 到 v5 的接口变化

| 旧写法 | 新写法 |
|---|---|
| `evaluation_strategy="epoch"` | `eval_strategy="epoch"` |
| `Trainer(tokenizer=tokenizer)` | `Trainer(processing_class=tokenizer)` |
| `compute_loss(self, model, inputs, return_outputs=False)` | 增加参数 `num_items_in_batch=None` |
| `warmup_ratio=0.1` | `warmup_steps=0.1`（小于 1 时表示比例） |

## 常见问题

**1. 开启梯度累积后，损失和梯度变大了几倍？**

通常是 `compute_loss` 忽略了 `num_items_in_batch`。模型的 `forward` 支持 `**kwargs` 时，`Trainer` 会认为损失已经归一化，不再除以累积步数。正确做法是对逐条损失求和，再除以 `num_items_in_batch`。

在 `transformers` 5.27.1 上实测，原生 `Trainer` 搭配 `BertForSequenceClassification` 也有这个现象：累积 4 步时，梯度是不累积时的 4 倍。本章的 `WeightedLossTrainer` 两种情况下梯度一致。

**2. 加载 `hfl/rbt3` 时提示 `weights_only` 相关错误？**

该模型只提供旧格式的 pickle 权重，新版 PyTorch 默认拒绝加载。本章代码只对这一个模型的固定提交放行。请不要对来源不明的模型使用 `weights_only=False`，它可能执行文件中的恶意代码；建议优先选择提供 `safetensors` 权重的模型。

**3. 在回调的 `on_train_end` 中调用 `trackio.log` 报错？**

`Trainer` 内置的 Trackio 回调先于自定义回调执行，此时实验已经结束。请在 `on_log` 或 `on_evaluate` 中记录。

**4. 训练结束后又调用了 `trainer.predict()`，实验一直没有结束？**

`predict()` 和 `evaluate()` 会重新打开同一个实验，最后需要手动调用一次 `trackio.finish()`。

**5. 日志中的 `learning_rate` 为什么只有一个值？**

它只显示第一个参数组（本章中是主干）。分类头的学习率由 `EpochMonitorCallback` 记录为 `monitor/lr_head`。

## 参考资料

- [Trainer 文档](https://huggingface.co/docs/transformers/main_classes/trainer)
- [Callbacks 文档](https://huggingface.co/docs/transformers/main_classes/callback)
- [Trackio 文档](https://huggingface.co/docs/trackio)
- [Focal Loss 论文](https://arxiv.org/abs/1708.02002)
