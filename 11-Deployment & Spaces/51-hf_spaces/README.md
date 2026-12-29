# 51 部署到 Hugging Face Spaces

把第 01 章的本地 `demo.py` 升级为线上应用：别人可以用浏览器访问，AI 智能体也可以通过 MCP 调用。

## 学习目标

- 了解 Space 的文件结构，正确编写 YAML 配置
- 用 `gr.Blocks` 和 `gr.ChatInterface` 搭建流式应用，并准备离线回复
- 用 `@spaces.GPU` 按需使用 ZeroGPU，同时保证代码能在本地运行
- 用 `mcp_server=True` 把函数变成智能体可以调用的工具
- 用 Space Secret 管理密钥
- 通过 Python 接口、`hf` 命令行或 Git 部署，并根据日志排查问题

建议先学习 `34-huggingface_hub` 和 `40-tool_use_and_agents`。

## 部署前须知

> ⚠️ **免费硬件不等于免费创建**。根据 `huggingface_hub` 2.8.0 的接口文档，在 `cpu-basic` 上创建 Gradio 或 Docker Space，个人需要 PRO 订阅，组织需要 Team 或 Enterprise 订阅；使用付费硬件则只需绑定支付方式并预存额度。只有 `static`（纯静态网页）Space 对所有人免费。规则可能调整，请以[官方文档](https://huggingface.co/docs/hub/spaces-overview)为准。

没有订阅时，除真正部署外的内容都可以在本地完成。需要临时给别人演示，可以运行 `python app.py --share` 生成公网链接，有效期最长一周，期间自己的电脑要保持运行。

## 环境准备

**硬件**：仅需 CPU。**软件**：Python 3.10 及以上，推荐 3.12。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows：.venv\Scripts\activate

pip install -r space_template/requirements.txt
pip install jupyter              # 使用 VS Code 等自带环境时无需安装
```

`gradio` 5.50.0 要求 `huggingface_hub` 低于 2.0，因此不能与最新版装在同一个环境中。本章的 Python 代码只使用新旧版本都有的接口。`hf spaces` 系列命令需要新版本，请单独安装：

```bash
uv tool install huggingface_hub  # 或者 pipx install huggingface_hub
```

本章用到的接口已对照 `gradio` 5.50.0 和 `huggingface_hub` 2.8.0 的源码核对。

## 文件说明

| 文件 | 说明 |
|------|------|
| [`hf_spaces.ipynb`](./hf_spaces.ipynb) | 主教程，按 Step1–Step7 讲解 |
| [`deploy_space.py`](./deploy_space.py) | 部署工具：离线检查，确认后上传 |
| [`space_template/README.md`](./space_template/README.md) | Space 的配置和说明 |
| [`space_template/app.py`](./space_template/app.py) | 应用代码：流式聊天、两个 MCP 工具、ZeroGPU 示例 |
| [`space_template/requirements.txt`](./space_template/requirements.txt) | Space 的运行依赖 |

## 快速开始

```bash
# 1. 在本地启动，不需要 GPU 和 Token
python space_template/app.py
python space_template/app.py --mcp    # 同时启动 MCP 服务

# 2. 离线检查，不会上传任何内容
python deploy_space.py --validate-only

# 3. 部署为私有 Space，需要输入仓库 ID 确认
hf auth login
python deploy_space.py --deploy --repo-id your-username/my-first-space
```

加上 `--public` 会创建公开的 Space，加上 `--enable-mcp` 会开启 MCP。Notebook 中的部署代码由 `ENABLE_DEPLOY` 控制，默认为 `False`。

## YAML 配置参考

配置写在 `README.md` 的最开头，用两行 `---` 包围：

```yaml
---
title: 我的第一个 Space
emoji: 🚀
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.50.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: 流式聊天与 MCP 工具演示
suggested_hardware: cpu-basic
models:
  - openai/gpt-oss-20b
---
```

| 字段 | 说明 |
|------|------|
| `title` / `emoji` | 标题和图标 |
| `colorFrom` / `colorTo` | 卡片的渐变色，可选 `red`、`yellow`、`green`、`blue`、`indigo`、`purple`、`pink`、`gray` |
| `sdk` / `sdk_version` | 框架及其版本。写完整的三段版本号，并与 `requirements.txt` 保持一致 |
| `python_version` | Python 版本。必须加引号，否则 `3.10` 会变成 `3.1` |
| `app_file` | 入口文件 |
| `pinned` | 是否在个人主页置顶 |
| `license` | 许可证 |
| `short_description` | 卡片上的简介，不宜超过 60 个字符 |
| `suggested_hardware` | 建议他人复制时使用的硬件，**不会**改变当前 Space 的硬件 |
| `models` / `datasets` | 用到的模型和数据集，会在对应页面显示关联 |

需要 `ffmpeg` 等系统软件时，再添加 `packages.txt`，每行写一个 Debian 软件包名。

## 硬件对比

| 对比项 | CPU Basic | ZeroGPU | 付费 GPU |
|--------|-----------|---------|----------|
| 配置 | 2 vCPU、16 GB 内存 | 多个 Space 共享显卡，按需分配 | 独占显卡，多种型号可选 |
| 硬件费用 | 免费 | 免费，受使用额度限制 | 按运行时间计费 |
| 创建条件 | 付费订阅（见上文） | 付费订阅 | 绑定支付方式并预存额度 |
| 用量由谁承担 | 无 | 访客自己的 ZeroGPU 额度 | Space 所有者 |
| 支持的 SDK | 全部 | 仅 Gradio | 全部 |
| 代码改动 | 无 | 需要 `@spaces.GPU` | 无 |
| 闲置时 | 48 小时后休眠，不可修改 | 函数结束后立即释放显卡 | 默认不休眠并持续计费，可设置休眠时间 |
| 适合场景 | 界面、调用云端 API、小模型 | 单次耗时较短的推理演示 | 长时间任务、稳定的低延迟服务 |

运行 `hf spaces hardware` 可以查看最新的型号和价格。

**如何选择**：先用 CPU Basic 加云端 API；必须自己运行模型时考虑 ZeroGPU；只有需要长时间独占显卡时才用付费 GPU，并记得设置休眠时间。

## 密钥管理

| 类型 | 适合存放 | 特点 |
|------|----------|------|
| **Secret** | Token、API 密钥 | 设置后无法再读取，只能覆盖或删除 |
| **Variable** | 模型名称、功能开关 | 公开可见 |

两者在应用中都用 `os.getenv("名称")` 读取。设置方式：

- **网页**：Settings → Variables and secrets
- **Python**：`api.add_space_secret(repo_id, "HF_TOKEN", value)`，其中 `value` 从环境变量读取
- **部署工具**：命令中只写变量名，不写密钥本身

```bash
# 把本机环境变量 SPACE_HF_TOKEN 的值，保存为 Space 中名为 HF_TOKEN 的 Secret
python deploy_space.py --deploy --repo-id your-username/my-first-space --secret HF_TOKEN=SPACE_HF_TOKEN
```

安全要点：

- **使用两个 Token**：部署用的写权限 Token 只留在本机；放进 Space 的 Token 选择 fine-grained 类型，只勾选 Inference Providers 权限
- **注意额度**：公开 Space 使用你的 Token 时，所有访客的请求都消耗你的额度。模板已经限制了输入长度、历史条数和输出长度
- **泄露后立即吊销**：只删除文件没有用，Git 历史中仍能找到

## 作为 MCP 服务使用

开启方式任选其一：

- 代码：`demo.launch(mcp_server=True)`
- 环境变量：`GRADIO_MCP_SERVER=true`，在 Spaces 上推荐这种方式，不用改代码

部署后的地址：

```text
https://<用户名>-<Space 名称>.hf.space/gradio_api/mcp/
```

在支持 Streamable HTTP 的客户端中填入地址即可，具体字段名以客户端的文档为准：

```json
{
  "mcpServers": {
    "my-first-space": {
      "url": "https://your-username-my-first-space.hf.space/gradio_api/mcp/"
    }
  }
}
```

Claude Code 可以用一条命令添加：

```bash
claude mcp add --transport http my-first-space https://your-username-my-first-space.hf.space/gradio_api/mcp/
```

编写工具时请注意：

- 写清楚类型标注和 Google 风格的 docstring，`Args:` 和 `Returns:` 保留英文，参数名后面用英文冒号
- 用 `show_api=False` 隐藏不想提供给智能体的函数
- 在函数内部校验参数，因为公开 Space 的工具任何人都能调用
- 调试时访问 `/gradio_api/mcp/schema`，可以看到所有工具的说明
- 连接私有 Space 时，客户端需要发送 `Authorization: Bearer <Token>` 请求头

## 其他部署方式

```bash
# hf 命令行：仓库不存在时自动创建
hf upload your-username/my-first-space ./space_template . --repo-type=space --private

# Git：在本教程仓库之外的目录执行
git clone https://huggingface.co/spaces/your-username/my-first-space
```

## 常见问题

**1. 创建 Space 时提示 402？**

当前账号没有所需的订阅，见上文的“部署前须知”。

**2. 状态为 `BUILD_ERROR`？**

用 `hf spaces logs <仓库 ID> --build` 查看构建日志。最常见的原因是 `requirements.txt` 与 `sdk_version` 冲突，或者把 `huggingface_hub` 固定到了 2.x。

**3. 状态为 `RUNTIME_ERROR`？**

去掉 `--build` 查看运行日志。常见原因是缺少依赖，或者选择了 ZeroGPU 却没有任何 `@spaces.GPU` 函数。

**4. 设置了 `HF_TOKEN`，聊天仍然失败？**

运行日志中会有 `[推理失败]` 开头的记录。请检查 Token 是否有 Inference Providers 权限、额度是否用完，以及模型是否仍有服务商提供。可以用变量 `MODEL_ID` 更换模型。

**5. 第一次打开很慢？**

Space 可能处于休眠状态，访问时会自动唤醒，需要等待应用重新启动。

**6. 重启后保存的文件不见了？**

Space 的本地磁盘是临时的。请把数据写入数据集仓库，或者挂载持久化存储。

**7. 能换成 Gradio 6 吗？**

可以，但部分参数有变化，例如 `gr.ChatInterface` 的 `type` 参数、事件的 `show_api` 参数都被移除或替换。升级时需要同时修改 `sdk_version`、`requirements.txt` 和代码。

## 参考资料

- [Spaces 文档](https://huggingface.co/docs/hub/spaces)
- [Spaces 配置参考](https://huggingface.co/docs/hub/spaces-config-reference)
- [ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu)
- [Gradio：构建 MCP 服务](https://www.gradio.app/guides/building-mcp-server-with-gradio)
- [huggingface_hub：管理 Space](https://huggingface.co/docs/huggingface_hub/guides/manage-spaces)
