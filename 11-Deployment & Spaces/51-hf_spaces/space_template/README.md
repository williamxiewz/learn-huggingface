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
tags:
  - mcp-server
---

# 我的第一个 Space

一个可以直接部署的 Gradio 5 应用，仅需 CPU。

## 功能

- **聊天**：流式输出。设置了 `HF_TOKEN` 时调用云端模型，否则使用离线回复
- **文本统计**：统计字符数、汉字数、英文单词数和预计阅读时间
- **权重估算**：根据参数量和精度，估算加载模型需要的内存或显存
- **运行设备**：演示 ZeroGPU 的 `@spaces.GPU` 装饰器

## 本地运行

```bash
pip install -r requirements.txt
python app.py            # 只启动网页
python app.py --mcp      # 同时启动 MCP 服务
```

## 配置

在 Space 的 **Settings → Variables and secrets** 中设置，三项都是可选的：

| 名称 | 类型 | 说明 |
|------|------|------|
| `HF_TOKEN` | Secret | 用于调用云端模型，只需要 Inference Providers 权限 |
| `MODEL_ID` | Variable | 云端模型名称，默认为 `openai/gpt-oss-20b` |
| `GRADIO_MCP_SERVER` | Variable | 设为 `true` 时启动 MCP 服务 |

> 设置 `HF_TOKEN` 后，所有访客的聊天都会消耗 Token 所有者的推理额度。

## 作为 MCP 服务使用

开启 MCP 后，把下面的地址填入支持 Streamable HTTP 的 MCP 客户端：

```text
https://<用户名>-<Space 名称>.hf.space/gradio_api/mcp/
```

可用的工具是 `text_stats` 和 `estimate_weights`。在 Spaces 上，工具名前会自动加上 Space 的名称。
