# 34 Hugging Face Hub

学会用 `huggingface_hub` 下载、上传和管理 Hub 上的模型与数据集。

## 学习目标

- 用 `hf auth login` 或 `HF_TOKEN` 安全地完成身份认证
- 用 `hf_hub_download` 和 `snapshot_download` 按需下载，并固定版本
- 用 `HfApi` 搜索仓库，查看许可证、参数量和文件大小
- 创建仓库、上传文件，并通过 Pull Request 检查改动
- 用分支和标签管理版本
- 编写包含结构化元数据的 Model Card
- 查看并清理本地缓存

## 环境准备

**硬件**：仅需 CPU。完整运行 Notebook 的下载量不到 1 MB。

**软件**：Python 3.10 及以上，`huggingface_hub` 2.8 及以上。

> ⚠️ 请为本章单独创建虚拟环境。仓库根目录的 `requirements.txt` 面向旧章节，要求 `huggingface_hub<1.0`，与本章不兼容。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows：.venv\Scripts\activate

pip install -U huggingface_hub
pip install jupyter              # 使用 VS Code 等自带环境时无需安装
```

**登录（可选）**：下载公开仓库不需要登录。访问私有或受限仓库，以及上传内容时，请先在 [Access Tokens](https://huggingface.co/settings/tokens) 页面创建 Token，然后执行：

```bash
hf auth login
hf auth whoami                   # 确认登录成功
```

在服务器或 CI 中，可以改用环境变量 `HF_TOKEN`。不要把 Token 写进代码或提交到 Git。

## 文件说明

| 文件 | 说明 |
|------|------|
| [`huggingface_hub_demo.ipynb`](./huggingface_hub_demo.ipynb) | 主教程，按 Step1–Step7 讲解 |
| [`hub_utils.py`](./hub_utils.py) | 命令行小工具：安全下载、查看仓库信息、生成 Model Card |

运行时产生的文件都保存在 `outputs/` 目录，该目录已被 Git 忽略。

## 运行方式

### Notebook

用 Jupyter 或 VS Code 打开 `huggingface_hub_demo.ipynb`，从头到尾依次运行即可。

会修改 Hub 账号的代码由 `ENABLE_UPLOAD` 控制，删除缓存的代码由 `ENABLE_DELETE` 控制，两者默认都是 `False`，不会影响你的账号和已有缓存。

### 命令行工具

```bash
python hub_utils.py --help

# 查看仓库信息
python hub_utils.py info hfl/rbt3
python hub_utils.py info madao33/new-title-chinese --repo-type dataset

# 先预览，再下载
python hub_utils.py download hfl/rbt3 --include "*.json" "*.txt" --dry-run
python hub_utils.py download hfl/rbt3 --include "*.json" "*.txt" --local-dir outputs/rbt3

# 在本地生成 Model Card
python hub_utils.py card --model-id your-username/my-model \
    --base-model hfl/rbt3 --language zh --license apache-2.0 \
    --pipeline-tag text-classification
```

这个脚本不会上传任何内容。下载前会先列出文件清单，体积超过 2 GB 时会停止，可以用 `--max-gb` 调整上限。

## 命令行与 Python 速查

| 功能 | `hf` 命令 | Python 接口 |
|------|----------|------------|
| 登录 | `hf auth login` | `login()` |
| 查看当前账号 | `hf auth whoami` | `whoami()` |
| 下载单个文件 | `hf download <repo_id> <文件名>` | `hf_hub_download()` |
| 下载整个仓库 | `hf download <repo_id>` | `snapshot_download()` |
| 筛选文件 | `--include` / `--exclude` | `allow_patterns` / `ignore_patterns` |
| 指定版本 | `--revision` | `revision` |
| 只预览不下载 | `--dry-run` | `dry_run=True` |
| 搜索模型 | `hf models ls` | `HfApi().list_models()` |
| 查看模型信息 | `hf models info <repo_id>` | `HfApi().model_info()` |
| 创建仓库 | `hf repos create <repo_id>` | `HfApi().create_repo()` |
| 上传文件或文件夹 | `hf upload <repo_id> <本地路径> <仓库内路径>` | `HfApi().upload_file()` / `upload_folder()` |
| 以 PR 形式上传 | `--create-pr` | `create_pr=True` |
| 创建分支 | `hf repos branch create <repo_id> <分支名>` | `HfApi().create_branch()` |
| 创建标签 | `hf repos tag create <repo_id> <标签名>` | `HfApi().create_tag()` |
| 查看缓存 | `hf cache ls` | `scan_cache_dir()` |
| 删除缓存 | `hf cache rm model/<repo_id>` | `scan_cache_dir().delete_revisions(...).execute()` |

> **从旧版迁移**：旧教程中的 `huggingface-cli` 已被 `hf` 取代，例如 `huggingface-cli login` 现在是 `hf auth login`。

## 国内镜像

无法直接访问 Hub 时，可以使用社区镜像 [hf-mirror.com](https://hf-mirror.com)：

```bash
# Linux / macOS
export HF_ENDPOINT=https://hf-mirror.com

# Windows PowerShell
$env:HF_ENDPOINT = "https://hf-mirror.com"
```

使用时请注意：

- **设置时机**：在 Python 中设置时，必须写在导入 `huggingface_hub`、`transformers` 或 `datasets` 之前。
- **Token 安全**：镜像由第三方维护，设置后请求会发往镜像，其中可能包含你的 Token。下载公开仓库时建议不要登录；必须使用 Token 时，请使用只读 Token。
- **登录与上传**：请取消 `HF_ENDPOINT`，直接使用官方地址。

## 常见问题

**下载时提示 401 或找不到仓库**

先检查仓库 ID 是否正确，以及数据集是否漏了 `--repo-type dataset`。如果是私有或受限仓库，还需要登录，受限仓库要先在网页上申请访问权限。

**提示 `403 Forbidden`，无法上传**

通常是 Token 只有读权限，请换用具有写权限的 Token。

**缓存占满了系统盘**

用环境变量 `HF_HOME` 把缓存移到其他磁盘，或者用 `hf cache ls` 找出不需要的仓库，再用 `hf cache rm` 删除。

## 参考资料

- [huggingface_hub 官方文档](https://huggingface.co/docs/huggingface_hub)
- [`hf` 命令行指南](https://huggingface.co/docs/huggingface_hub/guides/cli)
- [Model Card 说明](https://huggingface.co/docs/hub/model-cards)
