"""Hugging Face Hub 小工具：安全下载、查看仓库信息、生成 Model Card。

本脚本只读取 Hub，不会创建仓库或上传任何内容，仅需 CPU。

使用示例：
    python hub_utils.py info hfl/rbt3
    python hub_utils.py download hfl/rbt3 --filename config.json
    python hub_utils.py download hfl/rbt3 --include "*.json" "vocab.txt" --dry-run
    python hub_utils.py card --model-id your-username/my-model --base-model hfl/rbt3

认证：访问私有或受限（gated）仓库时，请先执行 `hf auth login`，或设置环境变量 HF_TOKEN。
镜像：国内网络可在运行前设置环境变量 HF_ENDPOINT=https://hf-mirror.com。
"""

import argparse
import sys
from pathlib import Path

from huggingface_hub import HfApi, ModelCard, ModelCardData, hf_hub_download, snapshot_download
from huggingface_hub.errors import (
    EntryNotFoundError,
    GatedRepoError,
    HFValidationError,
    HTTPError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

REPO_TYPES = ["model", "dataset", "space"]


def format_size(num_bytes):
    """把字节数转换为易读的字符串（1 KB = 1000 B，与 Hub 网页一致）。"""
    size = float(num_bytes or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1000:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1000
    return f"{size:.1f} TB"


def download(repo_id, filename=None, repo_type="model", revision=None, include=None,
             exclude=None, local_dir=None, max_gb=2.0, dry_run=False):
    """先预览文件清单与体积，确认未超过上限后再下载，返回本地路径。

    dry_run=True 时只预览，返回 None。
    """
    common = {
        "repo_id": repo_id,
        "repo_type": repo_type,
        "revision": revision,
        "local_dir": local_dir,
    }

    # dry_run=True 只查询元数据，不会下载文件内容
    if filename:
        plan = [hf_hub_download(filename=filename, dry_run=True, **common)]
    else:
        common.update(allow_patterns=include, ignore_patterns=exclude)
        plan = snapshot_download(dry_run=True, **common)

    if not plan:
        raise ValueError("没有匹配到任何文件，请检查 --include / --exclude 的通配符。")

    todo_bytes = sum(f.file_size for f in plan if f.will_download)
    print(f"仓库：{repo_id}（{repo_type}），commit：{plan[0].commit_hash[:8]}")
    for f in plan:
        status = "待下载" if f.will_download else "已缓存"
        print(f"  [{status}] {f.filename}  {format_size(f.file_size)}")
    print(f"共 {len(plan)} 个文件，需要下载 {format_size(todo_bytes)}")

    if dry_run:
        print("当前为预览模式，未下载任何文件。")
        return None

    if todo_bytes > max_gb * 1000**3:
        raise ValueError(
            f"需要下载 {format_size(todo_bytes)}，超过上限 {max_gb} GB。"
            "请用 --include 缩小范围，或用 --max-gb 提高上限。"
        )

    if filename:
        return hf_hub_download(filename=filename, **common)
    return snapshot_download(**common)


def show_info(repo_id, repo_type="model", revision=None):
    """打印仓库的元数据与文件清单。"""
    # files_metadata=True 才会返回每个文件的大小
    info = HfApi().repo_info(repo_id, repo_type=repo_type, revision=revision, files_metadata=True)
    files = info.siblings or []

    print(f"仓库 ID    ：{info.id}（{repo_type}）")
    print(f"commit     ：{info.sha}")
    print(f"最后更新   ：{info.last_modified}")
    print(f"私有 / 受限：{info.private} / {info.gated}")
    # 不同类型的仓库字段不同（例如 Space 没有下载量），因此用 getattr 兜底
    print(f"近期下载量 ：{getattr(info, 'downloads', None)}")
    print(f"点赞数     ：{info.likes}")
    if repo_type == "model":
        print(f"任务 / 库  ：{info.pipeline_tag} / {info.library_name}")
        if info.safetensors:
            print(f"参数量     ：{info.safetensors.total:,}")
    print(f"标签       ：{', '.join(info.tags or [])}")

    print(f"文件       ：共 {len(files)} 个，合计 {format_size(sum(f.size or 0 for f in files))}")
    for f in files:
        print(f"  {format_size(f.size):>10}  {f.rfilename}")


def build_model_card(model_id, base_model=None, language=None, license=None, pipeline_tag=None,
                     library_name="transformers", datasets=None, tags=None, description=None):
    """生成 ModelCard 对象：上半部分是 YAML 元数据，下半部分是 Markdown 正文。"""
    card_data = ModelCardData(
        base_model=base_model,
        language=language,
        license=license,
        pipeline_tag=pipeline_tag,
        library_name=library_name,
        datasets=datasets,
        tags=tags,
    )
    content = f"""---
{card_data.to_yaml()}
---

# {model_id.split("/")[-1]}

{description or "（请用一两句话说明模型的用途。）"}

## 模型信息

- 模型 ID：`{model_id}`
- 基座模型：{f"[{base_model}](https://huggingface.co/{base_model})" if base_model else "（待补充）"}
- 许可证：{license or "（待补充）"}

## 使用方法

（请补充可以直接运行的加载与推理代码。）

## 训练数据与训练过程

（请说明数据来源、预处理方式与主要超参数。）

## 评估结果

（请填写真实的评估结果，并注明数据集与指标。）

## 局限性与使用风险

（请说明不适用的场景以及已知的偏差。）
"""
    return ModelCard(content)


def save_model_card(card, output, force=False):
    """保存 Model Card，默认不覆盖已有文件。"""
    output = Path(output)
    if output.exists() and not force:
        raise ValueError(f"{output} 已存在。如需覆盖，请添加 --force。")
    output.parent.mkdir(parents=True, exist_ok=True)
    card.save(output)
    return output


def build_parser():
    parser = argparse.ArgumentParser(
        description="Hugging Face Hub 小工具：安全下载、查看仓库信息、生成 Model Card（不会上传任何内容）"
    )
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="{download,info,card}")

    # 多个子命令共用的参数
    repo_args = argparse.ArgumentParser(add_help=False)
    repo_args.add_argument("repo_id", help="仓库 ID，例如 hfl/rbt3")
    repo_args.add_argument("--repo-type", choices=REPO_TYPES, default="model", help="仓库类型，默认 model")
    repo_args.add_argument("--revision", help="分支名、标签名或 commit hash，默认 main")

    p = subparsers.add_parser("download", parents=[repo_args], help="下载单个文件或整个仓库")
    p.add_argument("--filename", help="只下载这一个文件；不填则按仓库下载")
    p.add_argument("--include", nargs="+", metavar="PATTERN", help='只下载匹配的文件，例如 "*.json"')
    p.add_argument("--exclude", nargs="+", metavar="PATTERN", help='排除匹配的文件，例如 "*.bin"')
    p.add_argument("--local-dir", help="下载到指定目录；不填则使用 Hub 缓存")
    p.add_argument("--max-gb", type=float, default=2.0, help="单次下载体积上限（GB），默认 2.0")
    p.add_argument("--dry-run", action="store_true", help="只预览文件清单与体积，不下载")

    subparsers.add_parser("info", parents=[repo_args], help="查看仓库元数据与文件清单")

    p = subparsers.add_parser("card", help="在本地生成 Model Card")
    p.add_argument("--model-id", required=True, help="模型 ID，例如 your-username/my-model")
    p.add_argument("--base-model", help="基座模型 ID")
    p.add_argument("--language", nargs="+", help="语言代码，例如 zh en")
    p.add_argument("--license", help="许可证标识，例如 apache-2.0、mit")
    p.add_argument("--pipeline-tag", help="任务类型，例如 text-classification")
    p.add_argument("--library-name", default="transformers", help="所用的库，默认 transformers")
    p.add_argument("--datasets", nargs="+", help="训练数据集 ID")
    p.add_argument("--tags", nargs="+", help="自定义标签")
    p.add_argument("--description", help="模型简介")
    p.add_argument("--output", default="outputs/model_card/README.md", help="保存路径，默认 %(default)s")
    p.add_argument("--force", action="store_true", help="允许覆盖已有文件")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "download":
        if args.filename and (args.include or args.exclude):
            parser.error("--filename 不能与 --include / --exclude 同时使用")
        path = download(
            args.repo_id, args.filename, args.repo_type, args.revision, args.include,
            args.exclude, args.local_dir, args.max_gb, args.dry_run,
        )
        if path:
            print(f"下载完成：{path}")
    elif args.command == "info":
        show_info(args.repo_id, args.repo_type, args.revision)
    else:
        card = build_model_card(
            args.model_id, args.base_model, args.language, args.license, args.pipeline_tag,
            args.library_name, args.datasets, args.tags, args.description,
        )
        print(f"Model Card 已保存到：{save_model_card(card, args.output, args.force)}")
        print("请补全正文中的占位内容，确认无误后再上传。")


if __name__ == "__main__":
    try:
        main()
    # GatedRepoError 是 RepositoryNotFoundError 的子类，必须先捕获
    except GatedRepoError:
        sys.exit("错误：这是受限仓库，请先在网页上申请访问权限，再执行 hf auth login。")
    except RepositoryNotFoundError:
        sys.exit("错误：仓库不存在，或者没有访问权限。请检查仓库 ID、--repo-type 与登录状态。")
    except RevisionNotFoundError:
        sys.exit("错误：找不到指定的 revision，请检查分支名、标签名或 commit hash。")
    # 断网且本地无缓存时抛出的 LocalEntryNotFoundError 也属于 EntryNotFoundError
    except EntryNotFoundError as e:
        sys.exit(f"错误：找不到文件，或者无法连接 Hub。\n{e}")
    except (HFValidationError, ValueError) as e:
        sys.exit(f"错误：{e}")
    except (HTTPError, OSError) as e:
        sys.exit(f"错误：网络请求或文件读写失败。国内网络可尝试设置 HF_ENDPOINT。\n{e}")
