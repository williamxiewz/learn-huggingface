"""Hugging Face Space 部署工具：先在本地检查，确认后再上传。

使用示例：
    # 离线检查，不联网，也不会上传任何内容（默认行为）
    python deploy_space.py --validate-only
    python deploy_space.py --validate-only --folder path/to/my-space

    # 部署为私有 Space，执行前需要手动输入仓库 ID 确认
    python deploy_space.py --deploy --repo-id your-username/my-first-space

    # 部署为公开 Space，开启 MCP，并从本机环境变量 SPACE_HF_TOKEN 读取 Secret
    python deploy_space.py --deploy --repo-id your-username/my-first-space \\
        --public --enable-mcp --secret HF_TOKEN=SPACE_HF_TOKEN

认证：部署前请执行 `hf auth login`，使用具有写权限的 Token。
"""

import argparse
import ast
import os
import re
import sys
import time
from fnmatch import fnmatch
from pathlib import Path

import yaml
from packaging.requirements import InvalidRequirement, Requirement

DEFAULT_FOLDER = Path(__file__).resolve().parent / "space_template"

# 检查和上传使用同一份规则，因此本地看到的清单就是实际上传的内容
IGNORE_PATTERNS = [
    ".git/*", ".venv/*", "venv/*", "outputs/*",
    "*__pycache__/*", "*.pyc", "*.ipynb_checkpoints/*", "*.gradio/*",
    "*.env", "*.env.*", "*.DS_Store",
]

FRONTMATTER = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
CARD_COLORS = {"red", "yellow", "green", "blue", "indigo", "purple", "pink", "gray"}
REPO_ID = re.compile(r"[\w.-]+/[\w.-]+")
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

SECRET_PATTERNS = {
    "Hugging Face Token": re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    "sk- 开头的 API 密钥": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    "AWS 访问密钥": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
}
MAX_SCAN_BYTES = 1_000_000

# 刚上传完时，状态可能还停留在 NO_APP_FILE，因此也当作“进行中”处理
BUSY_STAGES = {"NO_APP_FILE", "BUILDING", "RUNNING_BUILDING", "APP_STARTING", "RUNNING_APP_STARTING"}


# ------------------------------------------------------------
# 一、离线检查
# ------------------------------------------------------------
def list_upload_files(folder):
    """返回会被上传的文件，路径相对于 folder。"""
    folder = Path(folder)
    files = []
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder).as_posix()
        if path.is_file() and not any(fnmatch(relative, pattern) for pattern in IGNORE_PATTERNS):
            files.append(relative)
    return files


def read_frontmatter(readme_path):
    """读取 README.md 开头的 YAML 元数据，格式不正确时抛出 ValueError。"""
    match = FRONTMATTER.match(readme_path.read_text(encoding="utf-8-sig"))
    if match is None:
        raise ValueError("README.md 必须以 --- 包围的 YAML 元数据开头")
    try:
        metadata = yaml.safe_load(match.group(1))
    except yaml.YAMLError as error:
        raise ValueError(f"README.md 的 YAML 格式错误：{error}") from error
    if not isinstance(metadata, dict):
        raise ValueError("README.md 的 YAML 元数据必须是键值对")
    return metadata


def check_metadata(metadata, folder):
    """检查 Space 的配置字段，返回（错误，警告）。"""
    errors, warnings = [], []

    if not metadata.get("title"):
        errors.append("缺少 title")
    if metadata.get("sdk") != "gradio":
        errors.append("本工具只支持 sdk: gradio")

    version = metadata.get("sdk_version")
    if version is None:
        warnings.append("没有设置 sdk_version，重新构建时可能会换用别的 Gradio 版本")
    elif not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+\.\d+", version):
        errors.append(f"sdk_version 需要写完整的三段版本号，例如 5.50.0，当前解析为 {version!r}")

    python_version = metadata.get("python_version")
    if python_version is not None and not isinstance(python_version, str):
        errors.append(f'python_version 需要加引号，例如 "3.12"，当前解析为 {python_version!r}')

    app_file = metadata.get("app_file", "app.py")
    if not isinstance(app_file, str) or not (folder / app_file).is_file():
        errors.append(f"找不到 app_file 指定的文件：{app_file}")
    elif app_file.endswith(".py"):
        try:
            ast.parse((folder / app_file).read_text(encoding="utf-8"), filename=app_file)
        except SyntaxError as error:
            errors.append(f"{app_file} 第 {error.lineno} 行有语法错误：{error.msg}")

    for key in ("colorFrom", "colorTo"):
        if key in metadata and metadata[key] not in CARD_COLORS:
            errors.append(f"{key} 只能是：{', '.join(sorted(CARD_COLORS))}")

    for key in ("models", "datasets"):
        value = metadata.get(key, [])
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            errors.append(f"{key} 必须是仓库 ID 的列表")

    if len(str(metadata.get("short_description", ""))) > 60:
        errors.append("short_description 不能超过 60 个字符")
    if not metadata.get("license"):
        warnings.append("没有设置 license，使用者无法判断能否复用你的代码")
    return errors, warnings


def check_requirements(folder, sdk_version):
    """检查 requirements.txt 中的 Gradio 版本是否与 sdk_version 冲突。"""
    path = folder / "requirements.txt"
    if not path.is_file():
        return [], ["没有 requirements.txt，Space 只会安装 Gradio 及其依赖"]

    errors = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = re.split(r"(?:^|\s)#", line)[0].strip()
        if not line or line.startswith("-"):
            continue
        try:
            requirement = Requirement(line)
        except InvalidRequirement:
            continue  # 例如 Git 地址，pip 支持但这里不做检查
        if requirement.name.lower() == "gradio" and isinstance(sdk_version, str):
            if not requirement.specifier.contains(sdk_version, prereleases=True):
                errors.append(f"requirements.txt 中的 {line} 与 sdk_version: {sdk_version} 冲突")
    return errors, []


def scan_secrets(folder, files):
    """查找疑似写死在文件中的密钥。只报告位置，不打印密钥内容。"""
    errors = []
    for name in files:
        path = folder / name
        if path.stat().st_size > MAX_SCAN_BYTES:
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue  # 二进制文件
        for number, line in enumerate(lines, start=1):
            for label, pattern in SECRET_PATTERNS.items():
                if pattern.search(line):
                    errors.append(f"{name}:{number} 疑似包含 {label}，请改用 Space Secret，并立即吊销它")
    return errors


def validate_space(folder):
    """检查整个 Space 文件夹，返回（元数据，错误，警告）。全程离线。"""
    folder = Path(folder)
    readme = folder / "README.md"
    if not readme.is_file():
        return {}, [f"找不到 {readme}"], []
    try:
        metadata = read_frontmatter(readme)
    except ValueError as error:
        return {}, [str(error)], []

    errors, warnings = check_metadata(metadata, folder)
    more_errors, more_warnings = check_requirements(folder, metadata.get("sdk_version"))
    errors += more_errors + scan_secrets(folder, list_upload_files(folder))
    return metadata, errors, warnings + more_warnings


def print_report(folder, metadata, errors, warnings):
    print(f"[目录] {folder}")
    if metadata:
        print(f"[配置] {metadata.get('title')}（{metadata.get('sdk')} {metadata.get('sdk_version')}）")
    if folder.is_dir():
        print("[文件] 将会上传：")
        for name in list_upload_files(folder):
            print(f"  {(folder / name).stat().st_size:>8,} B  {name}")
    for message in warnings:
        print(f"[警告] {message}")
    for message in errors:
        print(f"[错误] {message}")
    print("[结果] 检查通过" if not errors else f"[结果] 发现 {len(errors)} 个错误，请先修复")


# ------------------------------------------------------------
# 二、部署
# ------------------------------------------------------------
def read_secrets(specs, deploy_token):
    """从本机环境变量读取 Secret。命令行中只出现变量名，不出现密钥本身。"""
    secrets = {}
    for spec in specs:
        name, _, env_name = spec.partition("=")
        if not ENV_NAME.fullmatch(name):
            raise ValueError("Secret 的名称只能包含字母、数字和下划线，且不能以数字开头")
        value = os.getenv(env_name or name, "").strip()
        if not value:
            # 不回显等号右边的内容：用户可能误把密钥本身写在了那里
            raise ValueError(
                f"没有读取到 Secret {name} 的值。格式为 --secret {name}=本机环境变量名，"
                "等号右边是变量的名字，不是密钥本身"
            )
        if value == deploy_token:
            raise ValueError(
                f"Secret {name} 与当前登录的 Token 相同。请为 Space 单独创建一个只有必要权限的 Token，"
                "不要把具有写权限的 Token 放进 Space"
            )
        secrets[name] = value
    return secrets


def confirm(repo_id, assume_yes):
    """要求输入完整的仓库 ID，防止误操作。"""
    if assume_yes:
        return True
    try:
        return input(f"\n以上操作会修改 Hub。请输入 {repo_id} 确认：").strip() == repo_id
    except EOFError:
        return False  # 非交互环境中没有输入，需要显式使用 --yes


def wait_until_ready(api, repo_id, timeout):
    """等待构建结束，返回最后一次查询到的状态。"""
    deadline = time.monotonic() + timeout
    stage = None
    while time.monotonic() < deadline:
        time.sleep(5)
        current = str(api.get_space_runtime(repo_id).stage)
        if current != stage:
            print(f"[状态] {current}")
            stage = current
        if stage not in BUSY_STAGES:
            break
    return stage


def deploy(args, folder):
    # 只在部署时导入，离线检查不需要它
    from huggingface_hub import HfApi, SpaceCard, get_token

    token = get_token()
    if token is None:
        raise ValueError("尚未登录，请先执行 hf auth login")
    secrets = read_secrets(args.secret, token)

    print(f"\n[计划] 仓库：https://huggingface.co/spaces/{args.repo_id}")
    print(f"[计划] 可见性：{'公开，任何人都能访问' if args.public else '私有'}（仓库已存在时保持不变）")
    print(f"[计划] MCP：{'开启' if args.enable_mcp else '不修改'}")
    print(f"[计划] Secret：{', '.join(secrets) or '不修改'}")
    print("[计划] 同名文件会被覆盖，仓库中的其他文件保持不变")
    if not confirm(args.repo_id, args.yes):
        print("[取消] 没有修改任何内容")
        return 1

    api = HfApi()
    SpaceCard.load(folder / "README.md").validate()  # 由 Hub 再检查一次元数据
    api.create_repo(
        args.repo_id, repo_type="space", space_sdk="gradio", private=not args.public, exist_ok=True
    )
    # 先写入配置再上传代码，这样应用第一次启动时就能读到它们
    if args.enable_mcp:
        api.add_space_variable(args.repo_id, "GRADIO_MCP_SERVER", "true")
    for name, value in secrets.items():
        api.add_space_secret(args.repo_id, name, value)
    api.upload_folder(
        repo_id=args.repo_id,
        repo_type="space",
        folder_path=folder,
        ignore_patterns=IGNORE_PATTERNS,
        commit_message="使用 deploy_space.py 部署",
    )
    print("[上传] 完成，等待 Space 构建")

    stage = wait_until_ready(api, args.repo_id, args.timeout)
    page = f"https://huggingface.co/spaces/{args.repo_id}"
    if stage == "RUNNING":
        info = api.space_info(args.repo_id)
        print(f"[完成] {page}")
        print(f"[可见性] {'私有' if info.private else '公开'}")
        if args.enable_mcp and info.host:
            print(f"[MCP] {info.host.rstrip('/')}/gradio_api/mcp/")
        return 0
    if stage in BUSY_STAGES:
        print(f"[超时] 仍在构建中，请到网页上查看进度：{page}")
    else:
        print(f"[失败] 当前状态为 {stage}，请查看日志：{page}?logs=build")
    return 1


def explain_http_error(error):
    status = getattr(getattr(error, "response", None), "status_code", None)
    hints = {
        401: "Token 无效或已过期，请重新执行 hf auth login",
        402: "需要付费：在免费的 cpu-basic 上创建 Gradio Space 需要 PRO、Team 或 Enterprise 订阅",
        403: "Token 没有写权限，或者你无权修改这个仓库",
    }
    return hints.get(status, str(error))


def parse_args():
    parser = argparse.ArgumentParser(description="检查并部署 Hugging Face Space")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate-only", action="store_true", help="只做离线检查（默认）")
    mode.add_argument("--deploy", action="store_true", help="检查通过并确认后，上传到 Hub")
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER, help="Space 文件夹，默认为 space_template")
    parser.add_argument("--repo-id", help="Space 的仓库 ID，例如 your-username/my-first-space")
    parser.add_argument("--public", action="store_true", help="创建公开的 Space，默认为私有")
    parser.add_argument("--enable-mcp", action="store_true", help="设置 GRADIO_MCP_SERVER=true")
    parser.add_argument("--secret", action="append", default=[], metavar="NAME=ENV_VAR",
                        help="从本机环境变量 ENV_VAR 读取 Secret，可以重复使用")
    parser.add_argument("--timeout", type=int, default=600, help="等待构建的最长秒数，默认 600")
    parser.add_argument("--yes", action="store_true", help="跳过确认，仅用于 CI 等非交互环境")
    args = parser.parse_args()

    if args.deploy:
        if not args.repo_id or not REPO_ID.fullmatch(args.repo_id):
            parser.error("--deploy 需要 --repo-id，格式为 用户名/Space名称")
        if args.repo_id.startswith("your-username/"):
            parser.error("请把 your-username 换成自己的用户名")
    return args


def main():
    args = parse_args()
    folder = args.folder.resolve()
    metadata, errors, warnings = validate_space(folder)
    print_report(folder, metadata, errors, warnings)
    if errors:
        return 1
    if not args.deploy:
        return 0

    from huggingface_hub.errors import HfHubHTTPError

    try:
        return deploy(args, folder)
    except HfHubHTTPError as error:
        print(f"[错误] {explain_http_error(error)}")
    except ValueError as error:
        print(f"[错误] {error}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
