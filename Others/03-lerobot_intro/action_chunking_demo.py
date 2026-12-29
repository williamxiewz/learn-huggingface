"""动作分块（Action Chunking）离线演示（可独立运行）

只用 Python 标准库，不需要 GPU、网络、仿真器或 LeRobot。

任务：控制一个点绕过圆形障碍物，到达目标。示范者会先走到障碍物前，停下来观察一会儿，
再随机选择从上方或下方绕行。这段示范包含真实数据中常见的两个难点：
    停顿      位置相同，但有时该等待，有时该出发
    多种走法  从上方和下方绕行都正确，但两者的平均值会撞上障碍物

三种模式：
    dataset  生成示范数据集，查看目录结构、统计量、归一化和动作块
    rollout  用同一份数据，比较单步预测和动作分块的闭环表现
    sweep    比较不同的动作块长度

用法示例：
    python action_chunking_demo.py
    python action_chunking_demo.py --mode dataset --episodes 20
    python action_chunking_demo.py --mode rollout --chunk-size 16 --n-action-steps 8
    python action_chunking_demo.py --mode sweep --rollouts 50
"""

import argparse
import heapq
import json
import math
import random
import statistics
import unicodedata
from collections import Counter, deque
from pathlib import Path

# 坐标单位是像素，y 轴向下，范围与 PushT 一样是 0 到 512
FPS = 10
WORLD_SIZE = 512.0
START_CENTER, START_JITTER = (60.0, 256.0), (15.0, 30.0)
DECISION_POINT = (170.0, 256.0)  # 示范者在这里停顿，然后选择方向
OBSTACLE, OBSTACLE_RADIUS = (256.0, 256.0), 45.0
TARGET, TARGET_RADIUS = (440.0, 256.0), 10.0
DETOUR = 110.0  # 绕行时偏离中线的距离
PAUSE_FRAMES = (14, 18)  # 停顿帧数的范围

EXPERT_STEP = 14.0  # 示范者每帧移动的距离
MAX_STEP = 20.0  # 每帧最多移动的距离
NOISE_STD = 1.0  # 执行动作时的随机误差

TASK = "绕过障碍物，到达目标"
VECTOR_KEYS = ("observation.state", "action")
STATUS_NAMES = {"success": "成功", "collision": "碰撞", "timeout": "超时"}


# ------------------------------------------------------------
# 一、环境：动作是目标位置，与 PushT 相同
# ------------------------------------------------------------
class ReachEnv:
    def __init__(self, seed, max_steps=60):
        self.rng = random.Random(seed)
        self.max_steps = max_steps
        self.position = START_CENTER
        self.steps = 0

    def reset(self):
        self.position = tuple(
            center + self.rng.uniform(-jitter, jitter) for center, jitter in zip(START_CENTER, START_JITTER)
        )
        self.steps = 0
        return self.position

    def step(self, action):
        """朝 action 指定的位置移动一帧，返回新的观测和状态。"""
        distance = math.dist(self.position, action)
        ratio = min(1.0, MAX_STEP / distance) if distance > 0 else 0.0
        self.position = tuple(
            min(WORLD_SIZE, max(0.0, now + (goal - now) * ratio + self.rng.gauss(0, NOISE_STD)))
            for now, goal in zip(self.position, action)
        )
        self.steps += 1

        if math.dist(self.position, OBSTACLE) <= OBSTACLE_RADIUS:
            status = "collision"
        elif math.dist(self.position, TARGET) <= TARGET_RADIUS:
            status = "success"
        elif self.steps >= self.max_steps:
            status = "timeout"
        else:
            status = "running"
        return self.position, status


# ------------------------------------------------------------
# 二、录制示范，并保存成类似 LeRobotDataset 的目录
# ------------------------------------------------------------
def split_segment(begin, end):
    """把线段分成若干步，每步不超过 EXPERT_STEP。返回值不包含起点。"""
    count = max(1, math.ceil(math.dist(begin, end) / EXPERT_STEP))
    return [tuple(a + (b - a) * i / count for a, b in zip(begin, end)) for i in range(1, count + 1)]


def plan_expert_path(start, side, pause):
    """side 为 -1 时从上方绕行，为 1 时从下方绕行。"""
    detour = (OBSTACLE[0], OBSTACLE[1] + side * DETOUR)
    return (
        split_segment(start, DECISION_POINT)
        + [DECISION_POINT] * pause
        + split_segment(DECISION_POINT, detour)
        + split_segment(detour, TARGET)
    )


def record_episodes(count, seed=0):
    """返回所有回合的帧。每一帧记录当前观测，以及示范者接下来的动作。"""
    rng = random.Random(f"expert-{seed}")
    frames = []
    for episode_index in range(count):
        env = ReachEnv(seed=f"record-{seed}-{episode_index}", max_steps=1000)
        observation = env.reset()
        # 两个方向各占一半，停顿时间随机
        side = -1 if episode_index % 2 == 0 else 1
        path = plan_expert_path(observation, side, rng.randint(*PAUSE_FRAMES))
        for frame_index, action in enumerate(path):
            next_observation, status = env.step(action)
            done = status != "running" or frame_index == len(path) - 1
            frames.append(
                {
                    "observation.state": list(observation),
                    "action": list(action),
                    "timestamp": frame_index / FPS,
                    "frame_index": frame_index,  # 在当前回合中的序号
                    "episode_index": episode_index,
                    "index": len(frames),  # 在整个数据集中的序号
                    "task_index": 0,
                    "next.done": done,
                }
            )
            observation = next_observation
            if done:
                break
    return frames


def compute_stats(frames):
    """对每个维度分别计算统计量。"""
    stats = {}
    for key in VECTOR_KEYS:
        columns = list(zip(*(frame[key] for frame in frames)))
        stats[key] = {
            "min": [min(column) for column in columns],
            "max": [max(column) for column in columns],
            "mean": [statistics.fmean(column) for column in columns],
            "std": [statistics.pstdev(column) for column in columns],
            "count": [len(frames)],
        }
    return stats


def build_info(frames):
    """info.json 描述数据集的结构，读取数据前应当先看它。"""
    episodes = len({frame["episode_index"] for frame in frames})
    scalar_types = {
        "timestamp": "float32",
        "frame_index": "int64",
        "episode_index": "int64",
        "index": "int64",
        "task_index": "int64",
        "next.done": "bool",
    }
    features = {key: {"dtype": "float32", "shape": [2], "names": ["x", "y"]} for key in VECTOR_KEYS}
    features |= {key: {"dtype": dtype, "shape": [1], "names": None} for key, dtype in scalar_types.items()}
    return {
        "codebase_version": "toy",  # 真实数据集在这里记录格式版本，例如 v3.0
        "robot_type": "toy_point",
        "total_episodes": episodes,
        "total_frames": len(frames),
        "total_tasks": 1,
        "fps": FPS,
        "splits": {"train": f"0:{episodes}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.jsonl",
        "video_path": None,  # 本示例没有相机
        "features": features,
    }


def write_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_dataset(root, frames):
    """目录结构模仿 LeRobotDataset，但表格用 JSONL 代替 Parquet，因此不能用 LeRobot 直接加载。"""
    root = Path(root)
    info = build_info(frames)
    write_json(root / "meta/info.json", info)
    write_json(root / "meta/stats.json", compute_stats(frames))
    (root / "meta/tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": TASK}, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    data_path = root / info["data_path"].format(chunk_index=0, file_index=0)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.write_text("".join(json.dumps(frame) + "\n" for frame in frames), encoding="utf-8")
    return root


def load_dataset(root):
    """返回 info、stats，以及按回合分组的帧。"""
    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    stats = json.loads((root / "meta/stats.json").read_text(encoding="utf-8"))
    episodes = [[] for _ in range(info["total_episodes"])]
    data_path = root / info["data_path"].format(chunk_index=0, file_index=0)
    with data_path.open(encoding="utf-8") as file:
        for line in file:
            frame = json.loads(line)
            episodes[frame["episode_index"]].append(frame)
    return {"info": info, "stats": stats, "episodes": episodes}


# ------------------------------------------------------------
# 三、归一化与动作块
# ------------------------------------------------------------
def normalize(values, stats):
    """减去均值，再除以标准差，让各个维度的数值范围接近。"""
    return tuple((v - mean) / max(std, 1e-8) for v, mean, std in zip(values, stats["mean"], stats["std"]))


def unnormalize(values, stats):
    """把模型输出还原成真实单位。漏掉这一步，机器人会执行完全错误的动作。"""
    return tuple(v * max(std, 1e-8) + mean for v, mean, std in zip(values, stats["mean"], stats["std"]))


def take_action_chunk(actions, start, chunk_size):
    """取出从 start 开始的 chunk_size 个动作。超出回合末尾时，重复最后一个动作并标记为填充。"""
    last = len(actions) - 1
    chunk = [actions[min(start + offset, last)] for offset in range(chunk_size)]
    is_pad = [start + offset > last for offset in range(chunk_size)]
    return chunk, is_pad


# ------------------------------------------------------------
# 四、策略：用最近邻检索代替神经网络
# ------------------------------------------------------------
class NearestNeighborPolicy:
    """找出与当前观测最相似的若干示范帧，再根据它们后续的动作得到动作块。

    select="mean"    对候选动作块取平均，类似用均方误差训练的策略
    select="sample"  随机选择其中一条，类似能够表示多种走法的生成式策略
    """

    def __init__(self, dataset, chunk_size, select, neighbors=10, seed=0):
        self.stats = dataset["stats"]
        self.chunk_size = chunk_size
        self.select = select
        self.neighbors = neighbors
        self.rng = random.Random(f"policy-{seed}")
        self.observations = []
        self.sources = []  # 每个观测对应的（回合动作，帧序号）
        for frames in dataset["episodes"]:
            actions = [normalize(frame["action"], self.stats["action"]) for frame in frames]
            for index, frame in enumerate(frames):
                self.observations.append(normalize(frame["observation.state"], self.stats["observation.state"]))
                self.sources.append((actions, index))

    def predict_action_chunk(self, observation):
        x, y = normalize(observation, self.stats["observation.state"])
        distances = ((ox - x) ** 2 + (oy - y) ** 2 for ox, oy in self.observations)
        nearest = heapq.nsmallest(self.neighbors, zip(distances, range(len(self.observations))))

        if self.select == "sample":
            nearest = [self.rng.choice(nearest)]
        chunks = [take_action_chunk(*self.sources[index], self.chunk_size)[0] for _, index in nearest]
        # 对每个时刻、每个维度分别取平均；只有一个候选时，结果就是它本身
        chunk = [[statistics.fmean(axis) for axis in zip(*actions)] for actions in zip(*chunks)]
        return [unnormalize(action, self.stats["action"]) for action in chunk]


def rollout(env, policy, n_action_steps):
    """闭环运行一个回合：执行完队列中的动作后，再根据最新观测重新预测。"""
    observation = env.reset()
    trajectory, queue = [observation], deque()
    status, calls = "running", 0
    while status == "running":
        if not queue:
            queue.extend(policy.predict_action_chunk(observation)[:n_action_steps])
            calls += 1
        observation, status = env.step(queue.popleft())
        trajectory.append(observation)
    return {"status": status, "steps": env.steps, "calls": calls, "trajectory": trajectory}


def default_max_steps(dataset):
    """步数上限：比最长的示范多 6 步。"""
    return max(len(frames) for frames in dataset["episodes"]) + 6


def evaluate(dataset, chunk_size, select, n_action_steps=None, rollouts=100, max_steps=None, neighbors=10, seed=0):
    """运行多个回合。不同策略使用相同的随机种子，因此起点一致。"""
    max_steps = max_steps or default_max_steps(dataset)
    policy = NearestNeighborPolicy(dataset, chunk_size, select, neighbors, seed)
    return [
        rollout(ReachEnv(f"eval-{seed}-{index}", max_steps), policy, n_action_steps or chunk_size)
        for index in range(rollouts)
    ]


def summarize(results):
    counts = Counter(result["status"] for result in results)
    summary = {status: counts[status] / len(results) for status in STATUS_NAMES}
    summary["steps"] = statistics.fmean(result["steps"] for result in results)
    summary["calls"] = statistics.fmean(result["calls"] for result in results)
    return summary


# ------------------------------------------------------------
# 五、命令行演示
# ------------------------------------------------------------
def pad(text, width):
    """按显示宽度补空格。一个汉字占两列。"""
    used = sum(2 if unicodedata.east_asian_width(char) in "WF" else 1 for char in text)
    return text + " " * max(0, width - used)


def print_row(*cells):
    print("  " + pad(cells[0], 28) + "".join(pad(cell, 10) for cell in cells[1:]).rstrip())


def print_summary(rows):
    print_row("策略", *STATUS_NAMES.values(), "平均步数", "推理次数")
    for name, summary in rows:
        rates = [f"{summary[status]:.0%}" for status in STATUS_NAMES]
        print_row(name, *rates, f"{summary['steps']:.1f}", f"{summary['calls']:.1f}")


def draw_map(trajectory):
    """用字符画出轨迹。S 是起点，* 是轨迹，# 是障碍物，T 是目标。"""
    cell_width, cell_height, top = 8, 16, 120
    columns, rows = 64, 17
    grid = [[" "] * columns for _ in range(rows)]
    for row in range(rows):
        for column in range(columns):
            center = ((column + 0.5) * cell_width, top + (row + 0.5) * cell_height)
            if math.dist(center, OBSTACLE) <= OBSTACLE_RADIUS:
                grid[row][column] = "#"

    marks = [(point, "*") for point in trajectory] + [(TARGET, "T"), (trajectory[0], "S")]
    for (x, y), mark in marks:
        column, row = int(x // cell_width), int((y - top) // cell_height)
        if 0 <= column < columns and 0 <= row < rows:
            grid[row][column] = mark
    border = "  +" + "-" * columns + "+"
    return "\n".join([border, *("  |" + "".join(line) + "|" for line in grid), border])


def check(condition, name):
    if not condition:
        raise SystemExit(f"[失败] {name}")
    print(f"[通过] {name}")


def format_vector(values):
    return "[" + ", ".join(f"{value:8.3f}" for value in values) + "]"


def run_dataset(args, dataset):
    info, stats, episodes = dataset["info"], dataset["stats"], dataset["episodes"]
    print("\n=== 1. 目录结构 ===")
    for path in sorted(args.output_dir.rglob("*")):
        if path.is_file():
            print(f"  {path.relative_to(args.output_dir).as_posix()}")
    print("  真实的 LeRobotDataset 用 Parquet 保存表格，用 MP4 保存相机画面。")

    print("\n=== 2. meta/info.json ===")
    print(f"  回合数 {info['total_episodes']}，总帧数 {info['total_frames']}，帧率 {info['fps']}")
    for key, feature in info["features"].items():
        print(f"  {key:<20}{feature['dtype']:<10}{feature['shape']}")

    print("\n=== 3. 第 0 回合的前 3 帧 ===")
    for frame in episodes[0][:3]:
        print(
            f"  t={frame['timestamp']:.1f}s  state={format_vector(frame['observation.state'])}"
            f"  action={format_vector(frame['action'])}"
        )

    print("\n=== 4. meta/stats.json 与归一化 ===")
    for key in VECTOR_KEYS:
        print(f"  {key:<20}mean={format_vector(stats[key]['mean'])}  std={format_vector(stats[key]['std'])}")
    action = episodes[0][0]["action"]
    normalized = normalize(action, stats["action"])
    restored = unnormalize(normalized, stats["action"])
    print(f"  原始动作 {format_vector(action)} -> 归一化 {format_vector(normalized)}")
    check(all(math.isclose(a, b, abs_tol=1e-6) for a, b in zip(action, restored)), "反归一化可以还原动作")
    all_actions = [normalize(frame["action"], stats["action"]) for frames in episodes for frame in frames]
    check(
        all(
            math.isclose(statistics.fmean(axis), 0, abs_tol=1e-6)
            and math.isclose(statistics.pstdev(axis), 1, abs_tol=1e-6)
            for axis in zip(*all_actions)
        ),
        "归一化后，每个维度的均值为 0，标准差为 1",
    )

    print("\n=== 5. 动作块 ===")
    actions = [frame["action"] for frame in episodes[0]]
    chunk, is_pad = take_action_chunk(actions, len(actions) - 3, args.chunk_size)
    print(f"  从倒数第 3 帧开始，取 {args.chunk_size} 个动作，其中 {sum(is_pad)} 个是填充")
    check(len(chunk) == args.chunk_size, "动作块长度正确")
    check(sum(is_pad) == max(0, args.chunk_size - 3), "填充标记正确，训练时这些位置不计算损失")


def run_rollout(args, dataset):
    k = args.chunk_size
    n = args.n_action_steps or k
    max_steps = args.max_steps or default_max_steps(dataset)
    print(f"\n=== 闭环评估：每种策略 {args.rollouts} 个回合，每回合最多 {max_steps} 步 ===")
    print(f"  动作块策略每次预测 {k} 步，执行前 {n} 步。四种策略使用同一份示范数据。\n")
    settings = [
        ("单步 + 取平均", 1, 1, "mean"),
        ("动作块 + 取平均", k, n, "mean"),
        ("单步 + 随机选一条", 1, 1, "sample"),
        ("动作块 + 随机选一条", k, n, "sample"),
    ]
    results = {}
    for name, chunk_size, n_action_steps, select in settings:
        results[name] = evaluate(
            dataset, chunk_size, select, n_action_steps, args.rollouts, max_steps, args.neighbors, args.seed
        )
    print_summary([(name, summarize(items)) for name, items in results.items()])

    print("\n  如何理解这张表：")
    print("  - 单步 + 取平均：停顿点附近大多是“等待”，平均后几乎不动，容易一直停在原地")
    print("  - 动作块 + 取平均：动作块包含停顿之后的动作，能够出发；但上下两条路线会被平均成中间路线")
    print("  - 单步 + 随机选一条：每一步都重新决定是否出发，等待时间不稳定，推理次数也最多")
    print("  - 动作块 + 随机选一条：一次选定一段完整动作，既能走出停顿，又不会混合两条路线")

    for name in ("单步 + 取平均", "动作块 + 随机选一条"):
        result = results[name][0]
        print(f"\n  第 1 个回合，{name}：{STATUS_NAMES[result['status']]}，共 {result['steps']} 步")
        print(draw_map(result["trajectory"]))


def run_sweep(args, dataset):
    print(f"\n=== 不同的动作块长度：每种 {args.rollouts} 个回合，均为随机选一条，并执行整个动作块 ===")
    rows = []
    for chunk_size in (1, 4, 8, 16, 32):
        results = evaluate(
            dataset,
            chunk_size,
            "sample",
            rollouts=args.rollouts,
            max_steps=args.max_steps,
            neighbors=args.neighbors,
            seed=args.seed,
        )
        rows.append((f"K = {chunk_size}", summarize(results)))
    print_summary(rows)
    print("\n  注意：这里的障碍物和目标都不会移动，因此看不出动作块过长的缺点。")
    print("  真实场景会有意外变化，执行期间不看新的观测，反应就会变慢。")


# ------------------------------------------------------------
# 六、命令行入口
# ------------------------------------------------------------
def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("必须是正整数")
    return value


def parse_args():
    parser = argparse.ArgumentParser(description="动作分块离线演示：数据集结构、归一化与闭环评估")
    parser.add_argument("--mode", choices=["all", "dataset", "rollout", "sweep"], default="all",
                        help="all 依次运行 dataset 和 rollout")
    parser.add_argument("--episodes", type=positive_int, default=40, help="录制多少个示范回合")
    parser.add_argument("--chunk-size", type=positive_int, default=16, help="每次预测多少个动作，即 K")
    parser.add_argument("--n-action-steps", type=positive_int, default=None, help="每次执行多少个动作，默认等于 K")
    parser.add_argument("--neighbors", type=positive_int, default=10, help="检索多少个最相似的示范帧")
    parser.add_argument("--rollouts", type=positive_int, default=100, help="每种策略评估多少个回合")
    parser.add_argument("--max-steps", type=positive_int, default=None, help="每个回合最多多少步，默认比最长的示范多 6 步")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/toy_reach"),
                        help="数据集保存位置，同名文件会被覆盖")
    args = parser.parse_args()

    if args.episodes < 2:
        parser.error("--episodes 至少为 2，才能同时包含两种绕行方向")
    if args.n_action_steps and args.n_action_steps > args.chunk_size:
        parser.error("--n-action-steps 不能大于 --chunk-size")
    return args


def main():
    args = parse_args()
    save_dataset(args.output_dir, record_episodes(args.episodes, args.seed))
    dataset = load_dataset(args.output_dir)
    print(f"已录制 {args.episodes} 个示范回合，保存到 {args.output_dir}")

    if args.mode in ("all", "dataset"):
        run_dataset(args, dataset)
    if args.mode in ("all", "rollout"):
        run_rollout(args, dataset)
    if args.mode == "sweep":
        run_sweep(args, dataset)


if __name__ == "__main__":
    main()
