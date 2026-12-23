"""Portable launchers and preflight checks. Kit is only loaded by a requested script."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import sys

if __package__:
    from .registry import TASKS, register_tasks
else:
    from registry import TASKS, register_tasks

ROOT = Path(__file__).resolve().parent
ASSET = "usd/coarm7.usd"
RUNNERS = {
    "sim": "scripts/run_isaac.py",
    "smoke": "examples/isaac_lab_smoke.py",
    "cpu": "scripts/physx_cpu.py",
}
TRAINERS = {
    "ball": ("scripts/train_ball.py", "参考抛接轨迹，PPO 修正 6 项参数"),
    "free-pass": ("scripts/train_free_pass.py", "自由传球，PPO 输出 16 维动作"),
    "line": ("scripts/train_line.py", "传送带抓取、交接与入槽，PPO 输出 16 维动作"),
}


def check_manifest(manifest, asset):
    if manifest["asset"] != ASSET or manifest["root"] != "/CoArm7":
        raise ValueError("模型路径或根节点不符")
    if hashlib.sha256(asset.read_bytes()).hexdigest() != manifest["usd_sha256"]:
        raise ValueError("USD SHA-256 与 manifest.json 不一致")
    names = set(manifest["joint_names"])
    commands = set(manifest["command_names"])
    followers = manifest["mimic"]
    if (len(names) != 26 or len(manifest["joint_names"]) != 26
            or len(commands) != 16 or len(manifest["command_names"]) != 16
            or set(followers) != names - commands or len(followers) != 10):
        raise ValueError("需要 16 个独立关节和 10 个从动关节，名称不可重复")
    home = manifest["initial_positions"]
    for name in names:
        limit = manifest["limits"][name]
        if not (math.isfinite(home[name]) and limit["lower"] <= home[name] <= limit["upper"]):
            raise ValueError(f"{name} 初始值越界")
    for name, rule in followers.items():
        origin = rule["joint"]
        if origin not in commands or not math.isclose(
                home[name], home[origin] * rule["multiplier"] + rule["offset"], abs_tol=1e-7):
            raise ValueError(f"{name} 联动配置无效")


def check_usd(asset, manifest):
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(asset))
    if (str(stage.GetDefaultPrim().GetPath()) != manifest["root"]
            or UsdGeom.GetStageUpAxis(stage) != "Z"
            or UsdGeom.GetStageMetersPerUnit(stage) != 1.0):
        raise ValueError("USD 根节点、坐标轴或长度单位不符")
    bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    joints = [p.GetName() for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
    if len(bodies) != 45 or sorted(joints) != sorted(manifest["joint_names"]):
        raise ValueError("USD 刚体或关节与模型清单不一致")
    print("PASS OpenUSD /CoArm7 · 45 rigid bodies · 26 revolute joints · Z up · m")


def check(root=ROOT, usd=False):
    manifest = json.loads((root / "assets/manifest.json").read_text(encoding="utf-8"))
    asset = root / "assets" / ASSET
    check_manifest(manifest, asset)
    for path in ("ball/poses", "dimm/starts", "free_pass/starts", "line/starts"):
        data = root / "tasks" / (path + ".json")
        if not json.loads(data.read_text(encoding="utf-8")):
            raise ValueError(f"缺少初态数据 {data}")
    bank = json.loads((root / "tasks/bimanual/targets.json").read_text())
    if [len(side) for side in bank["targets"]] != [256, 256]:
        raise ValueError("Incomplete Reach target set")
    paths = ["registry.py", "scripts/lab.py", "agents/lab_runner.py",
             "tasks/bimanual/config.py", "tasks/bimanual/env.py", "tasks/bimanual/terms.py",
             *RUNNERS.values(), *(script for script, _ in TRAINERS.values()),
             "robots/coarm7_cfg.py", "agents/ball_ppo.py", "ros2/joint_bridge.py",
             "tasks/ball/lab_scene.py", "tasks/ball/exchange.py", "tasks/dimm/scene.py",
             "tasks/free_pass/world.py", "tasks/free_pass/task.py",
             "tasks/line/world.py", "tasks/line/task.py"]
    for path in paths:
        compile((root / path).read_bytes(), str(path), "exec")
    print("PASS USD SHA-256 · 16 commands + 10 followers · 2 Gym tasks + 3 legacy trainers (static)")
    if usd:
        check_usd(asset, manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="coarm7-isaac", description=__doc__,
        epilog="train / play --task <ID> 运行原生 Isaac Lab 任务。check [--usd] [--gym] 可选验证资产与注册。")
    parser.add_argument("--dry-run", action="store_true", help="只打印将执行的命令")
    parser.add_argument("command", choices=["check", "asset", "list", *RUNNERS, "train", "play"])
    parser.add_argument("args", nargs=argparse.REMAINDER)
    opts = parser.parse_args(argv)
    if opts.command == "check":
        if set(opts.args) - {"--usd", "--gym"}:
            parser.error("用法 coarm7-isaac check [--usd] [--gym]")
        try:
            check(usd="--usd" in opts.args)
            if "--gym" in opts.args:
                register_tasks()
                print("PASS Gymnasium " + ", ".join(TASKS))
        except ImportError as exc:
            parser.error(f"{exc}。请为 --usd 安装 requirements-usd.txt，为 --gym 安装 gymnasium")
        except (OSError, KeyError, ValueError, TypeError, SyntaxError, RuntimeError) as exc:
            parser.error(str(exc))
        return
    if opts.command in ("asset", "list"):
        if opts.args:
            parser.error("该命令不接受额外参数")
        if opts.command == "asset":
            print(ROOT / "assets" / ASSET)
        else:
            for task_id, (_, detail) in TASKS.items():
                print(f"{task_id:40} {detail}")
            for name, (path, detail) in TRAINERS.items():
                print(f"{name:10} {path:30} {detail}")
        return
    if opts.command == "play" or (opts.command == "train" and opts.args and opts.args[0].startswith("-")):
        check_args = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        check_args.add_argument("--task", choices=TASKS, required=not any(
            flag in opts.args for flag in ("-h", "--help")))
        check_args.parse_known_args(opts.args)
        command = [sys.executable, "-m", "coarm7_isaac_lab.scripts.lab", opts.command, *opts.args]
    elif opts.command == "train":
        if not opts.args or opts.args[0] not in TRAINERS:
            parser.error("train 需要以下任务之一 " + ", ".join(TRAINERS))
        script = TRAINERS[opts.args.pop(0)][0]
        command = [sys.executable, str(ROOT / script), *opts.args]
    else:
        command = [sys.executable, str(ROOT / RUNNERS[opts.command]), *opts.args]
    if opts.dry_run:
        print(shlex.join(command))
        return
    os.execv(command[0], command)


if __name__ == "__main__":
    main()
