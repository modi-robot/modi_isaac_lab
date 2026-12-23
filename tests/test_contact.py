"""使用独立的 NVIDIA ovphysx 进程验证量规对两爪的影响。先运行 build_gauge.py。"""
from contextlib import ExitStack
import hashlib
import os
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
TEST_ROOT = Path(os.environ.get("COARM7_GAUGE_DIR", Path.cwd() / "var/usd-check")).expanduser().resolve()
CLOSED = .85536


def main():
    sys.path.insert(0, str(ROOT / "scripts"))
    import physx_cpu

    manifest = json.loads((ROOT / "assets/manifest.json").read_text())
    copy = TEST_ROOT / "assets" / manifest["asset"]
    if not copy.is_file() or not copy.with_suffix(".sha256").is_file():
        raise FileNotFoundError("请先执行 tests/build_gauge.py 生成带量规的 USD 副本")
    digest = hashlib.sha256((ROOT / "assets" / manifest["asset"]).read_bytes()).hexdigest()
    if digest != copy.with_suffix(".sha256").read_text():
        raise RuntimeError("源模型已更新。请重新运行 tests/build_gauge.py")
    # 比较相同控制指令下空载与受阻的稳态反馈，不直接向关节写入测量角。
    for blocked in (False, True):
        physx_cpu.ROOT = TEST_ROOT if blocked else ROOT
        check_grasp(physx_cpu, manifest, blocked)
    print("PASS: 24 mm gauge blocks only the left gripper, both reopen")


def check_grasp(physx_cpu, manifest, blocked):
    label = "gauge" if blocked else "free"
    with ExitStack() as stack:
        sim = physx_cpu.Physics(stack, manifest)
        for phase, goal in [("initial", 0.), ("close", CLOSED), ("open", 0.)]:
            command = dict(manifest["initial_positions"])
            for side in "LR":
                command[side + "_4C2_r_1_joint"] = goal
            for name, rule in manifest["mimic"].items():
                command[name] = command[rule["joint"]] * rule["multiplier"] + rule["offset"]
            sim.write("jointPositionTarget", command)
            sim.advance(400)
            samples = []
            for _ in range(100):
                sim.advance(1)
                q, _ = sim.read()
                samples.append(q)
            for side in "LR":
                key = side + "_4C2_r_1_joint"
                window = [s[key] for s in samples]
                print(f"{label} {phase} {side} [{min(window):.5f}, {max(window):.5f}] rad",
                      flush=True)
                if phase == "close" and blocked and side == "L":
                    # 指尖对应的前两段关节可以受阻。此模型未加入物理四连杆闭环，
                    # 其余两个平行驱动关节仍可能到达目标。
                    for finger in ("l", "r"):
                        for segment in (1, 3):
                            name = f"L_4C2_{finger}_{segment}_joint"
                            if not all(.25 < s[name] < CLOSED - .08 for s in samples):
                                raise AssertionError(f"{name} 未稳定受阻")
                else:
                    for name in command:
                        if name.startswith(side + "_4C2_"):
                            if max(abs(s[name] - command[name]) for s in samples) >= .01:
                                raise AssertionError(f"{label} {phase} {name} 未到达目标")


if __name__ == "__main__":
    main()
