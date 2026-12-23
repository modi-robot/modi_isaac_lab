#!/usr/bin/env python3
"""Isaac Sim 5.1 独立入口。仅在启动和复位时写关节状态，之后由 PhysX 驱动。"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
DT = 0.002


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headless', action='store_true', help='关闭图形窗口')
    parser.add_argument('--compact', action='store_true', help='缩小 Kit 窗口，与 RViz 并排显示')
    parser.add_argument('--steps', type=int, default=0, help='物理步数，0 表示连续运行')
    parser.add_argument('--no-ros', action='store_true', help='仅加载并保持初态')
    parser.add_argument('--self-test', action='store_true', help='独立验证双腕与两爪，需配合 --no-ros')
    args = parser.parse_args()
    if args.steps < 0:
        parser.error('--steps 必须非负')
    if args.self_test and (not args.no_ros or args.steps):
        parser.error('自检使用固定 720 步，需传 --no-ros 并省略 --steps')
    if args.self_test:
        args.steps = 720
    return args


def test_positions(manifest, step):
    """原位起步，各侧手腕反向旋转，两爪小幅闭合，最后回到初始姿态。"""
    amplitude = (0.5 - 0.5 * math.cos(2.0 * math.pi * min(step, 576) / 576))
    target = manifest['initial_positions'].copy()
    target['L_joint7'] += 0.12 * amplitude
    target['R_joint7'] -= 0.12 * amplitude
    target['L_4C2_r_1_joint'] += 0.28 * amplitude
    target['R_4C2_r_1_joint'] += 0.18 * amplitude
    for child, link in manifest['mimic'].items():
        target[child] = target[link['joint']] * link['multiplier'] + link['offset']
    return target


def run(app, args, manifest, asset, node):
    # Kit 初始化完成后才导入仿真模块。
    import numpy as np
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import FixedCuboid
    from isaacsim.core.prims import SingleArticulation
    from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
    from isaacsim.core.utils.types import ArticulationAction
    from pxr import UsdLux

    if node is not None:
        import rclpy

    world = World(stage_units_in_meters=1.0, physics_dt=DT, rendering_dt=DT, backend='numpy')
    path = '/World/CoArm7'
    add_reference_to_stage(usd_path=str(asset), prim_path=path)
    robot = world.scene.add(SingleArticulation(prim_path=path, name='coarm7'))
    # 使用本地几何，避免地面材质触发在线资产下载。
    world.scene.add(FixedCuboid(
        prim_path='/World/Floor', name='floor', position=np.array([0.0, 0.0, -0.026]),
        scale=np.array([8.0, 8.0, 0.05]), size=1.0, color=np.array([0.12, 0.155, 0.20])))
    UsdLux.DomeLight.Define(get_current_stage(), '/World/Sky').CreateIntensityAttr(650.0)
    if not args.headless:
        from isaacsim.core.utils.viewports import set_camera_view
        eye = [-1.18, 0.0, 1.88] if args.compact else [-2.1, 0.0, 1.75]
        set_camera_view(eye=np.array(eye), target=np.array([0.27, 0.0, 0.57]))
        if args.compact:
            from pxr import UsdGeom
            camera = UsdGeom.Camera.Get(get_current_stage(), '/OmniverseKit_Persp')
            if camera:
                camera.GetFocalLengthAttr().Set(camera.GetFocalLengthAttr().Get() * 1.39)

    world.reset()
    names = list(robot.dof_names)
    if len(names) != 26 or set(names) != set(manifest['joint_names']):
        raise RuntimeError(f'PhysX 关节和清单不匹配，实测 {names}')
    home = np.array([manifest['initial_positions'][n] for n in names], dtype=np.float32)
    robot.set_joint_positions(home)
    robot.set_joint_velocities(np.zeros_like(home))
    target = home.copy()
    peak = np.zeros_like(home)
    connected = False
    step = 0
    deadline = time.monotonic()
    while app.is_running() and (not args.steps or step < args.steps):
        if world.is_stopped():
            break
        if not world.is_playing():
            world.render()
            deadline = time.monotonic()
            continue
        if args.self_test:
            sample = test_positions(manifest, step)
            target = np.array([sample[n] for n in names], dtype=np.float32)
        elif node is not None:
            if not rclpy.ok():
                break
            rclpy.spin_once(node, timeout_sec=0.0)
            sample = node.take_targets()
            if sample is not None:
                target = np.array([sample[n] for n in names], dtype=np.float32)
                connected = True
            elif connected:
                # 刚失联时只采样一次，保持当前位置，不回零也不重放旧目标。
                target = robot.get_joint_positions().copy()
                connected = False
        if not np.isfinite(target).all():
            raise RuntimeError('非有限控制目标')
        robot.apply_action(ArticulationAction(joint_positions=target))
        world.step(render=not args.headless and step % 8 == 0)
        step += 1
        q, dq = robot.get_joint_positions(), robot.get_joint_velocities()
        if not np.isfinite(q).all() or not np.isfinite(dq).all():
            raise RuntimeError(f'第 {step} 步反馈异常')
        if node is not None and step % 4 == 0:
            node.publish_state(dict(zip(names, q.tolist())), dict(zip(names, dq.tolist())))
        if step == 4:
            print(f'COARM7_READY  DOF={len(names)}  ROS={node is not None}', flush=True)
        if args.self_test:
            np.maximum(peak, np.abs(q - home), out=peak)
        if node is not None:
            deadline = max(deadline + DT, time.monotonic())
            time.sleep(max(0.0, deadline - time.monotonic()))

    if args.steps and step != args.steps:
        raise RuntimeError(f'仅运行 {step}/{args.steps} 步')
    if args.self_test:
        expected = test_positions(manifest, 288)
        requested = np.abs(np.array([expected[n] for n in names], dtype=np.float32) - home)
        if np.any(peak < 0.5 * requested) or np.max(np.abs(q - home)) > 0.025:
            raise RuntimeError(f'关节未按预期运动或复位，峰值 {dict(zip(names, peak.tolist()))}')
        print(f'PASS  steps={step}  max_final_error_rad={np.max(np.abs(q - home)):.6f}')


def main():
    args = parse_args()
    manifest = json.loads((ROOT / 'assets/manifest.json').read_text())
    asset = ROOT / 'assets' / manifest['asset']
    if hashlib.sha256(asset.read_bytes()).hexdigest() != manifest['usd_sha256']:
        raise RuntimeError('USD 和清单来自不同构建，请重新生成或同步 assets 目录')
    from isaacsim import SimulationApp
    config = {'headless': args.headless}
    if args.compact and not args.headless:
        config.update(hide_ui=True, window_width=590, window_height=665,
                      width=590, height=665, anti_aliasing=2,
                      extra_args=['--/app/window/center=false', '--/app/window/x=690',
                                  '--/app/window/y=54'])
    app = SimulationApp(config)
    node = None
    context_started = False
    try:
        if not args.no_ros:
            from isaacsim.core.utils.extensions import enable_extension
            enable_extension('isaacsim.ros2.bridge')
            app.update()
            import rclpy
            sys.path.insert(0, str(ROOT))
            from ros2.joint_bridge import JointBridge
            rclpy.init(args=[])
            context_started = True
            node = JointBridge(manifest)
        run(app, args, manifest, asset, node)
    finally:
        if node is not None:
            node.destroy_node()
        if context_started and rclpy.ok():
            rclpy.shutdown()
        app.close()


if __name__ == '__main__':
    main()
