#!/usr/bin/env python3
"""在一个 Isaac Lab 环境中验证 26 个关节、双腕与夹爪，无训练。"""
import argparse
from pathlib import Path
import sys


def run(app, device):
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation

    root = Path(__file__).resolve().parents[1]
    sys.path[0:0] = [str(root), str(root / 'scripts')]
    from robots.coarm7_cfg import COARM7_CFG, MANIFEST
    from run_isaac import DT, test_positions

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device=device))
    sim.set_camera_view([-2.1, 0.0, 1.75], [0.27, 0.0, 0.57])
    light = sim_utils.DomeLightCfg(intensity=1400.0)
    light.func('/World/Sky', light)
    robot = Articulation(cfg=COARM7_CFG)
    sim.reset()
    names = list(robot.joint_names)
    if len(names) != 26 or set(names) != set(MANIFEST['joint_names']):
        raise RuntimeError(f'Isaac Lab 关节和 USD 不一致 {names}')

    home = robot.data.default_joint_pos.clone()
    print(f'CoArm7 Isaac Lab  device={home.device}  DOF={len(names)}', flush=True)
    robot.write_joint_state_to_sim(home, torch.zeros_like(home))
    robot.reset()
    peak = torch.zeros_like(home)
    for step in range(720):
        if not app.is_running():
            raise RuntimeError(f'自检提前退出，执行到第 {step} 步')
        q = test_positions(MANIFEST, step)
        target = home.new_tensor([[q[name] for name in names]])
        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        sim.step(render=step % 8 == 0)
        robot.update(DT)
        peak = torch.maximum(peak, (robot.data.joint_pos - home).abs())

    expected = test_positions(MANIFEST, 288)
    amplitude = (home.new_tensor([[expected[n] for n in names]]) - home).abs()
    error = (robot.data.joint_pos - home).abs().max().item()
    if not torch.isfinite(peak).all() or (peak < 0.5 * amplitude).any() or error > 0.025:
        raise RuntimeError(f'关节反馈未通过，峰值 {peak.tolist()}，返回误差 {error}')
    print(f'PASS  DOF={len(names)}  steps=720  max_final_error_rad={error:.6f}')


def main():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    launcher = AppLauncher(args)
    try:
        from isaaclab.sim import SimulationContext
        try:
            run(launcher.app, args.device)
        finally:
            # 先解除时间线停止时等待恢复播放的回调，无窗口测试才能正常关闭场景。
            SimulationContext.clear_instance()
    finally:
        launcher.app.close()


if __name__ == '__main__':
    main()
