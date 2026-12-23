#!/usr/bin/env python3
"""直接用 NVIDIA ovphysx 执行 USD 物理，在没有 RTX 的机器上预检控制链。"""
import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ['OVPHYSX_DISABLE_GPU'] = '1'
import numpy as np
import ovstage
from ovphysx import PhysX
from ovphysx.population import physics_population_descs
from ovphysx.samples.python_samples.schema_support import physx_schema_paths
from ovphysx.types import SimObjectType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
JOINT = SimObjectType.ARTICULATION_JOINT
DT = 0.002


class Physics:
    """每次载入一台 CoArm7。ovphysx 角度列用度，ROS 和对外方法用弧度。"""
    def __init__(self, stack, manifest):
        self.manifest = manifest
        self.joints = set(manifest['joint_names'])
        PhysX.set_cpu_mode(True)
        ovstage.population.register_usd_schemas([str(p) for p in physx_schema_paths()])
        stage = ovstage.Stage('coarm7')
        stack.callback(stage.destroy)
        ovstage.population.open_usd_with_desc(
            stage, str(ROOT / 'assets/usd/coarm7.usd'), ordinal=1,
            time=ovstage.population.DEFAULT_TIME, descs=physics_population_descs(rendering=True))
        stage.advance_write_floor(ordinal=1).wait()
        self.engine = engine = PhysX()
        stack.callback(engine.destroy)
        engine.wait_task(engine.attach_ovstage(stage, read_ordinal=1))
        stack.callback(lambda: engine.wait_task(engine.detach_ovstage()))
        self.paths = stack.enter_context(ovstage.PathDictionary(stage))
        self.fields = {self.paths.intern_token(s): s for s in ['jointPosition', 'jointVelocity']}
        self.names_by_list = {}
        # 只在初始化时写状态。之后只更新驱动器目标并读取物理积分结果。
        self.write('jointPosition', manifest['initial_positions'])
        self.write('jointPositionTarget', manifest['initial_positions'])
        self.advance(5)

    def names(self, group):
        key = group.prim_list
        if key not in self.names_by_list:
            names = [path.rsplit('/', 1)[-1] for path in self.paths.get_path_strings(key)]
            if len(names) != len(set(names)) or not set(names).issubset(self.joints):
                raise RuntimeError(f'Unknown or duplicate PhysX joints: {names}')
            self.names_by_list[key] = names
        return self.names_by_list[key]

    def write(self, field, rad):
        seen = set()
        with self.engine.write_sync(JOINT, field) as tx:
            for group in tx.groups:
                names = self.names(group)
                seen.update(names)
                values = np.asarray([math.degrees(rad[n]) for n in names], dtype=np.float32)
                group.tensors[0].assign(values)
                tx.commit_sync(group)
        if seen != self.joints:
            raise RuntimeError(f'Missing drive(s): {self.joints - seen}')

    def read(self):
        result = {'jointPosition': {}, 'jointVelocity': {}}
        with self.engine.read_sync(JOINT, list(result)) as rx:
            for group in rx.groups:
                column = result[self.fields[group.attribute]]
                names = self.names(group)
                column.update(zip(names, np.deg2rad(group.tensors[0].numpy()).tolist()))
        if any(self.joints != field.keys() or not all(map(math.isfinite, field.values()))
               for field in result.values()):
            raise RuntimeError('Incomplete / non-finite PhysX state')
        return result['jointPosition'], result['jointVelocity']

    def advance(self, steps):
        for _ in range(steps):
            self.engine.step_sync(DT)


def serve(sim, steps):
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from ros2.joint_bridge import JointBridge

    rclpy.init()
    node = JointBridge(sim.manifest)
    q, dq = sim.read()
    node.get_logger().info('COARM7_READY: ovphysx CPU, 26 joints, 16 position inputs')
    last = None
    tick = 0
    deadline = time.monotonic()
    try:
        while rclpy.ok() and (steps == 0 or tick < steps):
            rclpy.spin_once(node, timeout_sec=0.)
            target = node.take_targets()
            if target != last:
                sim.write('jointPositionTarget', q if target is None else target)
                last = target
            # 每个控制周期 4 个 2ms 物理步。渲染不参与调度。
            sim.advance(4)
            q, dq = sim.read()
            node.publish_state(q, dq)
            tick += 1
            deadline += 4 * DT
            now = time.monotonic()
            if deadline > now:
                time.sleep(deadline - now)
            elif now - deadline > .04:
                deadline = now
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    args = argparse.ArgumentParser()
    args.add_argument('--steps', type=int, default=0, help='0 keeps the ROS bridge running')
    args.add_argument('--self-test', action='store_true')
    opts = args.parse_args()
    manifest = json.loads((ROOT / 'assets/manifest.json').read_text())
    with ExitStack() as stack:
        sim = Physics(stack, manifest)
        if not opts.self_test:
            serve(sim, opts.steps)
            return
        home = manifest['initial_positions']
        for label, changes in [('home', {}), ('arms', {'L_joint1': .12, 'R_joint1': -.1}),
                               ('grip', {'L_4C2_r_1_joint': .85536, 'R_4C2_r_1_joint': .43}),
                               ('open', {})]:
            goal = dict(home, **changes)
            for k, v in manifest['mimic'].items():
                goal[k] = goal[v['joint']] * v['multiplier'] + v['offset']
            sim.write('jointPositionTarget', goal)
            sim.advance(500)
            q, vel = sim.read()
            err = {n: abs(q[n] - goal[n]) for n in goal}
            print(label, 'max error (rad)', max(err.values()), 'max speed', max(map(abs, vel.values())), flush=True)
            if max(err.values()) > .01:
                raise AssertionError({k: round(v, 5) for k, v in err.items() if v > .005})


if __name__ == '__main__':
    main()
