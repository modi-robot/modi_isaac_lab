"""验证 ROS 桥的关节名称、单位、限幅、过期指令和超时保持。无需 Kit。"""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import rclpy
from sensor_msgs.msg import JointState

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ros2.joint_bridge import JointBridge


class BridgeTest(unittest.TestCase):
    def test_commands(self):
        manifest = json.loads((ROOT / 'assets/manifest.json').read_text())
        rclpy.init(args=[])
        self.addCleanup(rclpy.try_shutdown)
        bridge = JointBridge(manifest)
        self.addCleanup(bridge.destroy_node)

        msg = JointState()
        msg.name = list(reversed(manifest['command_names']))
        msg.position = [float(manifest['initial_positions'][k]) for k in msg.name]
        msg.position[msg.name.index('R_4C2_r_1_joint')] = .41
        msg.position[msg.name.index('L_joint1')] = 100.0
        msg.header.stamp = bridge.get_clock().now().to_msg()
        bridge.receive(msg)
        q = bridge.take_targets()
        self.assertEqual(set(q), set(manifest['joint_names']))
        self.assertAlmostEqual(q['L_joint1'], manifest['limits']['L_joint1']['upper'])
        self.assertAlmostEqual(q['R_4C2_r_1_joint'], .41)
        for child, rule in manifest['mimic'].items():
            self.assertAlmostEqual(q[child], q[rule['joint']] * rule['multiplier'] + rule['offset'])

        # 模拟操作者断开，不能重用已处理的旧报文。
        bridge.last_rx -= .5
        self.assertIsNone(bridge.take_targets())
        bridge.receive(msg)
        self.assertIsNone(bridge.take_targets())
        for fault in ('stale', 'future', 'missing', 'duplicate', 'nonfinite'):
            bad = deepcopy(msg)
            bad.header.stamp = bridge.get_clock().now().to_msg()
            if fault == 'stale':
                bad.header.stamp.sec -= 1
            elif fault == 'future':
                bad.header.stamp.sec += 1
            elif fault == 'missing':
                bad.position.pop()
            elif fault == 'duplicate':
                bad.name[0] = bad.name[1]
            else:
                bad.position[0] = float('nan')
            bridge.receive(bad)
            self.assertIsNone(bridge.take_targets(), fault)


if __name__ == '__main__':
    unittest.main()
