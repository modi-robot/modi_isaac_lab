"""以关节名绑定 16 个独立指令与 26 个反馈。对外始终使用弧度和秒。"""
from math import isfinite
import time

from rclpy.node import Node
from sensor_msgs.msg import JointState


class JointBridge(Node):
    def __init__(self, manifest):
        super().__init__('coarm7_isaac_bridge')
        self.names = list(manifest['joint_names'])
        self.drives = set(manifest['command_names'])
        self.followers = manifest['mimic']
        self.bounds = manifest['limits']
        if (len(self.names) != 26 or len(self.drives) != 16 or len(self.followers) != 10
                or self.drives | self.followers.keys() != set(self.names)
                or any(v['joint'] not in self.drives for v in self.followers.values())):
            raise ValueError('Invalid CoArm7 joint manifest')
        self.state = self.create_publisher(JointState, '/coarm7/isaac/state', 1)
        self.create_subscription(JointState, '/coarm7/isaac/command', self.receive, 1)
        self.command = None
        self.last_rx = 0.0
        self.last_stamp = 0

    def receive(self, frame):
        stamp = frame.header.stamp.sec * 10**9 + frame.header.stamp.nanosec
        age = self.get_clock().now().nanoseconds - stamp
        if (not -20_000_000 <= age <= 250_000_000 or stamp <= self.last_stamp or
                len(frame.name) != 16 or set(frame.name) != self.drives or
                len(frame.position) != 16 or not all(map(isfinite, frame.position))):
            self.get_logger().warning('Dropped invalid or stale target', throttle_duration_sec=3.0)
            return
        targets = {}
        for name, value in zip(frame.name, frame.position):
            limit = self.bounds[name]
            targets[name] = max(limit['lower'], min(value, limit['upper']))
        for name, desc in self.followers.items():
            value = targets[desc['joint']] * desc['multiplier'] + desc['offset']
            limit = self.bounds[name]
            targets[name] = max(limit['lower'], min(value, limit['upper']))
        self.last_stamp = stamp
        self.command = targets
        self.last_rx = time.monotonic()

    def take_targets(self):
        if self.command is not None and time.monotonic() - self.last_rx > .35:
            self.get_logger().warning('No fresh command. Holding measured angles.')
            self.command = None
        return self.command

    def publish_state(self, positions, velocities):
        frame = JointState()
        frame.name = self.names
        frame.position = [float(positions[n]) for n in self.names]
        frame.velocity = [float(velocities[n]) for n in self.names]
        if not all(map(isfinite, frame.position)) or not all(map(isfinite, frame.velocity)):
            raise RuntimeError('Non-finite PhysX feedback')
        frame.header.stamp = self.get_clock().now().to_msg()
        self.state.publish(frame)
