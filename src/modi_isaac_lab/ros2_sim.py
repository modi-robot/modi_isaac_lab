"""Run a single CoArm7 simulation with namespaced ROS 2 JointState I/O."""

import argparse
import math

from .scene import ASSETS, DT, create_scene, simulation_cfg
from .tasks.manager_based.coarm7_manipulation.asset_paths import MANIFEST


def apply_command(names, positions, targets):
    """Validate the entire message before changing any target. Units are radians."""
    if len(names) != len(positions) or len(set(names)) != len(names):
        raise ValueError("Expected one position per unique joint")
    updates = {}
    for key, angle in zip(names, positions):
        if key not in targets or key not in MANIFEST["command_names"] or not math.isfinite(angle):
            raise ValueError(f"Invalid joint command: {key}")
        limit = MANIFEST["limits"][key]
        if not limit["lower"] <= angle <= limit["upper"]:
            raise ValueError(f"Joint outside limits: {key}")
        updates[key] = angle
    for key, follower in MANIFEST["mimic"].items():
        if follower["joint"] in updates:
            updates[key] = updates[follower["joint"]] * follower["multiplier"] + follower["offset"]
    targets.update(updates)


def serve(world, scene, asset):
    import time

    import rclpy
    import torch
    from sensor_msgs.msg import JointState

    robot = scene["robot"]
    names = list(robot.joint_names)
    targets = {key: MANIFEST["initial_positions"][key] for key in names}
    rclpy.init(args=[])
    node = rclpy.create_node("modi_isaac_lab", namespace="/coarm7_" + asset)
    pub = node.create_publisher(JointState, "joint_states", 10)

    def receive(msg):
        try:
            apply_command(msg.name, msg.position, targets)
        except ValueError as exc:
            node.get_logger().warning(str(exc))

    node.create_subscription(JointState, "joint_command", receive, 1)
    try:
        while world.is_running() and rclpy.ok():
            start = time.monotonic()
            rclpy.spin_once(node, timeout_sec=0.0)
            command = torch.tensor([[targets[n] for n in names]], dtype=torch.float32, device=robot.device)
            robot.actuators.target_command.set_position_index(value=command)
            scene.write_data_to_sim()
            world.step()
            scene.update(DT)
            state = JointState()
            state.header.stamp = node.get_clock().now().to_msg()
            state.name = names
            state.position = robot.data.joint_pos.torch[0].tolist()
            state.velocity = robot.data.joint_vel.torch[0].tolist()
            pub.publish(state)
            time.sleep(max(0.0, DT - (time.monotonic() - start)))
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    from isaaclab import sim
    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", choices=ASSETS, default="cell")
    parser.add_argument("--backend", choices=("physx", "newton"), default="physx")
    add_launcher_args(parser)
    parser.set_defaults(visualizer=["kit"])
    args = parser.parse_args()
    cfg = simulation_cfg(args.backend, args.device, 1)
    with launch_simulation(cfg, args):
        world = sim.SimulationContext(cfg)
        scene = create_scene(args.asset)
        world.reset()
        serve(world, scene, args.asset)


if __name__ == "__main__":
    main()
