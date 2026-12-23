"""Regenerate the TCP target set offline from the sibling CoArm7 MJCF (no trajectories)."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# coarm7_description/urdf/coarm7.urdf.xacro: {L,R}_4C2_ee_link_4_joint.
OFFSET = 0.147469863647503


def generate(model_path):
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    joints = [[model.joint(f"{side}_joint{i}").id for i in range(1, 8)] for side in "LR"]
    arm = model.jnt_qposadr[joints]
    limits = model.jnt_range[joints]
    hands = [data.body(f"{side}_4C2_base_link") for side in "LR"]
    states = json.loads((ROOT / "tasks/line/starts.json").read_text())
    q = states["pick_up"]["q"][0]
    start = np.array([q, np.negative(q)])
    rng = np.random.default_rng(708)
    data.qpos[:] = 0

    def pose(angles, offset=OFFSET):
        data.qpos[arm] = angles
        mujoco.mj_forward(model, data)
        return np.stack([np.r_[h.xpos + offset * h.xmat.reshape(3, 3)[:, 2], h.xquat] for h in hands])

    initial = pose(start)
    if data.ncon:
        raise ValueError("Initial pose in collision")
    bank = [[], []]
    for _ in range(5000):
        target = np.clip(start + rng.uniform(-.32, .32, size=(2, 7)),
                         limits[:, :, 0] + .03, limits[:, :, 1] - .03)
        poses = pose(target)
        if data.ncon:
            continue
        for side, hand in enumerate(poses):
            distance = np.linalg.norm(hand[:3] - initial[side, :3])
            alignment = abs(hand[3:] @ initial[side, 3:])
            if (.07 < distance < .24 and .15 < hand[0] and .17 < (-1)**side * hand[1]
                    and .46 < hand[2] and alignment > .87 and len(bank[side]) < 256):
                bank[side].append(hand.round(8).tolist())
        if min(map(len, bank)) == 256:
            break
    else:
        raise ValueError("Too few feasible goals")
    pick = np.array(states["pick"]["q"][0])
    lift_start = np.stack((pick, -pick))
    lift_pose = pose(lift_start, .130)
    if data.ncon:
        raise ValueError("Lift initial pose in collision")
    return dict(tcp_offset=OFFSET, start_q=start.tolist(), start_pose=initial.tolist(), targets=bank,
                lift_tcp_offset=.130, lift_start_q=lift_start.tolist(), lift_start_pose=lift_pose.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT.parent / "modi_coarm7_mujoco/assets/robot.xml")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(generate(args.model), separators=(",", ":")) + "\n")
