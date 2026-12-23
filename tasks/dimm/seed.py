"""Offline, independent reset poses for a two-handed DIMM insertion task.

The JSON files contain joint angles in radians, not an action sequence.
All coordinates are metres in the CoArm7 base frame. Run with MuJoCo 3.3.7,
NumPy and SciPy. The board is an unrestrained 16 x 170 x 60 mm box.
"""
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
MUJOCO = Path(os.environ.get("COARM7_MUJOCO_DIR", Path(__file__).resolve().parents[3] / "modi_coarm7_mujoco")).expanduser().resolve()
MODEL = MUJOCO / "assets/robot.xml"
CENTER = np.array([.35, 0., .66])
GRIP = np.array([0., 0., .130])
HALF_SPAN = .065
GRIP_HEIGHT = .010
OPEN = .45
NEAR = .653
CONTACT = .655
REFERENCE = np.array([-.75, -1.60, 1.05, -1.4, -.56, -.85, -.85])


def with_dimm():
    """Retain the robot's original collision meshes and exclusions."""
    xml = MODEL.read_text().split("<keyframe>")[0] + "</mujoco>"
    xml = xml.replace('"meshes/', f'"{MODEL.parent}/meshes/')
    xml = xml.replace('"../assets/components/', f'"{MODEL.parent}/components/')
    board = """
    <body name="dimm">
      <freejoint/>
      <inertial mass=".060" pos="0 0 0" diaginertia=".0001625 .00001928 .00014578"/>
      <geom type="box" size=".008 .085 .030" friction="1 .005 .0001"/>
    </body>
    """
    return mj.MjModel.from_xml_string(xml.replace("</worldbody>", board + "</worldbody>"))


class ResetSampler:
    def __init__(self):
        self.m = with_dimm()
        self.d = mj.MjData(self.m)
        self.arms = np.array([[self.m.joint(f"{s}_joint{i}").id for i in range(1, 8)]
                              for s in "LR"])
        self.fingers = np.array([i for i in range(self.m.njnt)
                                 if "_4C2_" in self.m.joint(i).name])
        self.hands = [self.d.body(s + "_4C2_base_link") for s in "LR"]
        self.board = self.d.body("dimm").id
        self.pads = {self.d.body(f"{s}_4C2_{jaw}_3").id for s in "LR" for jaw in "lr"}

    def solve(self, center, side):
        # The palm's Z axis points down, the closing axis (local Y) along X.
        sign = 1 - 2 * side
        ori = np.array([[0., -sign, 0.], [-sign, 0., 0.], [0., 0., -1.]])
        target = center + [0., sign * HALF_SPAN, GRIP_HEIGHT] - ori @ GRIP
        ids = self.arms[side]
        lower, upper = self.m.jnt_range[ids].T
        q = sign * REFERENCE
        hand = self.hands[side]
        jac = np.zeros((6, self.m.nv))
        for _ in range(24):
            self.d.qpos[ids] = q
            mj.mj_kinematics(self.m, self.d)
            mj.mj_comPos(self.m, self.d)
            rotation = ori @ hand.xmat.reshape(3, 3).T
            err = np.r_[target - hand.xpos, .2 * Rotation.from_matrix(rotation).as_rotvec()]
            if np.linalg.norm(err) < 1e-10:
                if np.any(q < lower + .025) or np.any(q > upper - .025):
                    return None
                return q.round(10)
            mj.mj_jacBody(self.m, self.d, jac[:3], jac[3:], hand.id)
            a = jac[:, ids]
            a[3:] *= .2
            damp = min(.00035, err @ err + 1e-9)
            delta = a.T @ np.linalg.solve(a @ a.T + damp * np.eye(6), err)
            q += delta / max(1., np.max(abs(delta)) / .42)
        return None

    def place(self, pair, center, grip):
        mj.mj_resetData(self.m, self.d)
        self.d.qpos[self.arms] = pair
        self.d.qpos[self.fingers] = grip
        self.d.qpos[-7:-4] = center
        mj.mj_forward(self.m, self.d)

    def reset(self, center):
        center = np.asarray(center, dtype=float).round(7)
        pair = [self.solve(center, side) for side in range(2)]
        if any(q is None for q in pair):
            return None
        # Approach and pre-grip must be collision-free. At .655 rad check that
        # all four pads actually reach the board, with less than 25 um overlap.
        for grip in (OPEN, .55, NEAR):
            self.place(pair, center, grip)
            if self.d.ncon:
                return None
        self.place(pair, center, CONTACT)
        touched = set()
        for contact in self.d.contact:
            bodies = set(self.m.geom_bodyid[contact.geom])
            if self.board not in bodies or contact.dist < -25e-6:
                return None
            touched.update(bodies - {self.board})
        if touched != self.pads:
            return None
        return dict(center=center.tolist(), yaw=0., q=np.array(pair).tolist())


def generate():
    sampler = ResetSampler()
    offsets = [(0., 0., 0.), (-.03, 0., 0.), (.03, 0., 0.)]
    offsets.extend((dx, dy, dz) for dx in (-.02, 0., .02) for dy in (-.015, 0., .015)
                   for dz in (-.015, 0., .015) if (dx, dy, dz) != (0., 0., 0.))
    poses = [sampler.reset(CENTER + offset) for offset in offsets]
    down = sampler.reset(CENTER - [0., 0., .04])
    if down is None or any(item is None for item in poses):
        raise RuntimeError("A required reset pose is infeasible")
    rng = np.random.default_rng(221250)
    for delta in rng.uniform([-.025, -.020, -.020], [.025, .020, .020], size=(500, 3)):
        pose = sampler.reset(CENTER + delta)
        if pose is not None:
            poses.append(pose)
        if len(poses) >= 128:
            break
    if len(poses) != 128:
        raise RuntimeError("Insufficient valid reset poses")
    (HERE / "starts.json").write_text(json.dumps(poses, indent=1) + "\n")
    (HERE / "check_down.json").write_text(json.dumps(down, indent=1) + "\n")
    print(f"Validated {len(poses)} independent reset poses plus one downward check.")


if __name__ == "__main__":
    generate()
