"""Independent second-station physics probe, never used by the trainer.

Run after generating demo.json. The original reset states and first probe are
read only. Station B is 60 mm closer to the base than occupied station A.
"""
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from seed import m, d, ROT, hand, solve

HERE = Path(__file__).resolve().parent
PLACE = np.array([.290, .260, .620])  # solved for L, mirrored into R
FIRST = np.array([.350, -.260, .620])
UP = np.array([0., 0., .060])


def empty_return(t, first, wait):
    """Clear the first installed board while the empty wrist is free to tilt."""
    seed = first + t * (wait - first)
    tip = np.array([.35, .325 - .26*t, .670 + .04*t + .015*np.sin(np.pi*t)])

    def residual(q):
        d.qpos[:7] = q
        mj.mj_kinematics(m, d)
        r = hand.xmat.reshape(3, 3)
        p = hand.xpos + .150*r[:, 2]
        rv = Rotation.from_matrix(ROT @ r.T).as_rotvec()
        return np.r_[(p - tip)/.003, rv/.2, (q - seed)/.20]

    lower, upper = m.jnt_range[:7].T
    return least_squares(residual, seed, bounds=(lower + .014, upper - .014)).x


def build():
    demo = json.loads((HERE / "demo.json").read_text())
    first = np.array(demo["lift"][-1][:7])
    wait = np.array(demo["retract"][-1][:7])
    mid = np.array(demo["receive"][-1][:7])
    second = solve(PLACE + UP, first)
    down = solve(PLACE, second)
    reverse = [empty_return(t, first, wait) for t in np.linspace(0, 1, 12)]
    reverse[0], reverse[-1] = first, wait
    carry = []
    for t in np.linspace(0, 1, 12):
        # Move inboard early so the two parts never sweep through one another.
        xyz = np.array([.290 + .060*(1-t)**5, .26*t,
                        .660 + .020*t - .012*np.sin(np.pi*t)**2])
        q = solve(xyz, mid + t*(second - mid), margin=.040)
        carry.append(q)
    carry[0], carry[-1] = mid, second
    insert = [solve(PLACE + (1-t)*UP, second + t*(down - second))
              for t in np.linspace(0, 1, 9)]
    insert[0], insert[-1] = second, down
    return {
        "returnL": np.array([np.r_[q, -wait] for q in reversed(reverse)]),
        "returnR": np.array([np.r_[wait, -q] for q in reverse]),
        "deliver": np.array([np.r_[wait, -q] for q in carry]),
        "insert": np.array([np.r_[wait, -q] for q in insert]),
    }


def validate(moves):
    mj.mj_resetData(m, d)
    d.qpos[26:29] = FIRST
    gripper = [i for i in range(m.ngeom)
               if m.body(m.geom_bodyid[i]).name.startswith("R_4C2_")]
    vertices = {}
    for i in gripper:
        mesh = m.mesh(m.geom_dataid[i])
        start = mesh.vertadr[0]
        vertices[i] = m.mesh_vert[start:start+mesh.vertnum[0]]
    half = np.array([.008, .085, .030])
    wrist = d.body("R_4C2_base_link")
    for name, section in moves.items():
        min_grip = .2
        min_board = .2
        for a, b in zip(section, section[1:]):
            for q in np.linspace(a, b, 21):
                d.qpos[:7], d.qpos[13:20] = q[:7], q[7:]
                for grip in (.45, .655):
                    d.qpos[7:13] = d.qpos[20:26] = grip
                    mj.mj_forward(m, d)
                    if d.ncon:
                        raise ValueError(f"Unexpected contact in {name}")
                    for i, v in vertices.items():
                        points = v @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i] - FIRST
                        gap = np.maximum(points.min(0), -points.max(0)) - half
                        min_grip = min(min_grip, np.linalg.norm(np.maximum(0., gap)))
                if name in ("deliver", "insert"):
                    # Conservative axis-aligned bound for a nominally held part.
                    r = wrist.xmat.reshape(3, 3)
                    center = wrist.xpos + r @ [.065, 0., .140]
                    gap = np.abs(FIRST - center) - half - np.abs(r) @ half[[1, 0, 2]]
                    min_board = min(min_board, np.linalg.norm(np.maximum(0., gap)))
        print(name, "gripper clearance mm", round(1e3 * min_grip, 3),
              "board clearance mm", round(1e3 * min_board, 3) if min_board < .2 else "n/a")
        if min_board < .01 or min_grip < .005:
            raise ValueError("Insufficient clearance from installed board")


if __name__ == "__main__":
    poses = build()
    validate(poses)
    packed = {k: np.round(v, 10).tolist() for k, v in poses.items()}
    (HERE / "second.json").write_text(json.dumps(packed, indent=1) + "\n")
