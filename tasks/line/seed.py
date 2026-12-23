"""CoArm7 conveyor reset states. Offline geometric checks only, no trainer."""
from pathlib import Path
import json
import os

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
MUJOCO = Path(os.environ.get("COARM7_MUJOCO_DIR", Path(__file__).resolve().parents[3] / "modi_coarm7_mujoco")).expanduser().resolve()
MODEL = MUJOCO / "assets/robot.xml"
TRANSFER = np.array([.35, 0., .66])
PICK = np.array([.35, .26, .62])
UP = np.array([0., 0., .06])
Q_CENTER = np.array([-.75, -1.60, 1.05, -1.4, -.56, -.85, -.85])
Q_END = np.array([-.8, -1.3, 1.95, -1.15, .8, -1., .8])


def load_model():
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


m = load_model()
d = mj.MjData(m)
hand = d.body("L_4C2_base_link")
J = np.zeros((6, m.nv))
ROT = np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])
OFFSET = np.array([0., .065, .140])


def solve(center, seed, margin=.015):
    """Damped least squares for the left hand. Mirror all seven axes for right."""
    low, high = m.jnt_range[:7].T
    low, high = low + margin, high - margin
    q = seed.copy()
    for _ in range(60):
        d.qpos[:7] = q
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        rot = Rotation.from_matrix(ROT @ hand.xmat.reshape(3, 3).T)
        e = np.r_[center + OFFSET - hand.xpos, .2 * rot.as_rotvec()]
        if np.linalg.norm(e) < 2e-11:
            return q
        mj.mj_jacBody(m, d, J[:3], J[3:], hand.id)
        a = J[:, :7].copy()
        a[3:] *= .20
        for _ in range(7):
            damp = min(.00035, e @ e + 1e-9)
            dq = a.T @ np.linalg.solve(a @ a.T + damp * np.eye(6), e)
            blocked = ((q <= low + 1e-6) & (dq < 0)) | ((q >= high-1e-6) & (dq > 0))
            if not np.any(blocked):
                break
            a[:, blocked] = 0.
        q = np.clip(q + dq / max(1., np.max(abs(dq))/.42), low, high)
    raise ValueError(f"Cannot reach {center} from {seed}")


def check(ql, qr, center, active):
    """Reject robot self-contacts and unintended contacts with a free board."""
    mj.mj_resetData(m, d)
    d.qpos[:7] = ql
    d.qpos[13:20] = qr
    d.qpos[26:29] = center
    for grip in (.45, .653, .655):
        d.qpos[7:13] = d.qpos[20:26] = grip
        mj.mj_forward(m, d)
        expected = ({s + "_4C2_" + j + "_3" for s in active for j in "lr"}
                    if grip == .655 else set())
        actual = set()
        for c in d.contact:
            bodies = {m.body(m.geom_bodyid[gid]).name for gid in c.geom}
            if "dimm" not in bodies or c.dist < -25e-6:
                raise ValueError(f"Collision {bodies} at {center}")
            actual |= bodies - {"dimm"}
        if actual != expected:
            raise ValueError(f"Contact mismatch {actual}, expected {expected}")


def reset_states():
    center = solve(TRANSFER, Q_CENTER)
    wait = solve(TRANSFER + UP, center)
    lift = solve(PICK + UP, Q_END, .045)
    pick = solve(PICK, lift)
    states = {}

    def add(name, xyz, ql, qr, active):
        check(ql, qr, xyz, active)
        states[name] = {"center": xyz.round(8).tolist(), "q": np.round([ql, qr], 10).tolist()}

    add("transfer", TRANSFER, center, -center, "LR")
    add("pick", PICK, pick, -wait, "L")
    add("pick_up", PICK + UP, lift, -wait, "L")
    mirrored = PICK * [1., -1., 1.]
    add("place", mirrored, wait, -pick, "R")
    add("place_up", mirrored + UP, wait, -lift, "R")
    (HERE / "starts.json").write_text(json.dumps(states, indent=1) + "\n")
    return center, wait, lift, pick


def carry_pose(t, lift, center):
    """Probe only. Preserve height and orientation near the wrist joint limits."""
    from scipy.optimize import minimize

    p = PICK + UP + t * (TRANSFER - PICK - UP)
    init = lift + t * (center - lift)

    def error(q):
        d.qpos[:7] = q
        mj.mj_kinematics(m, d)
        angle = Rotation.from_matrix(ROT @ hand.xmat.reshape(3, 3).T).as_rotvec()
        return hand.xpos - OFFSET - p, angle

    def cost(q):
        delta, _ = error(q)
        return (delta[0]/.024)**2 + (delta[2]/.015)**2 + np.sum(((q - init)/.38)**2)

    def constraints(q):
        delta, angle = error(q)
        return np.r_[delta[1], angle, q[6] - init[6]]

    result = minimize(cost, init, bounds=m.jnt_range[:7] + [.035, -.035],
                      method="SLSQP", constraints=[dict(type="eq", fun=constraints)],
                      options=dict(ftol=1e-12, maxiter=100))
    if np.max(abs(constraints(result.x))) > 1e-8:
        raise RuntimeError(result.message)
    return result.x


def probe_only(center, wait, lift, pick):
    """Export arm-only keyframes for a physics check, never for training."""
    vertical = [solve(PICK + t*UP, pick + t*(lift - pick)) for t in np.linspace(0, 1, 9)]
    clear = [solve(TRANSFER + t*UP, center + t*(wait - center)) for t in np.linspace(0, 1, 9)]
    cross = [carry_pose(t, lift, center) for t in np.linspace(0, 1, 12)]
    vertical[0], vertical[-1] = pick, lift
    clear[0], clear[-1] = center, wait
    cross[0], cross[-1] = lift, center
    left = lambda q: np.r_[q, -wait]
    right = lambda q: np.r_[wait, -q]
    moves = {
        "approach": [left(q) for q in reversed(vertical)],
        "lift": [left(q) for q in vertical],
        "carry": [left(q) for q in cross],
        "receive": [np.r_[center, -q] for q in reversed(clear)],
        "retract": [np.r_[q, -center] for q in clear],
        "deliver": [right(q) for q in reversed(cross)],
        "insert": [right(q) for q in reversed(vertical)],
    }
    last = None
    for name, section in moves.items():
        if last is not None and not np.array_equal(section[0], last):
            raise ValueError(f"Discontinuous phase {name}")
        last = section[-1]
        for a, b in zip(section, section[1:]):
            for pair in np.linspace(a, b, 11):
                mj.mj_resetData(m, d)
                d.qpos[:7], d.qpos[13:20] = pair[:7], pair[7:]
                d.qpos[7:13] = d.qpos[20:26] = .45
                d.qpos[26:29] = [0., 0., -2.]
                mj.mj_forward(m, d)
                if d.ncon:
                    raise ValueError(f"Self-collision in {name}")
    packed = {k: np.round(v, 10).tolist() for k, v in moves.items()}
    (HERE / "demo.json").write_text(json.dumps(packed, indent=1) + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true", help="Also export demo.json for physics checks")
    poses = reset_states()
    if parser.parse_args().probe:
        probe_only(*poses)
