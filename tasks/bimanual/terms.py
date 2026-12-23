"""Batched kinematics, observations and task criteria. No Kit or physics engine imports."""
import json
from pathlib import Path

import torch

TABLE = .496
EDGE = .05
CONTACT_N = .04
HOLD_STEPS = 12
REACH_DIM = 84
LIFT_DIM = 91
NUM_ACTIONS = 16


class Targets:
    def __init__(self, device, lift=False):
        prefix = "lift_" if lift else ""
        data = json.loads(Path(__file__).with_name("targets.json").read_text())
        self.start = torch.tensor(data[prefix + "start_pose"], device=device)
        self.joints = torch.tensor(data[prefix + "start_q"], device=device)
        self.bank = torch.tensor(data["targets"], device=device)
        self.offset = data[prefix + "tcp_offset"]
        self.side = torch.arange(2, device=device)

    def reach(self, n):
        idx = torch.randint(self.bank.shape[1], (n, 2), device=self.bank.device)
        return self.bank[self.side, idx]

    def lift(self, n):
        # Same cube and goal ranges as the MuJoCo benchmark, in local coordinates.
        rng = torch.rand((n, 6), device=self.bank.device) * 2 - 1
        y = torch.where(rng[:, 0] >= 0., .26, -.26)
        center = torch.stack((.34 + .020*rng[:, 1], y + .015*rng[:, 2],
                              torch.full_like(y, TABLE + EDGE / 2 + .00002)), -1)
        goal = torch.stack((.34 + .024*rng[:, 3], y + .020*rng[:, 4], .644 + .015*rng[:, 5]), -1)
        return center, goal


class Motors:
    """Map arbitrary PhysX joint order onto the two groups of 7+1 independent motors."""
    def __init__(self, names, manifest, device):
        motors = manifest["command_names"]
        expected = [j for side in "LR" for j in
                    [f"{side}_joint{i}" for i in range(1, 8)] + [f"{side}_4C2_r_1_joint"]]
        if motors != expected or sorted(names) != sorted(manifest["joint_names"]):
            raise ValueError("Invalid motor or articulation names")
        mimic = manifest["mimic"]
        rules = [mimic.get(j, dict(joint=j, multiplier=1., offset=0.)) for j in names]
        self.read = [names.index(name) for name in motors]
        self.index = [motors.index(v["joint"]) for v in rules]
        self.multiplier, self.offset = torch.tensor(
            [[v[k] for v in rules] for k in ("multiplier", "offset")], device=device)
        self.lo, self.hi, vmax = torch.tensor(
            [[manifest["limits"][m][k] for m in motors] for k in ("lower", "upper", "velocity")],
            device=device)
        self.speed = torch.minimum(vmax, torch.tensor(([1.25]*7 + [1.9])*2, device=device))

    def expand(self, q):
        return q[:, self.index] * self.multiplier + self.offset

    def command(self, q, action, dt):
        # Increment from measured positions so tracking errors cannot wind up.
        return (q + action.clamp(-1., 1.) * self.speed * dt).clamp(self.lo, self.hi)

    def features(self, q, velocity, action):
        return torch.cat((2*(q-self.lo)/(self.hi-self.lo)-1, velocity/self.speed, action), -1)

    def cost(self, q, action, previous):
        edge = (2*(q-self.lo)/(self.hi-self.lo)-1).abs().sub(.8).clamp_min(0)
        return (.015 * action.square().mean(-1) + .02 * (action-previous).square().mean(-1)
                + .10 * edge.amax(-1))


def axes(quaternion):
    """Columns of R(q), wxyz ordering. q and -q have exactly the same representation."""
    w, x, y, z = quaternion.unbind(-1)
    rotation = torch.stack((
        1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y),
        2*(x*y-w*z), 1-2*(x*x+z*z), 2*(y*z+w*x),
        2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y),
    ), -1)
    return rotation


def tcp_pose(base_pos, base_quat, offset):
    return torch.cat((base_pos + offset * axes(base_quat)[..., 6:9], base_quat), -1)


def shared_features(joint_features, pose):
    return torch.cat((joint_features, pose[..., :3].flatten(1),
                      axes(pose[..., 3:])[..., :6].flatten(1)), -1)


def reach_features(common, pose, goal):
    return torch.cat((common, ((goal[..., :3]-pose[..., :3])/.25).flatten(1),
                      axes(goal[..., 3:])[..., :6].flatten(1)), -1)


def reach_score(pose, goal):
    distance = (pose[..., :3] - goal[..., :3]).norm(dim=-1)
    dot = (pose[..., 3:] * goal[..., 3:]).sum(-1).abs().clamp(max=1.)
    angle = 2*torch.acos(dot)
    within = ((distance < .05) & (angle < .2)).all(-1)
    # Track the worse side as well as the mean so that both arms must move.
    error = distance/.10 + angle/.4
    reward = -.4 * error.mean(-1) - .3 * error.amax(-1)
    return reward, within, {"position_m": distance.amax(-1), "angle_rad": angle.amax(-1)}


def pad_contacts(force_matrix):
    if tuple(force_matrix.shape[1:]) != (1, 8, 3):
        raise ValueError(f"Expected cube vs 8 finger surfaces, got {force_matrix.shape}")
    return force_matrix.norm(dim=-1).reshape(-1, 2, 2, 2).amax(-1) > CONTACT_N


def lift_features(common, pose, cube, goal, contact):
    rel = cube[:, None, :3] - pose[..., :3]
    return torch.cat((common, rel.flatten(1), axes(cube[:, 3:7])[:, :6],
                      cube[:, 7:13], (goal-cube[:, :3])/.15, contact.float().flatten(1)), -1)


def lift_score(pose, cube, goal, contact):
    pos = cube[:, :3]
    distance = (pose[..., :3] - pos[:, None, :]).norm(dim=-1)
    nearest = distance.amin(-1)
    close = distance < .06
    # Require both finger pads of the SAME hand. A nearby idle hand cannot borrow contact.
    grasp = (close & contact.all(-1)).any(-1)
    raised = pos[:, 2] > TABLE + EDGE / 2 + .075
    error = (goal-pos).norm(dim=-1)
    within = grasp & raised & (error < .025) & (cube[:, 7:10].norm(dim=-1) < .055)
    # Non-positive shaping makes a quick success preferable to camping in a partial grasp.
    progress = torch.exp(-nearest/.08) + .5 * grasp.float()
    progress += (grasp & raised).float() * (.5 + torch.exp(-error/.08))
    reward = progress - 3.
    return reward, within, {"nearest_m": nearest, "goal_m": error, "grasp": grasp, "raised": grasp & raised}


def finish(hold, within, failure, elapsed, horizon):
    count = torch.where(within & ~failure, hold + 1, 0)
    success = count >= HOLD_STEPS
    terminated = success | failure
    return count, success, terminated, (elapsed >= horizon) & ~terminated
