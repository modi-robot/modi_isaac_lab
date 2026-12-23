"""Generate collision-screened random *initial* joints from robot geometry alone.

Run offline with MuJoCo 3.3.7, NumPy and SciPy. Only the joint angles of both
arms are exported. No IK solver, reference path or target is needed at runtime.
"""
from pathlib import Path
import json
import os

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
MUJOCO = Path(os.environ.get("COARM7_MUJOCO_DIR", Path(__file__).resolve().parents[3] / "modi_coarm7_mujoco")).expanduser().resolve()
MODEL = MUJOCO / "assets/robot.xml"
OFFSET = np.array([0., 0., .121])


class Sampler:
    def __init__(self, seed=71322):
        self.rng = np.random.default_rng(seed)
        self.m = mj.MjModel.from_xml_path(str(MODEL))
        self.d = mj.MjData(self.m)
        self.hands = [self.d.body(s + '_4C2_base_link') for s in 'LR']
        self.arm = [[self.m.joint(f'{s}_joint{i}').id for i in range(1, 8)] for s in 'LR']
        self.grip = [[i for i in range(self.m.njnt)
                      if self.m.joint(i).name.startswith(s + '_4C2_')] for s in 'LR']
        self.elbows = [self.d.body(s + '_Link4') for s in 'LR']

    def palm(self, side):
        hand = self.hands[side]
        rot = hand.xmat.reshape(3, 3)
        return hand.xpos + rot @ OFFSET, rot

    def solve(self, side, pos, orient):
        ids = self.arm[side]
        low, high = self.m.jnt_range[ids].T
        low, high = low + .09, high - .09
        J = np.zeros((6, self.m.nv))
        for attempt in range(24):
            q = self.rng.uniform(low, high)
            last = np.inf
            for _ in range(48):
                self.d.qpos[ids] = q
                mj.mj_kinematics(self.m, self.d)
                mj.mj_comPos(self.m, self.d)
                p, r = self.palm(side)
                rot_err = Rotation.from_matrix(orient @ r.T).as_rotvec()
                e = np.r_[pos-p, .20*rot_err]
                err = e @ e
                if err < 1e-10:
                    # Keep each elbow outboard, so the arms do not interleave.
                    if (1-2*side)*self.elbows[side].xpos[1] > .12:
                        return q.copy()
                    break
                if abs(err-last) < 1e-11:
                    break
                last = err
                mj.mj_jac(self.m, self.d, J[:3], J[3:], p, self.hands[side].id)
                A = J[:, ids]
                A[3:] *= .20
                for _ in range(7):
                    dq = A.T @ np.linalg.solve(A@A.T + .00035*np.eye(6), e)
                    blocked = ((q <= low + 1e-6) & (dq < 0)) | ((q >= high-1e-6) & (dq > 0))
                    if not np.any(blocked):
                        break
                    A[:, blocked] = 0.
                q = np.clip(q+dq/max(1., np.max(abs(dq))/.42), low, high)
        return None

    def collision_free(self, q):
        self.d.qpos[np.array(self.arm)] = q
        for grip in ([0.,0.], [.25,0.], [0.,.25], [.37,.37]):
            self.d.qpos[np.array(self.grip)] = np.array(grip)[:,None]
            mj.mj_forward(self.m, self.d)
            if self.d.ncon:
                return False
        return True

    def sample(self, count):
        out = []
        stats = []
        tried = 0
        while len(out) < count and tried < 20 * count:
            tried += 1
            center = self.rng.uniform([.315, -.022, .98], [.397, .022, 1.065])
            gap = self.rng.uniform(*[(.135,.17),(.17,.205),(.205,.26)][len(out)%3])
            pair = []
            for side in range(2):
                p = center + self.rng.uniform([-.018,0.,-.025], [.018,0.,.025])
                p[1] += (1-2*side)*gap/2
                r = Rotation.from_euler('xyz', self.rng.uniform(-1.,1.,3)*[.053,.045,.18])
                q = self.solve(side, p, r.as_matrix())
                if q is None:
                    break
                pair.append(q)
            if len(pair)!=2 or not self.collision_free(pair):
                continue
            out.append(np.array(pair).round(9).tolist())
            stats.append([self.palm(s)[0] for s in range(2)])
            if len(out) in (1, 8, 32, 64, 128):
                print('accepted', len(out), 'of', tried, flush=True)
        if len(out)!=count:
            raise ValueError(f'Only {len(out)} acceptable initial pairs')
        pts = np.array(stats)
        print('min', np.min(pts,axis=0),'max',np.max(pts,axis=0))
        dist = np.linalg.norm(pts[:,0]-pts[:,1],axis=1)
        print('spacing', np.percentile(dist,[0,50,100]))
        return out


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count',type=int,default=128)
    options = parser.parse_args()
    poses = Sampler().sample(options.count)
    (HERE/'starts.json').write_text(json.dumps(poses,indent=1)+'\n')
