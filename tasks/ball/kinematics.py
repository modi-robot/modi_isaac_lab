"""CoArm7 球心姿态、雅可比和短抛起始轨迹。仅离线生成参数，需 MuJoCo 3.3.7 和 SciPy。"""
import json
import os
from pathlib import Path
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares, lsq_linear
from scipy.spatial.transform import Rotation as Rot

MUJOCO = Path(os.environ.get("COARM7_MUJOCO_DIR", Path(__file__).resolve().parents[3] / "modi_coarm7_mujoco")).expanduser().resolve()
ASSETS = MUJOCO / "assets"
SEED = np.array([0.74848138,-1.64554458,-1.08478143,-1.67143424,-1.43431869,-0.473445,-0.59633935])
RADIUS = .024
OFFSET = np.array([0., 0., .097 + RADIUS])
HOME = np.array([.34, .1, 1.05 - .13747 + OFFSET[2]])


def model(radius=RADIUS, mass=.03):
    xml = (ASSETS / 'robot.xml').read_text().split('<keyframe>')[0]
    xml = xml.replace('"meshes/', f'"{ASSETS}/meshes/')
    xml = xml.replace('"../assets/components/', f'"{ASSETS}/components/')
    inertia = ' '.join([str(.4 * mass * radius**2)] * 3)
    ball = f"""<body name="ball" pos="0 0 3"><freejoint/>
        <inertial pos="0 0 0" mass="{mass}" diaginertia="{inertia}"/>
        <geom name="ball" type="sphere" friction="1 .005 .0001" size="{radius}"/>
        </body></worldbody>"""
    return mj.MjModel.from_xml_string(xml.replace('</worldbody>', ball) + '</mujoco>')


m = model()
d = mj.MjData(m)


def fk(q, side='L'):
    i = 13 * (side == 'R')
    d.qpos[i:i+7] = q
    mj.mj_kinematics(m,d)
    b = d.body(side + '_4C2_base_link')
    R = b.xmat.reshape(3,3).copy()
    return b.xpos + R @ OFFSET, R


def solve(p, R=np.eye(3), q=SEED):
    def fun(u):
        p1, R1 = fk(u)
        return np.r_[p1-p, .25*Rot.from_matrix(R.T@R1).as_rotvec(), .0001*(u-q)]
    low, high = m.jnt_range[:7].T
    res = least_squares(fun, q, bounds=(low+.01,high-.01),
                        ftol=1e-7, gtol=1e-7, max_nfev=80)
    if np.linalg.norm(res.fun[:6]) > .0001:
        raise ValueError(f'IK residual: {res.fun[:6]}')
    return res.x


def jac(q, side='L'):
    p, R = fk(q, side)
    mj.mj_forward(m, d)
    J = np.zeros((6,m.nv))
    mj.mj_jac(m, d, J[:3], J[3:], p, m.body(side + '_4C2_base_link').id)
    i = 13 * (side == 'R')
    return J[:, i:i+7].copy()


def record(q, side):
    p, R = fk(q, side)
    J = jac(q, side)
    return dict(q=q.tolist(), position=p.tolist(), R=R.tolist(),
                Jv=J[:3].tolist(), Jw=J[3:].tolist())


def throw():
    """用速度雅各比确定甩动方向。只给位置目标，球完全由碰撞和重力驱动。"""
    home = solve(HOME)
    face = Rot.from_euler('x', .30).as_matrix()
    pivot = solve([.34, .085, 1.085], face, home)
    catch = solve([.377, .104, HOME[2]], face, home)
    J = jac(pivot)
    J[3:] *= .05
    fit = lsq_linear(np.r_[J, .01*np.eye(7)], np.r_[[-.24, -.85, 1.04], np.zeros(10)],
                     bounds=(-3.5, 3.5))
    dq = fit.x
    return dict(qr=pivot.tolist(), u=dq.tolist(), ready=(pivot-.16*dq).tolist(),
                follow=(pivot+.046*dq).tolist(), catch=(-catch).tolist(),
                wind_s=.16, follow_s=.046, open_s=.176, close_s=.430,
                initial_grip=.255, grip=.35, settle_s=.180)



def contacts():
    names = set()
    for i, j in d.contact.geom:
        pair = {m.geom(i).name, m.geom(j).name}
        if 'ball' not in pair:
            raise AssertionError(f'Self-collision at {d.time} s: {pair}')
        names |= pair - {'ball'}
    return names


def initialize(params, source):
    # 关节排列为每侧 7 臂关节与 6 手指关节，球的自由关节排在机器人之后。
    mirror = source == 'R'
    sign = -1 if mirror else 1
    i = 13 * mirror
    j = 13 - i
    ready = sign * np.array(params['ready'])
    mj.mj_resetData(m, d)
    d.qpos[i:i+7] = ready
    d.qpos[i+7:i+13] = params['initial_grip']
    d.qpos[j:j+7] = sign * np.array(params['catch'])
    d.qpos[26:29] = fk(ready, source)[0]
    d.ctrl[:] = d.qpos[m.actuator_trnid[:, 0]]
    d.ctrl[8*mirror+7] = params['grip']
    settle(params)


def settle(params):
    for _ in range(round(params['settle_s']/m.opt.timestep)):
        mj.mj_step(m, d)
        contacts()


def handoff(params, source, duration=.94):
    """验证一次真实飞行和双指接触，仅使用仿真反馈。"""
    mirror = source == 'R'
    target = 'L' if mirror else 'R'
    sign = -1 if mirror else 1
    a = 8 * mirror
    b = 8 - a
    ready = sign * np.array(params['ready'])
    direction = sign * np.array(params['u'])
    dt = m.opt.timestep
    first = None
    last = None
    release = None
    peak = 0.
    for k in range(round(duration/dt)):
        elapsed = k*dt
        d.ctrl[a:a+7] = ready + min(elapsed, params['wind_s']+params['follow_s'])*direction
        d.ctrl[a+7] = params['grip'] if elapsed < params['open_s'] else 0.
        d.ctrl[b+7] = params['grip'] if elapsed >= params['close_s'] else 0.
        mj.mj_step(m, d)
        hit = contacts()
        if any(name.startswith(source+'_') for name in hit):
            last = k
        if first is None and any(name.startswith(target+'_') for name in hit):
            first = k
        if last == k-1:
            release = np.r_[d.qpos[26:29], d.qvel[26:29]]
        peak = max(peak, d.qpos[28])
    if last is None or first is None or first-last < .08/dt:
        raise AssertionError('No free flight between hands')
    fingers = {target + '_4C2_' + name + '_3' for name in ('l', 'r')}
    if not fingers.issubset(hit):
        raise AssertionError(f'No bilateral grip: {hit}')
    palm = d.body(target + '_4C2_base_link')
    delta = d.qpos[26:29] - (palm.xpos + palm.xmat.reshape(3,3) @ OFFSET)
    return dict(release_s=(last+1)*dt, contact_s=first*dt,
                release_pos=release[:3].tolist(), release_vel=release[3:].tolist(),
                peak_z=float(peak), grip_error_m=float(np.linalg.norm(delta)),
                gripped_at_s=duration)


def cycle(params, count=20):
    """只在开局放球一次。每轮接稳后将两臂换位，下一轮反向抛给另一侧。"""
    face = Rot.from_euler('x', .30).as_matrix()
    catch = -solve([.3791, .104, HOME[2]], face, solve(HOME))
    params = dict(params, catch=catch.tolist())
    duration = .810
    blend = .480
    initialize(params, 'L')
    errors = []
    for index in range(count):
        reverse = index % 2
        outcome = handoff(params, 'R' if reverse else 'L', duration)
        errors.append(outcome['grip_error_m'])
        if index == count-1:
            break
        sign = -1 if reverse else 1
        a = 8 * reverse
        b = 8 - a
        start = d.ctrl.copy()
        goal = d.ctrl.copy()
        goal[a:a+7] = -sign * catch
        goal[b:b+7] = -sign * np.array(params['ready'])
        for k in range(round(blend/m.opt.timestep)):
            phase = k * m.opt.timestep / blend
            d.ctrl[:] = start + (goal-start)*(.5-.5*np.cos(phase*np.pi))
            mj.mj_step(m, d)
            contacts()
        settle(params)
    return dict(catch=catch.tolist(), swap_start_s=duration, swap_duration_s=blend,
                passes=count, max_error_m=max(errors))


def references():
    q = solve(HOME)
    data = dict(offset=OFFSET.tolist(), radius=RADIUS, L=record(q, 'L'), R=record(-q, 'R'))
    assert d.ncon == 0
    data['throw'] = throw()
    data['mujoco'] = {}
    for side in 'LR':
        initialize(data['throw'], side)
        data['mujoco'][side] = handoff(data['throw'], side)
    data['cycle'] = cycle(data['throw'])
    return data


if __name__ == '__main__':
    Path(__file__).with_name('poses.json').write_text(json.dumps(references(), indent=2)+'\n')
