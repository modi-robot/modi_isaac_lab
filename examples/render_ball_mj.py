"""把单个 Isaac Lab 环境的最长连续传球记录逐帧画成视频。MuJoCo 只做正向运动学和渲染。"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('EGL_PLATFORM', 'surfaceless')

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont


SAMPLES = 120
DT = 0.009
SOURCE = Path(__file__).resolve().parents[2]
MUJOCO = Path(os.environ.get("COARM7_MUJOCO_DIR", SOURCE / "modi_coarm7_mujoco")).expanduser()
ROS = Path(os.environ.get("COARM7_ROS2_DIR", SOURCE / "modi_coarm7_ros2")).expanduser()


def longest(folder):
    """相邻文件必须来自同一环境、同一轮连续成功，且每次交替抛接方向。"""
    steps = sorted((int(p.stem[5:]), p) for p in folder.glob('step_*.npz'))
    best = 0
    previous = None
    for i, (number, path) in enumerate(steps):
        with np.load(path, allow_pickle=False) as a:
            good = a['success'].astype(bool)
            streak = a['streak'].astype(np.int64)
            side = a['side'].astype(np.int64)
        if (good.ndim != 1 or good.shape != side.shape or good.shape != streak.shape
                or not np.isin(side, [0, 1]).all() or not np.array_equal(good, streak > 0)):
            raise ValueError(f'评估标记无效 {path}')
        if previous is None or number != previous + 1:
            run = good.astype(np.int64)
        else:
            if run.shape != good.shape:
                raise ValueError('并行环境数发生变化')
            continues = (streak == last_streak + 1) & (side != last_side)
            run = np.where(good, np.where(continues, run + 1, 1), 0)
        previous, last_side, last_streak = number, side, streak
        env = int(run.argmax())
        if run[env] > best:
            best, chosen, end = int(run[env]), env, i + 1
    if best == 0:
        raise ValueError('未发现成功的真实传球记录，不生成视频')
    return chosen, steps[end - best:end]


def trajectory(steps, env, model):
    joints = [model.joint(i).name for i in np.argsort(model.jnt_qposadr)]
    points, angles, sides = [], [], []
    for _, file in steps:
        with np.load(file, allow_pickle=False) as a:
            names = list(a['names'].astype(str))
            if len(names) != 26 or set(names) != set(joints):
                raise ValueError(f'关节名与模型不匹配 {file}')
            p = a['p'][:, env, :]
            q = a['q'][:, env, :][:, [names.index(name) for name in joints]]
            side = int(a['side'][env])
        if (p.shape != (SAMPLES, 3) or q.shape != (SAMPLES, 26)
                or not np.isfinite(p).all() or not np.isfinite(q).all()):
            raise ValueError(f'评估轨迹无效 {file}')
        if points and (np.linalg.norm(p[0] - points[-1][-1]) > .02
                       or np.max(np.abs(q[0] - angles[-1][-1])) > .2):
            raise ValueError(f'相邻传球之间检测到位置跳变，拒绝拼接 {file}')
        points.append(p.copy())
        angles.append(q)
        sides.append(side)
    return np.concatenate(points), np.concatenate(angles), sides


def load_model():
    spec = mj.MjSpec.from_file(str(MUJOCO / 'scenes/pedestal.xml'))
    # 采用 RViz 轻量显示网格以加快 CPU 离屏渲染。
    for mesh in spec.meshes:
        light = ROS / 'coarm7_bringup/rviz/meshes' / Path(mesh.file).name
        if light.is_file():
            mesh.file = str(light)
    return spec.compile()


def compose(frame, sample, env, sides, speed, fonts):
    image = Image.fromarray(frame)
    w, h = image.size
    title, info = fonts
    draw = ImageDraw.Draw(image)
    i = sample // SAMPLES
    color = ('#51D8FF', '#FFB068')[sides[i]]
    route = ('LEFT   →   RIGHT', 'RIGHT   →   LEFT')[sides[i]]
    text = '#E4ECF7'
    for y in (0, h - 44):
        draw.rectangle([0, y, w, y + 44], fill='#101A29')
    draw.text((22, 22), 'CoArm7', font=title, fill=text, anchor='lm')
    draw.text((125, 22), 'Isaac Lab trajectory  /  MuJoCo replay', font=info,
              fill='#B9CDDF', anchor='lm')
    draw.text((w - 22, 22), f'ENV {env:03d}    {speed:g}×', font=info, fill=text, anchor='rm')
    draw.text((22, h - 20), route, font=title, fill=color, anchor='lm')
    draw.text((w / 2, h - 20), f'PASS  {i + 1:02d} / {len(sides):02d}', font=title,
              fill=text, anchor='mm')
    draw.text((w - 22, h - 20), f'{(sample + 1) * DT:.3f} s', font=info, fill=text, anchor='rm')
    draw.rectangle((0, h - 44, w * (sample + 1) / (len(sides) * SAMPLES), h - 42), fill=color)
    return image.tobytes()


def render(args):
    env, steps = longest(args.dir)
    print(f'Environment {env}, files {steps[0][1].name} to {steps[-1][1].name}, '
          f'{len(steps)} consecutive passes', flush=True)
    model = load_model()
    data = mj.MjData(model)
    p, q, sides = trajectory(steps, env, model)
    camera = mj.MjvCamera()
    camera.azimuth, camera.elevation = 0, -20
    high = max(1.18, float(p[:, 2].max()))
    camera.distance = max(1.26, (high - .74) / .435)
    camera.lookat[:] = [.36, 0, (high + .79) / 2]
    width, height = 960, 540
    fonts = ImageFont.truetype('DejaVuSans-Bold.ttf', 17), ImageFont.truetype('DejaVuSans.ttf', 16)
    fps = args.fps
    # 均匀选择原始记录帧，包含第 9 ms 和最后一帧，不重算或平滑球的轨迹。
    count = max(2, round(len(p) * DT * fps / args.speed))
    samples = np.linspace(0, len(p) - 1, count).round().astype(int)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    command = [args.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
               '-s', f'{width}x{height}', '-pix_fmt', 'rgb24', '-r', str(fps), '-i', '-',
               '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '17', '-pix_fmt',
               'yuv420p', '-movflags', '+faststart', str(args.out)]
    with mj.Renderer(model, height=height, width=width) as renderer:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
            for k in samples:
                data.qpos[:] = q[k]
                mj.mj_fwdPosition(model, data)
                renderer.update_scene(data, camera=camera)
                scene = renderer.scene
                scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
                # 仅显示物理引擎记录的球心及其真实半径，不给 MuJoCo 添加动力学。
                ball = scene.geoms[scene.ngeom]
                scene.ngeom += 1
                mj.mjv_initGeom(ball, mj.mjtGeom.mjGEOM_SPHERE, np.full(3, .024),
                                p[k].astype(float), np.eye(3).ravel(),
                                np.array([.87, .97, .08, 1], dtype=np.float32))
                ball.emission = .18
                proc.stdin.write(compose(renderer.render(), k, env, sides, args.speed, fonts))
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError('ffmpeg 编码失败')
    print(f'{count} frames at {fps} fps, {count / fps:.2f} seconds, {args.out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--speed', type=float, default=.5)
    parser.add_argument('--ffmpeg', default=shutil.which('ffmpeg'))
    args = parser.parse_args()
    if args.fps <= 0 or not np.isfinite(args.speed) or args.speed <= 0 or not args.ffmpeg:
        parser.error('需要正数 fps、speed 和可用的 ffmpeg')
    render(args)
