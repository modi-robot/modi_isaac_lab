<p align="center">
  <img src="docs/images/modi.png" alt="墨的智能 MODI" width="300">
</p>

<h1 align="center">CoArm7 Isaac Lab</h1>

<p align="center">
  基于 Isaac Lab 3.0 的 CoArm7 双臂操作与强化学习训练
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v0.2.0-2f80ed" alt="Version v0.2.0">
  <img src="https://img.shields.io/badge/Platform-Linux-fcc624?logo=linux&amp;logoColor=black" alt="Platform Linux">
  <img src="https://img.shields.io/badge/Python-3.12-5c6bc0?logo=python&amp;logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/Isaac%20Lab-3.0-22314e" alt="Isaac Lab 3.0">
  <img src="https://img.shields.io/badge/PPO-RSL--RL-0082c9" alt="PPO RSL-RL">
  <img src="https://img.shields.io/badge/License-Apache%202.0-2e7d32" alt="License Apache 2.0">
</p>

<p align="center">
  <a href="#快速开始"><strong>快速开始</strong></a>
  ·
  <a href="#任务目录"><strong>任务目录</strong></a>
  ·
  <a href="#训练与回放"><strong>训练与回放</strong></a>
  ·
  <a href="#机器人与动作接口"><strong>机器人与动作接口</strong></a>
  ·
  <a href="#交互示例"><strong>交互示例</strong></a>
  ·
  <a href="#常见问题"><strong>常见问题</strong></a>
</p>

---

项目提供 **4 种机器人布局、5 类任务、12 个 Gymnasium 环境**，支持用 RSL-RL 训练 PPO，提供 Newton + MuJoCo Warp 和 Isaac Sim PhysX 两套物理配置。

<p align="center">
  <img src="docs/images/coarm7-trajectory.gif" width="760" alt="固定立柱上的 CoArm7 双臂同步向内收拢并返回初始姿态">
  <br>
  <sub>立柱双臂 · 4 秒关节往返轨迹 · <a href="#无窗口关节轨迹">运行示例</a></sub>
</p>

| 你的目标 | 建议从这里开始 | 需要的组件 |
| --- | --- | --- |
| 确认 GPU 和仿真环境可用 | [立柱双臂 Reach 短测试](#快速开始) | 基础安装 |
| 训练抓取、搬运或双臂协作 | [选择环境 ID](#任务目录)，再运行 [PPO 训练](#训练与回放) | 基础安装 |
| 看模型、检查碰撞、用键盘操作 | [预览和交互](#交互示例) | Isaac Sim 6.2 和图形桌面 |
| 用 ROS 2 发送关节目标 | [ROS 2 联合仿真](#ros-2-关节收发) | 与 Python 3.12 兼容的 ROS 2 |
| 更新几何、关节限位或初始姿态 | [重新生成 USD](#更新模型与开发) | CoArm7 ROS 2 描述文件 |

机器人主体、工作站和抽屉资产随 Python 包分发。常规训练无需启动 ROS 2，也无需在本地检出 `modi_coarm7_ros2`、`modi_mujoco` 或 `openarm_isaac_lab`。当前策略使用机器人与物体的状态观测，相机用于观察和录制。仓库不附带预训练权重。

## 快速开始

以下命令面向 Linux、Bash 和 NVIDIA GPU。使用独立的 Python 3.12 Conda 环境。项目要求 `isaaclab>=3.0.0,<3.1`，已有的 Isaac Lab 2.3 / Isaac Sim 5.1 环境请分开保留。

### 1. 安装项目

已有本地仓库时，直接进入 `modi_isaac_lab` 根目录，跳过克隆。

```bash
git clone https://github.com/modi-robot/modi_isaac_lab.git
cd modi_isaac_lab
```

```bash
conda create -n modi_lab3 python=3.12 pip -y
conda activate modi_lab3
python -m pip install -e .
python -m pip check
```

后面的脚本均从仓库根目录执行。重新打开终端时，先激活 `modi_lab3`。

### 2. 检查 GPU 和任务注册

```bash
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
python -m isaaclab list_envs --keyword CoArm7
```

确认 PyTorch 输出包含 `True`，环境列表中有 12 个包含 `CoArm7` 的任务。项目通过 [pyproject.toml](pyproject.toml) 中的 `isaaclab.tasks` 入口注册任务。

### 3. 无窗口运行第一个环境

```bash
python scripts/smoke.py --task Isaac-Reach-CoArm7-Pedestal-v0 \
  --backend newton_mjwarp --device cuda:0 --viz none --steps 16
```

[测试脚本](scripts/smoke.py) 使用随机种子 42、2 个并行环境和全零动作，逐步检查策略观测及奖励是否为有限值。首次启动会编译 Warp 内核。本地测试的最后一行如下。

```text
Isaac-Reach-CoArm7-Pedestal-v0 steps 16 action torch.Size([2, 14]) policy torch.Size([2, 56]) resets 0
```

这里的 `2` 是并行环境数，`14` 是每个环境的动作维度，`56` 是策略观测维度。`resets` 统计测试期间的提前终止和超时次数。短测试不训练策略，也不衡量任务成功率。

### 4. 可选安装 Isaac Sim

使用 PhysX、Kit 可视化或相机渲染时，在同一个 Conda 环境中安装 `sim` 可选依赖。首次启动请按 NVIDIA 提示阅读许可。

```bash
python -m pip install --extra-index-url https://pypi.nvidia.com -e '.[sim]'
python scripts/preview/preview_usd.py --asset cell
```

## 任务目录

| [Lift Cube · 立柱方块搬运](src/modi_isaac_lab/tasks/manager_based/coarm7_manipulation/lift/) | [Lift Tray · Cell 双手抬托盘](src/modi_isaac_lab/tasks/manager_based/coarm7_manipulation/lift_tray/) |
| :---: | :---: |
| ![右侧 4C2 夹爪张开，靠近桌面上的橙色方块](docs/images/coarm7-cube.jpg) | ![Cell 工作站内的双臂位于蓝色托盘两侧](docs/images/coarm7-tray.jpg) |
| 任选一只手抓取方块并移向目标 | 双手抓住两侧把手，抬起托盘并保持水平 |

页首动图和上方两幅预览图使用仓库中的 USD 网格与 Newton 仿真位姿离线渲染。动图演示预设关节轨迹，静图展示任务起始状态。为便于观察，Cell 预览省略了围板。

环境 ID 区分大小写。表中的维度均针对单个环境，采用默认策略观测配置。回合时长是模拟时间上限，碰撞、物体跌落等条件可能使回合提前结束。

| 任务与布局 | 环境 ID | 动作维度 | 观测维度 | 策略频率 | 回合上限 |
| --- | --- | ---: | ---: | ---: | ---: |
| 单臂跟踪 | `Isaac-Reach-CoArm7-v0` | 7 | 28 | 30 Hz | 12 s |
| 独立双臂跟踪 | `Isaac-Reach-CoArm7-Bi-v0` | 14 | 56 | 30 Hz | 24 s |
| 立柱双臂跟踪 | `Isaac-Reach-CoArm7-Pedestal-v0` | 14 | 56 | 30 Hz | 24 s |
| Cell 双臂跟踪 | `Isaac-Reach-CoArm7-Cell-v0` | 14 | 56 | 30 Hz | 24 s |
| 单臂搬运方块 | `Isaac-Lift-Cube-CoArm7-v0` | 8 | 44 | 30 Hz | 5 s |
| 立柱搬运方块 | `Isaac-Lift-Cube-CoArm7-Pedestal-v0` | 16 | 78 | 30 Hz | 5 s |
| Cell 搬运方块 | `Isaac-Lift-Cube-CoArm7-Cell-v0` | 16 | 78 | 30 Hz | 5 s |
| 单臂拉抽屉 | `Isaac-Open-Drawer-CoArm7-v0` | 8 | 39 | 60 Hz | 8 s |
| 立柱拉抽屉 | `Isaac-Open-Drawer-CoArm7-Pedestal-v0` | 8 | 39 | 60 Hz | 8 s |
| 立柱双手抬托盘 | `Isaac-Lift-Tray-CoArm7-Pedestal-v0` | 16 | 82 | 50 Hz | 5 s |
| Cell 双手抬托盘 | `Isaac-Lift-Tray-CoArm7-Cell-v0` | 16 | 82 | 50 Hz | 5 s |
| Cell 双臂递球 | `Isaac-Handover-Ball-CoArm7-Cell-v0` | 16 | 71 | 50 Hz | 8 s |

### 如何选择任务

- **Reach** 适合先检查运动方向、关节范围和末端工具中心点（TCP）。每个受控 TCP 的位置误差需小于 5 cm，姿态误差需小于 0.2 rad。双臂任务要求两侧同时满足条件。
- **Lift Cube** 要求抬起边长 4.8 cm 的方块，并把它移动到目标附近。成功判定同时检查抬升高度、方块与末端的距离，以及 5 cm 的目标位置容差。双臂版本可以任选一只手抓取。
- **Open Drawer** 要求左臂将抽屉拉开超过 30 cm。立柱版本的右臂保持初始姿态，所以两种布局均为 8 维动作。
- **Lift Tray** 要求双手协作抬起托盘。成功条件包含抬升至少 4 cm、倾角小于 0.1 rad、托盘距目标小于 5 cm。奖励还考虑手指接触和水平姿态。
- **Handover Ball** 要求左手取球、右手接球并持球回位。交接完成后，两侧 TCP 都要回到距各自初始位置 5 cm 以内。球在取起后重新压到桌面、碰到围板或被右手直接从桌面取走都会导致失败。

如果目标是学习双手同时操作同一物体，建议选择 Lift Tray。托盘上滚动小球平衡、VR 遥操作、LeRobot 和 HIL-SERL 不在当前任务集中。

## 训练与回放

### 先验证训练和保存

用 4 个并行环境训练 2 轮 PPO，确认能够采集轨迹、更新网络并保存检查点。

```bash
python -m isaaclab train --rl_library rsl_rl \
  --task Isaac-Reach-CoArm7-Pedestal-v0 \
  --num_envs 4 --max_iterations 2 --device cuda:0 \
  --viz none physics=newton_mjwarp
```

### 选择正式训练任务

下面以 Cell 双手抬托盘为例。把 `TASK` 换成表中任一环境 ID 即可切换任务。首次尝试可从 4 个环境开始，根据显存占用逐步增加。

```bash
TASK=Isaac-Lift-Tray-CoArm7-Cell-v0
python -m isaaclab train --rl_library rsl_rl \
  --task "$TASK" --num_envs 64 --device cuda:0 \
  --viz none physics=newton_mjwarp
```

| 参数 | 使用说明 |
| --- | --- |
| `--num_envs` | 并行仿真实例数。增大后每轮采集的样本量和显存占用通常都会增加 |
| `--max_iterations` | PPO 更新轮数。省略时读取当前任务的训练配置 |
| `--device cuda:0` | 指定可见 GPU 中的第一张卡 |
| `--viz none` / `--viz kit` | 无窗口运行或使用 Kit 可视化 |
| `physics=newton_mjwarp` | 使用 Newton 和 MuJoCo Warp 求解器 |
| `physics=isaacsim_physx` | 使用 Isaac Sim PhysX，需要安装 `.[sim]` |

脚本参数与训练入口略有不同。`scripts/smoke.py` 使用 `--backend newton_mjwarp` 或 `--backend isaacsim_physx`，交互示例使用 `--backend newton` 或 `--backend physx`。

全部任务提供 RSL-RL PPO 配置。Reach、Lift Cube 和 Open Drawer 还提供 skrl、RL-Games 配置，需要另行安装相应训练库，并将 `--rl_library` 改为 `skrl` 或 `rl_games`。当前 RSL-RL 的默认迭代数为单臂 Reach 1000、双臂 Reach 1500、方块 2000、抽屉 400、托盘 2200、递球 2500。默认轮数不保证收敛。

### 查看训练结果

训练输出位于 `logs/rsl_rl/<实验名>/<运行目录>/`。以立柱 Reach 为例，检查点保存在 `coarm7_pedestal_reach` 下，`params/` 保存本次运行配置。

```bash
find logs/rsl_rl/coarm7_pedestal_reach -name 'model_*.pt'
tensorboard --logdir logs/rsl_rl
```

重点观察 `Metrics/success_rate`、平均回合长度和 `Episode_Termination/*`。如果回合很短，先查看自碰撞、关节超速和物体跌落的占比。部分任务按回合内是否至少一次达标统计成功率，评估稳定抓取还应通过回放检查保持时间。

### 回放立柱 Reach

下面的命令会选择最近修改的立柱 Reach 检查点。需要图形桌面和 Kit。回放时保持训练时的任务 ID、物理后端及观测和动作定义一致。

```bash
MODEL=$(find logs/rsl_rl/coarm7_pedestal_reach -name 'model_*.pt' -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2-)
if [ -f "$MODEL" ]; then
  python -m isaaclab play --rl_library rsl_rl \
    --task Isaac-Reach-CoArm7-Pedestal-v0 --num_envs 4 \
    --checkpoint "$MODEL" --viz kit physics=newton_mjwarp
else
  echo "没有找到立柱 Reach 检查点，请先运行短训练。"
fi
```

回放 Cell 任务时，可追加 `env.scene.robot.spawn.hide_walls_from_camera=true` 打开正面观察视图。隐藏围板只改变观察窗口，物理碰撞仍然有效。

## 机器人与动作接口

### 模型布局

| 预览参数 | USD 入口 | 组成 |
| --- | --- | --- |
| `--asset single` | `single.usda` | 左侧 7 轴机械臂和一只 4C2 夹爪 |
| `--asset bimanual` | `bimanual.usda` | 保留双臂安装位置，移除立柱网格 |
| `--asset pedestal` | `coarm7.usd` | 固定立柱、双臂和双夹爪 |
| `--asset cell` | `cell.usda` | 固定立柱机器人、桌面、框架、围板及顶部相机 |

双臂主体包含 45 个刚体，14 个机械臂关节和 12 个夹爪关节。双臂安装中心高 0.81 m，操作桌面高 0.52 m。长度使用米，运行时关节角使用弧度。TCP 使用 `L_4C2_ee_link_4` 和 `R_4C2_ee_link_4`。Cell 是固定安装的简化工作站，相机外参为仿真布置。

### 策略动作的排列

**三个双臂操作任务都接收 16 维动作，但夹爪所在位置不同。** 下表使用 Python 从 0 开始的索引，切片不含右端点。

| 任务 | 左臂 | 左夹爪 | 右臂 | 右夹爪 |
| --- | --- | --- | --- | --- |
| 单臂 Reach | `0:7` | — | — | — |
| 双臂 Reach | `0:7` | — | `7:14` | — |
| 单臂方块、两种抽屉任务 | `0:7` | `7` | — | — |
| 双臂方块 | `0:7` | `7` | `8:15` | `15` |
| 托盘、递球 | `0:7` | `14` | `7:14` | `15` |

- 机械臂使用关节位置目标。不同任务会对网络输出做缩放、增量转换或平滑处理。接入自定义策略时，请先检查对应的 `ActionsCfg` 和 [joint_actions.py](src/modi_isaac_lab/tasks/manager_based/coarm7_manipulation/joint_actions.py)。
- 夹爪策略动作按符号解释，负值闭合，零或正值张开。每只夹爪的一个动作会展开为 6 个驱动目标，接触时各关节可以独立受阻。
- ROS 2 关节指令使用实际目标角度。夹爪主关节取 0 rad 时张开，取 0.85536 rad 时接近闭合。不要把网络动作直接作为 ROS 2 角度发送。
- 双臂 Reach、方块和托盘使用左右镜像增强。双臂操作任务在判断自碰撞失败时排除同一只夹爪内部的连杆接触，物理碰撞响应仍然保留。

## 交互示例

### 无窗口关节轨迹

```bash
python scripts/examples/drive_joint_trajectory.py \
  --asset pedestal --backend newton --device cuda:0 --viz none
```

脚本运行 4 秒模拟时间的往返轨迹，打印左肘 `L_joint4` 的目标角与测量角。适合在接入策略之前检查关节控制。

### 预览、键盘控制与相机录制

下面的示例需要 Isaac Sim 和图形桌面。录制还需要系统可执行的 FFmpeg。

```bash
python scripts/preview/preview_usd.py --asset single
python scripts/preview/preview_usd.py --asset bimanual --collisions
python scripts/preview/preview_usd.py --asset pedestal --inspector
python scripts/preview/preview_usd.py --asset cell --cell-front
python scripts/examples/build_indoor_scene.py
python scripts/examples/simple_task_scene.py --backend physx
python scripts/examples/record_robot_cameras.py --asset cell --backend physx
```

键盘场景中，W/S、A/D、R/F 移动左手，I/K、J/L、Y/H 移动右手。按住 Shift 并使用相同按键可调整末端姿态。C/X 和 N/M 分别控制左右夹爪。Backspace 重置，Esc 退出。

立柱版提供头部双目和两只腕部相机，Cell 另有顶部相机。录制结果默认写入 `outputs/cameras/`，分辨率为 640 × 480，帧率为 30 FPS。

### ROS 2 关节收发

训练时无需启动 ROS 2。以下示例使用 Ubuntu 24.04 和 ROS 2 Jazzy，要求 Python 3.12 环境能导入 `rclpy` 和 `sensor_msgs`。两个终端都从仓库根目录运行，并使用相同的仿真专用 `ROS_DOMAIN_ID`，与实机控制隔离。

**终端一** 启动单个 Cell 仿真实例。

```bash
conda activate modi_lab3
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=67
python -m modi_isaac_lab.ros2_sim --asset cell --backend newton --viz none --device cuda:0
```

**终端二** 读取一次关节状态，再向左腕发送 0.15 rad 的位置目标。

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=67
ros2 topic echo /coarm7_cell/joint_states --once
python3 scripts/examples/ros2_wrist_command.py --asset cell --position 0.15
```

| Cell 话题 | 仿真端行为 | 消息类型 |
| --- | --- | --- |
| `/coarm7_cell/joint_states` | 发布全部仿真关节的位置、速度 | `sensor_msgs/msg/JointState` |
| `/coarm7_cell/joint_command` | 接收按名称指定的关节目标，允许只更新部分关节 | `sensor_msgs/msg/JointState` |

话题前缀随布局变化，格式为 `/coarm7_<asset>`。状态消息使用 ROS 节点时钟打时间戳。发送指令时，在 `name` 和 `position` 中按相同顺序填写关节名和目标角度（rad）。未指定的关节保持原目标。

- 左臂使用 `L_joint1` 至 `L_joint7`，右臂使用 `R_joint1` 至 `R_joint7`。
- 左右夹爪主关节分别为 `L_4C2_r_1_joint` 和 `R_4C2_r_1_joint`，节点自动展开从动关节目标。
- 名称与位置数量不符、名称重复、关节未知、角度非有限或越界、直接控制从动关节时，节点会拒绝整条消息。

该接口使用 Python `rclpy` 收发仿真关节状态和指令。项目未包含 `ros2_control` 硬件插件、VR 位姿映射或实机驱动。

## 更新模型与开发

| 路径 | 适合修改的内容 |
| --- | --- |
| [data/](src/modi_isaac_lab/data/) | USD 资产、关节清单、驱动参数和源文件校验值 |
| [assets/](src/modi_isaac_lab/tasks/manager_based/coarm7_manipulation/assets/) | 四种机器人布局、执行器和传感器绑定 |
| [coarm7_manipulation/](src/modi_isaac_lab/tasks/manager_based/coarm7_manipulation/) | 共享控制、物理后端、接触判定、镜像增强和各任务实现 |
| [scripts/](scripts/) | 模型预览、交互、录制和短步进检查 |
| [tools/build_usd.py](tools/build_usd.py) | 从机器人描述重新生成 USD 和清单 |
| [tests/test_platform.py](tests/test_platform.py) | 模型引用、关节镜像、命令校验和任务注册测试 |

以[双臂方块任务](src/modi_isaac_lab/tasks/manager_based/coarm7_manipulation/lift/)为例，先在 `lift_env_cfg.py` 查看观测、奖励和终止条件，再进入 `config/coarm7_pedestal/joint_pos_env_cfg.py` 查看机器人布局和动作覆盖。奖励计算位于 `mdp/`，PPO 超参数位于对应布局的 `agents/rsl_rl_ppo_cfg.py`。

仅在更新机器人描述时重新生成模型。下列第一条命令会改写包内 USD 和清单，假设 `modi_coarm7_ros2` 与本仓库位于同一父目录。

```bash
python tools/build_usd.py --ros ../modi_coarm7_ros2
python -m unittest discover -s tests
```

也可用 `MODI_USD_DIR` 指向结构兼容的 USD 目录。关节名称、限位和夹爪联动关系仍需与[包内清单](src/modi_isaac_lab/data/manifest.json)一致。详见[开发与测试指南](CONTRIBUTING.md)。

## 常见问题

| 现象 | 优先检查 |
| --- | --- |
| 环境列表没有 CoArm7 | 确认已激活正确的 Conda 环境，从仓库根目录执行 `python -m pip install -e .`，再运行 `python -m pip show modi_isaac_lab` |
| PyTorch 返回 `False` 或找不到 CUDA 设备 | 检查 `nvidia-smi`、当前环境的 PyTorch 构建和 `CUDA_VISIBLE_DEVICES` |
| 首次 Newton 启动较慢 | 查看 Warp 编译日志，确保缓存目录可写。先用 2 个环境的短步进脚本排查 |
| GPU 显存不足 | 先降低 `--num_envs`，使用 `--viz none`，关闭录制和其他 GPU 进程 |
| 找不到 Kit、PhysX 或相机模块 | 检查是否在当前环境安装了 `.[sim]`。需要窗口时还要确认桌面会话可用 |
| 回放出现网络输入维度不匹配 | 对照任务表核查训练时的环境 ID、观测维度和检查点目录 |
| ROS 2 有话题但夹爪不动 | 核对两端 `ROS_DOMAIN_ID`、布局前缀、主关节名称和目标角度范围 |

## 验证范围

| 检查项目 | 本地结果 |
| --- | --- |
| 环境注册及配置 | 12 个环境均已注册，Newton 和 PhysX 共 24 组配置通过解析 |
| Newton GPU 步进 | RTX 4090 上，12 个任务各用 2 个实例执行 16 步，观测与奖励均为有限值，期间无重置 |
| RSL-RL PPO | 五类任务各选 1 个环境，用 4 个并行实例完成 2 轮更新和检查点保存 |
| 打包与安装 | wheel 独立安装通过 4 项测试，Cell 方块任务另运行了 64 步 |
| 待验证 | 长训练成功率、PhysX 实际步进、Kit 画面、相机视频、ROS 2 联机及实机迁移 |

短训练用于确认训练流程能运行，不能据此判断策略已学会任务。Newton 初始化时报告双臂模型每个环境有 6 个刚体发生惯量修正。做精确动力学对比或实机迁移前，请复核惯量和驱动参数。

## 来源与许可

任务架构与算法配置改编自 [OpenArm Isaac Lab](https://github.com/enactic/openarm_isaac_lab/tree/cec6b0e17b2be6eebc65bd7063b99c5ba192e87b)，几何来自 [MODI CoArm7 ROS 2](https://github.com/modi-robot/modi_coarm7_ros2/tree/817562a552e71a4c697eacb890ab088484d3415d)。本仓库采用 [Apache-2.0](LICENSE)，来源与变更见 [NOTICE](NOTICE)。外部运行时遵循各自许可。
