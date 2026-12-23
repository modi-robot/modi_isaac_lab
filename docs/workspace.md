# CoArm7 双臂与夹爪 · 从 RViz 到 USD

以下命令仅用于包含 `src/modi_coarm7_*`、`tests/` 和顶层启动器的集成工作区。独立安装请从 [项目首页](../README.md) 开始。

历史验证在 Ubuntu 虚拟机中用 [NVIDIA ovphysx 的 CPU 模式](https://nvidia-omniverse.github.io/PhysX/ovphysx/latest/python_api.html) 执行物理计算。RViz 显示回读的实际关节角。RTX 4090 上的 Isaac Sim 使用同一份 USD 和 ROS 消息接口。详见 [服务器部署与验证](isaac_sim.md) 和 [Isaac Lab 双臂传球与 PPO 训练](ball.md)。

[查看本机实测结果与局限](local_check.md) · [查看 13 项 MoveIt 原始记录](moveit_check.json)

## 在本机看两个引擎如何响应

从包含 `isaac.sh` 的工作区根目录执行。首次使用先按工作区文档构建并准备依赖。新的 Linux x86_64 机器需要 Docker、可用的 X11 或 XWayland 会话，首次构建需联网。容器内的仿真通过本地回环通信，不连接实机、CAN 或 4090。

~~~bash
./isaac.sh compare
./isaac.sh status
~~~

五个控制器显示 active 后，在 RViz 工具栏选择 **Interact**。先用蓝色箭头把左手向上拖几厘米，再把右手往下拖。彩色圆环调节手腕姿态。下方青色小球控制左爪，橙色小球控制右爪。往 Close 推会闭合，往 Open 拉会张开。MuJoCo 窗口底部两幅小图是夹爪放大图。实时拖动只做局部逆运动学，不能代替全局避障。

| 工作区命令 | 作用 |
|---|---|
| `./isaac.sh start` | 只运行本机 PhysX 与 RViz，物理计算无独立渲染窗口 |
| `./isaac.sh compare` | 同时启动本机 PhysX 与 MuJoCo，在 RViz 操作两者 |
| `./isaac.sh plan` | 本机 PhysX 加 MoveIt，在 MotionPlanning 面板选规划组，再点 Plan 和 Execute |
| `./isaac.sh logs`、`./isaac.sh shell` | 观察实时日志，或进入已加载 ROS 环境的容器 |
| `./isaac.sh stop` | 关闭上述本地会话。切换模式前先执行 |
| `./isaac.sh build` | 核对已提供的 USD 和 MJCF，重新编译控制与仿真包。重建资产参见 [贡献说明](../CONTRIBUTING.md) |
| `./isaac.sh test` | 无窗口运行模型、消息、空载、接触、双引擎对比和 MoveIt 测试 |
| `./isaac.sh latency compare 12` | 在独立虚拟屏幕做 12 次鼠标到关节、画面的延迟实测，见工作区 `tests/latency.md` |
| `./coarm7.sh start` | 保留上一版独立 MuJoCo 模式，另用 `./coarm7.sh stop` 关闭 |

## 拖动一只手时发生了什么

1. `modi_coarm7_ros2/coarm7_bringup/scripts/rviz_teleop.py` 读取当前 7 个关节角，根据雅各比矩阵把手腕的位姿变化换算成一小步关节变化。夹爪滑块单独产生一个开合角目标。
2. 两个手臂控制器与两个夹爪控制器经 `ros2_control` 的 `coarm7_sim_hardware/SimSystem` 发出 16 个目标角。另一个控制器 `joint_state_broadcaster` 发布实际角度。
3. `ros2/joint_bridge.py` 按关节名称匹配命令，检查时间戳、数量和限位。两个夹爪各有 5 个从动关节，用描述文件中的联动关系把 16 个目标扩展为 26 个。超过 0.35 秒未收到新命令时，仿真驱动保持当前实测角度。
4. `scripts/physx_cpu.py` 把目标交给 PhysX 驱动器，每个物理步长 2 毫秒，每 4 步读取角度和角速度。初始化之后不直接覆盖机器人姿态。ROS 使用弧度，ovphysx 的关节属性读写使用度。
5. 对比模式下，`/coarm7/isaac/command` 同时传给两个引擎。只有 `/coarm7/isaac/state` 进入控制器反馈，`/coarm7/mujoco/state` 单独显示和对照。两个引擎的接触和伺服模型不同，不要求每一帧完全重合。

## 文件与验证

| 相对本包的路径 | 用途 |
|---|---|
| [tools/build_usd.py](../tools/build_usd.py) | 读取同级 ROS 工程的 coarm7_description、STL、SRDF，生成固定基座、网格、惯量、碰撞、限位和位置驱动 |
| [assets/usd/coarm7.usd](../assets/usd/coarm7.usd) | 独立的完整双臂模型，45 个刚体、26 个活动关节 |
| [assets/manifest.json](../assets/manifest.json) | 关节名、初态、限位、联动关系、坐标系与文件校验值 |
| [scripts/run_isaac.py](../scripts/run_isaac.py) | RTX 机器上的 Isaac Sim 入口，可单独自测或接 ROS |
| [robots/coarm7_cfg.py](../robots/coarm7_cfg.py) 与 [examples/isaac_lab_smoke.py](../examples/isaac_lab_smoke.py) | Isaac Lab 机器人配置和 720 步双腕、双爪自检 |
| [tests/test_usd.py](../tests/test_usd.py) | 6 项模型检查，包含 8 组姿态的 URDF 与 USD 正向运动学比对 |
| [tests/build_gauge.py](../tests/build_gauge.py) 与 [tests/test_contact.py](../tests/test_contact.py) | 在副本里给左夹爪放一个直径 24 毫米的固定球，验证受阻、空载和复位 |
| [tests/test_bridge.py](../tests/test_bridge.py) | 检验关节乱序、缺项、重复、非有限值、失联与过期命令 |

无窗口测试的执行脚本在工作区 `tests/run_physx.sh`。两臂的目标各移动 4 厘米，依据关节实测值做正向运动学，检查能否进入 3 毫米容差。两套物理引擎须在各检查点达到 26 个关节角差均小于 0.005 弧度。结果保存在工作区 `var/physx/` 下的 `teleop-check.log`、`plan-check.log` 和 `plan-check.json`。发布包不包含缓存、Docker 镜像或任何 NVIDIA 二进制运行库。

## 这个模型能验证什么

本机 MoveIt 2.5.10 曾在停止 `move_group` 时出现回调析构错误，调用栈与 [MoveIt 上游报告](https://github.com/moveit/moveit2/issues/1597) 相似。仿真启动文件仅对 Humble 这一版本的 `move_group` 预先加载其系统自带的控制器库，使它保持到进程退出。测试会检查规划执行和节点退出。未配置 OctoMap 的三维传感器或 Pilz 的 LIN/CIRC 参数，规划验收只覆盖现有 OMPL 目标和夹爪动作。

当前 USD 关闭机械臂刚体的重力响应，用来模拟重力补偿后的姿态跟随。碰撞网格用凸包近似，保留 SRDF 与同指内部销轴的排除项，并对左右手共四处被凸包封住的销孔单独排除内部碰撞。已验证空载开合和固定量规阻挡。夹爪按联动目标分别驱动，受阻时各段可能产生不同的偏差，尚未建立严格的四连杆机械闭环。不要用这组结果推断真实抓取力、负载能力或所有姿态下都无穿模。传球任务中的球受重力和碰撞力作用，未接入实机。
