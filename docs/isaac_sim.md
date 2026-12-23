# CoArm7 在 Isaac Sim 和 Isaac Lab 中的启动与核验

**集成工作区历史实测**　Ubuntu 22.04、驱动 580.95.05、Isaac Sim 5.1、Isaac Lab 2.3、PyTorch 2.7.0 与 CUDA 12.6。Kit 和 Lab 独立测试各运行 720 步，均识别 26 个活动关节，复位最大误差显示为 0.000000 rad。Lab 关节张量位于 cuda:0。实测一个仿真状态源、一个命令源、一个关节发布者，五个控制器全部激活。

交互标记验收通过 8/8 项。左臂、右臂各移动 4 厘米后返回，两爪分别闭合和张开。首动延迟为手臂 41.15–47.51 ms、夹爪 12.41–23.33 ms。另在 4090 图形桌面通过鼠标操作 RViz，左腕上移 75.4 毫米，右腕下移 71.1 毫米，两个夹爪分别从 0 转到 0.8554 rad 后再次张开。鼠标测试只确认位移，延迟为前述标记消息到物理反馈的计时。

## 可选的集成工作区

本节使用工作区额外提供的 `isaac_gpu.sh` 与 `tests/check_isaac.py`，它们不在本仓库内。单独安装时请直接看下方的「重建环境」并使用 [首页命令](../README.md)。

从服务器的图形桌面打开终端。启动器会分别加载系统 ROS 2 Humble 和独立的 Isaac Python 3.11，无需手动激活环境。运行前须阅读并同意 [NVIDIA Omniverse 许可协议](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html)。请在所用 NVIDIA 安装程序或首次运行提示中自行完成确认。脚本不会设置许可变量。

~~~bash
# 在集成工作区根目录中执行
./isaac_gpu.sh status
# 若没有正在运行的会话
./isaac_gpu.sh run
~~~

打开两个窗口后等待五个控制器就绪。在 RViz 的 **Interact** 模式按住蓝色箭头上拖，彩色圆环改变手腕方向。下方青色小球控制左爪，橙色小球控制右爪。向 Close 推闭合，向 Open 拉张开。两只手可以分别调整。Isaac 窗口显示物理仿真，RViz 的手臂模型使用关节反馈。先小幅拖动，本模式不做全局路径规划。

在另一个终端进入同一目录，执行 `./isaac_gpu.sh status`。正常应有一个状态发布者、一个命令发布者、一个关节发布者，以及五个 active 控制器。停止时执行 `./isaac_gpu.sh stop`，或在前台启动的终端按 Ctrl+C。日志在 `var/isaac-gpu/sim.log` 和 `var/isaac-gpu/ros.log`。启动器拒绝在同一工作区重复启动。

### 独立自检与双臂验收

下面两条独立自检要在图形演示停止后分别执行。两者加载相同的机器人和动作。Lab 调用其自身的 Articulation 和执行器接口，不启动训练。

~~~bash
./isaac_gpu.sh sim-test
./isaac_gpu.sh lab-test
~~~

要检验整条控制链路，先用 `run` 新开一个空场景，让两爪保持张开。另开终端在工作区根目录运行以下命令。测试会自动移动两臂并开合夹爪，运行时请勿同时操作 RViz。

~~~bash
source /opt/ros/humble/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=75 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
/usr/bin/python3 tests/check_isaac.py --report var/isaac-check.json
~~~

测试先核对唯一的仿真硬件插件、状态源与控制器，再向 RViz 使用的交互标记话题发送事件。从 Isaac 的关节角用正向运动学算出末端位置。左末端上移 40 毫米、右末端下移 40 毫米、两爪分别闭合，每次动作之后复位，共 8 项。末端误差需在 3 毫米内、夹爪各关节误差在 0.015 弧度内，连续保持 100 毫秒。报告中的 `onset_ms` 从发出交互事件计到首次测得末端移动 0.5 毫米或夹爪主关节转过 0.005 弧度。`elapsed_s` 还包含后续运动和稳定时间。两者都不含 ToDesk 传输与显示耗时。

## 重建环境

请在独立源码仓库根目录运行。可设置 `COARM7_ISAAC_ENV` 指向 Conda 环境根目录，供集成工作区启动器使用。完整版本见 [Isaac Sim 5.1 Python 安装](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html) 和 [Isaac Lab 2.3 安装](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/setup/installation/pip_installation.html)。重建时使用独立环境，避免混入系统 ROS 的 Python 库。

~~~bash
conda create -n coarm7_isaac python=3.11 pip setuptools=80.9.0
conda activate coarm7_isaac
mkdir -p var/deploy
echo 'setuptools==80.9.0' > var/deploy/build-pins.txt
python -m pip install --build-constraint var/deploy/build-pins.txt \
  --extra-index-url https://pypi.nvidia.com \
  'isaacsim[all,extscache]==5.1.0' 'isaaclab==2.3.0' 'warp-lang==1.10.1' \
  'onnx==1.18.0' 'transformers==4.57.3' 'setuptools==80.9.0' 'wheel==0.45.1'
python -m pip install -e .
python -m pip check
coarm7-isaac check
~~~

上面是重建命令，要求 pip 支持 `--build-constraint`。重建后检查 `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"`，确认 CUDA 可用。4090 实际安装时从 NVIDIA 的索引下载 wheel 并校验 SHA-256，再使用 `uv pip install --python` 指向 Conda 环境安装。固定构建用的 setuptools 是为了解决 flatdict 依赖 pkg_resources 的问题。wheel 0.45.1 兼容 Isaac 依赖的 packaging 23.0。ROS 编译命令见第 3 节，已经编译的机器无需重复执行。

## 1. 其他安装方式与手动启动

目标为 Linux、Isaac Sim 5.1.0 和它的 Python 3.11，ROS 2 使用 Isaac Sim 内置 Humble。Isaac Lab 2.3 仅用于最后一节。请先按 [Isaac Sim 5.1 安装文档](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/index.html) 在符合要求的 RTX 机器上完成安装与授权。没有 RTX 的虚拟机不适合启动完整 Kit，即使传入 `--headless` 也需要满足对应的运行要求。

第 2 节和第 4 节从本源码仓库根目录开始，假设 Isaac Sim 解压安装在 `$HOME/isaacsim`。若安装在其他目录，请相应修改 `ISAAC`。避免在 Kit 的 Python 环境单独安装 `usd-core` 或从 Ubuntu 系统 Python 导入 `rclpy`，它们可能与 Kit 捆绑版本不兼容。模型已生成，运行脚本无需转换工具环境。

## 2. 先在 Isaac Sim 验证两只腕和夹爪

在新的终端运行，无需先加载 ROS 环境。

~~~bash
export ISAAC="$HOME/isaacsim"
"$ISAAC/python.sh" "$PWD/scripts/run_isaac.py" --no-ros --headless --self-test
~~~

脚本检验 `assets/manifest.json` 与 `assets/usd/coarm7.usd` 的散列，加载模型后按 PhysX 实际关节名重排命令。自检共 720 步，步长 0.002 秒。左、右第七关节向相反方向转动 0.12 弧度，两只夹爪分别闭合到约 0.28 与 0.18 弧度，再返回初态。脚本要求每个被驱动关节达到目标行程的一半以上，并且最后所有关节偏离初态不超过 0.025 弧度。控制台打印 `PASS` 才算完成。去掉 `--headless` 可以观察动作。

单独查看静止模型可运行下列命令。去掉 `--steps 500` 后持续运行。

~~~bash
"$ISAAC/python.sh" "$PWD/scripts/run_isaac.py" --no-ros --steps 500
~~~

## 3. 用同一台服务器上的 RViz 控制

首次部署需要先在服务器编译原生 ROS 工作区。将完整的集成工作区放到本机文件系统，预先安装 ROS 2 Humble、MoveIt、ros2_control、交互标记、RViz 以及 NumPy 和 SciPy。依赖清单可参考工作区的 `Dockerfile`。请勿复用其他机器的编译产物。从工作区根目录，在 ROS 终端执行一次以下命令。

~~~bash
source /opt/ros/humble/setup.bash
colcon build --base-paths src --parallel-workers 2 \
  --packages-up-to coarm7_bringup coarm7_sim_hardware coarm7_isaac_lab \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
~~~

仅使用 Isaac 时无需安装 MuJoCo 运行库。双引擎对照需要在上面的构建列表加入 `coarm7_mujoco`，并在 ROS 终端的 Python 环境中安装 `src/modi_coarm7_mujoco/requirements.txt` 列出的依赖。正常仿真使用 `coarm7_sim_hardware/SimSystem`，无需加载硬件 SDK。

在运行 Isaac Sim 的独立终端中，保持第 2 节的目录和 `ISAAC` 路径，使用 [NVIDIA 内置 Humble 库配置](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_ros.html)。启动前不要在这个终端加载系统 ROS 环境。

~~~bash
export ROS_DISTRO=humble
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID=75
export ROS_LOCALHOST_ONLY=1
export LD_LIBRARY_PATH="$ISAAC/exts/isaacsim.ros2.bridge/humble/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$ISAAC/python.sh" "$PWD/scripts/run_isaac.py"
~~~

等到打印 `COARM7_READY  DOF=26  ROS=True`。另开一个终端，进入**同一台机器、相同网络命名空间**的 `coarm7_ws`。此例使用已编译工作区的 Ubuntu ROS 2 Humble 节点。不要用隔离网络的本地 CPU 预检容器直连另一台机器的 Kit。停止同域中其他同名发布者，避免两套物理反馈同时进入同一控制器。

~~~bash
source /opt/ros/humble/setup.bash
source install/setup.bash
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID=75
export ROS_LOCALHOST_ONLY=1
ros2 topic echo /coarm7/isaac/state --once
ros2 launch coarm7_bringup sim.launch.py engine:=isaac
~~~

先确认上述状态消息包含全部 26 个关节，再操作 RViz。拖动左右末端的箭头、圆环和夹爪滑块。出现 `COARM7_READY` 只能说明仿真脚本已初始化，端到端验收还需核实下表。

如需同一组指令同时控制 Isaac Sim 和 MuJoCo，在安装好 MuJoCo 的 ROS 终端将上面的启动命令换成 `ros2 launch coarm7_bringup sim.launch.py engine:=isaac_compare`。只启动一次控制器管理器。RViz 跟随 Isaac，MuJoCo 通过独立的 `/coarm7/mujoco/state` 输出结果。加 `teleop:=false` 可以切到 MoveIt。此组合的 ROS 路由已在本机用独立的 CPU 进程验证，尚未在完整 Kit 上运行。

| 接口 | 方向 | 核对项 |
|---|---|---|
| `/coarm7/isaac/command` | ROS → Kit | 16 个独立位置目标，包括 14 个手臂关节和两个夹爪主关节 |
| `/coarm7/isaac/state` | Kit → ROS | 26 个实测角和角速度，含 10 个夹爪从动关节 |
| `/joint_states` | 控制器 → RViz | 两臂与手指均随实测状态改变，无双重发布 |

角度和角速度分别使用弧度、弧度每秒。USD 文件的角度属性由仿真接口转换。ROS 适配层用系统时间戳检查消息新鲜度，每四个物理步发送一次状态。该周期按仿真时间计算，渲染性能会影响实际频率。超时后保持当前实测关节角。若暂停或重载场景导致控制器失联，请先停止 ROS 启动进程，等新的物理反馈就绪后再启动控制器。

完整文档见 [Isaac Sim 5.1 关节控制器](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/robot_simulation/articulation_controller.html) 与 [官方独立脚本的 ROS 示例](https://github.com/isaac-sim/IsaacSim/blob/v5.1.0/source/standalone_examples/api/isaacsim.ros2.bridge/subscriber.py)。

## 4. 可选的 Isaac Lab 机器人检查

在装有匹配的 Isaac Lab 2.3 的环境中新开终端，从本仓库源码根目录运行。使用普通的 Isaac Lab Python 启动器即可，此脚本不连接 ROS。

~~~bash
"$HOME/IsaacLab/isaaclab.sh" -p "$PWD/examples/isaac_lab_smoke.py" --headless
~~~

`robots/coarm7_cfg.py` 指向同一份本地 USD，配置初态、驱动和限幅。`examples/isaac_lab_smoke.py` 创建一台机器人，运行相同的 720 步测试。这个阶段只检查机器人能否加载、驱动和回读，未创建训练环境、奖励函数或策略网络。参见 [Isaac Lab 2.3 机器人关节示例](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/scripts/tutorials/01_assets/run_articulation.py) 和 [执行器配置](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab/isaaclab/actuators/actuator_cfg.py)。

## 模型边界

为了让手臂保持重力补偿后的效果，模型当前关闭各刚体的重力响应。手指采用按名称联动的独立位置驱动，遇到外物时从动关节可被分别挡住，严格闭环机械约束仍待标定。完整仿真验收时还需实际检查自碰撞、夹物和腕部姿态变化。
