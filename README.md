# CoArm7 双臂仿真与训练

本仓库提供一套带两只 4C2 夹爪的 CoArm7 双臂模型、独立仿真示例、两个 Gymnasium 注册任务和三套保留的 Isaac Lab 训练程序。模型已转换为 [USD](assets/usd/coarm7.usd)，包含 45 个刚体和 26 个活动关节。控制接口接收 14 个手臂关节和 2 个夹爪主关节的位置目标，另外 10 个手指关节按联动关系展开。

**只看模型、做 CPU 自检、运行 Isaac Sim 或训练策略，都可以单独使用这个仓库。** 需要在 RViz 拖动时，再接入 ROS 2 工作区。项目没有捆绑 NVIDIA 软件、训练权重或运行日志。

## 获取源码

```bash
git clone https://github.com/modi-robot/modi_isaac_lab.git modi_coarm7_isaac_lab
cd modi_coarm7_isaac_lab
```

## 第一次运行

从源码根目录执行，建议使用干净的 Python 3.10 或 3.11 环境。基础包仅使用标准库。安装不会启动 Kit、安装 GPU 运行库或代为接受许可。

```bash
python -m pip install -e .
coarm7-isaac check
coarm7-isaac asset
coarm7-isaac list
coarm7-isaac --dry-run train line --headless --count 32 --iterations 2 --out runs/line
```

`check` 校验 USD 的 SHA-256、关节初值和联动、训练初态文件与入口脚本语法。`asset` 打印已安装模型的绝对路径。`--dry-run` 只打印将要执行的命令。以上操作不需要 ROS、显卡或其他源码仓库。需要离线分发时使用 `python -m pip wheel --no-deps . -w dist`，目标环境运行 `python -m pip install dist/*.whl`。开发时用可编辑安装，普通安装后修改源码需重新构建安装。

## 按用途选择环境

三个运行环境要分开创建，避免 OpenUSD 和 Kit 自带的二进制库互相覆盖。以下命令中的 `python` 和 `coarm7-isaac` 应来自同一环境。

| 要验证什么 | 依赖和入口 | 通过标准 |
|---|---|---|
| USD 拓扑 | 独立 Python 3.10，`python -m pip install . -r requirements-usd.txt` 后运行 `coarm7-isaac check --usd` | OpenUSD 读取根节点 `/CoArm7`、Z 轴向上、米制单位、45 个刚体及 26 个关节名 |
| 双腕、双爪物理响应 | Ubuntu 22.04 x86_64、Python 3.10，`python -m pip install . -r requirements-physx.txt` 后运行 `coarm7-isaac cpu --self-test` | 四段动作的最大关节误差均不超过 0.01 rad，无窗口 |
| 可视化与训练 | 按 [GPU 安装说明](docs/isaac_sim.md) 准备 RTX、驱动、Python 3.11、Isaac Sim 5.1 和 Isaac Lab 2.3，再在该环境安装本包 | 分别执行下方两个 720 步自检，核对关节反馈和复位误差 |

CPU 测试使用 NVIDIA ovphysx 的 CPU 模式。若所装 Warp 包带 CUDA，在没有驱动的机器上可能提示回退到 CPU。该测试不能验证 Kit 渲染或 GPU 训练。

### 在 RTX 机器上打开模型

请先阅读 [NVIDIA Omniverse 许可协议](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html)，由有权使用该软件的人自行完成授权。只在已配置的专用环境中执行以下命令，勿混入系统 ROS 的 Python 库。

```bash
python -m pip install -e .
coarm7-isaac sim --no-ros --headless --self-test
coarm7-isaac smoke --headless
coarm7-isaac sim --no-ros --self-test
```

第一条自检使用 Isaac Sim 的关节接口，第二条经 Isaac Lab 的 `Articulation`，最后一条在桌面窗口显示双腕反向旋转、两爪闭合再复位。无显示器时省略最后一条。若只查看静止模型，使用 `coarm7-isaac sim --no-ros`。源码中的对应文件是 [run_isaac.py](scripts/run_isaac.py) 和 [isaac_lab_smoke.py](examples/isaac_lab_smoke.py)。

## 用统一入口训练 Reach 与 Lift

两个并行环境采用 [Isaac Lab 2.3 的 DirectRLEnv](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab/isaaclab/envs/direct_rl_env.py) 和本仓库的 PPO。它们通过 Gymnasium 注册，在 Isaac Sim 5.1 的 PhysX 后端运行。**新任务目前仅通过 CPU 侧的注册、批量计算与 PPO 单元测试。尚未在 Kit 中实测，未提供训练成功率或现成权重。** [任务细节、奖励和 RTX 验收方法](docs/bimanual.md)

| 任务 ID | 策略输入与输出 | 成功条件，均持续 0.24 秒 |
|---|---|---|
| `Isaac-Reach-CoArm7-Bi-v0` | 84 维状态，16 个关节和夹爪指令 | 左右手同时距离各自目标小于 5 cm，姿态误差均小于 0.2 rad |
| `Isaac-Lift-Cube-CoArm7-Bi-v0` | 91 维状态，16 个关节和夹爪指令 | 同一手两指接触，抓取点距方块中心小于 6 cm，抬高超过 7.5 cm，距目标小于 2.5 cm，速度小于 0.055 m/s |

只需核对任务注册时，在普通 Python 环境执行 `python -m pip install -e ".[gym]"` 和 `coarm7-isaac check --gym`。训练时请改用已有 Isaac Lab 的专用环境，执行 `python -m pip install -e .`，沿用 Lab 的 Gymnasium、PyTorch 和 OpenUSD 版本。

```bash
TASK=Isaac-Reach-CoArm7-Bi-v0
# 换任务时将上一行改为 TASK=Isaac-Lift-Cube-CoArm7-Bi-v0
RUN="runs/$TASK-$(date +%s)"
coarm7-isaac train --task "$TASK" --headless --num_envs 64 --iterations 500 --out "$RUN"
coarm7-isaac play --task "$TASK" --num_envs 1 --steps 500 --checkpoint "$RUN/latest.pt"
```

`play` 打开桌面窗口，使用固定策略进行新回合。它不会重放预存动作。无窗口评估加 `--headless`。要先做短测，在已授权的 RTX 环境从源码目录执行 `bash scripts/check_bimanual.sh`。

## 已保留的传球和流水线训练程序

以下三套程序都用 [PPO](agents/ball_ppo.py) 更新策略和价值网络，通过独立脚本启动，无需 Gym 任务注册。它们没有启用 HIL-SERL、真人纠偏或外部数据集。`probe_*.py` 的固定动作仅检查物理和评分，不能作为学习成功的证据。

| 任务 | 策略每次看到的信息 | 策略实际控制什么 |
|---|---|---|
| [ball](docs/ball.md) | 9 维，来自持球侧关节偏差等 | 抛接参考曲线上的 4 个速度与 2 个时刻修正量。每次决策完成一次抛接 |
| [free-pass](tasks/free_pass/task.py) | 78 维，含关节读数、动作历史、两腕的球框及变化 | 16 个速度指令，逐步控制双臂和夹爪。复位时一侧持球 |
| [line](docs/line.md) | 88 维，含关节读数、动作历史和双腕投影标记 | 16 个速度指令，分组练习抓取、换手和入槽，另看从传送带来料起步的完整回合 |

后两项的投影由仿真几何生成，未处理真实画面的遮挡和误检。`tasks/dimm` 提供装配场景和测试工具，没有单独的第四套训练入口。

### 先验证训练和评估能串起来

在前述 GPU 环境中运行。短测只检查数据、梯度更新、权重写入和加载。判断能否连续接球要用更长训练和独立评估。

```bash
RUN="runs/ball-$(date +%s)"
coarm7-isaac train ball --headless --count 32 --iterations 2 --out "$RUN/train"
coarm7-isaac train ball --headless --eval --count 32 --iterations 4 \
  --resume "$RUN/train/latest.pt" --out "$RUN/eval"
coarm7-isaac train ball --watch --wide --iterations 4 \
  --resume "$RUN/train/latest.pt" --out "$RUN/watch"
```

第三条要求图形桌面。训练日志在 `train/log.jsonl`。`--watch` 使用已有权重，默认的一组参考动作和速度修正始终属于 `ball` 任务。若要直接训练 16 维策略，任选一项单独运行。

```bash
coarm7-isaac train free-pass --headless --count 32 --iterations 10 --out runs/pass-01
coarm7-isaac train line --headless --count 32 --iterations 10 --out runs/line-01
coarm7-isaac train line --headless --count 32 --iterations 10 --evaluate \
  --checkpoint runs/line-01/latest.pt --out runs/line-eval-01
```

每次 `--out` 指向一个新的目录，避免覆盖实验。后两项记录 `metrics.jsonl`，用 `--checkpoint` 续训，评估另加 `--evaluate`。只加载可信来源、同任务生成的权重。更多参数用 `coarm7-isaac train line --help` 等查看，脚本帮助需要已安装 Isaac Lab。历史测试条件和不足分别记录在 [传球实验](docs/ball.md) 与 [流水线实验](docs/line.md)。

## 接入 ROS 2 或修改模型

- [ROS 2 工作区与 RViz](docs/workspace.md) 说明控制链路、双引擎对照和工作区工具。使用 `coarm7_isaac_lab` 这个 ament 包名。`/coarm7/isaac/command` 接收 16 个目标，`/coarm7/isaac/state` 返回 26 个实测位置和速度。单位为 rad 与 rad/s。
- [模型清单](assets/manifest.json) 保存初态、关节顺序、联动、限位及输入散列。[机器人配置](robots/coarm7_cfg.py) 在 Kit 初始化后加载。USD 关闭了机器人本体的重力响应以近似重力补偿，指节用独立驱动近似联动，碰撞网格做了凸包近似。不要从仿真推断真实抓力、额定负载或全姿态无碰撞。
- [贡献与复测](CONTRIBUTING.md) 说明如何对照原 URDF、重建 USD、检查夹爪接触及构建 wheel。模型来自 [CoArm7 ROS 2](https://github.com/modi-robot/modi_coarm7_ros2)。详见 [NOTICE](NOTICE) 和 [Apache-2.0](LICENSE)。
