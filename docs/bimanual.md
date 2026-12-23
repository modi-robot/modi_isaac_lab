# 双臂 Reach 与 Lift

两个任务参考 [OpenArm 的 Reach 和 Cube lift](https://github.com/enactic/openarm_isaac_lab) 设计。训练采用原生 Isaac Lab 2.3 并行场景、Isaac Sim 5.1 PhysX 和本仓库的 PPO。当前版本不接 Newton、RSL-RL、SKRL 或 RL Games。模型沿用 CoArm7 的重力补偿近似。方块有重力，只有复位时写入初始状态，之后通过碰撞、摩擦和关节驱动运动。

**验证边界**　已在 CPU 验证真实 Gymnasium 注册、批量张量计算、策略更新和保存恢复。未在 Kit 实测这两个新任务，尚需核对并行场景、接触过滤、实测帧率、收敛与成功率。既有传球和流水线的 GPU 数据不适用于本页。

## 快速核对

在源码目录执行。第一组仅检查入口，适用于没有 NVIDIA 显卡的环境。

```bash
python -m pip install -e ".[gym]"
coarm7-isaac list
coarm7-isaac check --gym
coarm7-isaac --dry-run train --task Isaac-Reach-CoArm7-Bi-v0 --num_envs 64 --headless
python tests/test_registration.py -v
# 已装 PyTorch 时
python tests/test_bimanual.py -v
```

在已按 [安装说明](isaac_sim.md) 配置并手动完成 NVIDIA 授权的 RTX 机器上，使用专用的 Python 3.11 环境。不要将独立 OpenUSD、CPU ovphysx 或系统 ROS 安装到此环境中。

```bash
python -m pip install -e .
coarm7-isaac smoke --headless
bash scripts/check_bimanual.sh
```

[验收脚本](../scripts/check_bimanual.sh) 逐项启动 8 个环境训练 2 轮，共 256 个控制样本。然后在另一个进程加载 `latest.pt`，开 2 个环境各运行 420 步，检查更新指标、回合结束和自动复位。通过此检查仅说明训练链路可运行。确认成功率时请另用完整训练后的权重和独立种子。

## 训练、续训与回放

```bash
TASK=Isaac-Lift-Cube-CoArm7-Bi-v0
BASE="runs/$TASK-$(date +%s)"
coarm7-isaac train --task "$TASK" --num_envs 64 --headless --seed 43 \
    --iterations 500 --horizon 32 --out "$BASE/one"
coarm7-isaac train --task "$TASK" --num_envs 64 --headless --seed 44 \
    --checkpoint "$BASE/one/latest.pt" --iterations 100 --out "$BASE/two"
coarm7-isaac play --task "$TASK" --checkpoint "$BASE/two/latest.pt" \
    --num_envs 16 --headless --steps 2000 --seed 704 --out "$BASE/eval"
coarm7-isaac play --task "$TASK" --checkpoint "$BASE/two/latest.pt" \
    --num_envs 1 --steps 1000 --seed 705 --out "$BASE/view"
```

- 更换 `TASK=Isaac-Reach-CoArm7-Bi-v0` 即可运行双臂到达。两项权重不能互换。`--num_envs` 是单一仿真进程中的并行场景数，每个场景有独立的双臂、目标和回合进度。显存不足时先降至 8。
- `--iterations` 表示本次新增的更新次数，`--horizon` 表示每轮每环境采样的步数。`train` 的 `--checkpoint` 恢复网络、优化器和更新计数，仿真从新回合开始。`play` 关闭随机探索和梯度更新，`--steps` 按每个环境计数。GUI 中 Reach 的红绿蓝三轴显示目标，Lift 的绿色小球是无碰撞目标。
- 每次需使用新目录。`config.json` 记录参数，`metrics.jsonl` 每行记录一次更新或最多 100 个评估步。`latest.pt` 在训练每轮后保存，`--save-every` 控制带编号的权重间隔。建议保留独立种子评估结果。短测没有结束回合时，`success_rate` 为 `null`。
- 总成功率使用各行 `successes` 之和除以 `episodes` 之和，分母包含失败与超时，不计最后未完成的回合。`reward` 是每个控制步的平均奖励，`state_mean` 汇总位置误差、接触等逐步状态。

## 任务定义与学习过程

物理步长 4 ms，每 5 个物理步决策一次。策略输出 16 个数，依次为左臂 7 轴、左爪、右臂 7 轴、右爪。动作限制在 [−1, 1]，按实测角度增量控制，机械臂和夹爪的速度上限分别为 1.25 和 1.9 rad/s。指令经过限位后按清单中的联动关系展开到 26 个关节。归一化关节角、速度、上次动作共 48 维，双腕位置与旋转矩阵前两列共 18 维。仿真直接使用物体与手腕状态，无视觉识别或人在环控制。

**Reach**　策略再获得双手到目标的相对位移和目标朝向共 18 维，合计 84 维。TCP 取两侧 `4C2_ee_link_4`，在夹爪基座局部 Z 轴上偏移 147.47 mm。每次复位从每只手的 256 个末端位姿中独立抽取一个，初始距离为 7–24 cm。目标库保存位姿和复位关节角，无逐步动作。它由 [离线工具](../tools/build_targets.py) 在相应 MJCF 上通过正向运动学与静态接触筛选生成。随机左右组合及中间路径仍可能碰撞，目标库不提供路径规划保证。

位置误差为欧氏距离。姿态误差为单位四元数点积绝对值的两倍反余弦，因此正负四元数表示同一旋转。每臂将距离除以 0.10 m、角误差除以 0.4 rad 后相加。基础奖励为两臂平均误差乘 −0.4，再减去最大误差的 0.3 倍。两手必须同时满足位置误差小于 5 cm、姿态误差小于 0.2 rad，持续 12 个决策步才完成，超时为 5 秒。

**Lift**　策略增加两手到方块的相对位移、方块姿态、线速度、角速度、目标偏差和四个指垫接触标志，共 91 维。桌高 0.496 m，方块边长 5 cm、质量 60 g。每回合在桌面左右两侧随机选一边，方块中心初始高度约 0.521 m。目标中心高度 0.629–0.659 m。即使目标最低，减去允许的 2.5 cm 偏差后，仍高于最低抬升要求。

抓取点在夹爪基座局部 Z 轴上偏移 130 mm。两侧手指必须属于同一只手，每侧至少一块指垫对方块的接触力超过 0.04 N，且该手抓取点离方块中心小于 6 cm。接近奖励为 exp(−最近距离 / 0.08 m)。满足抓取门槛加 0.5，且方块中心高于桌面加半边长再加 7.5 cm 时，才额外获得 0.5 和 exp(−目标距离 / 0.08 m)。基础奖励再减 3。成功还要求方块中心距目标小于 2.5 cm、线速度小于 0.055 m/s，全部条件连续满足 12 步。方块中心低于初始支撑高度 4 cm 判失败，超时为 8 秒。

两项均扣除动作幅度、动作突变和关节接近限位的代价，基础奖励下限为 −3。逐步分数乘 0.05，成功额外加 1，掉落另扣 16。若中间某帧未达标则清零连续计数。与 MuJoCo 共用 0.24 秒稳定窗口，MuJoCo 为 6 帧 × 40 ms，Isaac 为 12 帧 × 20 ms。两者的动作维度、复位分布、奖励及接触过滤存在差异。MuJoCo Reach 使用 14 轴，Isaac 还输出两爪动作。Isaac Lift 允许任意一手抓取，未复制 MuJoCo 的全局碰撞失败规则。请分别报告各平台结果。

## 源码入口

`import coarm7_isaac_lab.tasks` 注册 [任务 ID](../registry.py)，导入过程不启动 Kit。启动 Kit 后可用 `gymnasium.make("Isaac-Reach-CoArm7-Bi-v0")` 创建环境或传入 `cfg=` 覆盖配置。返回的是 Isaac Lab 原生向量环境，观测为 `obs["policy"]`，每个张量第一维是环境编号。

- [配置](../tasks/bimanual/config.py) 定义场景、方块、传感器、步长和维度。[环境](../tasks/bimanual/env.py) 负责控制、读取物理状态并对结束回合的子环境复位。
- [张量计算](../tasks/bimanual/terms.py) 集中实现观测、奖励、接触与成功条件。离线目标重新生成示例为 `python tools/build_targets.py --model ../modi_coarm7_mujoco/assets/robot.xml --output targets-test.json`，仅此操作需要 MuJoCo 与配套模型。
- [命令入口](../scripts/lab.py) 启动 Kit 和 Gym 环境。[采样器](../agents/lab_runner.py) 在自动复位前保留最后一帧的估值供超时截断使用，真正终止不计后续价值。[PPO](../agents/ball_ppo.py) 更新策略网络与价值网络，回放时只推理。
