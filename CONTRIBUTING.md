# 贡献与复测

请在独立的 Python 环境中测试改动。说明改动涉及模型、控制接口、训练还是文档，并记录依赖版本和实际执行过的命令。不要提交环境目录、用户配置、密钥、运行日志或大体积检查点。模型改动需保留来源、原许可和变更说明。

## 没有 NVIDIA 显卡时

在本仓库源码根目录使用 Python 3.10。以下检查不要求同级仓库。

```bash
python -m pip install -e . -r requirements-usd.txt
python -m unittest discover -s tests -p test_package.py -v
coarm7-isaac check --usd
python -m pip wheel --no-deps . -w dist
```

在另一个干净环境中安装 `dist/*.whl` 并切换到工程外目录，再次执行 `coarm7-isaac check`。这样可以发现只在源码目录才能找到的 USD 或初态文件。持续集成运行包、OpenUSD、Gymnasium 注册、CPU 批量任务和 PPO 测试，不运行 Kit、发布包或上传模型。

## 何时需要 ROS 与 MuJoCo 源码

只在更改或核对模型时需要 ROS 2 源描述。建议使用 [NOTICE](NOTICE) 所记录的源版本。`COARM7_ROS2_DIR` 应指向包含 `coarm7_description` 和 `coarm7_moveit_config` 的目录，不要求 ROS 运行环境。

```bash
export COARM7_ROS2_DIR="$(cd ../modi_coarm7_ros2 && pwd)"
python tools/build_usd.py --ros "$COARM7_ROS2_DIR" --output var/rebuilt
python tests/test_usd.py -v
```

第一条 Python 命令生成临时 USD 和新清单。第二条对照源描述检查仓库中已有的 `assets`，包含 8 组姿态的正向运动学。需要更新仓库资产时，请先核对新旧差异，然后将生成的 USD 和清单一起替换并复跑两套测试。OpenUSD 版本不同可能造成二进制文件差异。

`tasks/ball/kinematics.py`、`tasks/free_pass/seed_poses.py` 及 `tasks/{line,dimm}/seed.py` 是离线计算工具。生成新初始姿态需要 MuJoCo 3.3.7、NumPy、SciPy 和 `COARM7_MUJOCO_DIR` 指向的 MuJoCo 仓库，默认与本项目同级。工具可能重写任务目录下的 JSON，请在源码副本中运行并检查差异。`examples/render_ball_mj.py` 依赖同一场景目录以及 Pillow、ffmpeg 和字体，仅用于离线回放。

## 夹爪接触与 ROS

在上面的 OpenUSD 环境执行 `python tests/build_gauge.py`，将在 `var/usd-check` 中生成含直径 24 毫米固定量规的副本。切到单独安装了 `requirements-physx.txt` 的环境，再从相同目录运行 `python tests/test_contact.py`。可在两个终端设置相同的 `COARM7_GAUGE_DIR` 改变临时目录。左爪应被挡住，右爪应能闭合，最后两爪都应张开。

需要验证 ROS 2 桥时，另开已加载 ROS 2 Humble 的终端，执行 `python3 tests/test_bridge.py -v`。完整的 RViz 拖动及多引擎对照见 [工作区说明](docs/workspace.md)。系统 ROS 的 Python 与 Kit 分开运行。

## 修改训练任务

对于双臂 Reach 与 Lift，在装有本包、Gymnasium 和 PyTorch 的环境执行 `python tests/test_registration.py -v` 和 `python tests/test_bimanual.py -v`。RTX 验证另见 [任务说明](docs/bimanual.md)。修改 URDF、关节顺序或 TCP 定义时，需同步复核双臂目标库与 `tools/build_targets.py`。

可在装有 PyTorch 和本包的环境运行 `python tests/test_ppo.py -v`。该测试使用 CPU 合成样本检查三种输入与输出维度下的参数更新、检查点恢复、终止与超时的区别，不连接仿真器。

将初态、动作、观测、奖励、终止和复位条件分别说明。在 [README](README.md) 的硬件环境运行短训练，再用冻结的权重、独立种子和完整任务初态复测。报告成功数和总回合数，标出使用了参考控制器、模拟器真值或分段起步的部分。CPU 资产检查与脚本语法检查不能证明 GPU 训练已完成。
