# 开发与测试

主包位于 `src/modi_isaac_lab`。任务通过 `isaaclab.tasks` 入口发现，注册和配置位于 `tasks/manager_based/coarm7_manipulation/<任务>/config/<布局>/`。每个任务的环境类定义场景、动作、奖励和终止条件，`mdp/` 放计算函数，`agents/` 放训练参数。

## 更新模型

常规训练直接用包内资源。只有重新导入时需要同级目录中的 `modi_coarm7_ros2`，无须启动 ROS。确认当前环境有 NumPy、PyYAML 和 OpenUSD 的 pxr 模块。

```bash
python tools/build_usd.py --ros ../modi_coarm7_ros2
python -m unittest discover -s tests
```

转换工具读取 Xacro、SRDF、初始角度和网格。输出包括 `data/manifest.json`、主体 `data/usd/coarm7.usd`、三个相对引用层和抽屉资产。若源描述改为参数化宏，可加 `--urdf` 传入展开结果。更新资源后同时更新 NOTICE 中的版本并检查关节范围和 TCP。若只替换同构模型，可设置 `MODI_USD_DIR` 指向包含四个布局入口的目录，控制接口仍读取包内 manifest。

## 回归与打包

```bash
python -m unittest discover -s tests
python scripts/smoke.py --task Isaac-Lift-Cube-CoArm7-Cell-v0 --device cuda:0 --viz none
python -m pip wheel --no-deps . -w dist
```

提交时保留 Apache 许可和来源声明，忽略日志、检查点、构建目录和本机缓存。新增环境应加入注册测试和 README 的任务表。
