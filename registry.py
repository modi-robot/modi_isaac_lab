"""The base CLI can enumerate tasks without importing Kit, Gymnasium or PyTorch."""
from importlib import import_module

REACH = "Isaac-Reach-CoArm7-Bi-v0"
LIFT = "Isaac-Lift-Cube-CoArm7-Bi-v0"
TASKS = {
    REACH: ("ReachCfg", "双腕同时到达目标位姿"),
    LIFT: ("LiftCfg", "任一夹爪从桌面抓起自由方块并移动至目标"),
}
MODULE = "coarm7_isaac_lab.tasks.bimanual"
ENTRY = MODULE + ".env:CoArm7Env"


def register_tasks():
    import gymnasium as gym

    for task_id, (name, _) in TASKS.items():
        cfg = MODULE + ".config:" + name
        if task_id in gym.registry:
            existing = gym.spec(task_id)
            if existing.entry_point != ENTRY or existing.kwargs.get("env_cfg_entry_point") != cfg:
                raise RuntimeError(f"Gymnasium task name already in use: {task_id}")
            continue
        gym.register(id=task_id, entry_point=ENTRY, disable_env_checker=True,
                     kwargs={"env_cfg_entry_point": cfg})


def load_config(entry_point):
    """Resolve a registered config only after AppLauncher has initialized Kit."""
    module, name = entry_point.split(":")
    return getattr(import_module(module), name)()
