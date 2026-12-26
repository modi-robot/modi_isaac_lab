"""Contracts that run without a GPU or Isaac Sim."""

import hashlib
import importlib
import re
import unittest
from pathlib import Path

import gymnasium as gym
from pxr import Usd, UsdGeom, UsdPhysics

from modi_isaac_lab.ros2_sim import apply_command
from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.asset_paths import (
    ASSETS,
    MANIFEST,
    asset_usd_path,
)
from modi_isaac_lab.tasks.manager_based.coarm7_manipulation.symmetry import (
    _mirror_joint,
)


class TestPlatform(unittest.TestCase):
    def test_layouts(self):
        for layout in ASSETS:
            stage = Usd.Stage.Open(asset_usd_path(layout))
            root = stage.GetDefaultPrim()
            joints = {p.GetName() for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
            expected = {k for k in MANIFEST["joint_names"] if layout != "single" or k.startswith("L_")}
            self.assertEqual(joints, expected)
            cameras = [p for p in stage.Traverse() if p.IsA(UsdGeom.Camera)]
            self.assertEqual(len(cameras), {"single": 3, "cell": 5}.get(layout, 4))
            for cam in cameras:
                self.assertEqual(root.GetRelationship("coarm7:cameras:" + cam.GetName()).GetTargets(), [cam.GetPath()])
            for p in stage.Traverse():
                for rel in p.GetRelationships():
                    for t in rel.GetTargets():
                        self.assertTrue(stage.GetPrimAtPath(t.GetPrimPath()), str(t))
        usd = Path(asset_usd_path("pedestal"))
        self.assertEqual(hashlib.sha256(usd.read_bytes()).hexdigest(), MANIFEST["usd_sha256"])

    def test_mirror(self):
        home = MANIFEST["initial_positions"]
        for name, q in home.items():
            other, sign = _mirror_joint(name)
            self.assertEqual(home[other], sign * q)
            self.assertEqual(_mirror_joint(other), (name, sign))

    def test_command(self):
        before = MANIFEST["initial_positions"]
        target = before.copy()
        for bad in (float("nan"), 100.0):
            with self.assertRaises(ValueError):
                apply_command(["L_joint1", "R_joint1"], [0.3, bad], target)
            self.assertEqual(target, before)
        apply_command(["R_4C2_r_1_joint"], [0.7], target)
        self.assertEqual(sum(v == 0.7 for v in target.values()), 6)

    def test_registration(self):
        tasks = [v for k, v in gym.registry.items() if "-CoArm7" in k]
        self.assertEqual(len(tasks), 12)
        experiments = set()
        for spec in tasks:
            with self.subTest(task=spec.id):

                def load(key):
                    name, attr = spec.kwargs[key].split(":")
                    module = importlib.import_module(name)
                    return getattr(module, attr)()

                env = load("env_cfg_entry_point")
                env.validate()
                experiments.add(load("rsl_rl_cfg_entry_point").experiment_name)
                for key, path in spec.kwargs.items():
                    if path.endswith(".yaml"):
                        mod, file = path.split(":")
                        self.assertTrue(Path(importlib.import_module(mod).__file__).with_name(file).is_file())
                joints = env.scene.robot.init_state.joint_pos
                for name, q in joints.items():
                    limit = MANIFEST["limits"][name]
                    self.assertLessEqual(limit["lower"], q)
                    self.assertGreaterEqual(limit["upper"], q)
                for action in vars(env.actions).values():
                    if action is None:
                        continue
                    for expr in action.joint_names:
                        self.assertTrue(any(re.fullmatch(expr, n) for n in joints), expr)
        self.assertEqual(len(experiments), 12)


if __name__ == "__main__":
    unittest.main()
