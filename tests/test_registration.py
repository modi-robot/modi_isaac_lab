"""Real Gymnasium registry. The tests deliberately run without Kit or a GPU."""
import importlib
import subprocess
import sys
import tempfile
import unittest

import gymnasium as gym

from coarm7_isaac_lab import registry
from coarm7_isaac_lab.scripts.lab import arguments


class RegistrationTest(unittest.TestCase):
    def test_register_idempotently(self):
        tasks = importlib.import_module("coarm7_isaac_lab.tasks")
        importlib.reload(tasks)
        for task_id, name in ((registry.REACH, "ReachCfg"), (registry.LIFT, "LiftCfg")):
            spec = gym.spec(task_id)
            self.assertEqual(spec.entry_point, "coarm7_isaac_lab.tasks.bimanual.env:CoArm7Env")
            self.assertEqual(spec.kwargs["env_cfg_entry_point"],
                             "coarm7_isaac_lab.tasks.bimanual.config:" + name)
            self.assertTrue(spec.disable_env_checker)

    def test_registration_does_not_import_kit(self):
        code = ("import sys, gymnasium as gym, coarm7_isaac_lab.tasks; "
                "assert gym.spec('Isaac-Reach-CoArm7-Bi-v0'); "
                "assert gym.spec('Isaac-Lift-Cube-CoArm7-Bi-v0'); "
                "assert 'isaaclab' not in sys.modules and 'isaacsim' not in sys.modules")
        with tempfile.TemporaryDirectory() as cwd:
            subprocess.run([sys.executable, "-c", code], cwd=cwd, check=True)

    def test_train_and_play_from_away(self):
        with tempfile.TemporaryDirectory() as cwd:
            for mode in ["train", "play"]:
                for task_id in registry.TASKS:
                    cmd = [sys.executable, "-m", "coarm7_isaac_lab.cli", "--dry-run",
                           mode, "--task", task_id, "--num_envs", "16", "--headless"]
                    output = subprocess.check_output(cmd, text=True, cwd=cwd)
                    self.assertIn(f"scripts.lab {mode} --task {task_id} --num_envs 16 --headless", output)

    def test_bad_play_and_unknown_task(self):
        for args in (["play", "--task", registry.REACH], ["train", "--task", "bad-task"],
                     ["train", "--task", registry.LIFT, "--num_envs", "0"]):
            with self.subTest(args=args):
                result = subprocess.run([sys.executable, "-m", "coarm7_isaac_lab.cli", *args],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 2, result.stderr)

    def test_defaults(self):
        args = arguments(["train", "--task", registry.LIFT])
        self.assertEqual((args.iterations, args.horizon, args.num_envs), (500, 32, 64))


if __name__ == "__main__":
    unittest.main()
