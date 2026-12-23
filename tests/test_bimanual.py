"""CPU task math and PPO integration with synthetic tensors, no Isaac Lab."""
import json
import math
import unittest

import torch

from coarm7_isaac_lab import cli
from coarm7_isaac_lab.agents.lab_runner import update_or_play
from coarm7_isaac_lab.agents.ball_ppo import PPO
from coarm7_isaac_lab.tasks.bimanual import terms as t


class BatchedTaskTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.targets = t.Targets("cpu")
        self.manifest = json.loads((cli.ROOT / "assets/manifest.json").read_text())
        self.names = list(reversed(self.manifest["joint_names"]))
        self.motor = t.Motors(self.names, self.manifest, "cpu")

    def test_command_reordering_and_saturation(self):
        q = torch.cat((self.targets.joints, torch.zeros(2, 1)), -1).reshape(1, 16)
        cmd = self.motor.command(q, torch.full_like(q, -10.), .02)
        self.assertTrue((cmd >= self.motor.lo).all() and (cmd <= self.motor.hi).all())
        self.assertTrue(((cmd-q).abs() < .04).all())
        cmd[0, 7], cmd[0, 15] = .56, .34
        full = self.motor.expand(cmd)
        torch.testing.assert_close(cmd, full[:, self.motor.read])
        for i, name in enumerate(self.names):
            if "4C2" in name:
                self.assertAlmostEqual(full[0, i].item(), .56 if name.startswith("L") else .34)

    def test_target_bank_and_tcp_offset(self):
        goal = self.targets.reach(8192)
        self.assertEqual(goal.shape, (8192, 2, 7))
        d = (goal[..., :3] - self.targets.start[..., :3]).norm(dim=-1)
        self.assertTrue(((d > .07) & (d < .24)).all())
        torch.testing.assert_close(goal[..., 3:].norm(dim=-1), torch.ones_like(d))
        xyz = torch.tensor([[.35, .325, .82], [.35, -.325, .82]])
        tcp = t.tcp_pose(xyz, self.targets.start[..., 3:], self.targets.offset)
        torch.testing.assert_close(tcp[:, :3], self.targets.start[:, :3], atol=6e-6, rtol=0)

    def test_reach_requires_both_positions_and_rotations_at_once(self):
        goal = torch.zeros(5, 2, 7)
        goal[..., 3] = 1.
        pose = goal.clone()
        pose[0, :, 3:] *= -1.
        pose[1, 0, 0], pose[2, 1, 0] = .051, .051
        pose[3, 1, 3:5] = torch.tensor([math.cos(.11), math.sin(.11)])
        pose[4, :, 0] = .049
        _, ok, info = t.reach_score(pose, goal)
        self.assertEqual(ok.tolist(), [True, False, False, False, True])
        self.assertAlmostEqual(info["angle_rad"][3].item(), .22, places=5)
        torch.testing.assert_close(t.axes(pose[..., 3:]), t.axes(-pose[..., 3:]))

    def test_lift_gating_and_contact_filter(self):
        cube = torch.zeros(7, 13)
        cube[:, 2], cube[:, 3] = .7, 1.
        cube[5, 2] = t.TABLE + t.EDGE/2
        cube[6, 7] = .2
        goal = cube[:, :3].clone()
        pose = cube[:, None, :7].repeat(1, 2, 1)
        pose[:, :, 0] = .1
        pose[0, 0, 0], pose[1, 1, 0] = .059, .059
        pose[2, 0, 0], pose[3:, 0, 0] = .061, .035
        force = torch.zeros(7, 1, 8, 3)
        force[:, :, [0, 3, 5, 6], 0] = .1
        force[3, :, [3, 5], 0] = 0  # one pad on each hand
        force[4, :, :4, 0] = 0      # only the far gripper has contact
        _, ok, info = t.lift_score(pose, cube, goal, t.pad_contacts(force))
        self.assertEqual(ok.tolist(), [True, True, False, False, False, False, False])
        self.assertFalse(info["grasp"][2:5].any())

    def test_lift_thresholds_and_target_clearance(self):
        targets = t.Targets("cpu", lift=True)
        center, goal = targets.lift(8192)
        self.assertAlmostEqual(targets.offset, .130)
        self.assertTrue((goal[:, 2] - center[:, 2] > .075 + .025).all())
        self.assertTrue((center[:, 1] * goal[:, 1] > 0).all())
        cube = torch.zeros(4, 13)
        cube[:, 2], cube[:, 3] = t.TABLE+t.EDGE/2 + .076, 1.
        cube[1, 2] -= .002
        goal = cube[:, :3].clone()
        goal[2, 0] += .026
        cube[3, 7] = .056
        pose = cube[:, None, :7].repeat(1, 2, 1)
        _, ok, _ = t.lift_score(pose, cube, goal, torch.ones(4, 2, 2, dtype=torch.bool))
        self.assertEqual(ok.tolist(), [True, False, False, False])
        self.assertEqual(t.HOLD_STEPS * .020, .24)

    def test_episode_boundaries(self):
        hold = torch.tensor([11, 11, 11, 2])
        ready = torch.tensor([True, False, True, True])
        failure = torch.tensor([False, False, True, False])
        result = t.finish(hold, ready, failure, torch.tensor([250, 250, 250, 3]), 250)
        self.assertEqual([v.int().tolist() for v in result], [
            [12, 0, 0, 3], [1, 0, 0, 0], [1, 0, 1, 0], [0, 1, 0, 0]])

    def test_observation_dimensions_and_finiteness(self):
        for n in (1, 64, 2048):
            q = torch.zeros(n, 16)
            pose = self.targets.start.expand(n, -1, -1)
            common = t.shared_features(self.motor.features(q, q, q), pose)
            reach = t.reach_features(common, pose, self.targets.reach(n))
            center, goal = self.targets.lift(n)
            self.assertTrue(((center[:, 2] - t.EDGE/2) > t.TABLE).all())
            cube = torch.zeros(n, 13)
            cube[:, :3], cube[:, 3] = center, 1.
            lift = t.lift_features(common, pose, cube, goal, torch.zeros(n, 2, 2))
            self.assertEqual(reach.shape, (n, 84))
            self.assertEqual(lift.shape, (n, 91))
            self.assertTrue(torch.isfinite(lift).all() and torch.isfinite(reach).all())

    def test_runner_retains_timeout_and_pre_reset_value(self):
        class Synthetic:
            count = 0
            done = torch.zeros(8, dtype=torch.bool)

            def step(self, action):
                self.count += 1
                self.done[:] = self.count == 2
                reset = torch.zeros(8, dim)
                terminal = torch.full_like(reset, float(self.count))
                info = dict(success=self.done.clone(), failure=torch.zeros_like(self.done),
                            terminal_observation=terminal, metrics={"x": terminal[:, 0]})
                return {"policy": reset}, -action.square().mean(-1), self.done, ~self.done, info

        for dim in (t.REACH_DIM, t.LIFT_DIM):
            model = PPO(dim, 16, "cpu", hidden=(16, 8), epochs=1, minibatches=1)
            old = model.actor[-1].weight.detach().clone()
            expected = model.value(torch.ones(8, dim))
            update = model.update

            def check(*batch):
                self.assertTrue(batch[5][1].all() and not batch[5][0].any())
                torch.testing.assert_close(batch[-1][0], expected)
                return update(*batch)

            model.update = check
            obs, stats = update_or_play(Synthetic(), model, torch.randn(8, dim), 4, True, lambda: True)
            self.assertEqual(stats["episodes"], 32)
            self.assertFalse(torch.equal(old, model.actor[-1].weight))
            trained = model.actor[-1].weight.detach().clone()
            update_or_play(Synthetic(), model, obs, 4, False, lambda: True)
            torch.testing.assert_close(model.actor[-1].weight, trained)


if __name__ == "__main__":
    unittest.main()
