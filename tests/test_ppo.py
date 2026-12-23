"""Optional CPU training checks with synthetic data and PyTorch, no Kit or ROS."""
from pathlib import Path
import tempfile
import unittest

import torch
from coarm7_isaac_lab.agents.ball_ppo import PPO


class PPOTest(unittest.TestCase):
    def test_update_and_restore(self):
        torch.manual_seed(17)
        for features, controls in [(9, 6), (78, 16), (88, 16)]:
            with self.subTest(obs_dim=features), tempfile.TemporaryDirectory() as directory:
                model = PPO(features, controls, "cpu", hidden=(32, 16), epochs=2, minibatches=2)
                obs = torch.randn(4, 8, features)
                action, logp, value = model.act(obs)
                self.assertEqual(action.shape, (4, 8, controls))
                self.assertTrue(torch.all(action.abs() < 1))
                before = model.actor[0].weight.detach().clone()
                done = torch.zeros_like(value, dtype=torch.bool)
                done[-1] = True
                reward = -action.square().mean(dim=-1)
                metrics = model.update(obs, action, logp, value, reward, done,
                                       torch.zeros_like(done), model.value(obs.roll(-1, 0)))
                self.assertIn("policy_loss", metrics)
                self.assertFalse(torch.equal(model.actor[0].weight, before))
                path = Path(directory) / "latest.pt"
                model.save(path, {"test": True})
                restored = PPO(features, controls, "cpu", hidden=(32, 16))
                self.assertEqual(restored.load(path), {"test": True})
                torch.testing.assert_close(model.act(obs, True)[0], restored.act(obs, True)[0])

    def test_terminal_vs_timeout(self):
        model = PPO(9, 6, "cpu", gamma=0.9, gae_lambda=1.0, hidden=(8,))
        reward = torch.tensor([[1., 1.], [100., 100.]])
        terminal = torch.tensor([[True, False], [True, True]])
        timeout = torch.tensor([[False, True], [False, False]])
        adv = model._gae(reward, torch.zeros_like(reward), torch.full_like(reward, 2.),
                         terminal, timeout)
        # Both events end this rollout. Only timeout can use the final state's value.
        torch.testing.assert_close(adv[0], torch.tensor([1., 2.8]))


if __name__ == "__main__":
    unittest.main()
