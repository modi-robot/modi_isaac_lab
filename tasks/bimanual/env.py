"""CoArm7 direct vectorized environments. Only resets may write measured states."""
import torch
import isaaclab.sim as sim
from isaaclab.envs import DirectRLEnv
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

from ...registry import load_config
from ...robots.coarm7_cfg import MANIFEST
from . import terms


class CoArm7Env(DirectRLEnv):
    def __init__(self, cfg=None, env_cfg_entry_point=None, **kwargs):
        if cfg is None:
            cfg = load_config(env_cfg_entry_point)
        super().__init__(cfg, **kwargs)
        self.robot = self.scene["robot"]
        self.motors = terms.Motors(self.robot.joint_names, MANIFEST, self.device)
        self.palms = [self.robot.body_names.index(side+"_4C2_base_link") for side in "LR"]
        self.targets = terms.Targets(self.device, lift=cfg.lift)
        self.start = torch.cat((self.targets.joints, self.targets.joints.new_zeros((2, 1))), 1).flatten()
        self.hold = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.actions = self.start.new_zeros(self.num_envs, terms.NUM_ACTIONS)
        self.commands = self.start.expand_as(self.actions).clone()
        if cfg.lift:
            self.cube, self.touch = self.scene["cube"], self.scene["touch"]
            self.goal = self.start.new_zeros(self.num_envs, 3)
            self.cube_start = self.start.new_zeros(self.num_envs, 13)
            self.cube_start[:, 3] = 1.
        else:
            self.goal = self.start.new_zeros(self.num_envs, 2, 7)
        self.markers = None
        if self.sim.has_gui():
            self.sim.set_camera_view([1.82, -.57, 1.42], [.23, 0., .65])
            self.markers = self._create_markers()

    def _setup_scene(self):
        # InteractiveScene has already spawned and cloned all entities in cfg.scene.
        # A second clone here would duplicate the robot and collision filters.
        pass

    def _create_markers(self):
        if self.cfg.lift:
            markers = {"goal": sim.SphereCfg(
                radius=.012, visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.15, 1., .3)))}
        else:
            markers = {}
            for i, color in enumerate(((1., .05, .05), (.05, .95, .08), (.1, .4, 1.))):
                size = [.005] * 3
                size[i] = .075
                markers["xyz"[i]] = sim.CuboidCfg(
                    size=tuple(size), visual_material=sim.PreviewSurfaceCfg(diffuse_color=color))
        return VisualizationMarkers(VisualizationMarkersCfg(
            prim_path="/Visuals/CoArm7Goal", markers=markers))

    def _draw_goals(self):
        if self.cfg.lift:
            self.markers.visualize(translations=self.goal + self.scene.env_origins)
            return
        origins = self.goal[..., :3] + self.scene.env_origins[:, None, :]
        quat = self.goal[..., 3:]
        xyz = origins[:, :, None, :] + .0375 * terms.axes(quat).reshape(-1, 2, 3, 3)
        self.markers.visualize(
            translations=xyz.reshape(-1, 3), orientations=quat.reshape(-1, 4).repeat_interleave(3, 0),
            marker_indices=torch.arange(3, device=self.device).repeat(2*self.num_envs))

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self.hold[env_ids] = 0
        self.actions[env_ids] = 0.
        self.commands[env_ids] = self.start
        q = self.motors.expand(self.commands[env_ids])
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)
        self.robot.set_joint_position_target(q, env_ids=env_ids)
        if self.cfg.lift:
            center, goal = self.targets.lift(len(env_ids))
            self.goal[env_ids] = goal
            self.cube_start[env_ids, :3] = center
            state = self.cube_start[env_ids].clone()
            state[:, :3] += self.scene.env_origins[env_ids]
            self.cube.write_root_state_to_sim(state, env_ids=env_ids)
        else:
            self.goal[env_ids] = self.targets.reach(len(env_ids))
        if self.markers is not None:
            self._draw_goals()

    def _pre_physics_step(self, actions):
        q = self.robot.data.joint_pos[:, self.motors.read]
        self.cost = self.motors.cost(q, actions, self.actions)
        self.actions = actions.clamp(-1., 1.)
        self.commands = self.motors.command(q, self.actions, self.step_dt)
        self.full_command = self.motors.expand(self.commands)

    def _apply_action(self):
        self.robot.set_joint_position_target(self.full_command)

    def _snapshot(self):
        data = self.robot.data
        first = self.episode_length_buf == 0
        origins = self.scene.env_origins
        pose = terms.tcp_pose(data.body_link_pos_w[:, self.palms]-origins[:, None, :],
                              data.body_link_quat_w[:, self.palms], self.targets.offset)
        # On a partial reset, the PhysX link and contact caches can represent the old frame.
        pose = torch.where(first[:, None, None], self.targets.start, pose)
        q = torch.where(first[:, None], self.start, data.joint_pos[:, self.motors.read])
        dq = torch.where(first[:, None], 0., data.joint_vel[:, self.motors.read])
        common = terms.shared_features(self.motors.features(q, dq, self.actions), pose)
        if self.cfg.lift:
            cube = self.cube.data.root_state_w.clone()
            cube[:, :3] -= origins
            cube = torch.where(first[:, None], self.cube_start, cube)
            contact = terms.pad_contacts(self.touch.data.force_matrix_w) & ~first[:, None, None]
            features = terms.lift_features(common, pose, cube, self.goal, contact)
            return features, (pose, cube, self.goal, contact)
        return terms.reach_features(common, pose, self.goal), (pose, self.goal)

    def _get_observations(self):
        return {"policy": self._snapshot()[0]}

    def _get_dones(self):
        # In Lab 2.3 this hook runs after physics, before rewards and per-env automatic reset.
        features, state = self._snapshot()
        if self.cfg.lift:
            reward, within, stats = terms.lift_score(*state)
            failure = state[1][:, 2] < terms.TABLE + terms.EDGE/2 - .04
        else:
            reward, within, stats = terms.reach_score(*state)
            failure = torch.zeros_like(within)
        self.hold, success, terminated, timeout = terms.finish(
            self.hold, within, failure, self.episode_length_buf, self.max_episode_length)
        self._reward = .05 * (reward.clamp(min=-3.) - self.cost) + success.float() - 16.*failure.float()
        self.extras.update(success=success, failure=failure, terminal_observation=features, metrics=stats)
        return terminated, timeout

    def _get_rewards(self):
        return self._reward
