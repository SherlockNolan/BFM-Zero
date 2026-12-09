"""Q1 SMP Steering with a residual latent action and a frozen BFM-Zero actor."""

from dataclasses import dataclass, replace
from math import expm1, pi, radians
from pathlib import Path

import torch
from mjlab.envs import mdp
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from smp.pretrain.q1_motion import Q1_EE_NAMES, Q1_JOINT_NAMES, sha256
from smp.rl.q1_robot import Q1_XML
from smp.rl.rational_reward import FROZEN_MSE_REFERENCE, TIMESTEPS
from smp.rl.rewards import smp_guidance_reward
from smp.rl.tasks.steering.mdp.commands import SteeringCommand, SteeringCommandCfg
from smp.rl.tasks.steering.steering_env_cfg import q1_steering_smp_env_cfg
from smp.rl.utils import DiffNormalizer, MotionFeatureBuffer, load_denoiser

from .residual_steer_actor import FrozenQ1Actor, SteeringLatentTable


@dataclass(kw_only=True)
class ResidualSteeringCommandCfg(SteeringCommandCfg):
    high_speed_start: float
    stop_fraction: float
    high_speed_fraction: float
    same_heading_fraction: float
    near_heading_fraction: float
    near_heading_rad: float

    def build(self, env):
        return ResidualSteeringCommand(self, env)


class ResidualSteeringCommand(SteeringCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        cfg = self.cfg
        sample = torch.rand((4, env_ids.numel()), device=self.device)
        u, r, face_group, near = sample
        low_speed = u * cfg.high_speed_start
        high_speed = cfg.high_speed_start + u * (cfg.tar_speed_max - cfg.high_speed_start)
        speed = torch.where(r < cfg.high_speed_fraction, high_speed, low_speed)
        self.tar_speed[env_ids] = torch.where(r >= 1 - cfg.stop_fraction, 0, speed)

        travel = self.tar_dir_w[env_ids]
        theta = torch.atan2(travel[:, 1], travel[:, 0]) + (2 * near - 1) * cfg.near_heading_rad
        near_facing = torch.stack((theta.cos(), theta.sin()), dim=-1)
        face = torch.where((face_group < cfg.same_heading_fraction + cfg.near_heading_fraction)[:, None],
                           near_facing, self.face_dir_w[env_ids])
        self.face_dir_w[env_ids] = torch.where((face_group < cfg.same_heading_fraction)[:, None], travel, face)


@dataclass(kw_only=True)
class ResidualBfmActionCfg(ActionTermCfg):
    actor: Path
    movement_latents: Path
    turn_latents: Path
    control: dict
    max_residual_norm: float
    latent_tau_s: float

    def build(self, env):
        return ResidualBfmAction(self, env)


class ResidualBfmAction(ActionTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        device = torch.device(self.device)
        control = cfg.control
        names = control["policy_joint_names"]
        indices, matched = self._entity.find_joints(names, preserve_order=True)
        if list(matched) != names or len(names) != 22:
            raise ValueError("The Q1 robot does not match the frozen BFM joint order")
        self.joint_ids = torch.as_tensor(indices, dtype=torch.long, device=device)
        observation = control["observation"]["policy"]
        self.home = torch.tensor(observation["dof_pos_minus_default"]["default_pos"], device=device)
        self.scale = torch.tensor([control["action_scale"][name] for name in names], device=device)
        self.gyro_scale = float(observation["base_ang_vel"]["scale"])
        self.rescale = float(control["action_rescale"])
        self.limit = float(control["action_limit"])
        if control["history_includes_current"] or control["clip_position_target"]:
            raise ValueError("Expected the Q1 BFM export's original history and joint-target convention")

        self.decoder = FrozenQ1Actor(cfg.actor, device, self.num_envs)
        self.table = SteeringLatentTable(cfg.movement_latents, cfg.turn_latents, device)
        self.alpha = -expm1(-env.step_dt / cfg.latent_tau_s)
        self._raw_action = torch.zeros((self.num_envs, 256), device=device)
        self.last_action = torch.zeros((self.num_envs, 22), device=device)
        self.history = torch.zeros((self.num_envs, 4, 72), device=device)
        self.latent = self.table.stand.expand(self.num_envs, -1).clone()
        self.targets = self.home.expand(self.num_envs, -1).clone()
        self.residual_norm = torch.zeros(self.num_envs, device=device)

    @property
    def action_dim(self):
        return 256

    @property
    def raw_action(self):
        return self._raw_action

    def proprioception(self):
        data = self._entity.data
        return torch.cat((data.joint_pos[:, self.joint_ids] - self.home,
                          data.joint_vel[:, self.joint_ids], data.projected_gravity_b,
                          self.gyro_scale * data.root_link_ang_vel_b), dim=-1)

    @torch.no_grad()
    def process_actions(self, actions):
        self._raw_action.copy_(actions)
        base = self.table.prompt(self._env.command_manager.get_term("steering").command)
        delta = actions.tanh()
        delta = delta - (delta * base).sum(dim=-1, keepdim=True) * base / 256
        norm = delta.norm(dim=-1, keepdim=True)
        delta = delta * (self.cfg.max_residual_norm / norm.clamp_min(1e-6)).clamp(max=1)
        self.residual_norm.copy_(delta.norm(dim=-1))
        candidate = 16.0 * torch.nn.functional.normalize(base + delta, dim=-1)
        self.latent.copy_(16.0 * torch.nn.functional.normalize(
            torch.lerp(self.latent, candidate, self.alpha), dim=-1))
        state = self.proprioception()
        # Field-major, newest to oldest, with the current state excluded.
        fields = (self.history[:, :, 50:72], self.history[:, :, 44:47],
                  self.history[:, :, 0:22], self.history[:, :, 22:44], self.history[:, :, 47:50])
        observation = torch.cat((state, self.last_action, *(v.flatten(1) for v in fields), self.latent), dim=-1)
        self.history[:, 1:].copy_(self.history[:, :-1].clone())
        self.history[:, 0, :50] = state
        self.history[:, 0, 50:] = self.last_action
        output = self.decoder(observation)
        self.last_action.copy_((output * self.rescale).clamp(-self.limit, self.limit))
        self.targets.copy_(self.home + self.scale * self.last_action)

    def apply_actions(self):
        target = self.targets - self._entity.data.encoder_bias[:, self.joint_ids]
        self._entity.set_joint_position_target(target, joint_ids=self.joint_ids)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._raw_action[ids] = 0
        self.last_action[ids] = 0
        self.history[ids] = 0
        self.latent[ids] = self.table.stand
        self.targets[ids] = self.home
        self.residual_norm[ids] = 0


def steering_observation(env):
    robot = env.scene["robot"]
    action = env.action_manager.get_term("latent")
    return torch.cat((action.proprioception(), robot.data.root_link_lin_vel_b,
                      env.command_manager.get_term("steering").command, action.last_action), dim=-1)


def init_style(env, env_ids=None, *, checkpoint):
    del env_ids
    metadata = torch.load(checkpoint, weights_only=False, map_location="cpu")["metadata"]["feature_profile"]
    bundle = load_denoiser(str(checkpoint), env.device)
    model, scheduler, _, _, features, window = bundle
    if (features != 52 or window != 10 or metadata["robot"] != "q1"
            or tuple(metadata["joint_names"]) != Q1_JOINT_NAMES
            or tuple(metadata["ee_body_names"]) != Q1_EE_NAMES or metadata["fps"] != 50
            or metadata["model_sha256"] != sha256(Q1_XML)):
        raise ValueError("The style prior must match SMP's Q1 model and its 50 Hz feature contract")
    env._smp_bundle = bundle
    robot = env.scene["robot"]
    joint_ids, _ = robot.find_joints(list(Q1_JOINT_NAMES), preserve_order=True)
    body_ids, _ = robot.find_bodies(list(Q1_EE_NAMES), preserve_order=True)
    env._smp_joint_indexes = torch.tensor(joint_ids, dtype=torch.long, device=env.device)
    env._smp_ee_indexes = torch.tensor(body_ids, dtype=torch.long, device=env.device)
    env._smp_buffer = MotionFeatureBuffer(env.num_envs, window, len(joint_ids), len(body_ids), env.device)
    normalizer = DiffNormalizer(scheduler.num_timesteps, env.device)
    normalizer.mean[list(TIMESTEPS)] = torch.tensor(FROZEN_MSE_REFERENCE, device=env.device)
    normalizer.count[list(TIMESTEPS)] = normalizer.max_count + 1
    env._smp_normalizer = normalizer
    assert not model.training and not any(p.requires_grad for p in model.parameters())


class SteeringReward(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(env)
        n = cfg.params["window"]
        self.velocities = torch.zeros((n, env.num_envs, 2), device=self.device)
        self.velocity_sum = torch.zeros_like(self.velocities[0])
        self.previous_goal = torch.zeros_like(self.velocity_sum)
        self.frames = torch.zeros(env.num_envs, dtype=torch.long, device=self.device)
        self.age = torch.zeros_like(self.frames)
        self.index = 0

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.frames[ids] = 0
        self.age[ids] = 0
        self.velocity_sum[ids] = 0

    def __call__(self, env, *, window, mean_velocity_weight, style_weight, style_sharpness):
        robot = env.scene["robot"]
        command = env.command_manager.get_term("steering")
        target = command.tar_dir_w * command.tar_speed[:, None]
        v = robot.data.root_link_lin_vel_w[:, :2]
        changed = (target != self.previous_goal).any(dim=-1)
        self.previous_goal.copy_(target)
        self.frames.masked_fill_(changed, 0)
        self.velocity_sum.masked_fill_(changed[:, None], 0)
        self.velocity_sum.add_(v - self.velocities[self.index] * (self.frames >= window)[:, None])
        self.velocities[self.index].copy_(v)
        self.index = (self.index + 1) % window
        self.frames.add_(1).clamp_(max=window)
        self.age.add_(1)
        mean_v = self.velocity_sum / self.frames[:, None]

        mean_error = (mean_v - target).norm(dim=-1)
        instantaneous_error = (v - target).norm(dim=-1)
        tracking = mean_velocity_weight / (1 + mean_error.square())
        tracking += (1 - mean_velocity_weight) / (1 + instantaneous_error.square())
        heading = robot.data.heading_w
        forward = torch.stack((heading.cos(), heading.sin()), dim=-1)
        face_cos = (forward * command.face_dir_w).sum(-1).clamp(-1, 1)
        velocity_reward = 0.9 * tracking
        face_reward = 0.1 * tracking * face_cos.clamp_min(0)
        total = velocity_reward + face_reward
        log = env.extras.setdefault("log", {})
        if style_weight:
            style = smp_guidance_reward(env, fixed_timesteps=TIMESTEPS, ws=style_sharpness)
            style_bonus = style_weight * torch.where(self.age >= 10, style, 0)
            total = total + style_bonus
            log["Reward/step/style_mean"] = style_bonus.mean()
            log["Metrics/Robot/style_raw_mse"] = env._smp_raw_err.mean()

        action = env.action_manager.get_term("latent")
        along = (mean_v * command.tar_dir_w).sum(-1)
        log.update({
            "Reward/step/velocity_mean": velocity_reward.mean(),
            "Reward/step/facing_mean": face_reward.mean(),
            "Reward/total_step_mean": total.mean() * env.step_dt,
            "Metrics/Task/mean_velocity_error_m_s": mean_error.mean(),
            "Metrics/Task/instantaneous_velocity_error_m_s": instantaneous_error.mean(),
            "Metrics/Task/mean_along_velocity_m_s": along.mean(),
            "Metrics/Task/face_error_deg": face_cos.acos().rad2deg().mean(),
            "Metrics/Task/target_speed_m_s": command.tar_speed.mean(),
            "Metrics/Env/terminated_fraction": env.termination_manager.terminated.float().mean(),
            "Policy/residual_norm_mean": action.residual_norm.mean(),
            "Policy/residual_saturation_rate": (action.residual_norm >= action.cfg.max_residual_norm - 1e-4).float().mean(),
        })
        high = (command.tar_speed >= command.cfg.high_speed_start).to(v.dtype)
        count = high.sum()
        log["Metrics/Task/high_speed_fraction"] = high.mean()
        log["Metrics/Task/high_speed_mean_along_m_s"] = (high * along).sum() / count.clamp_min(1)
        log["Metrics/Task/high_speed_mean_error_m_s"] = (high * mean_error).sum() / count.clamp_min(1)
        return total


def environment_config(recipe, paths, control, num_envs):
    cfg = q1_steering_smp_env_cfg()
    cfg.seed = recipe["seed"]
    cfg.scene.num_envs = num_envs
    robot = cfg.scene.entities["robot"]
    armatures = set(control["armatures"])
    friction = set(control["joint_friction"])
    if len(armatures) != 1 or len(friction) != 1:
        raise ValueError("Expected uniform Q1 joint armature and frictionloss")
    robot.articulation = replace(robot.articulation, actuators=tuple(
        replace(actuator, armature=next(iter(armatures)), frictionloss=next(iter(friction)))
        for actuator in robot.articulation.actuators
    ))
    cfg.commands["steering"] = ResidualSteeringCommandCfg(
        entity_name="robot", resampling_time_range=tuple(recipe["command_hold_s"]),
        tar_speed_min=0.0, tar_speed_max=recipe["max_speed_m_s"],
        high_speed_start=recipe["high_speed_start_m_s"], stop_fraction=recipe["stop_fraction"],
        high_speed_fraction=recipe["high_speed_fraction"], same_heading_fraction=recipe["same_heading_fraction"],
        near_heading_fraction=recipe["near_heading_fraction"], near_heading_rad=radians(recipe["near_heading_degrees"]),
        debug_vis=False,
    )
    cfg.actions = {"latent": ResidualBfmActionCfg(
        entity_name="robot", actor=paths["actor"], movement_latents=paths["movement"],
        turn_latents=paths["turn"], control=control, max_residual_norm=recipe["max_residual_norm"],
        latent_tau_s=recipe["latent_tau_s"],
    )}
    cfg.observations = {
        group: ObservationGroupCfg(terms={"steering": ObservationTermCfg(func=steering_observation)},
                                   concatenate_terms=True, enable_corruption=False, nan_policy="error")
        for group in ("actor", "critic")
    }
    for name in ("init_smp_state", "gsi_reset", "gsi_refresh"):
        cfg.events.pop(name, None)
    cfg.events["reset_stand"] = EventTermCfg(func=mdp.reset_scene_to_default, mode="reset")
    cfg.events["reset_yaw"] = EventTermCfg(func=mdp.reset_root_state_uniform, mode="reset",
                                          params={"pose_range": {"yaw": (-pi, pi)}})
    if recipe["style_weight"]:
        cfg.events["init_style"] = EventTermCfg(func=init_style, mode="startup", params={"checkpoint": paths["prior"]})
    cfg.rewards = {"steering": RewardTermCfg(func=SteeringReward, weight=1., params={
        "window": recipe["velocity_window_frames"], "mean_velocity_weight": recipe["mean_velocity_weight"],
        "style_weight": recipe["style_weight"], "style_sharpness": recipe["style_sharpness"],
    })}
    return cfg
