"""State reward prompts and physical trajectory rewards for getting up."""

from dataclasses import dataclass

import numpy as np

from ..g1_bfm_zero_getup.evaluate import backward_map, load_latents, project_z
from ..g1_bfm_zero_getup.reward import inference_reward


@dataclass(frozen=True)
class Prompt:
    stand: np.ndarray
    early: np.ndarray | None = None
    switch_seconds: float = 0.0
    switch_height: float = 0.46
    middle: np.ndarray | None = None
    middle_seconds: float = 0.0
    middle_height: float = 0.54


class PromptSchedule:
    def __init__(self, prompt):
        self.prompt = prompt
        self.middle_start = None
        self.phase = "Standing"

    def latent(self, episode):
        p = self.prompt
        if (
            p.early is not None and episode.steps * episode.dt < p.switch_seconds
            and episode.peak_height < p.switch_height
        ):
            self.phase = "Low support"
            return p.early
        if p.middle is not None and episode.peak_height < p.middle_height:
            if self.middle_start is None:
                self.middle_start = episode.steps
            if (episode.steps - self.middle_start) * episode.dt < p.middle_seconds:
                self.phase = "Weight transfer"
                return p.middle
        self.phase = "Standing"
        return p.stand


def observed_orientation(up_in_body):
    if up_in_body[2] > 0.7:
        return "upright"
    axis = int(np.abs(up_in_body[:2]).argmax())
    names = (("prone", "supine"), ("left_side", "right_side"))
    return names[axis][int(up_in_body[axis] > 0)]


def prompt_from_scores(features, scores, temperature):
    weights = temperature * scores
    weights = scores * np.exp(weights - weights.max())
    return project_z(weights @ features)


def get_prompts(assets, evaluation, settings):
    original, _ = load_latents(assets, evaluation)
    prompts = {name: Prompt(z) for name, z in original.items()}
    with np.load(assets / "sample_data.npz") as data, np.load(assets / "backward_encoder.npz") as weights:
        obs = data["next_obs.privileged_state"]
        features = backward_map(data["next_obs.state"], obs, weights)
    base = inference_reward(obs, evaluation["inference"])
    height = obs[:, 0]
    pos = obs[:, 1:91].reshape(-1, 30, 3)
    up = obs[:, 91:277].reshape(-1, 31, 6)[:, 15, 5]
    feet = pos[:, [5, 11]]
    delta = feet[:, 0, :2] - feet[:, 1, :2]
    planar = np.linalg.norm(delta, axis=1)
    lateral = np.abs(delta[:, 1])
    spread = (np.maximum(planar - 0.55, 0) / 0.30) ** 2 + (np.maximum(lateral - 0.36, 0) / 0.22) ** 2
    foot_floor = np.clip((0.25 - (height[:, None] + feet[..., 2]).max(axis=1)) / 0.20, 0, 1)
    centered = np.exp(-0.5 * (np.linalg.norm(feet[..., :2].mean(axis=1), axis=1) / 0.24) ** 2)
    rising = (
        np.exp(-0.5 * ((height - 0.43) / 0.16) ** 2)
        * np.clip((up + 0.16) / 0.95, 0, 1)
        * foot_floor * centered
    )
    temperature = evaluation["inference"]["softmax_temperature"]
    for stance in settings["stance_strengths"]:
        narrow = np.exp(-stance * spread)
        for transition in settings["transition_weights"]:
            scores = (base + transition * rising) * narrow
            name = f"stance{stance:g}_rise{transition:g}"
            prompts[name] = Prompt(prompt_from_scores(features, scores, temperature))
    stable = prompt_from_scores(features, base * np.exp(-min(settings["stance_strengths"]) * spread), temperature)
    # The state bank has sparse low poses. These are kinematic prompts for an
    # intermediate transition. Actual hand and foot loads are scored in simulation.
    crouch = prompt_from_scores(features, rising * np.exp(-spread), temperature)
    for blend in settings["phase_blends"]:
        early = project_z((1 - blend) * original["getup_reward"] + blend * crouch)
        for duration in settings["phase_seconds"]:
            name = f"crouch{blend:g}_{duration:g}s"
            prompts[name] = Prompt(stable, early, duration, settings["phase_switch_height_m"])
    return prompts


def intermediate_prompts(assets, model, stand, settings):
    """Prompt compact intermediate poses that receive high state reward."""
    with np.load(assets / "sample_data.npz") as data, np.load(assets / "backward_encoder.npz") as weights:
        obs = data["next_obs.privileged_state"]
        features = backward_map(data["next_obs.state"], obs, weights)
        qpos = data["qpos"]
    hip_ids = [model.jnt_qposadr[model.joint(f"{side}_hip_roll_joint").id] for side in ("left", "right")]
    knee_ids = [model.jnt_qposadr[model.joint(f"{side}_knee_joint").id] for side in ("left", "right")]
    pos = obs[:, 1:91].reshape(-1, 30, 3)
    height = obs[:, 0]
    up = obs[:, 91:277].reshape(-1, 31, 6)[:, 15, 5]
    delta = pos[:, 5, :2] - pos[:, 11, :2]
    width = np.linalg.norm(delta, axis=1)
    hip = np.abs(qpos[:, hip_ids]).max(axis=1)
    bend = np.clip((qpos[:, knee_ids].min(axis=1) - 0.7) / 0.8, 0, 1)
    wrist_h = height + pos[:, [21, 28], 2].min(axis=1)
    foot_h = height + pos[:, [5, 11], 2].max(axis=1)
    compact = (
        np.exp(-0.5 * (np.maximum(width - settings["width_target_m"], 0) / 0.15) ** 2)
        * np.exp(-0.5 * (np.maximum(hip - settings["hip_roll_budget_rad"], 0) / 0.20) ** 2)
        * bend
    )
    modes = {
        "hand": (
            np.exp(-0.5 * ((wrist_h - 0.09) / 0.12) ** 2)
            * np.clip((up + 0.20) / 0.60, 0, 1)
        ),
        "crouch": (
            np.exp(-0.5 * ((foot_h - 0.065) / 0.075) ** 2)
            * np.clip((up - 0.25) / 0.55, 0, 1)
        ),
    }
    prompts = {}
    for h in settings["heights_m"]:
        for mode, support in modes.items():
            score = compact * support * np.exp(-0.5 * ((height - h) / 0.085) ** 2)
            average = prompt_from_scores(features, score, 7.0)
            best_pose = features[np.argmax(score)]
            for seconds in settings["durations_s"]:
                for representation, early in (("mean", average), ("goal", best_pose)):
                    name = f"{mode}_{h:g}m_{seconds:g}s_{representation}"
                    prompts[name] = Prompt(stand, early, seconds, min(0.59, h + 0.08))
    return prompts


def sequence_prompts(prompts, settings):
    """Compose the low hand/crouch and higher hand-support targets."""
    sequences = {}
    lowest, *higher = settings["heights_m"]
    for first_style in ("hand", "crouch"):
        for first_time in settings["durations_s"]:
            low = prompts[f"{first_style}_{lowest:g}m_{first_time:g}s_mean"]
            for height in higher:
                middle = prompts[f"hand_{height:g}m_{first_time:g}s_mean"]
                for seconds in settings["middle_durations_s"]:
                    name = f"{first_style}_{first_time:g}s_then_hand_{height:g}m_{seconds:g}s"
                    sequences[name] = Prompt(
                        low.stand, low.early, low.switch_seconds, low.switch_height,
                        middle.early, seconds, middle.switch_height,
                    )
    return sequences


class Quality:
    def __init__(self, episode, settings):
        self.settings = settings
        self.dt = episode.dt
        model = episode.sim.model
        self.hips = [model.jnt_qposadr[model.joint(f"{side}_hip_roll_joint").id] for side in ("left", "right")]
        self.previous_action = episode.sim.last_action.copy()
        self.peak_lateral = self.peak_planar = self.peak_hip = 0.0
        self.peak_hand = self.peak_other = self.peak_spin = 0.0
        self.width_cost = self.hip_cost = self.spin_cost = self.action_cost = 0.0
        self.wide_seconds = self.hand_seconds = 0.0
        self.hand_steps = 0
        self.hand_start_height = self.support_height = self.support_time = None
        self.assist_time = self.transfer_time = None
        self.lateral, self.planar, self.hip = self.geometry(episode)

    def geometry(self, episode):
        sim = episode.sim
        delta = sim.data.xpos[sim.feet[0], :2] - sim.data.xpos[sim.feet[1], :2]
        torso_left = sim.data.xmat[sim.pelvis, [1, 4]]
        lateral = abs(float(delta @ torso_left)) / max(float(np.linalg.norm(torso_left)), 0.35)
        planar = float(np.linalg.norm(delta))
        hip = max(abs(float(sim.data.qpos[i])) for i in self.hips)
        return lateral, planar, hip

    def step(self, episode):
        cfg, pose = self.settings, episode.pose
        time = episode.steps * self.dt
        self.lateral, self.planar, self.hip = self.geometry(episode)
        low, high = cfg["low_height_m"]
        if low <= pose.pelvis_height <= high:
            self.peak_lateral = max(self.peak_lateral, self.lateral)
            self.peak_planar = max(self.peak_planar, self.planar)
            self.peak_hip = max(self.peak_hip, self.hip)
            self.wide_seconds += self.dt * (self.lateral > cfg["max_narrow_lateral_m"] or self.planar > cfg["max_narrow_planar_m"])
            self.width_cost += self.dt * (
                cfg["lateral_cost_per_s"] * (max(0, self.lateral - cfg["lateral_limit_m"]) / cfg["lateral_scale_m"]) ** 2
                + cfg["planar_cost_per_s"] * (max(0, self.planar - cfg["planar_limit_m"]) / cfg["planar_scale_m"]) ** 2
            )
            self.hip_cost += self.dt * cfg["hip_roll_cost_per_s"] * (max(0, self.hip - cfg["hip_roll_limit_rad"]) / cfg["hip_roll_scale_rad"]) ** 2
        self.peak_other = max(self.peak_other, pose.other_load)
        self.peak_spin = max(self.peak_spin, pose.root_angular_speed)
        self.spin_cost += self.dt * cfg["root_spin_cost_per_s"] * max(0, pose.root_angular_speed - cfg["root_spin_limit_rad_s"]) ** 2
        action = episode.sim.last_action
        self.action_cost += self.dt * cfg["action_change_cost_per_s"] * float(np.square(action - self.previous_action).mean())
        self.previous_action[:] = action

        hand = sum(pose.hand_load)
        if pose.pelvis_height <= cfg["hand_max_height_m"]:
            self.peak_hand = max(self.peak_hand, hand)
        if pose.pelvis_height <= cfg["hand_max_height_m"] and hand >= cfg["hand_min_bw"]:
            if self.hand_steps == 0:
                self.hand_start_height = pose.pelvis_height
            self.hand_steps += 1
            self.hand_seconds += self.dt
            if self.hand_steps >= round(cfg["hand_min_seconds"] / self.dt):
                self.support_time = time
                self.support_height = self.hand_start_height
        else:
            self.hand_steps = 0
        if (
            self.assist_time is None and self.support_time is not None
            and time - self.support_time <= cfg["hand_rise_window_seconds"]
            and pose.pelvis_height >= self.support_height + cfg["hand_rise_m"]
            and not episode.headstand
        ):
            self.assist_time = time
        if (
            self.transfer_time is None and self.assist_time is not None and time > self.assist_time
            and pose.pelvis_height >= cfg.get("transfer_min_height_m", 0.48)
            and min(pose.foot_load) >= cfg.get("transfer_min_each_foot_bw", 0.06)
            and sum(pose.foot_load) >= cfg["transfer_min_feet_bw"] and hand < cfg["hand_min_bw"]
            and not episode.headstand
        ):
            self.transfer_time = time

    def result(self, episode):
        cfg = self.settings
        assisted = self.assist_time is not None
        transfer = self.transfer_time is not None
        narrow = (
            self.peak_planar <= cfg["max_narrow_planar_m"]
            and self.peak_lateral <= cfg["max_narrow_lateral_m"]
            and self.peak_hip <= cfg["max_narrow_hip_roll_rad"]
        )
        style_return = (
            cfg["hand_bonus"] * assisted + cfg["transfer_bonus"] * transfer
            - self.width_cost - self.hip_cost - self.spin_cost - self.action_cost
        )
        safe = episode.success and not episode.headstand
        return {
            "hand_assisted": assisted,
            "hand_to_feet": transfer,
            "narrow_success": safe and narrow,
            "hand_narrow_success": safe and narrow and transfer,
            "hand_assist_time_s": self.assist_time,
            "transfer_time_s": self.transfer_time,
            "peak_hand_bw": self.peak_hand,
            "hand_support_s": self.hand_seconds,
            "peak_low_lateral_m": self.peak_lateral,
            "peak_low_planar_m": self.peak_planar,
            "peak_low_hip_rad": self.peak_hip,
            "wide_stance_s": self.wide_seconds,
            "peak_nonfoot_load_bw": self.peak_other,
            "peak_root_ang_vel": self.peak_spin,
            "stance_cost": self.width_cost,
            "hip_cost": self.hip_cost,
            "spin_cost": self.spin_cost,
            "action_cost": self.action_cost,
            "style_return": style_return,
            "shaped_return": episode.total_reward + style_return,
        }
