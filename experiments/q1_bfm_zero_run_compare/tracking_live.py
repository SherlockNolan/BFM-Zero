"""Run the frozen tracking actor with the same MuJoCo control as the offline eval."""

import json
from pathlib import Path

import numpy as np
import yaml

from experiments.g1_bfm_zero_getup_shaping.evaluate import Actor
from experiments.q1_bfm_zero_steer import evaluate as base

from .references import BackwardObservation, make_encoder
from .track_motion import PROMPTS, Reference, make_trial, prompt_sequence


class TrackingPhysics:
    def __init__(self, root, info, reference_inputs):
        self.cfg = yaml.safe_load(base.CONFIG.read_text())
        self.dt = self.cfg["control_dt"]
        if not np.isclose(self.dt, info["control_dt"]):
            raise ValueError("The evaluator and reference use different control rates")
        self.exports = {key: base.ROOT / item["export"] for key, item in info["models"].items()}
        controls = [yaml.safe_load((path / "deploy_policy.yaml").read_text()) for path in self.exports.values()]
        self.control = controls[0]
        if any(control != self.control for control in controls[1:]):
            raise ValueError("The checkpoints have different Q1 control contracts")
        scene = Path(info["scene"])
        if base.sha256(scene) != info["scene_sha256"]:
            raise ValueError("The scene differs from the recorded Q1 model")
        self.model = base.load_model(scene, self.control, self.cfg)
        body_names = json.loads(reference_inputs.read_text())["reference"]["body_names"]
        self.observations = BackwardObservation(self.model, self.control, body_names)
        with np.load(root / "references.npz", allow_pickle=False) as bank:
            self.references = {
                item["name"]: Reference(
                    item["name"], item["family"], bank[f"{item['name']}_qpos"], bank[f"{item['name']}_qvel"],
                    round(item["horizon_s"] / self.dt), {},
                ) for item in info["references"]
            }
        self.actors = {}
        self.encoders = {}
        self.embeddings = {}
        self.fall_hold = max(1, round(self.cfg["fall_hold_s"] / self.dt))

    def reset(self, update, row):
        if update not in self.actors:
            path = self.exports[update]
            manifest = json.loads((path / "manifest.json").read_text())
            if str(manifest["train_status"]["learner_updates"]) != update:
                raise ValueError(f"Model update count changed at {path}")
            for file in ("actor.onnx", "backward.onnx", "deploy_policy.yaml"):
                if base.sha256(path / file) != manifest["sha256"][file]:
                    raise ValueError(f"Checksum mismatch for {path / file}")
            encoder = make_encoder(path / "backward.onnx")
            self.actors[update] = Actor(path / "actor.onnx", "cpu", obs_dim=616, action_dim=22)
            self.encoders[update] = encoder

        reference = self.references[row["reference"]]
        key = (update, reference.name)
        if key not in self.embeddings:
            state, privileged = self.observations.batch(reference.qpos, reference.qvel)
            self.embeddings[key] = self.encoders[update].run(
                None, {"state": state, "privileged_state": privileged}
            )[0]
        seq = prompt_sequence(self.embeddings[key], *PROMPTS[row["prompt"]])
        trial = make_trial(reference, row["prompt"], seq, row["start"], int(row["offset"]),
                           self.model, self.control, self.cfg)
        trial.sim.substep_observer = None
        self.trial = trial
        self.actor = self.actors[update]
        self.frame = 0
        self.squared_error = float(np.square(self.poses[0, 7:] - self.poses[1, 7:]).mean())

    @property
    def poses(self):
        trial = self.trial
        return np.stack((trial.sim.data.qpos, trial.reference.qpos[trial.offset + self.frame]))

    @property
    def fallen(self):
        return self.trial.fall_at is not None

    @property
    def finished(self):
        return self.fallen or self.frame >= self.trial.reference.horizon

    def step(self):
        if self.finished:
            return
        trial = self.trial
        input_obs = trial.sim.policy_input(trial.prompts[trial.offset + self.frame])
        post = trial.sim.step(self.actor(input_obs)[0])
        self.frame += 1
        if not np.isfinite(trial.sim.data.qpos).all() or not np.isfinite(trial.sim.data.qvel).all():
            raise RuntimeError("The simulated Q1 state is non-finite")
        low = post.pelvis_height < self.cfg["fall_height_m"] or post.torso_up < self.cfg["fall_torso_up"]
        trial.low_frames = trial.low_frames + 1 if low else 0
        if trial.low_frames >= self.fall_hold:
            trial.fall_at = self.frame
        actual, reference = self.poses
        self.squared_error += float(np.square(actual[7:] - reference[7:]).mean())

    def metrics(self):
        actual, reference = self.poses
        if not self.frame:
            return f"**参考整段 {self.trial.reference.info(self.dt)['speed_m_s']:.2f} m/s**"
        elapsed = self.trial.sim.data.time
        average = (actual[0] - self.trial.positions[0][0]) / elapsed
        desired = (reference[0] - self.trial.reference.qpos[self.trial.offset, 0]) / elapsed
        rmse = np.rad2deg(np.sqrt(self.squared_error / (self.frame + 1)))
        return (f"**平均前进速度 · Q1 {average:.2f} m/s · 参考 {desired:.2f} m/s**\n\n"
                f"关节角 RMSE {rmse:.1f}° · 物理时刻 {elapsed:.2f} s · 已执行 {self.frame} 个控制步")
