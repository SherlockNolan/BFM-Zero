"""Build frozen BFM prompts from the Q1 PAiD and CMU strike references."""

import json
from dataclasses import dataclass

import numpy as np

from experiments.q1_bfm_zero_run_compare.references import qvel_from_qpos, resample
from experiments.q1_bfm_zero_steer.evaluate import sha256
from experiments.q1_bfm_zero_steer.reward import project_z


@dataclass
class KickReference:
    name: str
    group: str
    leg: str
    ball: np.ndarray
    strike: int
    qpos: np.ndarray
    qvel: np.ndarray
    prompts: dict
    source: str
    sha256: str
    replay_support: dict

    def metadata(self):
        return dict(
            group=self.group, leg=self.leg, ball_xyz_m=self.ball.tolist(),
            strike_frame=self.strike, frames=len(self.qpos), source=self.source,
            sha256=self.sha256, replay_reward=self.replay_support,
        )


def replay_prompt(replay, reference, names, leg, strike):
    """Give high weights to upright states with the reference foot geometry and velocity."""
    swing = names.index(f"{leg}_ankle_roll_link")
    opposite = names.index(f"{'right' if leg == 'left' else 'left'}_ankle_roll_link")
    torso = names.index("torso_link")
    frame = reference[strike]
    rotation_start = 1 + 3 * (len(names) - 1)
    v_mark = rotation_start + 6 * len(names) + 3 * swing
    p_mark = 1 + 3 * (swing - 1)
    p_support = 1 + 3 * (opposite - 1)
    swing_error = ((replay[:, p_mark:p_mark + 3] - frame[p_mark:p_mark + 3]) / [.12, .10, .08]) ** 2
    speed_error = ((replay[:, v_mark:v_mark + 3] - frame[v_mark:v_mark + 3]) / [1., .7, .8]) ** 2
    support_z = replay[:, p_support + 2] + replay[:, 0]
    reference_support_z = frame[p_support + 2] + frame[0]
    up = replay[:, rotation_start + 6 * torso + 5]
    reward = np.exp(-.5 * (
        swing_error.sum(axis=1) + speed_error.sum(axis=1)
        + ((support_z - reference_support_z) / .065) ** 2
        + ((replay[:, 0] - frame[0]) / .11) ** 2
    )) * np.clip(up, 0., 1.) ** 2
    return reward


def load_references(soccer, observations, encoder, replay_path, cfg, limit=None):
    data_dir = soccer / "datasets/q1"
    annotations = json.loads((data_dir / "local-incoming/motion_annotations.json").read_text())
    paths = [p for group in ("motions-soccer", "motions-cmu-paid") for p in sorted((data_dir / group).glob("*.npz"))]
    if len(paths) != 17:
        raise ValueError(f"Expected 13 PAiD and 4 CMU Q1 references, found {len(paths)}")
    names = tuple(observations.model.body(int(i)).name for i in observations.bodies)
    policy_joints = [observations.model.joint(i).name for i in range(1, observations.model.njnt)]
    with np.load(replay_path, allow_pickle=False) as sample:
        replay, embeddings = sample["privileged"], sample["embedding"]
    refs = []
    for path in paths[:limit]:
        digest = sha256(path)
        with np.load(path, allow_pickle=False) as source:
            joint_names = source["joint_names"].tolist()
            joint_order = [joint_names.index(joint) for joint in policy_joints]
            pelvis = source["body_names"].tolist().index("pelvis")
            qpos = np.c_[source["body_pos_w"][:, pelvis], source["body_quat_w"][:, pelvis],
                         source["joint_pos"][:, joint_order]]
            leg, fps = str(source["kick_leg"].item()), float(source["fps"])
            if path.name in annotations:
                label = annotations[path.name]
                if label["sha256"] != digest or label["kick_leg"] != leg or label["fps"] != fps:
                    raise ValueError(f"Stale nominal ball or strike annotation for {path.name}")
                ball = np.array(label["nominal_ball"])
                strike = label["strike_frame"]
                group = "paid_standard" if path.stem.startswith("soccer-standard") else "paid_stylized"
            else:
                ball = source["nominal_ball_pos"].astype(float)
                strike = int(source["kick_frame"])
                group = "cmu"
        if leg not in ("left", "right") or not 0 < strike < len(qpos) - 1 or not np.isfinite(qpos).all():
            raise ValueError(f"Invalid Q1 strike reference {path}")
        dt = cfg["control_dt"]
        qpos = resample(qpos, fps, dt, 1.0)
        strike = round(strike / fps / dt)
        qvel = qvel_from_qpos(observations.model, qpos, dt)
        state, priv = observations.batch(qpos, qvel)
        features = encoder.run(None, {"state": state, "privileged_state": priv})[0]
        frame_id = np.arange(len(features))
        prompts = {}
        for horizon in (3, 10):
            offsets = np.arange(horizon)
            ids = np.minimum(frame_id[:, None] + offsets, len(features) - 1)
            window = cfg["motion_lookahead_discount"] ** offsets
            prompts[f"sequence_{horizon}"] = project_z(np.einsum("fhd,h->fd", features[ids], window))
        first = max(0, strike - round(.20 / dt))
        last = min(len(qpos), strike + round(.16 / dt) + 1)
        prompts["strike_mean"] = project_z(features[first:last].mean(axis=0))
        weights = replay_prompt(replay, priv, names, leg, strike)
        prompts["replay_reward"] = project_z(weights @ embeddings)
        support = dict(best_weight=float(weights.max()), frames_above_half_weight=int((weights >= .5).sum()),
                       effective_frames=float(weights.sum() ** 2 / np.square(weights).sum()))
        refs.append(KickReference(path.stem, group, leg, ball, strike, qpos, qvel, prompts, str(path), digest, support))
    return refs
