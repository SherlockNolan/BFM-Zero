"""Recover BFM-Zero backward observations from coherent Q1 run cycles."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np
import onnxruntime as ort

from experiments.q1_bfm_zero_steer.reward import project_z


def qvel_from_qpos(model, qpos, dt):
    result = np.empty((len(qpos), model.nv))
    for i in range(len(qpos)):
        lo, hi = max(0, i - 1), min(len(qpos) - 1, i + 1)
        mj.mj_differentiatePos(model, result[i], (hi - lo) * dt, qpos[lo], qpos[hi])
    return result


def yaw_quaternion(q):
    w, x, y, z = q.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def with_heading_along_x(qpos, heading):
    """Rotate the full trajectory once so its average displacement is +X."""
    c, s = np.cos(heading), np.sin(heading)
    qpos = qpos.copy()
    qpos[:, :2] = (qpos[:, :2] - qpos[0, :2]) @ np.array([[c, -s], [s, c]])
    w, x, y, z = qpos[:, 3:7].T.copy()
    c, s = np.cos(-heading / 2), np.sin(-heading / 2)
    qpos[:, 3:7] = np.stack([c*w - s*z, c*x - s*y, c*y + s*x, c*z + s*w], axis=1)
    return qpos


def resample(qpos, fps, dt, rate):
    qpos = qpos.astype(float, copy=True)
    quats = qpos[:, 3:7]
    flips = np.where((quats[1:]*quats[:-1]).sum(axis=1) < 0, -1., 1.)
    quats[1:] *= np.cumprod(flips)[:, None]
    source = np.arange(len(qpos)) / fps
    target = np.arange(0., source[-1] + 1e-8, dt*rate)
    result = np.stack([np.interp(target, source, col) for col in qpos.T], axis=1)
    result[:, 3:7] /= np.linalg.norm(result[:, 3:7], axis=1, keepdims=True)
    return result


class BackwardObservation:
    def __init__(self, model, control, body_names, *, gyro_scale=None):
        self.model = model
        self.data = mj.MjData(model)
        self.bodies = np.array([model.body(name).id for name in (*body_names, "head_link")])
        names = control["policy_joint_names"]
        joint_ids = np.array([model.joint(name).id for name in names])
        self.qidx = model.jnt_qposadr[joint_ids]
        self.vidx = model.jnt_dofadr[joint_ids]
        self.home = np.array(control["observation"]["policy"]["dof_pos_minus_default"]["default_pos"])
        self.gyro_scale = control["observation"]["policy"]["base_ang_vel"]["scale"] if gyro_scale is None else gyro_scale
        if len(body_names) != len(names) + 1 or len(set(self.bodies)) != len(self.bodies) or self.bodies[0] != model.body("pelvis").id:
            raise ValueError("Expected the training order of robot bodies beginning with the pelvis, plus the head marker")

    def batch(self, qpos, qvel):
        state = np.empty((len(qpos), 2 * len(self.qidx) + 6), np.float32)
        privileged = np.empty((len(qpos), 15 * len(self.bodies) - 2), np.float32)
        jacp, jacr = np.empty((2, 3, self.model.nv))
        linear, angular = np.empty((2, len(self.bodies), 3))
        for i, (q, v) in enumerate(zip(qpos, qvel, strict=True)):
            data = self.data
            data.qpos[:] = q
            data.qvel[:] = v
            mj.mj_kinematics(self.model, data)
            mj.mj_comPos(self.model, data)
            pos = data.xpos[self.bodies]
            rot = data.xmat[self.bodies].reshape(-1, 3, 3)
            theta = np.arctan2(rot[0, 1, 0], rot[0, 0, 0])
            c, s = np.cos(theta), np.sin(theta)
            world_from_heading = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            for j, body in enumerate(self.bodies):
                mj.mj_jacBody(self.model, data, jacp, jacr, int(body))
                linear[j], angular[j] = jacp @ v, jacr @ v
            local_rot = world_from_heading.T @ rot
            privileged[i] = np.concatenate((
                pos[0, 2:3], ((pos[1:] - pos[:1]) @ world_from_heading).ravel(),
                local_rot[:, :, [0, 2]].transpose(0, 2, 1).ravel(),
                (linear @ world_from_heading).ravel(), (angular @ world_from_heading).ravel(),
            ))
            state[i] = np.concatenate((q[self.qidx] - self.home, v[self.vidx], -rot[0, 2], v[3:6]*self.gyro_scale))
        return state, privileged


def make_encoder(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def verify_backward(encoder, observations, replay):
    """Check the heading frame, body origin and order on exact replay qpos/qvel."""
    with np.load(replay, allow_pickle=False) as source:
        idx = np.random.default_rng(59330).choice(len(source["qpos"]), size=256, replace=False)
        state, pred = observations.batch(source["qpos"][idx], source["qvel"][idx])
        expected = source["privileged"][idx]
        probes = encoder.run(None, {"state": state, "privileged_state": pred})[0]
        saved = source["embedding"][idx]
    blocks = {
        name: float(np.abs(pred[:, a:b] - expected[:, a:b]).mean())
        for name, a, b in (("height", 0, 1), ("position", 1, 70), ("orientation", 70, 214),
                           ("linear_velocity", 214, 286), ("angular_velocity", 286, 358))
    }
    cosine = (project_z(probes) * project_z(saved)).sum(axis=1) / 256
    if blocks["position"] > .025 or blocks["orientation"] > .04 or np.median(cosine) < .9:
        raise ValueError(f"Reference encoder replay check failed {blocks}, median cosine {np.median(cosine):.4f}")
    return dict(block_mae=blocks, embedding_cosine_median=float(np.median(cosine)),
                embedding_cosine_p10=float(np.percentile(cosine, 10)), replay_frames=len(idx))


@dataclass
class RunClip:
    id: str
    motion: str
    first: int
    last: int
    rate: float
    native_speed: float
    qpos: np.ndarray
    qvel: np.ndarray
    cycle_seconds: float
    cycle_displacement: np.ndarray
    fixed_z: np.ndarray
    phase_z: dict

    def specs(self):
        return dict(id=self.id, motion=self.motion, source_frames=[self.first, self.last], playback_rate=self.rate,
                    source_speed_m_s=self.native_speed, cycle_duration_s=self.cycle_seconds,
                    phase_frames=len(self.qpos), comparison_speed_m_s=float(self.cycle_displacement[0] / self.cycle_seconds))


def candidate_cycles(qpos, fps, desired):
    def crossing(phase):
        smooth = np.convolve(phase, np.array([1, 2, 3, 2, 1]) / 9, mode="same")
        return np.flatnonzero((smooth[:-1] <= 0) & (smooth[1:] > 0)) + 1

    phase = qpos[:, 7] - qpos[:, 13]
    boundaries = crossing(phase)
    yaw = yaw_quaternion(qpos[:, 3:7])
    options = []
    for a, b, c in zip(boundaries, boundaries[1:], boundaries[2:]):
        durations = np.array([b - a, c - b]) / fps
        if durations.min() < .32 or durations.max() > .95 or durations.max() / durations.min() > 1.35:
            continue
        delta = qpos[c, :2] - qpos[a, :2]
        direction = np.arctan2(delta[1], delta[0])
        speed = np.linalg.norm(delta) * fps / (c - a)
        yaw_error = np.angle(np.exp(1j*(yaw[a:c] - direction)))
        if speed < 1.28 or np.quantile(np.abs(yaw_error), .9) > np.deg2rad(20):
            continue
        next_cycle = (qpos[b, :2] - qpos[a, :2]) @ np.array([np.cos(direction), np.sin(direction)]) / durations[0]
        if abs(next_cycle - speed) > .24:
            continue
        closure = np.linalg.norm(qpos[a, 7:] - qpos[b, 7:]) / np.sqrt(22)
        sagittal_range = np.ptp(phase[a:c])
        if sagittal_range < .32 or closure > .25:
            continue
        rank = abs(speed - desired) + .7*closure + .3*np.mean(np.abs(yaw_error))
        options.append((rank, int(a), int(b), int(c), float(direction), float(speed)))
    return sorted(options)


def build_clips(path, clip_info, observations, encoder, target, dt):
    """Use three coherent alternatives per source, with bounded tempo changes."""
    result = []
    with np.load(path, allow_pickle=False) as source:
        for name in clip_info["clips"]:
            qpos = source[name]
            fps = clip_info["clips"][name]["fps"]
            chosen = []
            for _, a, b, c, direction, native_speed in candidate_cycles(qpos, fps, target):
                if any(abs(a - last) < 2*fps for last in chosen):
                    continue
                chosen.append(a)
                base = with_heading_along_x(qpos[a:c + 1], direction)
                rates = (1., float(np.clip(target / native_speed, .85, 1.25))) if len(chosen) == 1 else (1.,)
                for rate in dict.fromkeys(round(value, 3) for value in rates):
                    full = resample(base, fps, dt, rate)
                    vel = qvel_from_qpos(observations.model, full, dt)
                    state, privileged = observations.batch(full, vel)
                    feature = encoder.run(None, {"state": state, "privileged_state": privileged})[0]
                    cycle_len = round((b - a) / fps / (dt*rate))
                    if cycle_len < 12 or cycle_len >= len(full) - 2:
                        continue
                    offsets = np.arange(cycle_len)
                    # The look-ahead can continue into the next actual cycle at the seam.
                    phase = {h: project_z(np.stack([feature[offsets+k] for k in range(h)]).mean(axis=0))
                             for h in (5, 10)}
                    result.append(RunClip(
                        f"{name}:{a}:{rate:.3f}", name, a, b, rate, native_speed,
                        full[:cycle_len], vel[:cycle_len], cycle_len*dt, full[cycle_len, :2] - full[0, :2],
                        project_z(feature.mean(axis=0)), phase,
                    ))
                if len(chosen) == 3:
                    break
    if not result:
        raise ValueError("No locally straight continuous run cycles found in the Q1 references")
    return result
