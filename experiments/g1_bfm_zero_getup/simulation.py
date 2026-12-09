"""Run the released actor with its deployment observation and PD convention."""

import re

import mujoco as mj
import numpy as np

from .reward import Posture


POSE_AXES = {
    "supine": (0, 1),
    "prone": (0, -1),
    "left_side": (1, -1),
    "right_side": (1, 1),
}


def body_descendants(model, parent):
    result = {parent}
    for child, body_parent in enumerate(model.body_parentid):
        if body_parent in result:
            result.add(child)
    return result


class G1Simulation:
    def __init__(self, model, control, cfg, *, ground_height=None):
        self.model = model
        self.data = mj.MjData(model)
        self.ground_height = ground_height
        self.substeps = int(round(cfg["control_dt"] / cfg["physics_dt"]))
        if not np.isclose(self.substeps * cfg["physics_dt"], cfg["control_dt"]):
            raise ValueError("Control period must be an integer number of physics steps")
        names = control["policy_joint_names"]
        joints = np.array([model.joint(name).id for name in names])
        self.qidx = model.jnt_qposadr[joints]
        self.vidx = model.jnt_dofadr[joints]
        self.actuators = np.array([np.where(model.actuator_trnid[:, 0] == j)[0].item() for j in joints])
        self.position_limits = model.jnt_range[joints].T
        self.torque_limits = np.asarray(control.get("torque_limits", model.actuator_ctrlrange[self.actuators, 1]))
        self.home = np.array(control["observation"]["policy"]["dof_pos_minus_default"]["default_pos"])
        self.gyro_scale = float(control["observation"]["policy"]["base_ang_vel"]["scale"])
        self.action_scale = np.array([control["action_scale"][name] for name in names])
        self.action_rescale = float(control["action_rescale"])
        self.action_limit = control.get("action_limit")
        self.clip_position_target = control.get("clip_position_target", True)
        self.history_includes_current = control.get("history_includes_current", True)
        self.kp, self.kd = (
            np.array([next(value for pattern, value in control[table].items() if re.fullmatch(pattern, name)) for name in names])
            for table in ("joint_kp", "joint_kd")
        )
        self.pelvis = model.body("pelvis").id
        self.torso = model.body("torso_link").id
        self.head = model.body("head_link").id
        self.feet = [model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
        self.floor = model.geom("floor").id
        self.body_weight = model.body_mass.sum() * abs(model.opt.gravity[2])
        self.foot_index = {body: i for i, foot in enumerate(self.feet) for body in self._descendants(foot)}
        hand_bodies = control.get("hand_bodies", ["left_wrist_yaw_link", "right_wrist_yaw_link"])
        wrists = [model.body(name).id for name in hand_bodies]
        self.hand_index = {body: i for i, wrist in enumerate(wrists, start=4) for body in self._descendants(wrist)}
        self.hand_contact_min_x = control.get("hand_contact_min_x_m")
        self.head_contact_radius = control.get("head_contact_radius_m", 0.16)
        n = len(names)
        self.state_dim = 2 * n + 6
        self.history_columns = (
            slice(self.state_dim, None), slice(2 * n + 3, self.state_dim),
            slice(0, n), slice(n, 2 * n), slice(2 * n, 2 * n + 3),
        )
        self.last_action = np.zeros(n, dtype=np.float32)
        self.history = np.zeros((4, 3 * n + 6), dtype=np.float32)
        self.torque = np.zeros(n)
        self.substep_observer = None

    def _descendants(self, parent):
        return body_descendants(self.model, parent)

    def _ground_load(self):
        load = np.zeros(6)
        force = np.empty(6)
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if self.floor not in (contact.geom1, contact.geom2) or contact.efc_address < 0:
                continue
            geom = contact.geom2 if contact.geom1 == self.floor else contact.geom1
            body = self.model.geom_bodyid[geom]
            mj.mj_contactForce(self.model, self.data, index, force)
            vertical = abs(force[:3] @ contact.frame.reshape(3, 3)[:, 2])
            if body in self.foot_index:
                load[self.foot_index[body]] += vertical
            else:
                load[2] += vertical
                if body in self.hand_index:
                    if self.hand_contact_min_x is None or (
                        (contact.pos - self.data.xpos[body]) @ self.data.xmat[body, [0, 3, 6]]
                    ) >= self.hand_contact_min_x:
                        load[self.hand_index[body]] += vertical
                if np.linalg.norm(contact.pos - self.data.xpos[self.head]) < self.head_contact_radius:
                    load[3] += vertical
        return load / self.body_weight

    def posture(self, load):
        data = self.data
        foot_speed = []
        velocity = np.empty(6)
        for foot in self.feet:
            mj.mj_objectVelocity(self.model, data, mj.mjtObj.mjOBJ_BODY, foot, velocity, 0)
            foot_speed.append(float(np.linalg.norm(velocity[3:5])))
        pelvis_height = float(data.qpos[2])
        head_height = float(data.xpos[self.head, 2])
        if self.ground_height is not None:
            pelvis_height -= self.ground_height(data, data.qpos[:2])
            head_height -= self.ground_height(data, data.xpos[self.head, :2])
        return Posture(
            pelvis_height,
            head_height,
            float(data.xmat[self.torso, 8]),
            float(np.linalg.norm(data.qvel[:3])),
            float(np.linalg.norm(data.qvel[3:6])),
            tuple(foot_speed),
            (float(load[0]), float(load[1])),
            float(load[2]),
            float(load[3]),
            (float(load[4]), float(load[5])),
        )

    def policy_input(self, latent):
        data = self.data
        state = np.concatenate((
            data.qpos[self.qidx] - self.home,
            data.qvel[self.vidx],
            -data.xmat[self.pelvis, 6:9],
            self.gyro_scale * data.qvel[3:6],
        ))
        if self.history_includes_current:
            self._append_history(state)
        history = [self.history[:, part].reshape(-1) for part in self.history_columns]
        observation = np.concatenate((state, self.last_action, *history, latent)).astype(np.float32)[None, :]
        if not self.history_includes_current:
            self._append_history(state)
        return observation

    def _append_history(self, state):
        self.history[1:] = self.history[:-1].copy()
        self.history[0, :self.state_dim] = state
        self.history[0, self.state_dim:] = self.last_action

    def reset(self, qpos, qvel=None):
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[:] = qpos
        if qvel is not None:
            self.data.qvel[:] = qvel
        self.last_action.fill(0)
        self.history.fill(0)
        self.torque.fill(0)
        mj.mj_forward(self.model, self.data)
        return self.posture(self._ground_load())

    def step(self, action):
        if self.action_limit is None:
            self.last_action[:] = np.clip(action, -1, 1) * self.action_rescale
        else:
            self.last_action[:] = np.clip(action * self.action_rescale, -self.action_limit, self.action_limit)
        target = self.home + self.last_action * self.action_scale
        if self.clip_position_target:
            target = np.clip(target, *self.position_limits)
        accumulated_load = np.zeros(6)
        for _ in range(self.substeps):
            self.torque[:] = (
                self.kp * (target - self.data.qpos[self.qidx])
                - self.kd * self.data.qvel[self.vidx]
            ).clip(-self.torque_limits, self.torque_limits)
            self.data.ctrl[self.actuators] = self.torque
            mj.mj_step(self.model, self.data)
            if self.substep_observer is not None:
                self.substep_observer(self)
            accumulated_load += self._ground_load()
        mj.mj_forward(self.model, self.data)
        return self.posture(accumulated_load / self.substeps)

    def settled_pose(self, name, rng):
        stand = self.model.key("stand").qpos.copy()
        if name == "upright":
            return stand
        projection_axis, sign = POSE_AXES[name]
        rotation_axis = np.array([0., 1., 0.]) if projection_axis == 0 else np.array([1., 0., 0.])
        angle = sign * np.pi / 2 * (-1 if projection_axis == 0 else 1)
        rotation = np.empty(4)
        yaw = np.empty(4)
        for _ in range(40):
            qpos = stand.copy()
            qpos[2] = 0.43
            qpos[self.qidx] = np.clip(self.home + rng.uniform(-0.20, 0.20, 29), *self.position_limits)
            mj.mju_axisAngle2Quat(rotation, rotation_axis, angle + rng.uniform(-0.14, 0.14))
            mj.mju_axisAngle2Quat(yaw, np.array([0., 0., 1.]), rng.uniform(-np.pi, np.pi))
            mj.mju_mulQuat(qpos[3:7], yaw, rotation)
            mj.mj_resetData(self.model, self.data)
            self.data.qpos[:] = qpos
            mj.mj_forward(self.model, self.data)
            mj.mj_step(self.model, self.data, nstep=round(1.25 / self.model.opt.timestep))
            mj.mj_forward(self.model, self.data)
            torso_vertical = self.data.xmat[self.torso, 6:9]
            if sign * torso_vertical[projection_axis] > 0.65 and self.data.qpos[2] < 0.38:
                return self.data.qpos.copy()
        raise RuntimeError(f"Could not settle a physical {name} starting pose")
