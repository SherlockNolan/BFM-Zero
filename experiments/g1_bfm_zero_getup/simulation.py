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


class G1Simulation:
    def __init__(self, model, control, cfg):
        self.model = model
        self.data = mj.MjData(model)
        self.substeps = int(round(cfg["control_dt"] / cfg["physics_dt"]))
        if not np.isclose(self.substeps * cfg["physics_dt"], cfg["control_dt"]):
            raise ValueError("Control period must be an integer number of physics steps")
        names = control["policy_joint_names"]
        joints = np.array([model.joint(name).id for name in names])
        self.qidx = model.jnt_qposadr[joints]
        self.vidx = model.jnt_dofadr[joints]
        self.actuators = np.array([np.where(model.actuator_trnid[:, 0] == j)[0].item() for j in joints])
        self.position_limits = model.jnt_range[joints].T
        self.torque_limits = model.actuator_ctrlrange[self.actuators, 1]
        self.home = np.array(control["observation"]["policy"]["dof_pos_minus_default"]["default_pos"])
        self.gyro_scale = float(control["observation"]["policy"]["base_ang_vel"]["scale"])
        self.action_scale = np.array([control["action_scale"][name] for name in names])
        self.action_rescale = float(control["action_rescale"])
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
        wrists = [model.body(f"{side}_wrist_yaw_link").id for side in ("left", "right")]
        self.hand_index = {body: i for i, wrist in enumerate(wrists, start=4) for body in self._descendants(wrist)}
        self.last_action = np.zeros(29, dtype=np.float32)
        self.history = np.zeros((4, 93), dtype=np.float32)
        self.torque = np.zeros(29)

    def _descendants(self, parent):
        result = {parent}
        for child, body_parent in enumerate(self.model.body_parentid):
            if body_parent in result:
                result.add(child)
        return result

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
                    load[self.hand_index[body]] += vertical
                if np.linalg.norm(contact.pos - self.data.xpos[self.head]) < 0.16:
                    load[3] += vertical
        return load / self.body_weight

    def posture(self, load):
        data = self.data
        foot_speed = []
        velocity = np.empty(6)
        for foot in self.feet:
            mj.mj_objectVelocity(self.model, data, mj.mjtObj.mjOBJ_BODY, foot, velocity, 0)
            foot_speed.append(float(np.linalg.norm(velocity[3:5])))
        return Posture(
            float(data.qpos[2]),
            float(data.xpos[self.head, 2]),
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
        self.history[1:] = self.history[:-1].copy()
        self.history[0, :64] = state
        self.history[0, 64:] = self.last_action
        history = [self.history[:, part].reshape(-1) for part in (
            slice(64, 93), slice(61, 64), slice(0, 29), slice(29, 58), slice(58, 61),
        )]
        return np.concatenate((state, self.last_action, *history, latent)).astype(np.float32)[None, :]

    def reset(self, qpos):
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[:] = qpos
        self.last_action.fill(0)
        self.history.fill(0)
        self.torque.fill(0)
        mj.mj_forward(self.model, self.data)
        return self.posture(self._ground_load())

    def step(self, action):
        self.last_action[:] = np.clip(action, -1, 1) * self.action_rescale
        target = np.clip(self.home + self.last_action * self.action_scale, *self.position_limits)
        accumulated_load = np.zeros(6)
        for _ in range(self.substeps):
            self.torque[:] = (
                self.kp * (target - self.data.qpos[self.qidx])
                - self.kd * self.data.qvel[self.vidx]
            ).clip(-self.torque_limits, self.torque_limits)
            self.data.ctrl[self.actuators] = self.torque
            mj.mj_step(self.model, self.data)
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
