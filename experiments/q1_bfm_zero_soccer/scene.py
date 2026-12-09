"""Physical ball contact on the existing flat BFM-Zero Q1 benchmark model."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

from experiments.g1_bfm_zero_getup.simulation import G1Simulation, body_descendants
from experiments.q1_bfm_zero_steer.evaluate import q1_scene_spec


def unit(vector):
    return vector / np.linalg.norm(vector)


def direction_error(velocity, direction):
    return float(np.degrees(np.arctan2(
        abs(velocity[0] * direction[1] - velocity[1] * direction[0]), velocity @ direction,
    )))


def append_ball(scene, robot, cfg):
    return append_soccer_ball(q1_scene_spec(scene), robot, cfg)


def append_soccer_ball(spec, robot, cfg):
    radius = cfg["ball_radius_m"]
    ball_pos = [25., 0., radius]
    ball = spec.worldbody.add_body(name="soccer_ball", pos=ball_pos)
    ball.add_freejoint(name="soccer_ball_free")
    settings = cfg["ball_mujoco"]
    ball.add_geom(
        name="soccer_ball_collision", type=mj.mjtGeom.mjGEOM_SPHERE, size=[radius, 0., 0.],
        mass=cfg["ball_mass_kg"], contype=32, conaffinity=int(np.bitwise_or.reduce(robot.geom_contype)),
        condim=3, friction=[settings["sliding_friction"], 0., 0.], priority=1,
        solref=settings["solref"], margin=settings["margin_m"], rgba=[.96, .96, .94, 1.],
    )
    for key in spec.keys:
        if len(key.qpos):
            key.qpos = np.r_[key.qpos, ball_pos, 1., 0., 0., 0.]
        if len(key.qvel):
            key.qvel = np.r_[key.qvel, np.zeros(6)]
    model = spec.compile()
    if (model.nq, model.nv, model.nu) != (robot.nq + 7, robot.nv + 6, robot.nu):
        raise ValueError("Adding the ball changed the robot control layout")
    for field in ("body_mass", "body_inertia", "body_pos", "geom_contype", "geom_conaffinity",
                  "geom_friction", "jnt_range", "jnt_qposadr", "jnt_dofadr", "qpos0", "actuator_trnid"):
        expected = getattr(robot, field)
        np.testing.assert_array_equal(getattr(model, field)[:len(expected)], expected, err_msg=field)
    for field in ("dof_armature", "dof_frictionloss", "dof_damping"):
        getattr(model, field)[:robot.nv] = getattr(robot, field)
    model.opt.timestep = robot.opt.timestep
    return model


@dataclass(frozen=True)
class BallLayout:
    arrival: np.ndarray
    spawn: np.ndarray
    velocity: np.ndarray
    start_frame: int
    time_to_strike: float


def make_layout(ref, case, seed, cfg):
    rng = np.random.default_rng(seed)
    dt = cfg["control_dt"]
    lead = cfg["late_lead_s"] if case in ("static_late", "aligned_late") else cfg["prekick_lead_s"]
    start = 0 if case in ("static_full", "aligned_full") else max(0, ref.strike - round(lead / dt))
    time = (ref.strike - start) * dt
    arrival = ref.ball.copy()
    goal = np.asarray(cfg["goal_xy_m"])
    ray = unit(goal - arrival[:2])
    tangent = np.array([-ray[1], ray[0]])
    offset_key = {"static_offset": "static_ball_offset_m", "rolling": "rolling_arrival_offset_m"}.get(case)
    offset = cfg[offset_key] if offset_key else None
    if offset is not None:
        along, lateral = rng.uniform(-1., 1., 2) * offset
        arrival[:2] += along * ray + lateral * tangent
    speed = 0.
    heading = np.arctan2(-ray[1], -ray[0])
    if case == "rolling":
        speed = rng.uniform(*cfg["rolling_speed_m_s"])
        heading += np.deg2rad(rng.uniform(*cfg["rolling_heading_offset_deg"]))
    velocity = speed * np.array([np.cos(heading), np.sin(heading), 0.])
    if case == "air":
        return BallLayout(arrival, np.array([25., 0., cfg["ball_radius_m"]]), velocity, start, time)
    return BallLayout(arrival, arrival - time * velocity, velocity, start, time)


class BallGeometry:
    """Audit that the scene is strikeable under the prescribed reference motion."""

    def __init__(self, model):
        self.model = model
        self.data = mj.MjData(model)
        self.ball_geom = model.geom("soccer_ball_collision").id
        self.ball_q = int(model.jnt_qposadr[model.joint("soccer_ball_free").id])
        self.foot_geoms = {}
        for leg in ("left", "right"):
            foot = model.body(f"{leg}_ankle_roll_link").id
            bodies = list(body_descendants(model, foot))
            self.foot_geoms[leg] = np.flatnonzero(np.isin(model.geom_bodyid, bodies) & (model.geom_contype > 0))

    def reference_gap(self, ref, layout, cfg):
        dt = cfg["control_dt"]
        half = round(cfg["reference_geometry_window_s"] / dt)
        first, last = max(layout.start_frame, ref.strike - half), min(len(ref.qpos), ref.strike + half + 1)
        min_gap = 1.
        for frame in range(first, last):
            time = (frame - layout.start_frame) * dt
            self.data.qpos[:self.ball_q] = ref.qpos[frame]
            self.data.qpos[self.ball_q:self.ball_q + 3] = layout.spawn + layout.velocity * time
            mj.mj_kinematics(self.model, self.data)
            for geom in self.foot_geoms[ref.leg]:
                gap = mj.mj_geomDistance(self.model, self.data, int(geom), self.ball_geom, 1., None)
                min_gap = min(min_gap, gap)
        return float(min_gap)


class KickEpisode:
    def __init__(self, model, control, cfg, ref, case, method, seed, geometry):
        self.sim = G1Simulation(model, control, cfg)
        self.sim.body_weight -= cfg["ball_mass_kg"] * abs(model.opt.gravity[2])
        self.sim.substep_observer = self.observe_ball
        self.cfg, self.ref, self.case, self.method, self.seed = cfg, ref, case, method, seed
        self.layout = make_layout(ref, case, seed, cfg)
        self.goal = np.asarray(cfg["goal_xy_m"])
        self.ball_geom = geometry.ball_geom
        self.ball_q = geometry.ball_q
        self.ball_v = int(model.jnt_dofadr[model.joint("soccer_ball_free").id])
        self.foot = 0 if ref.leg == "left" else 1
        self.reference_gap = None if case == "air" else geometry.reference_gap(ref, self.layout, cfg)
        self.distance_buffer = np.empty(6)
        self.force = np.empty(6)
        self.first_contact = None
        self.contact_direction = None
        self.incoming = None
        self.best_outgoing = None
        self.crossing_y = None
        self.closest_target = None
        self.down_s = 0.
        self.fall_time = None
        self.steps = 0
        self.min_gap = 1.
        self.arrival_error = None
        self.records = []
        self.reset()

    def reset(self):
        sim, layout = self.sim, self.layout
        q = sim.model.qpos0.copy()
        q[:self.ball_q] = self.ref.qpos[layout.start_frame]
        q[self.ball_q:self.ball_q + 3] = layout.spawn
        q[self.ball_q + 3:self.ball_q + 7] = [1., 0., 0., 0.]
        noise = np.random.default_rng(self.seed + 117).uniform(-1., 1., len(sim.qidx))
        q[sim.qidx] = np.clip(q[sim.qidx] + self.cfg["reset_joint_noise_rad"] * noise, *sim.position_limits)
        v = np.zeros(sim.model.nv)
        v[:self.ball_v] = self.ref.qvel[layout.start_frame]
        v[self.ball_v:self.ball_v + 3] = layout.velocity
        vx, vy = layout.velocity[:2]
        v[self.ball_v + 3:self.ball_v + 6] = np.array([-vy, vx, 0.]) / self.cfg["ball_radius_m"]
        sim.reset(q, v)
        ground_gap = min((c.dist for c in sim.data.contact if sim.floor in c.geom and self.ball_geom not in c.geom), default=0.)
        self.reset_raise = max(0., -ground_gap - .001)
        if self.reset_raise > 0.:
            q[2] += self.reset_raise
            sim.reset(q, v)
        self.initial_overlap = any(
            self.ball_geom in c.geom and sim.floor not in c.geom and c.dist < -.001 for c in sim.data.contact
        )
        self.previous_ball = self.ball_position.copy()
        self.previous_velocity = self.ball_velocity.copy()
        self.record(sim.posture(sim._ground_load()))

    @property
    def ball_position(self):
        return self.sim.data.qpos[self.ball_q:self.ball_q + 3]

    @property
    def ball_velocity(self):
        return self.sim.data.qvel[self.ball_v:self.ball_v + 2]

    def observe_ball(self, sim):
        data = sim.data
        position, velocity = self.ball_position, self.ball_velocity
        if self.first_contact is None:
            parts = set()
            for i, contact in enumerate(data.contact):
                if self.ball_geom not in contact.geom or sim.floor in contact.geom or contact.efc_address < 0:
                    continue
                mj.mj_contactForce(sim.model, data, i, self.force)
                if self.force[0] < self.cfg["contact_force_n"]:
                    continue
                other = contact.geom2 if contact.geom1 == self.ball_geom else contact.geom1
                body = int(sim.model.geom_bodyid[other])
                if body in sim.foot_index:
                    parts.add(("left", "right")[sim.foot_index[body]])
                else:
                    parts.add(sim.model.body(body).name)
            if parts:
                self.first_contact = (float(data.time), sorted(parts))
                self.incoming = self.previous_velocity.copy()
                self.contact_direction = unit(self.goal - self.previous_ball[:2])

        if self.first_contact is not None:
            age = data.time - self.first_contact[0]
            if age <= self.cfg["outgoing_window_s"] + 1e-8:
                forward = float(velocity @ self.contact_direction)
                if self.best_outgoing is None or forward > self.best_outgoing[0]:
                    self.best_outgoing = (forward, velocity.copy())
            distance = float(np.linalg.norm(position[:2] - self.goal))
            self.closest_target = distance if self.closest_target is None else min(self.closest_target, distance)
            if self.crossing_y is None and self.previous_ball[0] < self.goal[0] <= position[0]:
                fraction = (self.goal[0] - self.previous_ball[0]) / (position[0] - self.previous_ball[0])
                self.crossing_y = float((1 - fraction) * self.previous_ball[1] + fraction * position[1])
        self.previous_ball[:] = position
        self.previous_velocity[:] = velocity

    def latent(self, stand):
        if self.method == "stand":
            return stand
        prompt = self.ref.prompts[self.method]
        if prompt.ndim == 1:
            return prompt
        return prompt[min(self.layout.start_frame + self.steps, len(prompt) - 1)]

    def step(self, action, geometry):
        posture = self.sim.step(action)
        self.steps += 1
        now = self.sim.data.time
        self.record(posture)
        if (
            self.case != "air"
            and abs(now - self.layout.time_to_strike) <= self.cfg["reference_geometry_window_s"] + .1
        ):
            for geom in geometry.foot_geoms[self.ref.leg]:
                self.min_gap = min(self.min_gap, mj.mj_geomDistance(
                    self.sim.model, self.sim.data, int(geom), self.ball_geom, 1., self.distance_buffer,
                ))
        if self.arrival_error is None and now >= self.layout.time_to_strike - 1e-8 and self.case == "rolling":
            self.arrival_error = float(np.linalg.norm(self.ball_position[:2] - self.layout.arrival[:2]))
        fallen = posture.pelvis_height < self.cfg["fall_height_m"] or posture.torso_up < self.cfg["fall_torso_up"]
        self.down_s = self.down_s + self.cfg["control_dt"] if fallen else 0.
        if self.down_s >= self.cfg["fall_hold_s"] - 1e-8:
            self.fall_time = float(now)
        if not np.isfinite(self.sim.data.qpos).all() or not np.isfinite(self.sim.data.qvel).all():
            raise RuntimeError(f"Non-finite rollout for {self.ref.name}, {self.case}, {self.method}")
        return self.fall_time is None and now < self.layout.time_to_strike + self.cfg["post_strike_s"] - 1e-8

    def record(self, posture):
        data = self.sim.data
        self.records.append(np.r_[data.qpos, self.ball_velocity, data.xpos[self.sim.feet].ravel(),
                                  posture.foot_load, posture.torso_up])

    def metrics(self, index):
        ref, dt = self.ref, self.cfg["control_dt"]
        shots = self.first_contact
        correct = shots is not None and shots[1] == [ref.leg] and not self.initial_overlap
        forward, angle, speed, incoming_speed, gain = None, None, None, None, None
        if shots is not None:
            forward, velocity = self.best_outgoing
            speed = float(np.linalg.norm(velocity))
            angle = direction_error(velocity, self.contact_direction) if speed > .02 else None
            incoming_speed = float(np.linalg.norm(self.incoming))
            gain = float(forward - self.incoming @ self.contact_direction)
        directed = bool(correct and forward > self.cfg["min_target_speed_m_s"]
                        and gain >= self.cfg["min_target_speed_gain_m_s"]
                        and angle is not None and angle <= self.cfg["max_outgoing_error_deg"])
        balanced = bool(shots is not None and self.sim.data.time - shots[0] >= self.cfg["post_contact_balance_s"])
        target = bool(directed and self.crossing_y is not None
                      and abs(self.crossing_y - self.goal[1]) <= self.cfg["goal_half_width_m"])
        data = np.asarray(self.records)
        times = np.arange(len(data)) * dt
        phases = np.minimum(self.layout.start_frame + np.arange(len(data)), len(ref.qpos) - 1)
        window = np.abs(times - self.layout.time_to_strike) <= self.cfg["reference_geometry_window_s"]
        joint_rmse = float(np.sqrt(np.mean((data[window, 7:self.ball_q] - ref.qpos[phases[window], 7:]) ** 2))) if window.any() else None
        foot_xy = data[:, self.sim.model.nq + 2 + 3 * self.foot:self.sim.model.nq + 4 + 3 * self.foot]
        window_vel = np.diff(foot_xy, axis=0)[window[1:]] / dt
        peak_foot_speed = float(np.linalg.norm(window_vel, axis=1).max()) if len(window_vel) else None
        return dict(
            episode=index, case=self.case, method=self.method, seed=self.seed, clip=ref.name, group=ref.group,
            requested_foot=ref.leg, start_frame=self.layout.start_frame, expected_strike_s=self.layout.time_to_strike,
            planned_speed_m_s=float(np.linalg.norm(self.layout.velocity[:2])),
            arrival_x=float(self.layout.arrival[0]), arrival_y=float(self.layout.arrival[1]),
            spawn_x=float(self.layout.spawn[0]), spawn_y=float(self.layout.spawn[1]),
            initial_overlap=self.initial_overlap, reset_raise_m=self.reset_raise,
            reference_min_gap_m=self.reference_gap, arrival_error_m=self.arrival_error,
            min_striking_foot_gap_m=self.min_gap if self.case != "air" and self.min_gap < 1. else None,
            touched=shots is not None, first_contact_s=shots[0] if shots else None,
            first_contact_parts="+".join(shots[1]) if shots else None, correct=bool(correct), directed=directed,
            balanced_directed=directed and balanced, hit_goal=target, goal_plane_crossing_y_m=self.crossing_y,
            incoming_speed_m_s=incoming_speed, output_speed_m_s=speed, target_speed_m_s=forward,
            target_speed_gain_m_s=gain, angular_error_deg=angle, closest_target_m=self.closest_target,
            fall_s=self.fall_time, duration_s=float(self.sim.data.time),
            strike_joint_rmse_rad=joint_rmse, peak_striking_foot_speed_m_s=peak_foot_speed,
        )
