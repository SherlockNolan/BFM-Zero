"""Place a static ball using only the reference and the evaluation collision geometry."""

from dataclasses import replace

import mujoco as mj
import numpy as np

from .scene import unit


class ReferenceAlignment:
    def __init__(self, geometry, cfg):
        self.model, self.data = geometry.model, geometry.data
        self.cfg = cfg
        self.ball_q = geometry.ball_q
        self.geoms = np.flatnonzero((self.model.geom_bodyid > 0) & (self.model.geom_contype > 0))
        self.geoms = self.geoms[self.geoms != geometry.ball_geom]
        self.spheres = self.model.geom_type[self.geoms] == mj.mjtGeom.mjGEOM_SPHERE
        self.boxes = self.model.geom_type[self.geoms] == mj.mjtGeom.mjGEOM_BOX
        self.other = ~(self.spheres | self.boxes)
        self.foot_geoms = geometry.foot_geoms
        self.ball_geom = geometry.ball_geom
        self.sizes = self.model.geom_size[self.geoms]
        self.radius = cfg["ball_radius_m"]
        ticks = round(cfg["alignment_radius_m"] / cfg["alignment_grid_m"])
        xy = np.arange(-ticks, ticks + 1) * cfg["alignment_grid_m"]
        mesh = np.stack(np.meshgrid(xy, xy), axis=-1).reshape(-1, 2)
        distance = np.linalg.norm(mesh, axis=1)
        within = np.flatnonzero(distance <= cfg["alignment_radius_m"] + 1e-10)
        self.offsets = mesh[within[np.argsort(distance[within], kind="stable")]]

    def distances(self, centers):
        delta = centers[:, None, :] - self.data.geom_xpos[self.geoms]
        gap = np.empty(delta.shape[:2])
        gap[:, self.spheres] = (np.linalg.norm(delta[:, self.spheres], axis=-1)
                                - self.sizes[self.spheres, 0] - self.radius)
        orientation = self.data.geom_xmat[self.geoms[self.boxes]].reshape(-1, 3, 3)
        local = np.einsum("pgi,gij->pgj", delta[:, self.boxes], orientation)
        outside = np.abs(local) - self.sizes[self.boxes]
        gap[:, self.boxes] = (np.linalg.norm(outside.clip(0), axis=-1)
                              + outside.max(axis=-1).clip(None, 0) - self.radius)
        if self.other.any():
            # Meshes and cylinders only need exact distance near the contact/clearance thresholds.
            others = np.flatnonzero(self.other)
            gap[:, others] = (np.linalg.norm(delta[:, others], axis=-1)
                              - self.model.geom_rbound[self.geoms[others]] - self.radius)
            for point, i in zip(*np.nonzero(gap[:, others] <= .011), strict=True):
                geom = others[i]
                self.data.geom_xpos[self.ball_geom] = centers[point]
                gap[point, geom] = mj.mj_geomDistance(self.model, self.data, int(self.geoms[geom]),
                                                       self.ball_geom, .011, None)
        return gap

    def place(self, ref):
        dt = self.cfg["control_dt"]
        near = round(self.cfg["reference_geometry_window_s"] / dt)
        start = max(0, ref.strike - near - round(self.cfg["prekick_lead_s"] / dt))
        end = min(len(ref.qpos) - 1, ref.strike + near)
        centers = np.broadcast_to(ref.ball, (len(self.offsets), 3)).copy()
        centers[:, :2] += self.offsets
        foot = self.model.body(f"{ref.leg}_ankle_roll_link").id
        is_striker = np.isin(self.geoms, self.foot_geoms[ref.leg])
        toward_goal = unit(np.asarray(self.cfg["goal_xy_m"]) - ref.ball[:2])
        strike_clearance = .010
        first_hit_margin = .001
        eligible = np.ones(len(centers), dtype=bool)
        candidates = []
        previous_foot = None
        for frame in range(start, end + 1):
            if not eligible.any():
                break
            self.data.qpos[:self.ball_q] = ref.qpos[frame]
            mj.mj_kinematics(self.model, self.data)
            foot_xy = self.data.xpos[foot, :2].copy()
            forward_speed = 0. if previous_foot is None else float((foot_xy - previous_foot) @ toward_goal / dt)
            previous_foot = foot_xy
            ids = np.flatnonzero(eligible)
            dist = self.distances(centers[ids])
            swing_gap = dist[:, is_striker].min(axis=1)
            other_gap = dist[:, ~is_striker].min(axis=1)
            # Ordered first touch is required. Overlapping any geometry first
            # removes that point from the search, including earlier swing phases.
            hit = np.minimum(swing_gap, other_gap) <= first_hit_margin
            eligible[ids[hit]] = False
            if frame < ref.strike - near or forward_speed < .5:
                continue
            for point in ids[(swing_gap <= first_hit_margin) & (other_gap >= strike_clearance)]:
                candidates.append((int(point), frame, float(forward_speed)))
        if not candidates:
            return None, {"accepted": False}
        point, frame, foot_speed = min(candidates)
        ball = centers[point]
        return replace(ref, ball=ball, strike=frame), {
            "accepted": True, "nominal_ball_xyz_m": ref.ball.tolist(), "aligned_ball_xyz_m": ball.tolist(),
            "translation_m": float(np.linalg.norm(ball - ref.ball)), "nominal_strike_frame": ref.strike,
            "aligned_strike_frame": frame, "reference_foot_forward_m_s": foot_speed,
        }
