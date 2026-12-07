"""Audit Q1 contact and applied joint torque at every MuJoCo physics step."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from getup.evaluation.bfm_zero_terrain import World, add_model_arguments, rollout_batch


CONTACT_FORCE_N = 1.0
MESH_OVERLAP_M = 0.002
NEAR_LIMIT = 0.99
GAP_LIMIT_M = 0.10
CONTACT_GROUPS = ("self", "opposite_legs", "foot_to_foot")


class ContactLayout:
    def __init__(self, sim):
        model = sim.model
        self.bodies = model.geom_bodyid
        self.names = [model.body(i).name for i in range(model.nbody)]
        self.sides = np.zeros(model.nbody, dtype=int)
        for side, sign in (("left", -1), ("right", 1)):
            hip = model.body(f"{side}_hip_pitch_link").id
            self.sides[list(sim._descendants(hip))] = sign
        self.feet = frozenset(sim.feet)
        self.visual_feet = [
            np.flatnonzero((self.bodies == foot) & (model.geom_type == mj.mjtGeom.mjGEOM_MESH)).item()
            for foot in sim.feet
        ]
        self.mesh_closest_bound = sum(model.geom_rbound[self.visual_feet])
        self.joints = [model.joint(int(model.actuator_trnid[i, 0])).name for i in sim.actuators]


class Meter:
    def __init__(self, layout, sim):
        self.layout = layout
        self.limits = sim.torque_limits
        self.steps = 0
        self.any_torque_tight_steps = 0
        self.near_limit_steps = np.zeros_like(self.limits, dtype=int)
        self.peak_abs_nm = np.zeros_like(self.limits)
        self.peak_torque_error_nm = 0.0
        self.contact_steps = np.zeros(3, dtype=int)
        self.contact_after_reset_steps = np.zeros(3, dtype=int)
        self.peak_force_n = np.zeros(3)
        self.peak_depth_m = np.zeros(3)
        self.pair_steps = Counter()
        self.pair_peak_n = Counter()
        self.force = np.empty(6)
        self.mesh_overlap_steps = self.mesh_overlap_after_reset_steps = self.overlap_with_foot_contact_steps = 0
        self.min_mesh_gap_m = GAP_LIMIT_M
        self.min_mesh_gap_at_s = None
        self.first_foot_contact_s = None

    def __call__(self, sim):
        data, model, layout = sim.data, sim.model, self.layout
        # Read the solved quantities before the next forward pass updates them.
        self.steps += 1
        time = self.steps * model.opt.timestep
        after_reset = time > 0.10
        applied = data.qfrc_actuator[sim.vidx]
        absolute = np.abs(applied)
        tight = absolute >= NEAR_LIMIT * self.limits
        np.maximum(self.peak_abs_nm, absolute, out=self.peak_abs_nm)
        self.near_limit_steps += tight
        self.any_torque_tight_steps += bool(tight.any())
        self.peak_torque_error_nm = max(self.peak_torque_error_nm, float(np.abs(applied - sim.torque).max()))

        pair_forces, pair_depths = Counter(), Counter()
        for i, contact in enumerate(data.contact):
            b1, b2 = layout.bodies[contact.geom1], layout.bodies[contact.geom2]
            if b1 == 0 or b2 == 0 or b1 == b2 or contact.efc_address < 0:
                continue
            mj.mj_contactForce(model, data, i, self.force)
            if self.force[0] <= 0:
                continue
            pair = (min(b1, b2), max(b1, b2))
            pair_forces[pair] += self.force[0]
            pair_depths[pair] = max(pair_depths[pair], -contact.dist)

        loads = np.zeros(3)
        depths = np.zeros(3)
        for (b1, b2), force in pair_forces.items():
            if force < CONTACT_FORCE_N:
                continue
            against_other_leg = layout.sides[b1] * layout.sides[b2] == -1
            both_feet = b1 in layout.feet and b2 in layout.feet
            group = 2 if both_feet else int(against_other_leg)
            loads[:group + 1] += force
            depths[:group + 1] = np.maximum(depths[:group + 1], pair_depths[b1, b2])
            pair_name = f"{layout.names[b1]} / {layout.names[b2]}"
            self.pair_steps[pair_name] += 1
            self.pair_peak_n[pair_name] = max(self.pair_peak_n[pair_name], force)
        contacts = loads > 0
        self.contact_steps += contacts
        if after_reset:
            self.contact_after_reset_steps += contacts
        np.maximum(self.peak_force_n, loads, out=self.peak_force_n)
        np.maximum(self.peak_depth_m, depths, out=self.peak_depth_m)
        if contacts[2] and self.first_foot_contact_s is None:
            self.first_foot_contact_s = time

        a, b = layout.visual_feet
        displacement = data.geom_xpos[a] - data.geom_xpos[b]
        if displacement @ displacement < (layout.mesh_closest_bound + GAP_LIMIT_M) ** 2:
            gap = mj.mj_geomDistance(model, data, a, b, GAP_LIMIT_M, None)
            if gap < self.min_mesh_gap_m:
                self.min_mesh_gap_m = gap
                self.min_mesh_gap_at_s = time
            if gap < -MESH_OVERLAP_M:
                self.mesh_overlap_steps += 1
                self.mesh_overlap_after_reset_steps += after_reset
                self.overlap_with_foot_contact_steps += bool(contacts[2])

    def result(self):
        row = {
            "physics_steps": self.steps,
            "any_torque_tight_steps": self.any_torque_tight_steps,
            "peak_applied_minus_command_nm": self.peak_torque_error_nm,
            "first_foot_contact_s": self.first_foot_contact_s,
            "mesh_overlap_steps": self.mesh_overlap_steps,
            "mesh_overlap_after_reset_steps": self.mesh_overlap_after_reset_steps,
            "overlap_with_foot_contact_steps": self.overlap_with_foot_contact_steps,
            "min_mesh_gap_m": self.min_mesh_gap_m,
            "min_mesh_gap_at_s": self.min_mesh_gap_at_s,
            "pair_steps": json.dumps(self.pair_steps),
            "pair_peak_n": json.dumps(self.pair_peak_n),
        }
        for i, group in enumerate(CONTACT_GROUPS):
            row[f"{group}_steps"] = self.contact_steps[i]
            row[f"{group}_after_reset_steps"] = self.contact_after_reset_steps[i]
            row[f"{group}_peak_n"] = self.peak_force_n[i]
            row[f"{group}_peak_depth_m"] = self.peak_depth_m[i]
        for i, joint in enumerate(self.layout.joints):
            row[f"{joint}_peak_abs_nm"] = self.peak_abs_nm[i]
            row[f"{joint}_near_limit_steps"] = self.near_limit_steps[i]
        return row


def replay(args):
    source = json.loads((args.reference / "metadata.json").read_text())
    for name in ("actor", "bank", "prompts"):
        digest = hashlib.sha256(getattr(args, name).read_bytes()).hexdigest()
        if digest != source[name + "_sha256"]:
            raise ValueError(f"{name} differs from the reference eval")
    args.config = args.config or args.reference / "config.yaml"
    world = World(args, provider=source["provider"])
    with (args.reference / "metrics/episodes.csv").open(newline="") as file:
        reference = list(csv.DictReader(file))
    args.output.mkdir(parents=True)
    output = []
    for level in source["levels"]:
        rows = [row for row in reference if int(row["level"]) == level]
        episodes = [world.reset(int(row["case"]), row["method"]) for row in rows]
        layout = ContactLayout(episodes[0].episode.sim)
        meters = []
        for episode in episodes:
            sim = episode.episode.sim
            sim.substep_observer = Meter(layout, sim)
            meters.append(sim.substep_observer)
        for old, new, meter in zip(rows, rollout_batch(world, episodes, source["batch_size"]), meters, strict=True):
            trial = {key: new[key] for key in ("method", "reset", "case", "terrain", "level", "no_headstand_success")}
            trial["same_outcome"] = all(str(new[key]) == old[key] for key in (
                "success", "no_headstand_success", "headstand", "invalid", "left_patch",
            ))
            trial["abs_rollout_return_difference"] = abs(new["episode_return"] - float(old["episode_return"]))
            trial.update(meter.result())
            output.append(trial)
        print(f"Level {level}: {len(rows)} episodes", flush=True)

    with (args.output / "episodes.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=output[0].keys())
        writer.writeheader()
        writer.writerows(output)
    meta = {
        "reference": str(args.reference), "reference_inputs": {k: v for k, v in source.items() if k.endswith("_sha256")},
        "physics_dt_s": world.config["evaluation"]["physics_dt"], "mujoco": mj.__version__,
        "min_normal_force_n": CONTACT_FORCE_N, "mesh_overlap_threshold_m": MESH_OVERLAP_M,
        "near_limit_ratio": NEAR_LIMIT, "joint_limits_nm": dict(zip(layout.joints, world.control["torque_limits"], strict=True)),
    }
    (args.output / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.robot != "q1":
        parser.error("This audit uses the Q1 collision layout")
    replay(args)


if __name__ == "__main__":
    main()
