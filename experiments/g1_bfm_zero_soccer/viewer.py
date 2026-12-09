"""Play two recorded G1 BFM-Zero soccer trials side by side in Viser."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import yaml

from experiments.q1_bfm_zero_soccer.viewer import FOOT_NAME, Kick, bounds, serve_replay_pairs


CASE_LABEL = {
    "aligned_full": "从参考开头",
    "aligned_pre": "参考击球前 0.8 s",
    "aligned_late": "参考击球前 0.24 s",
    "static_late": "原球位 · 参考击球前 0.24 s",
}
METHOD_LABEL = {
    "sequence_3": "前视 3 帧",
    "sequence_8": "前视 8 帧",
    "strike_mean": "击球窗固定 latent",
    "replay_reward": "Replay reward latent",
    "stand": "站立 latent",
}


def trial_rank(row):
    return (
        row["hit_goal"] == "True",
        row["balanced_directed"] == "True",
        row["directed"] == "True",
        row["correct"] == "True",
        not row["fall_s"],
        -float(row["angular_error_deg"] or 181.),
        float(row["output_speed_m_s"] or 0.),
    )


def make_kick(row, trace, length, cfg, robot_nq):
    actual = row["first_contact_parts"]
    requested = FOOT_NAME[row["requested_foot"]]
    if row["hit_goal"] == "True":
        outcome = "进球"
    elif row["balanced_directed"] == "True":
        outcome = "定向击球"
    elif row["correct"] == "True":
        outcome = "指定脚触球"
    elif actual:
        outcome = f"首次触球 {FOOT_NAME.get(actual, actual)}"
    else:
        outcome = "未触球"
    episode = int(row["episode"])
    details = f"#{episode} · {CASE_LABEL[row['case']]} · {METHOD_LABEL[row['method']]}"
    if row["fall_s"]:
        details += f" · {float(row['fall_s']):.2f} s 跌倒"
    return Kick(
        f"{requested} · {outcome}", row["clip"], int(row["seed"]), actual if actual in FOOT_NAME else None,
        trace[episode, :length[episode]].copy(), float(row["first_contact_s"]) if actual else None,
        cfg["control_dt"], np.asarray(cfg["goal_xy_m"]), hit_goal=row["hit_goal"] == "True",
        robot_nq=robot_nq, expected_strike_s=float(row["expected_strike_s"]), description=details,
    )


def load_run(run):
    meta = json.loads((run / "metadata.json").read_text())
    if meta["status"] != "completed" or meta["robot"] != "Unitree G1 29 DoF":
        raise ValueError("Expected a completed official G1 soccer evaluation")
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    scene = Path(meta["robot_scene"]["path"])
    if hashlib.sha256(scene.read_bytes()).hexdigest() != meta["robot_scene"]["sha256"]:
        raise ValueError("The viewer's G1 asset differs from the evaluation scene")
    model = mj.MjModel.from_xml_path(str(scene))
    # When a body has a visual geom, suppress its overlapping physical collider in Viser.
    bodies_with_visual = model.geom_bodyid[model.geom_group == 1]
    hide = (model.geom_contype != 0) & np.isin(model.geom_bodyid, bodies_with_visual)
    model.geom_rgba[hide, 3] = 0.
    model.site_group[model.site_bodyid == 0] = 5
    with (run / "metrics/episodes.csv").open(newline="") as source:
        valid = [row for row in csv.DictReader(source) if row["initial_overlap"] == "False"]
    trials = [row for row in valid if row["method"] != "stand"]
    pairs = {}
    selected = set()
    with np.load(run / "metrics/rollouts.npz", allow_pickle=False) as data:
        trace, lengths = data["trace"], data["lengths"]

        def add(name, choices):
            if len(choices) != 2 or any(row is None for row in choices):
                return
            key = tuple(row["episode"] for row in choices)
            if key in selected:
                return
            pair = tuple(make_kick(row, trace, lengths, cfg, model.nq) for row in choices)
            if bounds(pair)[0] < bounds(pair)[1]:
                pairs[name] = pair
                selected.add(key)

        def side_best(pool):
            return tuple(max((row for row in pool if row["requested_foot"] == foot), key=trial_rank, default=None)
                         for foot in ("left", "right"))

        add("左右脚 · 代表回合", side_best(trials))
        for case in ("aligned_full", "aligned_pre", "aligned_late"):
            add(f"左右脚 · {CASE_LABEL[case]}", side_best([r for r in trials if r["case"] == case]))
        late = side_best([r for r in trials if r["case"] == "aligned_late"])
        for foot, kick in zip(FOOT_NAME, late, strict=True):
            if kick is not None:
                stand = next((r for r in valid if r["case"] == "aligned_late" and r["method"] == "stand"
                              and r["clip"] == kick["clip"] and r["seed"] == kick["seed"]), None)
                add(f"{FOOT_NAME[foot]} · 同初态的踢球与站立", (kick, stand))
    return model, cfg, meta, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8204)
    args = parser.parse_args()
    model, cfg, meta, pairs = load_run(args.run)
    revision = meta["release"]["model_revision"][:8]
    serve_replay_pairs(model, cfg, pairs, args.host, args.port, robot_name="G1",
                       checkpoint=f"官方 G1 BFM-Zero ONNX · {revision}", event_name="同步点")


if __name__ == "__main__":
    main()
