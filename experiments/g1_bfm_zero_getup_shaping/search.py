"""Fit frozen-actor latent prompts to get-up trajectory rewards in simulation."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..g1_bfm_zero_getup.evaluate import DEFAULT_ACTOR, DEFAULT_ASSETS, project_z
from ..g1_bfm_zero_getup.simulation import POSE_AXES
from .evaluate import Actor, create_cases, create_run, evaluate, load_config, load_scene, read_prompts, save_prompts, write_results
from .shaping import Prompt


def ranking(rows):
    return (
        sum(r["no_headstand_success"] for r in rows),
        sum(r["hand_narrow_success"] for r in rows),
        sum(r["narrow_success"] for r in rows),
        float(np.mean([r["shaped_return"] for r in rows])),
    )


def previous_scores(path, family):
    with (path / "metrics/episodes.csv").open() as file:
        rows = {}
        for row in csv.DictReader(file):
            if row["reset"] == family:
                for field in ("no_headstand_success", "hand_narrow_success", "narrow_success"):
                    row[field] = row[field] == "True"
                row["shaped_return"] = float(row["shaped_return"])
                rows.setdefault(row["method"], []).append(row)
    return {name: ranking(group) for name, group in rows.items()}


def candidate_vectors(rng, center, anchors, count, radius):
    # Search both near the current prompt and along directions found by state-reward shaping.
    random = rng.normal(size=(count, center.size))
    random *= radius / np.linalg.norm(random, axis=1, keepdims=True)
    directions = anchors - anchors.mean(axis=0)
    mixed = rng.normal(0, 0.55, (count, len(anchors))) @ directions
    return project_z(center + random + mixed)


def search(model, control, config, actor, cases, batch, previous, initial_prompts, rng):
    settings = config["latent_search"]
    count = settings["candidates_per_mode"]
    elite = settings["elite"]
    best_names = sorted(previous, key=previous.get, reverse=True)[:6]
    seeds = [initial_prompts[name] for name in best_names]
    anchors = {
        "fixed": np.stack([p.stand for p in seeds]),
        "phased": np.stack([p.early if p.early is not None else p.stand for p in seeds]),
    }
    top = initial_prompts[best_names[0]]
    steady = top.stand
    centers = {
        "fixed": steady,
        "phased": steady if top.early is None else top.early,
    }
    duration_range = settings["phase_seconds_range"]
    height_range = settings["phase_switch_height_range_m"]
    switch_time = float(np.mean(duration_range)) if top.early is None else top.switch_seconds
    switch_height = float(np.mean(height_range)) if top.early is None else top.switch_height
    tested = {name: initial_prompts[name] for name in best_names}
    scores = {name: previous[name] for name in best_names}
    episode_rows = []
    for round_index, radius in enumerate(settings["perturbation_norms"]):
        modes = {}
        candidates = {}
        for mode, center in centers.items():
            names = [f"{mode}_round{round_index + 1}_{i:02d}" for i in range(count)]
            vectors = candidate_vectors(rng, center, anchors[mode], count, radius)
            modes[mode] = names
            if mode == "fixed":
                candidates.update({name: Prompt(vector) for name, vector in zip(names, vectors, strict=True)})
            else:
                if round_index == 0:
                    durations = rng.uniform(*duration_range, count)
                    heights = rng.uniform(*height_range, count)
                else:
                    durations = np.clip(rng.normal(switch_time, 0.25, count), *duration_range)
                    heights = np.clip(rng.normal(switch_height, 0.045, count), *height_range)
                candidates.update({
                    name: Prompt(steady, vector, float(delay), float(height))
                    for name, vector, delay, height in zip(names, vectors, durations, heights, strict=True)
                })
        jobs = [(name, prompt, *case) for name, prompt in candidates.items() for case in cases]
        rows, _ = evaluate(model, control, config, actor, jobs, batch)
        episode_rows.extend(rows)
        by_method = {name: [row for row in rows if row["method"] == name] for name in candidates}
        tested.update(candidates)
        scores.update({name: ranking(group) for name, group in by_method.items()})
        for mode, names in modes.items():
            chosen = sorted(names, key=scores.get, reverse=True)[:elite]
            prompts = [candidates[name] for name in chosen]
            if mode == "fixed":
                centers[mode] = project_z(np.mean([p.stand for p in prompts], axis=0))
            else:
                centers[mode] = project_z(np.mean([p.early for p in prompts], axis=0))
                switch_time = float(np.mean([p.switch_seconds for p in prompts]))
                switch_height = float(np.mean([p.switch_height for p in prompts]))
        best = max(scores, key=scores.get)
        print(f"Round {round_index + 1}: {best}, score={scores[best]}", flush=True)
    return tested, scores, episode_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--family", required=True, choices=tuple(POSE_AXES))
    parser.add_argument("--actor", type=Path, default=DEFAULT_ACTOR)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "configs/sweep.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--provider", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=48)
    args = parser.parse_args()
    meta = json.loads((args.sweep / "metadata.json").read_text())
    args.seed, args.cases_per_pose = meta["seed"], meta["cases_per_pose"]
    config = load_config(args.config)
    model, control = load_scene(args.assets, config["evaluation"])
    cases = create_cases(model, control, config["evaluation"], args.seed, args.cases_per_pose, [args.family])
    initial_prompts = read_prompts(args.sweep / "latents.npz")
    previous = previous_scores(args.sweep, args.family)
    run = create_run(args, config)
    (run / "search.json").write_text(json.dumps({"family": args.family, "sweep": str(args.sweep.resolve())}, indent=2) + "\n")
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, tuple(POSE_AXES).index(args.family)]))
    tested, scores, rows = search(
        model, control, config, Actor(args.actor, args.provider), cases, args.batch_size,
        previous, initial_prompts, rng,
    )
    ranked = sorted(scores, key=scores.get, reverse=True)
    save_prompts(run / "latents.npz", tested)
    (run / "metrics/ranking.json").write_text(json.dumps({name: scores[name] for name in ranked}, indent=2) + "\n")
    write_results(run, rows, {})


if __name__ == "__main__":
    main()
