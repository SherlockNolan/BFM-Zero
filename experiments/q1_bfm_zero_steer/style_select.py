"""Choose among competitive steer schedules using gated SMP trajectory style."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from smp.pretrain.q1_motion import sha256

from .smp_style import DEFAULT_CHECKPOINT, W, Q1StyleScorer

SPLIT_WEIGHTS = {"static": 0.55, "changes": 0.45}
STYLE_WEIGHT = 0.10
RELATIVE_TRACKING_TOLERANCE = 0.05
STALL_TOLERANCE = 0.03
PROGRESS_FRACTION = 0.5
ABSOLUTE_ERROR_MARGIN = 0.15
SPEED_ERROR_FRACTION = 0.5


def frame_masks(trace):
    target = trace["speed"]
    direction = trace["direction"]
    qvel = trace["qvel"]
    valid = np.asarray(trace["valid"], dtype=bool)
    if (
        target.ndim != 2
        or direction.shape != (*target.shape, 2)
        or qvel.shape != (*target.shape, 28)
        or valid.shape != target.shape
    ):
        raise ValueError("Trace must contain aligned qvel, speed, direction and valid frames")
    eligible = valid & (target > 0)
    velocity = qvel[..., :2]
    progress = (velocity * direction).sum(axis=-1)
    error = np.linalg.norm(velocity - target[..., None] * direction, axis=-1)
    gate = eligible & (progress >= PROGRESS_FRACTION * target) & (
        error <= ABSOLUTE_ERROR_MARGIN + SPEED_ERROR_FRACTION * target
    )
    return eligible, gate


def split_score(scorer, path, *, stride, batch_size):
    with np.load(path, allow_pickle=False) as archive:
        trace = {key: archive[key] for key in ("qpos", "qvel", "speed", "direction", "valid", "fallen")}
    eligible, gate = frame_masks(trace)
    window_mask = np.lib.stride_tricks.sliding_window_view(eligible, W, axis=1)[:, ::stride].all(axis=-1)
    denominator = int(window_mask.sum())
    if denominator == 0:
        raise ValueError(f"No full positive-command windows in {path}")
    scored = scorer.score(trace, start_s=0, stride=stride, batch_size=batch_size, frame_mask=gate)
    earned = sum(episode["score"] * episode["windows"] for episode in scored["episodes"] if episode["windows"])
    numerator = sum(episode["windows"] for episode in scored["episodes"])
    if numerator > denominator:
        raise RuntimeError("Gated style numerator exceeds eligible window count")
    return {
        "score": earned / denominator,
        "windows_scored": numerator,
        "windows_possible": denominator,
        "window_coverage": numerator / denominator,
        "score_mean_on_scored_windows": earned / numerator if numerator else None,
        "trace": path.name,
    }


def choose(scores, scoring):
    pure = min(scores, key=lambda name: scores[name]["selection_loss"])
    minimum = scores[pure]["selection_loss"]

    def aggregate(name):
        metrics = scores[name]
        return (
            sum(metrics[key]["fall_episodes"] for key in SPLIT_WEIGHTS),
            sum(weight * metrics[key]["stall_fraction"] for key, weight in SPLIT_WEIGHTS.items()),
        )

    max_falls, min_stall = aggregate(pure)
    results = {}
    for name, score in scores.items():
        loss = score["selection_loss"]
        falls, stall = aggregate(name)
        allowed = {
            "tracking": loss <= minimum * (1 + RELATIVE_TRACKING_TOLERANCE) + 1e-12,
            "falls": falls <= max_falls,
            "stall": stall <= min_stall + STALL_TOLERANCE + 1e-12,
        }
        style = sum(SPLIT_WEIGHTS[key] * scoring[name][key]["score"] for key in SPLIT_WEIGHTS)
        results[name] = {
            "tracking_loss": loss,
            "fall_episodes": falls,
            "stall_fraction": stall,
            "style_score": style,
            "selection_loss": loss + STYLE_WEIGHT * (1 - style),
            "eligible": all(allowed.values()),
            "eligibility_checks": allowed,
            "splits": scoring[name],
        }
    rank = sorted(results, key=lambda name: (
        not results[name]["eligible"], results[name]["selection_loss"], results[name]["tracking_loss"], name
    ))
    return {
        "winner": rank[0],
        "tracking_winner": pure,
        "ranking": rank,
        "scores": results,
        "eligibility": {name: metrics["eligible"] for name, metrics in results.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--draws", type=int, default=2)
    args = parser.parse_args()
    if min(args.threads, args.stride, args.batch_size, args.draws) < 1:
        parser.error("Threads, stride, batch size and noise draws must all be positive")
    torch.set_num_threads(args.threads)
    start = time.monotonic()
    root = args.result_dir.resolve(strict=True)
    development_file = root / "development.json"
    development = json.loads(development_file.read_text())
    scores = development["scores"]
    scorer = Q1StyleScorer(args.checkpoint, draws=args.draws)
    scoring = {}
    for name in development["ranking"]:
        scoring[name] = {}
        for split in SPLIT_WEIGHTS:
            path = root / f"development_{split}_{name}.npz"
            scoring[name][split] = split_score(scorer, path, stride=args.stride, batch_size=args.batch_size)
        print(name, scoring[name], flush=True)
    result = choose(scores, scoring)
    result["provenance"] = {
        **scorer.provenance,
        "development_file_sha256": sha256(development_file),
        "development_seeds": development.get("seeds"),
        "style_trace_seed": (development.get("seeds") or [None])[0],
        "control_dt": 0.02,
        "window_frames": W,
        "window_stride": args.stride,
        "ws": 4.0,
        "split_weights": SPLIT_WEIGHTS,
        "style_weight": STYLE_WEIGHT,
        "maximum_relative_tracking_loss_increase": RELATIVE_TRACKING_TOLERANCE,
        "maximum_extra_fall_episodes": 0,
        "maximum_stall_fraction_increase": STALL_TOLERANCE,
        "minimum_progress_fraction": PROGRESS_FRACTION,
        "absolute_velocity_error_margin_m_s": ABSOLUTE_ERROR_MARGIN,
        "speed_proportional_error_margin": SPEED_ERROR_FRACTION,
        "aggregation": (
            "The denominator counts fully valid positive-command windows even after a fall. "
            "A window earns style only if every frame clears the progress, velocity-error and nonfall gates."
        ),
        "elapsed_s": time.monotonic() - start,
    }
    output = root / "style.json"
    temp = root / "style.json.pending"
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temp.replace(output)
    print(f"winner={result['winner']} tracking_winner={result['tracking_winner']} output={output}", flush=True)


if __name__ == "__main__":
    main()
