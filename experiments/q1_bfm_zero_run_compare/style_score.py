"""Score the matched replays with the previously verified Q1 SMP prior."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from experiments.q1_bfm_zero_steer.smp_style import DEFAULT_CHECKPOINT, Q1StyleScorer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    info = json.loads((args.run/"summary.json").read_text())
    scorer = Q1StyleScorer(args.checkpoint, draws=2)
    result = {}
    with np.load(args.run/"rollouts.npz", allow_pickle=False) as file:
        for i, name in enumerate(info["order"][:3]):
            qpos = file[f"{i}_qpos"][:, 1:]
            qvel = file[f"{i}_qvel"][:, 1:]
            fallen = np.arange(1, qpos.shape[1]+1)[None, :] > file[f"{i}_steps"][:, None]
            data = scorer.score({"qpos": qpos, "qvel": qvel, "fallen": fallen}, dt=info["dt"],
                                start_s=info["warmup_s"], end_s=info["horizon_s"], stride=5)
            for metric, key in (("score", "mean_style_score"), ("mse", "mean_denoising_mse")):
                values = [row[metric] for row in data["episodes"] if row[metric] is not None]
                data[key] = mean(values) if values else None
            print(name, data["mean_style_score"], flush=True)
            result[name] = data
    (args.run/"style.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
