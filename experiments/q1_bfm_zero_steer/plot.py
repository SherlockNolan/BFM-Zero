"""Plot the measured forward speed and fixed-world direction error."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(runs, output):
    figure, axes = plt.subplots(1, 3, figsize=(13.0, 4.2), layout="constrained")
    figure.suptitle("Q1 BFM-Zero steering on flat ground", fontsize=15, weight="semibold")
    max_error = 0.0
    for run in runs:
        summary = json.loads((run / "metrics/summary.json").read_text())
        meta, rows = summary["metadata"], summary["commands"]
        status = meta["checkpoint"].get("train_status") or {}
        updates = status.get("learner_updates")
        checkpoint = f"{updates:,} updates" if updates else f"{status.get('time', 0) / 1e6:.1f}M env steps"
        label = f"{checkpoint} · {meta['reward']}"
        forward = sorted(
            (row for row in rows if row["frame"] == "ego" and row["command_direction_deg"] == 0),
            key=lambda row: row["target_speed_m_s"],
        )
        speed = [row["target_speed_m_s"] for row in forward]
        measured = [row["speed_m_s"] for row in forward]
        line, = axes[0].plot(speed, measured, marker="o", label=label, lw=1.8, markersize=4)
        failed = [r for r in forward if r["falls"]]
        axes[0].scatter([r["target_speed_m_s"] for r in failed], [r["speed_m_s"] for r in failed],
                        marker="x", color=line.get_color(), s=55, zorder=3)
        for ax, target_speed in zip(axes[1:], (0.7, 1.5), strict=True):
            selected = sorted(
                (r for r in rows if r["frame"] == "world" and r["target_speed_m_s"] == target_speed),
                key=lambda r: r["command_direction_deg"],
            )
            directions = [r["command_direction_deg"] for r in selected]
            errors = [r["net_direction_error_deg"] for r in selected]
            ax.plot(directions, errors, marker="o", color=line.get_color(), lw=1.5, markersize=4)
            failed = [r for r in selected if r["falls"] and r["net_direction_error_deg"] is not None]
            ax.scatter([r["command_direction_deg"] for r in failed], [r["net_direction_error_deg"] for r in failed],
                       marker="x", color=line.get_color(), s=55, zorder=3)
            max_error = max(max_error, *(err for err in errors if err is not None), 0)
    axes[0].plot([0, 5], [0, 5], ":", color="0.5", label="Target")
    axes[0].set(title="Forward speed", xlabel="Command (m/s)", ylabel="Measured pelvis speed (m/s)", xlim=(-0.1, 5.1))
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    upper = max(30, 10 * np.ceil((max_error + 1) / 10))
    for ax, target_speed in zip(axes[1:], (0.7, 1.5), strict=True):
        ax.set(title=f"World direction · {target_speed:g} m/s",
               xlabel="Target offset at reset (deg)", ylabel="Net direction error (deg)",
               xticks=np.arange(-135, 181, 45), ylim=(-1, upper))
    axes[0].text(0.98, 0.03, "×  At least one fall in four trials", ha="right",
                 transform=axes[0].transAxes, fontsize=8, color="0.35")
    for ax in axes:
        ax.grid(alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.runs, args.output)


if __name__ == "__main__":
    main()
