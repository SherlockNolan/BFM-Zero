"""Render a paired frozen-policy get-up evaluation from saved MuJoCo states."""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import yaml


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ASSETS = ROOT / "scratch/g1_bfm_zero_getup/upstream"


def draw_label(frame, label, time, hold, hold_seconds):
    image = Image.new("RGB", (frame.shape[1], frame.shape[0] + 52), color=(18, 24, 31))
    image.paste(Image.fromarray(frame), (0, 52))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=16)
    draw.text((12, 7), label, fill=(250, 252, 255), font=font)
    subtitle = f"{time:4.2f} s  |  held {hold:4.2f} / {hold_seconds:.0f} s"
    draw.text((12, 29), subtitle, fill=(147, 228, 148) if hold >= hold_seconds else (202, 213, 223), font=font)
    return np.asarray(image)


def render(run, assets, pose, case, method, output, baseline="official_stand"):
    config = yaml.safe_load((run / "config.yaml").read_text())
    config = config.get("evaluation", config)
    dt = config["control_dt"]
    hold_seconds = config["hold_seconds"]
    with np.load(run / "trajectories.npz") as traces:
        keys = [f"{name}__{pose}__{case:02d}" for name in (baseline, method)]
        qpos = [traces[f"{key}__qpos"] for key in keys]
        scores = [traces[f"{key}__scalars"] for key in keys]
    np.testing.assert_array_equal(qpos[0][0], qpos[1][0])

    model = mj.MjModel.from_xml_path(str(assets / "bfm_zero_inference_code/g1_for_reward_inference.xml"))
    data = mj.MjData(model)
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.distance = 2.55
    camera.azimuth = 135
    camera.elevation = -17
    option = mj.MjvOption()
    option.sitegroup[:] = 0
    titles = {
        "official_stand": "Official stand latent",
        "getup_reward": "Get-up reward latent",
        "shaped_getup": "Shaped get-up",
    }
    labels = [titles.get(name, name) for name in (baseline, method)]
    output.parent.mkdir(parents=True, exist_ok=True)
    fps = 25
    stride = round(1 / (fps * dt))
    last = max(len(track) for track in qpos)
    with mj.Renderer(model, height=360, width=480) as renderer, imageio.get_writer(
        output, fps=fps, codec="libx264", quality=8, macro_block_size=None,
    ) as video:
        for i in range(0, last, stride):
            panes = []
            for label, track, stats in zip(labels, qpos, scores, strict=True):
                step = min(i, len(track) - 1)
                data.qpos[:] = track[step]
                mj.mj_forward(model, data)
                camera.lookat[:] = (*track[step, :2], 0.56)
                renderer.update_scene(data, camera=camera, scene_option=option)
                panes.append(draw_label(renderer.render(), label, step * dt, stats[step, 5] * dt, hold_seconds))
            video.append_data(np.concatenate(panes, axis=1))
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--pose", default="supine")
    parser.add_argument("--case", type=int, default=0)
    parser.add_argument("--method", default="getup_reward")
    parser.add_argument("--baseline", default="official_stand")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.run / "videos" / f"{args.pose}_{args.case:02d}.mp4"
    render(args.run, args.assets, args.pose, args.case, args.method, output, args.baseline)
