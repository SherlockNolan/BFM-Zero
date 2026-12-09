"""Interactive Q1 tracking simulation and recorded evaluation replay."""

import argparse
import csv
import json
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

import mujoco as mj
import numpy as np
import viser
from mjviser.scene import ViserMujocoScene

from .tracking_live import TrackingPhysics


PROMPTS = {"单帧": "frame", "3 帧 · 折扣 0.8": "deploy_3", "8 帧 · 均值": "native_8"}
SOURCES = {
    "lafan_run": "LAFAN1 跑步",
    "lafan_walk": "LAFAN1 走路",
    "smp_forward": "SMP Forward",
    "smp_forward_start": "SMP Forward 起步",
    "smp_steer": "SMP Steering",
}


@dataclass
class Replay:
    reference: np.ndarray
    rollout: np.ndarray
    metrics: dict


def load_replays(root, info):
    dt = info["control_dt"]
    replays = {}
    with np.load(root / "references.npz", allow_pickle=False) as references:
        for update in info["models"]:
            with (root / f"rollouts_{update}.csv").open() as file:
                rows = list(csv.DictReader(file))
            with np.load(root / f"trajectories_{update}.npz", allow_pickle=False) as data:
                for index, row in enumerate(rows):
                    if row["prompt"] not in PROMPTS.values():
                        continue
                    offset = int(row["offset"])
                    frames = round(float(row["horizon_s"]) / dt) + 1
                    reference = references[f"{row['reference']}_qpos"][offset:offset + frames]
                    rollout = data[f"trial_{index:03d}_qpos"]
                    if reference.shape != (frames, 29) or not 0 < len(rollout) <= frames:
                        raise ValueError(f"Invalid replay length for {update} / {index}")
                    if rollout.shape[1:] != (29,) or not (np.isfinite(reference).all() and np.isfinite(rollout).all()):
                        raise ValueError(f"Invalid Q1 poses for {update} / {index}")
                    init = f"参考状态 · {offset*dt:.2f} s" if row["start"] == "reference_state" else "站姿 · 静止"
                    replays[update, row["reference"], row["prompt"], init] = Replay(reference, rollout, row)
    return replays


def serve(root, reference_inputs, host, port):
    info = json.loads((root / "summary.json").read_text())
    dt = info["control_dt"]
    replays = load_replays(root, info)
    motions = {f"{SOURCES[r['family']]} · {r['name']}": r["name"] for r in info["references"]}
    updates = {f"{int(k):,} 更新 · {v['train_status']['time']/1e6:.1f}M 环境步": k
               for k, v in sorted(info["models"].items(), key=lambda item: int(item[0]), reverse=True)}
    physics = TrackingPhysics(root, info, reference_inputs)
    model = physics.model
    model.geom_rgba[model.geom("floor").id, 3] = 0
    data = [mj.MjData(model) for _ in range(2)]

    server = viser.ViserServer(host=host, port=port, label="Q1 · BFM-Zero 直接跟踪")
    if server.get_port() != port:
        server.stop()
        raise RuntimeError(f"Port {port} is already in use")
    server.scene.set_up_direction("+z")
    scene = ViserMujocoScene(server, model, len(data))
    scene.camera_tracking_enabled = False
    server.scene.add_grid("/floor", width=26., height=10., plane="xy", position=(0., 0., .002),
                          cell_size=.25, section_size=1., plane_color=(234, 240, 245), plane_opacity=1.)
    actual_label = server.scene.add_label("/labels/rollout", "Q1 · BFM-Zero", anchor="bottom-center")
    reference_label = server.scene.add_label("/labels/reference", "参考动作", anchor="bottom-center")

    tabs = server.gui.add_tab_group()
    with tabs.add_tab("Controls"):
        with server.gui.add_folder("Playback"):
            mode = server.gui.add_dropdown("模式", ("实时物理", "评估回放"))
            play = server.gui.add_button("播放 / 暂停")
            restart = server.gui.add_button("重置并开始")
            prev = server.gui.add_button("上一帧", visible=False)
            next_ = server.gui.add_button("单步")
            rate = server.gui.add_dropdown("运行倍率", ("0.25×", "0.5×", "1×"), initial_value="1×")
            loop = server.gui.add_checkbox("结束后自动重置", initial_value=True)
        with server.gui.add_folder("Tracking"):
            default_motion = next((k for k, v in motions.items() if v == "run1_subject2"), next(iter(motions)))
            motion = server.gui.add_dropdown("参考片段", tuple(motions), initial_value=default_motion)
            checkpoint = server.gui.add_dropdown("Checkpoint", tuple(updates))
            prompt = server.gui.add_dropdown("参考前瞻", tuple(PROMPTS), initial_value="3 帧 · 折扣 0.8")
            init = server.gui.add_dropdown("初始化", ("参考状态 · 0.16 s",))
            phase = server.gui.add_slider("时间（s）", min=0., max=4., step=dt, initial_value=0., disabled=True)
        with server.gui.add_folder("Camera"):
            reset_camera = server.gui.add_button("恢复侧视角")
            follow = server.gui.add_checkbox("相机跟随", initial_value=True)
            in_place = server.gui.add_checkbox("原地对比步态", initial_value=False)
        with server.gui.add_folder("Status"):
            server.gui.add_markdown("**左侧 Q1 · 右侧参考**")
            status = server.gui.add_markdown("")
            metrics = server.gui.add_markdown("")

    lock = RLock()
    camera_center = np.zeros(3)
    cursor = 0.
    playing, request_reset, dirty = True, True, True
    manual_steps = 0
    camera_reset = False

    def set_camera(client):
        client.camera.position = np.array((-.16, -3.55, 1.2)) + camera_center
        client.camera.look_at = np.array((-.16, 0., .54)) + camera_center
        client.camera.fov = np.deg2rad(46)
        client.camera.up_direction = (0., 0., 1.)

    @server.on_client_connect
    def _(client):
        with lock:
            set_camera(client)

    @reset_camera.on_click
    def _(_event):
        nonlocal camera_reset, dirty
        with lock:
            camera_reset, dirty = True, True

    def current_selection():
        selection = (updates[checkpoint.value], motions[motion.value], PROMPTS[prompt.value])
        options = tuple(key[3] for key in replays if key[:3] == selection)
        if init.options != options:
            init.options = options
        return (*selection, init.value)

    @mode.on_update
    @motion.on_update
    @checkpoint.on_update
    @prompt.on_update
    @init.on_update
    def _(event):
        nonlocal request_reset
        if event.client_id is not None:
            with lock:
                request_reset = True

    @play.on_click
    def _(_event):
        nonlocal playing
        with lock:
            playing = not playing

    @phase.on_update
    def _(event):
        nonlocal cursor, playing, dirty
        if event.client_id is not None:
            with lock:
                if mode.value == "评估回放":
                    cursor = round(event.target.value / dt)
                    playing, dirty = False, True

    @in_place.on_update
    def _(_event):
        nonlocal dirty
        with lock:
            dirty = True

    @restart.on_click
    def _(_event):
        nonlocal request_reset, playing
        with lock:
            request_reset, playing = True, True

    @prev.on_click
    def _(_event):
        nonlocal cursor, playing, dirty
        with lock:
            if mode.value == "评估回放":
                cursor = max(0, int(cursor) - 1)
                playing, dirty = False, True

    @next_.on_click
    def _(_event):
        nonlocal manual_steps, playing
        with lock:
            manual_steps = min(8, manual_steps + 1)
            playing = False

    def render(poses, origin, frame, fell, live):
        nonlocal camera_center, camera_reset
        if in_place.value:
            poses[:, :2] = 0.
        else:
            poses[:, :2] -= origin
        center = np.r_[poses[:, :2].mean(axis=0), 0.]
        poses[:, 0] += (-.70, .70)
        for datum, pose in zip(data, poses, strict=True):
            datum.qpos[:] = pose
            mj.mj_kinematics(model, datum)
        with server.atomic():
            scene.update_from_arrays(np.stack([d.xpos for d in data]),
                                     np.stack([d.xmat.reshape(-1, 3, 3) for d in data]))
            actual_label.text = ("实时 · BFM-Zero" if live else "回放 · BFM-Zero") + (" · 倒地终止" if fell else "")
            actual_label.position = (*poses[0, :2], 1.42)
            reference_label.position = (*poses[1, :2], 1.42)
            phase.value = frame * dt
            if camera_reset:
                camera_center = center
                for client in server.get_clients().values():
                    set_camera(client)
                camera_reset = False
            else:
                if follow.value:
                    delta = center - camera_center
                    for client in server.get_clients().values():
                        client.camera.position = client.camera.position + delta
                camera_center = center

    last = next_tick = time.monotonic()
    last_render = last_status = 0.
    ended_at = None
    active = None
    failure = ""
    try:
        while True:
            with lock:
                now = time.monotonic()
                clients = bool(server.get_clients())
                selected = (mode.value, current_selection())
                just_reset = False
                if request_reset or active != selected:
                    try:
                        name, keys = selected
                        replay = replays[keys]
                        live = name == "实时物理"
                        if live:
                            physics.reset(keys[0], replay.metrics)
                            origin = np.stack((physics.trial.positions[0][:2], physics.poses[1, :2]))
                        else:
                            origin = np.stack((replay.rollout[0, :2], replay.reference[0, :2]))
                        end = len(replay.reference) - 1
                        phase.max, phase.disabled, prev.visible = end * dt, live, not live
                        cursor, ended_at, next_tick = 0., None, now
                        actual_checkpoint = checkpoint.value
                        dirty = just_reset = True
                        if active is None:
                            print(f"READY http://{host}:{port} · interactive MuJoCo · {len(replays)} replay trials",
                                  flush=True)
                        failure = ""
                    except Exception as error:
                        traceback.print_exc()
                        failure, playing = str(error), False
                    active, request_reset = selected, False

                if not failure and not just_reset:
                    period = dt / float(rate.value.rstrip("×"))
                    if live:
                        if physics.finished:
                            if ended_at is None:
                                ended_at = now
                            if not loop.value:
                                playing = False
                            elif playing and clients and now - ended_at >= .7:
                                request_reset = True
                        elif manual_steps or (playing and clients and now >= next_tick):
                            try:
                                physics.step()
                                next_tick = max(next_tick + period, now + .5 * period)
                                dirty = True
                            except Exception as error:
                                traceback.print_exc()
                                failure, playing = str(error), False
                        if manual_steps:
                            manual_steps -= 1
                    elif manual_steps or (playing and clients):
                        advance = 1 if manual_steps else (now - last) / period
                        cursor += advance
                        if cursor >= end + 1:
                            if loop.value:
                                cursor %= end + 1
                            else:
                                cursor, playing = float(end), False
                        manual_steps = max(0, manual_steps - 1)
                        dirty = True
                    else:
                        next_tick = now
                last = now

                if not failure:
                    if live:
                        frame, fell = physics.frame, physics.fallen
                        poses = physics.poses if dirty else None
                    else:
                        frame = int(np.clip(cursor, 0, end))
                        actual_frame = min(frame, len(replay.rollout) - 1)
                        fell = replay.metrics["survived"] == "False" and actual_frame == len(replay.rollout) - 1
                        poses = np.stack((replay.rollout[actual_frame], replay.reference[frame])) if dirty else None
                    if dirty and (now - last_render >= 1/30 or just_reset):
                        render(poses, origin, frame, fell, live)
                        dirty, last_render = False, now
                    if now - last_status >= .12 or just_reset:
                        state = "倒地终止" if fell else "片段结束" if frame == end else "运行" if playing else "暂停"
                        prefix = "实时物理" if live else "评估回放"
                        status.content = f"**{prefix} · {state} · {frame*dt:.2f} / {end*dt:.2f} s**\n\n{actual_checkpoint}"
                        if live:
                            metrics.content = physics.metrics()
                        elif just_reset:
                            row = replay.metrics
                            metrics.content = (
                                f"**参考 {float(row['reference_speed_m_s']):.2f} m/s · "
                                f"实测 {float(row['along_m_s']):.2f} m/s**\n\n"
                                f"关节角 RMSE {float(row['joint_rmse_deg']):.1f}°"
                            )
                        last_status = now
                elif now - last_status >= .12:
                    status.content = f"**仿真暂停**\n\n{failure}"
                    last_status = now
            time.sleep(.004)
    finally:
        server.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--reference-inputs", type=Path,
                        default=Path("outputs/_analysis/20261208T115040Z_q1_bfm_zero_run_compare/inputs/inputs.json"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8201)
    args = parser.parse_args()
    serve(args.run, args.reference_inputs, args.host, args.port)


if __name__ == "__main__":
    main()
