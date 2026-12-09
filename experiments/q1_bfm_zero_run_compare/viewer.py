"""Synchronized Viser replay of the measured Q1 gait comparison."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from threading import RLock

import mujoco as mj
import numpy as np
import viser
from mjviser.scene import ViserMujocoScene


LABELS = {
    "current": "Current BFM-Zero",
    "reference_bfm": "BFM-Zero + run reference",
    "smp_forward": "SMP Forward",
    "raw_reference": "Retargeted reference",
}


def load_replay(root, label):
    info = json.loads((root/"summary.json").read_text())
    with np.load(root/"rollouts.npz", allow_pickle=False) as f:
        qpos = np.stack([f[f"{i}_qpos"] for i in range(len(info["order"]))])
        loads = np.stack([f[f"{i}_loads"] for i in range(len(info["order"]))])
        lengths = np.stack([f[f"{i}_steps"] for i in range(len(info["order"]))])
    if qpos.ndim != 4 or qpos.shape[-1] != 29 or len(info["order"]) != 4 or not np.isfinite(qpos).all():
        raise ValueError(f"Invalid Q1 replay {root}")
    if loads.shape != (*qpos.shape[:-1], 3) or lengths.shape != qpos.shape[:2]:
        raise ValueError(f"Mismatched trajectory and contact samples {root}")
    return dict(label=label, info=info, qpos=qpos, loads=loads, lengths=lengths)


def make_label(name, track):
    if name == "raw_reference":
        return LABELS[name]
    if name == "reference_bfm" and track.get("reference_blend", 0) == 0:
        return "BFM-Zero · pure run prompt"
    return LABELS[name]


def summary_markdown(info):
    label = "Matched average speed" if info["all_tracks_speed_matched"] else "Different average speeds"
    lines = [f"**{label}** · spread {info['held_out_speed_spread_m_s']:.2f} m/s", ""]
    for name in info["order"]:
        entry = info["tracks"][name]
        if name == "raw_reference":
            lines.append(
                f"- **Reference pose** · {entry['comparison_speed_m_s']:.2f} m/s · "
                f"{entry['cadence_hz']:.2f} steps/s · {entry['advance_per_step_m']:.2f} m/step"
            )
        else:
            m = entry["holdout"]
            lines.append(
                f"- **{make_label(name, entry)}** · {m['along_m_s']:.2f} m/s · {m['cadence_hz']:.2f} steps/s · "
                f"{m['advance_per_step_m']:.2f} m/step · {m['survived']}/{m['episodes']} survived"
            )
    lines += ["", f"Means use {info['warmup_s']:g}–{info['horizon_s']:g} s across all paired resets."]
    return "\n".join(lines)


def serve(run, diagnostic, host, port):
    main = load_replay(run, "Reference blend")
    available = {main["label"]: main}
    if diagnostic:
        check = load_replay(diagnostic, "Pure reference check")
        if check["info"]["scene_sha256"] != main["info"]["scene_sha256"]:
            raise ValueError("The comparison and diagnostic use different Q1 scene files")
        if check["info"]["holdout_seeds"] != main["info"]["holdout_seeds"]:
            raise ValueError("The comparison and diagnostic use different replay seed labels")
        if check["qpos"].shape != main["qpos"].shape:
            raise ValueError("Replay durations must match")
        available[check["label"]] = check
    info = main["info"]
    scene_path = Path(info["source_scene"])
    if hashlib.sha256(scene_path.read_bytes()).hexdigest() != info["scene_sha256"]:
        raise ValueError("The Viser scene must use the recorded Q1 model")
    model = mj.MjModel.from_xml_path(str(scene_path))
    if (model.nq, model.nv) != (29, 28):
        raise ValueError("Expected the fixed Q1 visualization skeleton")
    model.geom_rgba[model.geom("floor").id, 3] = 0
    data = [mj.MjData(model) for _ in info["order"]]
    pelvis = model.body("pelvis").id
    feet = [model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
    offsets = np.array([[-1.575, 0, 0], [-.525, 0, 0], [.525, 0, 0], [1.575, 0, 0]])
    dt = info["dt"]
    end_frame = main["qpos"].shape[2] - 1

    server = viser.ViserServer(host=host, port=port, label="Q1 Run Comparison")
    if server.get_port() != port:
        server.stop()
        raise RuntimeError(f"Port {port} is already in use")
    server.scene.set_up_direction("+z")
    scene = ViserMujocoScene(server, model, len(data))
    scene.camera_tracking_enabled = False
    server.scene.add_grid("/pace_grid", width=44., height=12., plane="xy", cell_size=.25, section_size=1.,
                          position=(0, 0, .002), cell_color=(203, 214, 224), section_color=(161, 182, 200),
                          plane_color=(234, 240, 245), plane_opacity=1.)
    labels = [
        server.scene.add_label(f"/lane_labels/{i}", make_label(name, info["tracks"][name]),
                               anchor="bottom-center", font_screen_scale=.91)
        for i, name in enumerate(info["order"])
    ]
    foot_marks = [
        [server.scene.add_icosphere(f"/support/{i}/{side}", radius=.026, color=color,
                                   subdivisions=1, visible=False, cast_shadow=False)
         for side, color in enumerate(((66, 143, 225), (232, 129, 61)))]
        for i in range(3)
    ]

    tabs = server.gui.add_tab_group()
    with tabs.add_tab("Controls"):
        with server.gui.add_folder("Playback"):
            play_pause = server.gui.add_button("Play / Pause")
            reset = server.gui.add_button("Jump to comparison window")
            prev = server.gui.add_button("Previous frame")
            next_ = server.gui.add_button("Next frame")
            multiplier = server.gui.add_dropdown("Playback rate", ("0.25×", "0.5×", "1×", "1.5×"), initial_value="1×")
        with server.gui.add_folder("Replay"):
            case = server.gui.add_dropdown("Comparison", tuple(available), initial_value=main["label"])
            seed = server.gui.add_dropdown("Reset seed", tuple(map(str, info["holdout_seeds"])))
            seek = server.gui.add_slider("Time (s)", min=0, max=end_frame*dt, step=dt, initial_value=info["warmup_s"])
            steady = server.gui.add_checkbox("Loop steady window", initial_value=True)
        with server.gui.add_folder("Camera"):
            camera_type = server.gui.add_dropdown("View", ("Side", "Three-quarter"), initial_value="Side")
            camera_reset = server.gui.add_button("Reset camera")
            inplace = server.gui.add_checkbox("Compare in place", initial_value=True)
        with server.gui.add_folder("Status"):
            status = server.gui.add_markdown("")
    with tabs.add_tab("Gait"):
        with server.gui.add_folder("Measured averages"):
            averages = server.gui.add_markdown(summary_markdown(info))
        with server.gui.add_folder("Support phase"):
            support = server.gui.add_checkbox("Show loaded feet", initial_value=True)
            server.gui.add_markdown("Blue is left foot. Orange is right foot. Markers use recorded contact loads.")
        with server.gui.add_folder("Reference"):
            reference = server.gui.add_markdown("")

    lock = RLock()
    cursor = round(info["warmup_s"]/dt)
    clock = float(cursor)
    playing, dirty = False, True

    def camera(client):
        if camera_type.value == "Side":
            client.camera.position = (.76, -3.25, 1.0)
        else:
            client.camera.position = (2.13, -3.0, 1.70)
        client.camera.look_at = (.66, 0., .45)
        client.camera.fov = np.deg2rad(53)
        client.camera.up_direction = (0., 0., 1.)

    @server.on_client_connect
    def _(client):
        camera(client)

    @camera_reset.on_click
    @camera_type.on_update
    def _(_event):
        for client in server.get_clients().values():
            camera(client)

    @play_pause.on_click
    def _(_event):
        nonlocal playing, dirty
        with lock:
            playing = not playing
            dirty = True

    @reset.on_click
    @case.on_update
    @seed.on_update
    def _(_event):
        nonlocal cursor, clock, playing, dirty
        with lock:
            cursor = round(info["warmup_s"]/dt)
            clock = float(cursor)
            playing, dirty = False, True

    def step(offset):
        nonlocal cursor, clock, playing, dirty
        with lock:
            cursor = int(np.clip(cursor + offset, 0, end_frame))
            clock = float(cursor)
            playing, dirty = False, True

    prev.on_click(lambda _: step(-1))
    next_.on_click(lambda _: step(1))

    @seek.on_update
    def _(event):
        nonlocal cursor, clock, playing, dirty
        if event.client_id is None:
            return
        with lock:
            cursor = round(event.target.value / dt)
            clock = float(cursor)
            playing, dirty = False, True

    @inplace.on_update
    @support.on_update
    def _(_event):
        nonlocal dirty
        with lock:
            dirty = True

    def render(selected, frame, seed_id):
        active = selected["info"]
        state = selected["qpos"][:, seed_id, frame].copy()
        if inplace.value:
            state[:, :2] = 0
        else:
            begin = round(active["warmup_s"]/dt)
            state[:, :2] -= selected["qpos"][:, seed_id, begin, :2]
            state[:, :2] -= state[:3, :2].mean(axis=0)
        state[:, :3] += offsets
        for d, pose in zip(data, state, strict=True):
            d.qpos[:] = pose
            mj.mj_kinematics(model, d)
        pos = np.stack([d.xpos for d in data])
        rot = np.stack([d.xmat.reshape(-1, 3, 3) for d in data])
        with server.atomic():
            scene.update_from_arrays(pos, rot)
            for i, (name, label) in enumerate(zip(active["order"], labels, strict=True)):
                stopped = selected["lengths"][i, seed_id] < frame
                label.position = pos[i, pelvis] + np.array([0., 0., .55])
                label.text = make_label(name, active["tracks"][name]) + (" · fell" if stopped else "")
            load = selected["loads"][:, seed_id, frame]
            for i, markers in enumerate(foot_marks):
                for side, (marker, foot) in enumerate(zip(markers, feet, strict=True)):
                    marker.position = pos[i, foot] + np.array([0., 0., -.015])
                    marker.visible = bool(support.value and load[i, side] >= .05)
            seek.value = float(frame*dt)

    print(f"READY http://{host}:{port} · {len(available)} comparisons · {len(info['holdout_seeds'])} paired resets", flush=True)
    last_update, last_details = time.monotonic(), 0.
    last_case = None
    while True:
        now = time.monotonic()
        with lock:
            if playing and server.get_clients():
                rate = float(multiplier.value.rstrip("×"))
                clock += (now - last_update)*rate/dt
                left = round(info["warmup_s"]/dt) if steady.value else 0
                if clock > end_frame:
                    clock = left
                frame = int(clock)
                dirty |= frame != cursor
                cursor = frame
            last_update = now
            selected = available[case.value]
            seed_id = selected["info"]["holdout_seeds"].index(int(seed.value))
            if dirty:
                render(selected, cursor, seed_id)
                dirty = False
            if last_case != case.value:
                info_active = selected["info"]
                averages.content = summary_markdown(info_active)
                src = info_active["tracks"]["raw_reference"]
                chosen = info_active["tracks"]["reference_bfm"]
                reference.content = (
                    f"**{src['motion']}** · frames {src['source_frames'][0]}–{src['source_frames'][1]} "
                    f"· cycle {src['cycle_duration_s']:.2f} s\n\n"
                    f"BFM prompt {chosen['method']} · reference contribution {chosen.get('reference_blend') or 1.:.0%}. "
                    "The retargeted track is a motion reference."
                )
                last_case = case.value
            if now - last_details > .14:
                mode = "Playing" if playing else "Paused"
                status.content = f"**{mode} · {cursor*dt:.2f} s**"
                last_details = now
        time.sleep(.025)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--diagnostic", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8199)
    args = parser.parse_args()
    serve(args.run, args.diagnostic, args.host, args.port)


if __name__ == "__main__":
    main()
