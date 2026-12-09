"""Viser playback of measured left-foot, right-foot and directional Q1 kicks."""

import argparse
import csv
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

import mujoco as mj
import numpy as np
import viser
import yaml
from mjviser.scene import ViserMujocoScene


FOOT_NAME = {"left": "左脚", "right": "右脚"}
FOOT_COLOR = {"left": (47, 126, 219), "right": (229, 115, 44)}
TARGET_COLOR = (220, 153, 36)
OUTGOING_COLOR = (31, 158, 110)
LANE_Y = (-1.45, 1.45)
OUTGOING_SAMPLE_S = .10
EMPTY_LINE = np.zeros((1, 2, 3), np.float32)


def bearing(vector):
    return np.arctan2(vector[1], vector[0])


def xyz(angle, length, height=0.):
    return np.array([length * np.cos(angle), length * np.sin(angle), height])


@dataclass(frozen=True)
class Kick:
    title: str
    clip: str
    seed: int
    foot: str | None
    trace: np.ndarray
    contact_s: float | None
    dt: float
    target: np.ndarray
    target_angle: float = 0.
    hit_goal: bool | None = None
    robot_nq: int = 29
    expected_strike_s: float | None = None
    description: str = ""

    @property
    def contact_frame(self):
        time_s = self.expected_strike_s if self.contact_s is None else self.contact_s
        return min(len(self.trace) - 1, round(time_s / self.dt))

    @property
    def ball_track(self):
        return self.trace[:, self.robot_nq:self.robot_nq + 3]

    @property
    def contact_ball(self):
        return self.ball_track[self.contact_frame]

    @property
    def outgoing(self):
        if self.contact_s is None:
            return None
        sample = round((self.contact_s + OUTGOING_SAMPLE_S) / self.dt)
        end_qpos = self.robot_nq + 7
        return self.trace[sample, end_qpos:end_qpos + 2] if sample < len(self.trace) else None

    @property
    def aim_yaw(self):
        return bearing(self.target - self.contact_ball[:2]) + np.deg2rad(self.target_angle)

    @property
    def signed_angle_error(self):
        error = np.rad2deg(bearing(self.outgoing) - self.aim_yaw)
        return (error + 180.) % 360. - 180.

    def verify(self):
        times = (self.contact_s, self.expected_strike_s)
        if (
            self.trace.ndim != 2 or self.trace.shape[-1] != self.robot_nq + 18
            or len(self.trace) < 2 or not np.isfinite(self.trace).all()
            or self.foot not in (None, *FOOT_NAME)
            or all(t is None for t in times) or any(t is not None and (not np.isfinite(t) or t < 0.) for t in times)
            or (self.contact_s is not None and self.contact_s > (len(self.trace) - 1) * self.dt + 1e-8)
        ):
            raise ValueError(f"Invalid or incomplete physical replay for {self.clip}")


def load_replays(run, direction_dir):
    meta = json.loads((run / "metadata.json").read_text())
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    scene = Path(meta["robot_scene"]["path"])
    if hashlib.sha256(scene.read_bytes()).hexdigest() != meta["robot_scene"]["sha256"]:
        raise ValueError("The visual robot model differs from the recorded Q1 scene")
    target = np.array(cfg["goal_xy_m"])
    dt = cfg["control_dt"]
    with (run / "metrics/episodes.csv").open() as handle:
        rows = {int(row["episode"]): row for row in csv.DictReader(handle)}
    with np.load(run / "metrics/rollouts.npz", allow_pickle=False) as values:
        trace, lengths = values["trace"], values["lengths"]
        kicks = {}
        for index in (1129, 1051, 1163):
            row = rows[index]
            foot = row["requested_foot"]
            if row["first_contact_parts"] != foot or row["balanced_directed"] != "True":
                raise ValueError(f"Episode {index} does not match the verified successful kick")
            kicks[index] = Kick(
                FOOT_NAME[foot] + (" · 进球" if row["hit_goal"] == "True" else " · 定向出球"),
                row["clip"], int(row["seed"]), foot, trace[index, :lengths[index]].copy(),
                float(row["first_contact_s"]), dt, target, hit_goal=row["hit_goal"] == "True",
            )
    pairs = {
        "左右脚 · 进球回放": (kicks[1129], kicks[1051]),
        "左右脚 · 同为提前 0.24 s 接管": (kicks[1129], kicks[1163]),
    }
    if direction_dir is not None:
        info = json.loads((direction_dir / "metadata.json").read_text())
        if (info["actor_sha256"] != meta["export_manifest"]["sha256"]["actor.onnx"]
            or info["control_dt"] != dt or Path(info["source_evaluation"]) != run.resolve()):
            raise ValueError("The directional replay does not come from the selected Q1 run")
        directions = []
        with np.load(direction_dir / "rollouts.npz", allow_pickle=False) as values:
            for index, row in enumerate(info["cases"]):
                angle = row["target_deg"]
                foot = row["expected_foot"]
                if row["first_contact_parts"] != [foot] or not row["correct_foot_recovered"]:
                    raise ValueError("The directional replay did not verify expected first-foot contact")
                kick = Kick(f"右脚 · 目标 {angle:+d}°", row["clip"], row["seed"], foot,
                            values[f"trace_{index}"].copy(), row["first_contact_s"], dt, target, angle)
                called_velocity = np.array(row["out_velocity_xy_m_s"])
                if float(np.linalg.norm(kick.outgoing - called_velocity)) > .08:
                    raise ValueError("Saved replay and confirmed outgoing velocities disagree")
                directions.append(kick)
        pairs["同一右脚 · 向左和向右"] = tuple(reversed(directions))
    for pair in pairs.values():
        if len(pair) != 2:
            raise ValueError("Each comparison needs two replays")
        for kick in pair:
            kick.verify()
    return scene, cfg, meta["export_manifest"]["train_status"]["learner_updates"], pairs


def lane_offset(kick, lane):
    x, y = kick.ball_track[0, :2]
    return np.array([-x, LANE_Y[lane] - y, 0.])


def position(kick, cursor, lane, cols):
    return kick.trace[kick.contact_frame + cursor, cols] + lane_offset(kick, lane)


def bounds(pair):
    return max(-kick.contact_frame for kick in pair), min(len(kick.trace) - 1 - kick.contact_frame for kick in pair)


def serve(run, direction_dir, host, port):
    xml, cfg, updates, pairs = load_replays(run, direction_dir)
    model = mj.MjModel.from_xml_path(str(xml))
    serve_replay_pairs(model, cfg, pairs, host, port, robot_name="Q1",
                       checkpoint=f"Q1 BFM-Zero · {updates:,} 次 learner 更新")


def serve_replay_pairs(model, cfg, pairs, host, port, *, robot_name, checkpoint, event_name="触球"):
    dt = cfg["control_dt"]
    if not pairs:
        raise ValueError("No physical replays available")
    for pair in pairs.values():
        if len(pair) != 2 or any(kick.robot_nq != model.nq for kick in pair):
            raise ValueError("The viewer needs two clips with the loaded robot's pose layout")
        for kick in pair:
            kick.verify()
        if bounds(pair)[0] >= bounds(pair)[1]:
            raise ValueError("The two physical replays have no shared time window")
    datasets = [mj.MjData(model) for _ in range(2)]
    server = viser.ViserServer(host=host, port=port, label=f"{robot_name} BFM-Zero · 左右脚踢球")
    if server.get_port() != port:
        server.stop()
        raise RuntimeError(f"Port {port} is already in use")
    server.gui.configure_theme(control_layout="fixed", show_logo=False, show_share_button=False,
                               brand_color=(55, 110, 178))
    server.scene.set_up_direction("+z")
    scene = ViserMujocoScene(server, model, len(datasets))
    scene.camera_tracking_enabled = False
    floor = server.scene.get_handle_by_name("/fixed_bodies/world/floor")
    if floor is not None:
        floor.visible = False
    server.scene.add_grid("/pitch/grid", infinite_grid=True, cell_size=.25, section_size=1.,
                          plane_color=(237, 242, 246), plane_opacity=1.,
                          cell_color=(211, 222, 232), section_color=(165, 185, 202))
    pair = next(iter(pairs.values()))
    caption_anchors = [server.scene.add_frame(f"/replay/{lane}/caption", show_axes=False) for lane in range(2)]
    captions = {
        name: [
            server.scene.add_label(f"{caption_anchors[lane].name}/{index}", kick.title,
                                   anchor="bottom-center", font_screen_scale=1.15, visible=clips is pair)
            for lane, kick in enumerate(clips)
        ]
        for index, (name, clips) in enumerate(pairs.items())
    }
    balls, targets, outgoing, paths, goal_lines, contacts = ([] for _ in range(6))
    for lane in range(2):
        prefix = f"/replay/{lane}"
        balls.append(server.scene.add_icosphere(prefix + "/ball", radius=cfg["ball_radius_m"],
                                                color=(247, 247, 243), subdivisions=3))
        targets.append(server.scene.add_arrows(prefix + "/target", EMPTY_LINE, TARGET_COLOR,
                                               shaft_radius=.009, head_radius=.029, head_length=.075))
        outgoing.append(server.scene.add_arrows(prefix + "/outgoing", EMPTY_LINE, OUTGOING_COLOR,
                                                shaft_radius=.010, head_radius=.031, head_length=.077))
        paths.append(server.scene.add_line_segments(prefix + "/path", EMPTY_LINE, OUTGOING_COLOR,
                                                    line_width=2., visible=False))
        goal_lines.append(server.scene.add_line_segments(prefix + "/goal", EMPTY_LINE, TARGET_COLOR, line_width=4.))
        contacts.append([
            server.scene.add_icosphere(prefix + f"/foot/{foot}", radius=.037, color=color, subdivisions=2,
                                       visible=False, cast_shadow=False)
            for foot, color in FOOT_COLOR.items()
        ])

    first, last = bounds(pair)
    tabs = server.gui.add_tab_group()
    with tabs.add_tab("Controls"):
        with server.gui.add_folder("Playback"):
            play = server.gui.add_button("播放 / 暂停")
            previous = server.gui.add_button("上一帧")
            following = server.gui.add_button("下一帧")
            reset = server.gui.add_button("回到开头")
            speed = server.gui.add_dropdown("播放速度", ("0.25×", "0.5×", "1×"), initial_value="0.5×")
            loop = server.gui.add_checkbox("循环", True)
        with server.gui.add_folder("Replay"):
            selection = server.gui.add_dropdown("对照", tuple(pairs))
            seek = server.gui.add_slider(f"{event_name}相对时间（s）", min=first * dt, max=last * dt, step=dt,
                                         initial_value=first * dt)
            jump = server.gui.add_button(f"跳到{event_name}")
        with server.gui.add_folder("Camera", expand_by_default=False):
            focus = server.gui.add_dropdown("观察对象", ("两侧", "左栏", "右栏"))
            view = server.gui.add_dropdown("视角", ("斜视", "侧视", "俯视"))
            track = server.gui.add_checkbox("跟随平移", False)
            reset_camera = server.gui.add_button("复位相机")
        with server.gui.add_folder("Status"):
            status = server.gui.add_markdown("")
            results = server.gui.add_markdown("")
    with tabs.add_tab("Visualization"):
        with server.gui.add_folder("Shot Overlays"):
            arrows = server.gui.add_checkbox("目标与实际出球", True)
            trail = server.gui.add_checkbox("录制球路", True)
            contact = server.gui.add_checkbox("触球脚标记", True)
            server.gui.add_markdown("金色为目标，绿色为实测出球。踝部标记来自记录的首次触球脚。")

    lock = RLock()
    cursor, playhead = first, float(first)
    playing, dirty, geometry_dirty = False, True, True
    old_camera_center = None

    def centered():
        centers = [position(kick, cursor, lane, slice(0, 3)) for lane, kick in enumerate(pair)]
        named = {"两侧": np.mean(centers, axis=0), "左栏": centers[0], "右栏": centers[1]}
        return named[focus.value]

    def set_camera(client):
        base = centered()
        at = base.copy()
        at[0] += .65 if focus.value == "两侧" else .31
        at[2] = .41
        offset = {"斜视": (4.05, -1.8, 1.9), "侧视": (.0, -4.9, 1.7), "俯视": (.02, -.02, 6.6)}[view.value]
        if focus.value != "两侧":
            offset = np.asarray(offset) * .58
        with client.atomic():
            client.camera.position = at + offset
            client.camera.look_at = at
            client.camera.up_direction = (0., 0., 1.)
            client.camera.fov = np.deg2rad(48)

    @server.on_client_connect
    def _(client):
        with lock:
            set_camera(client)

    @reset_camera.on_click
    @view.on_update
    @focus.on_update
    def _(_event):
        nonlocal old_camera_center
        with lock:
            for client in server.get_clients().values():
                set_camera(client)
            old_camera_center = centered()

    @track.on_update
    def _(_event):
        nonlocal old_camera_center
        with lock:
            old_camera_center = centered()

    def go_to(index):
        nonlocal cursor, playhead, playing, dirty
        cursor = min(last, max(first, index))
        playhead = float(cursor)
        playing, dirty = False, True

    @play.on_click
    def _(_event):
        nonlocal cursor, playhead, playing, dirty
        with lock:
            if not playing and cursor == last:
                cursor, playhead = first, float(first)
            playing, dirty = not playing, True

    @selection.on_update
    def _(event):
        nonlocal pair, first, last, geometry_dirty
        with lock:
            pair = pairs[event.target.value]
            first, last = bounds(pair)
            with server.atomic():
                seek.min, seek.max = first * dt, last * dt
            go_to(first)
            geometry_dirty = True

    @seek.on_update
    def _(event):
        if event.client_id is not None:
            with lock:
                go_to(round(event.target.value / dt))

    @arrows.on_update
    @trail.on_update
    @contact.on_update
    def _(_event):
        nonlocal dirty
        with lock:
            dirty = True

    def step(offset):
        with lock:
            go_to(cursor + offset)

    previous.on_click(lambda _: step(-1))
    following.on_click(lambda _: step(1))
    reset.on_click(lambda _: step(first - cursor))
    jump.on_click(lambda _: step(-cursor))

    def update_geometry():
        for name, labels in captions.items():
            for label in labels:
                label.visible = name == selection.value
        lines = []
        for i, kick in enumerate(pair):
            offset = lane_offset(kick, i)
            anchor = kick.contact_ball + offset
            anchor[2] = .16
            targets[i].points = np.array([[anchor, anchor + xyz(kick.aim_yaw, .88)]])
            velocity = kick.outgoing
            outgoing[i].points = (EMPTY_LINE if velocity is None else
                                  np.array([[anchor, anchor + xyz(bearing(velocity), .70, .035)]]))
            ball_route = kick.ball_track[kick.contact_frame:] + offset
            ball_route[:, 2] = .024
            paths[i].points = (np.stack((ball_route[:-1], ball_route[1:]), axis=1)
                               if len(ball_route) > 1 else EMPTY_LINE)
            half = cfg["goal_half_width_m"]
            x, y = kick.target
            goal_lines[i].points = np.array([[(x, y - half, .03), (x, y + half, .03)]]) + offset
            detail = f"{kick.description}  \n" if kick.description else ""
            shot = ("按回合末帧对齐" if kick.expected_strike_s is not None
                    and kick.expected_strike_s > (len(kick.trace) - 1) * dt else "按参考时刻对齐")
            if kick.contact_s is not None:
                shot = "回合在触球后 0.10 s 以内结束"
            if velocity is not None:
                speed_m_s = np.linalg.norm(velocity)
                shot = f"触球后 0.10 s 球速 {speed_m_s:.2f} m/s"
                if speed_m_s >= .02:
                    shot += f" · 方向误差 {kick.signed_angle_error:+.1f}°"
            lines.append(f"**{kick.title}**  \n{kick.clip} · seed {kick.seed}  \n{detail}{shot}")
        results.content = "\n\n".join(lines)

    def render():
        nonlocal old_camera_center
        for lane, (d, kick) in enumerate(zip(datasets, pair, strict=True)):
            d.qpos[:] = kick.trace[kick.contact_frame + cursor, :model.nq]
            d.qpos[:3] += lane_offset(kick, lane)
            mj.mj_kinematics(model, d)
        with server.atomic():
            if geometry_dirty:
                update_geometry()
            scene.update_from_arrays(np.stack([d.xpos for d in datasets]),
                                     np.stack([d.xmat.reshape(-1, 3, 3) for d in datasets]))
            for lane, kick in enumerate(pair):
                velocity = kick.outgoing
                balls[lane].position = kick.ball_track[kick.contact_frame + cursor] + lane_offset(kick, lane)
                caption_anchors[lane].position = datasets[lane].qpos[:3] + np.array([0., 0., .67])
                targets[lane].visible = arrows.value
                outgoing[lane].visible = (arrows.value and cursor >= 0 and velocity is not None
                                          and float(np.linalg.norm(velocity)) >= .02)
                goal_lines[lane].visible = arrows.value and kick.hit_goal is not None
                paths[lane].visible = trail.value and cursor >= 0 and kick.contact_s is not None
                for side, marker in enumerate(contacts[lane]):
                    marker.visible = (contact.value and kick.contact_s is not None
                                      and kick.foot == ("left", "right")[side] and -1 <= cursor <= 8)
                    if marker.visible:
                        foot_xyz = model.nq + 9 + 3 * side
                        marker.position = position(kick, cursor, lane, slice(foot_xyz, foot_xyz + 3))
            seek.value = round(cursor * dt, 3)
        center = centered()
        if track.value and old_camera_center is not None:
            delta = center - old_camera_center
            delta[2] = 0.
            for client in server.get_clients().values():
                with client.atomic():
                    client.camera.position = client.camera.position + delta
                    client.camera.look_at = client.camera.look_at + delta
        old_camera_center = center

    print(f"READY http://{host}:{port} · {len(pairs)} comparisons · {checkpoint}", flush=True)
    last_tick = time.monotonic()
    last_status = 0.
    try:
        while True:
            now = time.monotonic()
            with lock:
                if geometry_dirty:
                    for client in server.get_clients().values():
                        set_camera(client)
                    old_camera_center = centered()
                if playing and server.get_clients():
                    playhead += (now - last_tick) * float(speed.value.rstrip("×")) / dt
                    if playhead >= last + 1:
                        if loop.value:
                            playhead = first + (playhead - first) % (last - first + 1)
                        else:
                            playhead, playing, dirty = float(last), False, True
                    frame = int(np.floor(playhead + 1e-8))
                    dirty |= cursor != frame
                    cursor = frame
                last_tick = now
                if dirty:
                    render()
                    dirty = False
                    geometry_dirty = False
                if now - last_status > .3:
                    mode = "播放中" if playing else "已暂停"
                    content = f"**物理回放 · {mode} · {cursor * dt:+.2f} s**\n\n{checkpoint}"
                    if status.content != content:
                        status.content = content
                    last_status = now
            time.sleep(1 / 24)
    finally:
        server.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--direction-replay", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8200)
    args = parser.parse_args()
    serve(args.run, args.direction_replay, args.host, args.port)


if __name__ == "__main__":
    main()
