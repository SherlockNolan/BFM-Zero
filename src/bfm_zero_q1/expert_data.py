"""Pack the official LAFAN1 source clips retargeted to Q1 for MotionLibRobot."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from scipy.spatial.transform import Rotation

MOTION_FPS = 30
CLIP_FRAMES = 10 * MOTION_FPS
NUM_Q1_JOINTS = 22


@dataclass(frozen=True)
class Q1Skeleton:
    body_names: tuple[str, ...]
    joint_names: tuple[str, ...]
    joint_axes: np.ndarray


def read_q1_skeleton(mjcf: Path) -> Q1Skeleton:
    """Read MotionLibRobot's depth-first physical-body order from the same MJCF."""
    tree = ET.parse(mjcf)
    robot = tree.find("./worldbody/body")
    if robot is None or robot.get("name") != "pelvis":
        raise ValueError(f"{mjcf} must have a pelvis root")
    body_names = []
    joint_names = []
    joint_axes = []
    for body in robot.iter("body"):
        body_names.append(body.attrib["name"])
        if body is robot:
            continue
        joints = body.findall("joint")
        if len(joints) != 1 or joints[0].get("type", "hinge") != "hinge":
            raise ValueError(f"Expected one hinge on Q1 body {body.attrib['name']}")
        joint_names.append(joints[0].attrib["name"])
        joint_axes.append([float(value) for value in joints[0].attrib["axis"].split()])

    axes = np.asarray(joint_axes, dtype=np.float32)
    # The upstream extended-body FK recovers angles by summing the axis-angle components.
    if axes.shape != (NUM_Q1_JOINTS, 3) or not np.isin(axes, (0.0, 1.0)).all() or not (axes.sum(axis=1) == 1).all():
        raise ValueError(f"{mjcf} must describe {NUM_Q1_JOINTS} positive cardinal hinge axes")
    if len(set(body_names)) != len(body_names) or len(set(joint_names)) != len(joint_names):
        raise ValueError(f"{mjcf} contains duplicate body or joint names")
    return Q1Skeleton(tuple(body_names), tuple(joint_names), axes)


def to_expert_motion(
    motion: Mapping, skeleton: Q1Skeleton, source: str, expected_frames: int
) -> dict:
    """Convert one full 30 Hz Q1 GMR motion without shifting its sample times."""
    if motion["fps"] != MOTION_FPS or motion["quaternion_order"] != "xyzw":
        raise ValueError(f"{source}: expected a {MOTION_FPS} Hz motion with XYZW root quaternions")
    joint_names = tuple(motion["joint_names"])
    if len(joint_names) != NUM_Q1_JOINTS or set(joint_names) != set(skeleton.joint_names):
        raise ValueError(f"{source}: joint names do not match the target Q1 skeleton")
    indices = [joint_names.index(name) for name in skeleton.joint_names]

    translation = np.asarray(motion["root_pos"], dtype=np.float32)
    rotation = np.asarray(motion["root_rot"], dtype=np.float32)
    angles = np.asarray(motion["dof_pos"], dtype=np.float32)
    for field, array, n_cols in (
        ("root_pos", translation, 3),
        ("root_rot", rotation, 4),
        ("dof_pos", angles, NUM_Q1_JOINTS),
    ):
        if array.shape != (expected_frames, n_cols) or not np.isfinite(array).all():
            raise ValueError(f"{source}: invalid {field} array {array.shape}, expected ({expected_frames}, {n_cols})")
    norms = np.linalg.norm(rotation, axis=-1)
    if not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError(f"{source}: root orientations must be unit quaternions")

    angles = angles[:, indices]
    pose = np.empty((expected_frames, len(skeleton.body_names), 3), dtype=np.float32)
    pose[:, 0] = Rotation.from_quat(rotation).as_rotvec()
    pose[:, 1:] = angles[..., None] * skeleton.joint_axes
    return {
        "root_trans_offset": translation,
        "pose_aa": pose,
        "dof": angles,
        "root_rot": rotation,
        "fps": MOTION_FPS,
    }


def reference_windows(reference_full: Mapping, reference_clipped: Mapping) -> dict[str, tuple[str, int, int]]:
    """Verify and recover the exact 10-second windows from the official training file."""
    expected = {
        f"{source}_clip{index}": (source, start, start + CLIP_FRAMES)
        for source, motion in reference_full.items()
        for index, start in enumerate(range(0, len(motion["pose_aa"]) - CLIP_FRAMES + 1, CLIP_FRAMES))
    }
    if not expected or set(reference_clipped) != expected.keys():
        raise ValueError("Reference clips do not cover the released nonoverlapping 10-second windows")

    windows = {}
    for clip, motion in reference_clipped.items():
        source, start, stop = expected[clip]
        original = reference_full[source]
        if (
            motion["motion_name"] != source
            or motion["fps"] != MOTION_FPS
            or original["fps"] != MOTION_FPS
            or any(
                not np.array_equal(motion[key], original[key][start:stop])
                for key in ("root_trans_offset", "pose_aa")
            )
        ):
            raise ValueError(f"{clip}: reference clip does not match frames [{start}, {stop}) of {source}")
        windows[clip] = (source, start, stop)
    return windows


def _sha256(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def prepare_q1_expert(
    q1_motions: Path, mjcf: Path, reference_full: Path, reference_clipped: Path, output_dir: Path
) -> dict:
    """Write a versioned-by-manifest MotionLibRobot bundle with exact reference boundaries."""
    if output_dir.exists():
        raise FileExistsError(output_dir)
    skeleton = read_q1_skeleton(mjcf)
    g1_full = joblib.load(reference_full)
    windows = reference_windows(g1_full, joblib.load(reference_clipped))
    full = {}
    sources = {}
    for name, reference in g1_full.items():
        path = q1_motions / f"{name}.pkl"
        frames = len(reference["pose_aa"])
        q1 = joblib.load(path)
        full[name] = to_expert_motion(q1, skeleton, name, frames)
        metadata = q1.get("metadata", {})
        sources[name] = {
            "file": path.name,
            "sha256": _sha256(path),
            "bvh_sha256": metadata.get("source_sha256"),
            "frames": frames,
            "requires_kinematic_review": metadata.get("requires_review"),
            "relaxed_contact_frames": metadata.get("relaxed_contact_frames"),
            "body_contact_failed_frames": metadata.get("body_contact_failed_frames"),
        }

    clipped = {}
    for clip, (source, start, stop) in windows.items():
        clipped[clip] = {
            key: value[start:stop] if isinstance(value, np.ndarray) else value
            for key, value in full[source].items()
        }
        clipped[clip]["motion_name"] = source

    manifest = {
        "dataset": "LAFAN1 Q1 GMR v3 with official BFM-Zero clipping",
        "fps": MOTION_FPS,
        "clip_frames": CLIP_FRAMES,
        "reference_full": {"file": reference_full.name, "sha256": _sha256(reference_full)},
        "reference_clipped": {"file": reference_clipped.name, "sha256": _sha256(reference_clipped)},
        "retarget_source": str(q1_motions.resolve()),
        "skeleton": {
            "file": mjcf.name,
            "sha256": _sha256(mjcf),
            "body_names": list(skeleton.body_names),
            "joint_names": list(skeleton.joint_names),
            "root_quaternion_order": "xyzw",
        },
        "source_motions": sources,
        "train_windows": {
            name: {"source": source, "start_frame": start, "stop_frame_exclusive": stop}
            for name, (source, start, stop) in windows.items()
        },
        "outputs": {},
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent, prefix=f".{output_dir.name}-") as tmp:
        bundle = Path(tmp) / "bundle"
        bundle.mkdir()
        for filename, dataset in (("lafan_q1.pkl", full), ("lafan_q1_10s-clipped.pkl", clipped)):
            path = bundle / filename
            joblib.dump(dataset, path, compress=3)
            manifest["outputs"][filename] = {
                "clips": len(dataset),
                "frames": sum(len(motion["pose_aa"]) for motion in dataset.values()),
                "sha256": _sha256(path),
            }
        (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        bundle.rename(output_dir)
    return manifest


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    reference = repo / "humanoidverse/data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q1-motions", type=Path, required=True, help="Full Q1 GMR v3 pkl/ directory")
    parser.add_argument("--mjcf", type=Path, default=repo / "assets/robots/q1/q1_bfm_zero_fk.xml")
    parser.add_argument("--reference-full", type=Path, default=reference / "lafan_29dof.pkl")
    parser.add_argument("--reference-clipped", type=Path, default=reference / "lafan_29dof_10s-clipped.pkl")
    parser.add_argument("--output-dir", type=Path, required=True, help="New external dataset directory")
    args = parser.parse_args()
    manifest = prepare_q1_expert(**vars(args))
    print(json.dumps(manifest["outputs"], indent=2))
