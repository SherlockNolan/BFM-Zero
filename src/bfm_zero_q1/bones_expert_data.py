"""Prepare a bounded mixed LAFAN1 and BONES-SEED Q1 expert corpus."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from bfm_zero_q1.expert_data import (
    CLIP_FRAMES,
    MOTION_FPS,
    Q1Skeleton,
    _sha256,
    read_q1_skeleton,
    to_expert_motion,
)

# A 156-frame clip spans 5.17 s, giving the native 50 Hz loader more than
# 250 transitions for the original expert-conditioned exploration rollout.
MIN_CLIP_FRAMES = 156
PACKED_FPS = 50


@dataclass(frozen=True)
class PackedClip:
    source: str
    source_sha256: str
    retarget_fingerprint: str
    start: int
    stop: int

    @property
    def group(self) -> str:
        path = Path(self.source)
        return path.with_name(path.stem.removesuffix("_M")).as_posix()

    @property
    def frames(self) -> int:
        return self.stop - self.start


@dataclass(frozen=True)
class Window:
    clip: PackedClip
    start: int
    frames: int


def load_catalog(path: Path, split: str) -> tuple[dict, list[str], list[PackedClip]]:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    config = manifest["configuration"]
    if (
        manifest["status"] != "completed"
        or config["split"] != split
        or config["fps"] != PACKED_FPS
        or not config["require_all_frames_quality"]
    ):
        raise ValueError(f"{path} must contain a completed all-frame-QC BONES-SEED {split} pack at {PACKED_FPS} Hz")
    names = json.loads((path / "joint_names.json").read_text(encoding="utf-8"))
    catalog = []
    last = 0
    with (path / "clips.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            clip = PackedClip(
                record["source_relative"],
                record["source_sha256"],
                record["retarget_fingerprint"],
                record["start"],
                record["end"],
            )
            if clip.start != last or clip.frames != record["frames"] or clip.frames < 1:
                raise ValueError(f"Invalid packed interval for {clip.source}")
            catalog.append(clip)
            last = clip.stop
    if (
        len(catalog) != manifest["selected_clips"]
        or len(catalog) != len({clip.source for clip in catalog})
        or last != manifest["frames"]
    ):
        raise ValueError(f"{path} catalog disagrees with its manifest")
    return manifest, names, catalog


def sample_windows(
    catalog: list[PackedClip],
    *,
    target_frames: int,
    seed: int,
    min_frames: int,
    max_frames: int,
    exclude_keywords: tuple[str, ...] = (),
) -> list[Window]:
    """Choose one resampled window per original or mirrored source family."""
    if min_frames < MIN_CLIP_FRAMES or max_frames < min_frames or target_frames < min_frames:
        raise ValueError(f"Require {MIN_CLIP_FRAMES} <= min_frames <= max_frames and target_frames >= min_frames")
    rng = np.random.default_rng(seed)
    ordered = sorted(catalog, key=lambda clip: clip.source)
    windows = []
    groups = set()
    remaining = target_frames
    for index in rng.permutation(len(ordered)):
        clip = ordered[index]
        if clip.group in groups or any(keyword in clip.source.lower() for keyword in exclude_keywords):
            continue
        available = (clip.frames - 1) * MOTION_FPS // PACKED_FPS + 1
        count = min(available, max_frames, remaining)
        if count < min_frames:
            continue
        required = math.ceil((count - 1) * PACKED_FPS / MOTION_FPS) + 1
        start = clip.start + int(rng.integers(0, clip.frames - required + 1))
        windows.append(Window(clip, start, count))
        groups.add(clip.group)
        remaining -= count
        if remaining < min_frames:
            break
    if remaining >= min_frames:
        raise ValueError(f"Eligible BONES-SEED motions are {remaining} frames short of the requested budget")
    return windows


def resampled_motion(
    pos: np.ndarray,
    quat_wxyz: np.ndarray,
    dof: np.ndarray,
    joint_names: list[str],
    skeleton: Q1Skeleton,
    name: str,
    frames: int,
) -> dict:
    original_time = np.arange(len(pos), dtype=np.float64) / PACKED_FPS
    output_time = np.arange(frames, dtype=np.float64) / MOTION_FPS
    if len(pos) < 2 or output_time[-1] > original_time[-1]:
        raise ValueError(f"{name}: selected interval is too short to resample to {frames} frames")

    def linear(track: np.ndarray) -> np.ndarray:
        return np.stack([np.interp(output_time, original_time, axis) for axis in track.T], axis=-1)

    quat_xyzw = quat_wxyz[:, [1, 2, 3, 0]]
    if not np.allclose(np.linalg.norm(quat_xyzw, axis=-1), 1.0, atol=1e-4):
        raise ValueError(f"{name}: invalid packed root quaternions")
    motion = {
        "root_pos": linear(pos),
        "root_rot": Slerp(original_time, Rotation.from_quat(quat_xyzw))(output_time).as_quat(),
        "dof_pos": linear(dof),
        "joint_names": joint_names,
        "quaternion_order": "xyzw",
        "fps": MOTION_FPS,
    }
    converted = to_expert_motion(motion, skeleton, name, frames)
    converted["motion_name"] = name
    return converted


def load_windows(
    path: Path, pack: dict, windows: list[Window], skeleton: Q1Skeleton, joint_names: list[str]
) -> tuple[dict, dict]:
    fields = {"root_pos_w": 3, "root_quat_w": 4, "joint_pos": len(joint_names)}
    arrays = {}
    for field, width in fields.items():
        array = np.load(path / f"{field}.npy", mmap_mode="r", allow_pickle=False)
        if array.shape != (pack["frames"], width) or array.dtype != np.float32:
            raise ValueError(f"{path}/{field}.npy does not match the packed manifest")
        arrays[field] = array

    motions = {}
    records = {}
    # Read the mmap in disk order. The selection and starts are fixed before these reads.
    for window in sorted(windows, key=lambda item: item.start):
        clip = window.clip
        name = f"bones-seed/{clip.source}"
        count = math.ceil((window.frames - 1) * PACKED_FPS / MOTION_FPS) + 1
        interval = slice(window.start, window.start + count)
        motions[name] = resampled_motion(
            arrays["root_pos_w"][interval],
            arrays["root_quat_w"][interval],
            arrays["joint_pos"][interval],
            joint_names,
            skeleton,
            name,
            window.frames,
        )
        records[name] = {
            "source": clip.source,
            "source_sha256": clip.source_sha256,
            "source_group": clip.group,
            "retarget_fingerprint": clip.retarget_fingerprint,
            "start_frame_at_50hz": window.start - clip.start,
            "packed_source_frames": count,
            "frames_at_30hz": window.frames,
        }
    return motions, records


def prepare_mixed_expert(
    lafan_training: Path,
    bones_training: Path,
    bones_validation: Path,
    mjcf: Path,
    output_dir: Path,
    train_frames: int | None = None,
    validation_frames: int = 18_000,
    seed: int = 0,
    min_clip_frames: int = MIN_CLIP_FRAMES,
    max_clip_frames: int = CLIP_FRAMES,
    exclude_keyword: tuple[str, ...] = (),
) -> dict:
    if output_dir.exists():
        raise FileExistsError(output_dir)
    skeleton = read_q1_skeleton(mjcf)
    lafan_bundle = json.loads((lafan_training.parent / "manifest.json").read_text(encoding="utf-8"))
    lafan_sha = _sha256(lafan_training)
    if (
        lafan_bundle["skeleton"]["sha256"] != _sha256(mjcf)
        or lafan_bundle["outputs"][lafan_training.name]["sha256"] != lafan_sha
    ):
        raise ValueError("LAFAN1 data manifest does not match the selected Q1 skeleton or training file")
    lafan = joblib.load(lafan_training)
    lafan_frames = sum(len(motion["pose_aa"]) for motion in lafan.values())
    target = lafan_frames if train_frames is None else train_frames
    train_pack, train_names, train_catalog = load_catalog(bones_training, "train")
    val_pack, val_names, val_catalog = load_catalog(bones_validation, "validation")
    if {clip.group for clip in train_catalog} & {clip.group for clip in val_catalog}:
        raise ValueError("BONES-SEED train and validation packs share a source or mirror group")
    if val_pack["model_sha256"] != train_pack["model_sha256"]:
        raise ValueError("BONES-SEED train and validation packs use different retarget robot models")
    # The released split is by source/mirror name. Also exclude any identical
    # source content stored under a different name in the validation catalog.
    val_hashes = {clip.source_sha256 for clip in val_catalog}
    clean_train = [clip for clip in train_catalog if clip.source_sha256 not in val_hashes]
    settings = {
        "min_frames": min_clip_frames,
        "max_frames": max_clip_frames,
        "exclude_keywords": tuple(keyword.casefold() for keyword in exclude_keyword),
    }
    train_windows = sample_windows(clean_train, target_frames=target, seed=seed, **settings)
    val_windows = sample_windows(val_catalog, target_frames=validation_frames, seed=seed + 1, **settings)
    train, train_records = load_windows(bones_training, train_pack, train_windows, skeleton, train_names)
    val, val_records = load_windows(bones_validation, val_pack, val_windows, skeleton, val_names)
    if train.keys() & lafan.keys():
        raise ValueError("LAFAN1 and BONES-SEED clip IDs collide")

    manifest = {
        "dataset": "Q1 LAFAN1 and bounded BONES-SEED expert mix",
        "fps": MOTION_FPS,
        "sampling": {
            "seed": seed,
            "validation_seed": seed + 1,
            "bones_train_frames_requested": target,
            "bones_validation_frames_requested": validation_frames,
            **settings,
        },
        "lafan_training": {
            "path": str(lafan_training.resolve()),
            "sha256": lafan_sha,
            "manifest_sha256": _sha256(lafan_training.parent / "manifest.json"),
            "clips": len(lafan),
            "frames": lafan_frames,
        },
        "skeleton": lafan_bundle["skeleton"],
        "bones_training": {
            "path": str(bones_training.resolve()),
            "dataset_sha256": train_pack["dataset_sha256"],
            "manifest_sha256": _sha256(bones_training / "manifest.json"),
            "source_content_exclusions": len(train_catalog) - len(clean_train),
            "clips": len(train),
            "frames": sum(window.frames for window in train_windows),
            "windows": train_records,
        },
        "bones_validation": {
            "path": str(bones_validation.resolve()),
            "dataset_sha256": val_pack["dataset_sha256"],
            "manifest_sha256": _sha256(bones_validation / "manifest.json"),
            "clips": len(val),
            "frames": sum(window.frames for window in val_windows),
            "windows": val_records,
        },
        "outputs": {},
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent, prefix=f".{output_dir.name}-") as tmp:
        bundle = Path(tmp) / "bundle"
        bundle.mkdir()
        for name, motions in (("lafan1_bones_train.pkl", lafan | train), ("bones_validation.pkl", val)):
            path = bundle / name
            joblib.dump(motions, path, compress=3)
            manifest["outputs"][name] = {
                "clips": len(motions),
                "frames": sum(len(motion["pose_aa"]) for motion in motions.values()),
                "sha256": _sha256(path),
            }
        (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        bundle.rename(output_dir)
    return manifest


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lafan-training", type=Path, default=repo / "datasets/lafan1-q1/lafan_q1_10s-clipped.pkl")
    parser.add_argument("--bones-training", type=Path, required=True, help="BONES-SEED Q1 packed_train directory")
    parser.add_argument("--bones-validation", type=Path, required=True, help="BONES-SEED Q1 packed_validation directory")
    parser.add_argument("--mjcf", type=Path, default=repo / "assets/robots/q1/q1_bfm_zero_fk.xml")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-frames", type=int, help="BONES-SEED budget at 30 Hz. Default matches LAFAN1 duration")
    parser.add_argument("--validation-frames", type=int, default=18_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-clip-frames", type=int, default=MIN_CLIP_FRAMES)
    parser.add_argument("--max-clip-frames", type=int, default=CLIP_FRAMES)
    parser.add_argument("--exclude-keyword", action="append", default=[])
    args = parser.parse_args()
    manifest = prepare_mixed_expert(**vars(args))
    print(json.dumps(manifest["outputs"], indent=2))
