"""Prepare the official G1 reward-inference inputs without downloading the full checkpoint."""

import argparse
import hashlib
import json
import re
import struct
import subprocess
from pathlib import Path
from urllib.request import Request, urlopen

import joblib
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ASSETS = ROOT / "scratch/g1_bfm_zero_getup/upstream"
INFERENCE_REVISION = "df9c4a9633aa155c727419e82c906010b1e1845f"
DEPLOY_REVISION = "de9e248ce8b315508aafaecc8f15def3e057fccc"
MODEL_REVISION = "62b4206d68e026de5e5dc7efb1529bccfb95164c"
MODEL_URL = f"https://huggingface.co/LeCAR-Lab/BFM-Zero/resolve/{MODEL_REVISION}/model"
WEIGHTS_URL = f"{MODEL_URL}/checkpoint/model/model.safetensors"
REWARD_PROMPTS_SHA256 = "1b974e7278ab6183d809d11fbd77cca817f3714a4808737cd69f96606ab77718"
ENCODER_PREFIX = "_backward_map.net."
NORMALIZER_KEYS = ("state", "privileged_state")


def read_range(start, stop):
    request = Request(
        f"{WEIGHTS_URL}?download=true&bytes={start}-{stop}",
        headers={"Range": f"bytes={start}-{stop}"},
    )
    with urlopen(request, timeout=45) as response:
        expected = stop - start + 1
        content_range = response.headers.get("Content-Range", "")
        if response.status != 206 or not re.fullmatch(rf"bytes {start}-{stop}/\d+", content_range):
            raise RuntimeError(f"Unexpected checkpoint range: {response.status} {content_range}")
        data = response.read(expected + 1)
    if len(data) != expected:
        raise RuntimeError(f"Short checkpoint range {start}-{stop}")
    return data


def read_tensors(header, data_start, names):
    start = min(header[name]["data_offsets"][0] for name in names)
    stop = max(header[name]["data_offsets"][1] for name in names)
    data = read_range(data_start + start, data_start + stop - 1)
    result = {}
    for name in names:
        spec = header[name]
        if spec["dtype"] != "F32":
            raise ValueError(f"Unexpected dtype for {name}: {spec['dtype']}")
        begin, end = spec["data_offsets"]
        result[name] = np.frombuffer(data[begin - start:end - start], dtype="<f4").reshape(spec["shape"])
    return result


def write_encoder(output):
    header_size, = struct.unpack("<Q", read_range(0, 7))
    if not 8 < header_size < 1_000_000:
        raise ValueError(f"Invalid safetensors header size {header_size}")
    data_start = 8 + header_size
    header = json.loads(read_range(8, data_start - 1))
    layer_names = [f"{ENCODER_PREFIX}{layer}.{kind}" for layer in (0, 1, 3) for kind in ("weight", "bias")]
    norm_names = [
        f"_obs_normalizer._normalizers.{key}._normalizer.running_{stat}"
        for key in NORMALIZER_KEYS
        for stat in ("mean", "var")
    ]
    tensors = read_tensors(header, data_start, layer_names)
    tensors.update(read_tensors(header, data_start, norm_names))
    np.savez(output, **tensors)
    return sum(t.nbytes for t in tensors.values())


def git_bytes(revision, path):
    return subprocess.check_output(("git", "-C", str(ROOT), "show", f"{revision}:{path}"))


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "sample_data.npz").write_bytes(git_bytes(INFERENCE_REVISION, "sample_data.npz"))
    (directory / "deploy_policy.yaml").write_bytes(git_bytes(DEPLOY_REVISION, "config/policy/motivo_newG1.yaml"))
    scene = "bfm_zero_inference_code/g1_for_reward_inference.xml"
    meshes = "bfm_zero_inference_code/meshes"
    if not (directory / scene).exists():
        archive = subprocess.check_output(("git", "-C", str(ROOT), "archive", INFERENCE_REVISION, scene, meshes))
        subprocess.run(("tar", "-x", "-C", str(directory)), input=archive, check=True)

    file_url = f"{MODEL_URL}/reward_inference/reward_locomotion.pkl"
    pkl = directory / "reward_locomotion.pkl"
    if not pkl.exists():
        with urlopen(file_url, timeout=45) as response:
            pkl.write_bytes(response.read())
    if hashlib.sha256(pkl.read_bytes()).hexdigest() != REWARD_PROMPTS_SHA256:
        raise ValueError("Official reward prompt checksum mismatch")
    official_z = joblib.load(pkl)["move-ego-0-0"][0].detach().cpu().numpy().reshape(-1)
    if official_z.shape != (256,) or not np.isfinite(official_z).all():
        raise ValueError("Invalid official stand prompt")
    np.save(directory / "z_stand.npy", official_z)
    encoder_path = directory / "backward_encoder.npz"
    byte_count = write_encoder(encoder_path)
    metadata = {
        "model_revision": MODEL_REVISION,
        "sample_revision": INFERENCE_REVISION,
        "controller_revision": DEPLOY_REVISION,
        "backward_source": WEIGHTS_URL,
        "backward_tensor_bytes": byte_count,
        "sha256": {
            name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in ("sample_data.npz", "deploy_policy.yaml", scene, "backward_encoder.npz", "z_stand.npy")
        },
    }
    (directory / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Prepared {byte_count:,} bytes of encoder parameters and the official stand latent in {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    prepare(parser.parse_args().assets.resolve())
