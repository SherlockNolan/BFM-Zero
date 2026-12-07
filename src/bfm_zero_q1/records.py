"""Create traceable run directories and preserve the exact working source."""

import hashlib
import json
import platform
import signal
import socket
import subprocess
import sys
import tarfile
import traceback
import uuid
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path


SOURCES = ("humanoidverse", "src", "scripts", "configs", "experiments", "assets", "pyproject.toml", "uv.lock")


def utc_now():
    return datetime.now(timezone.utc)


def file_identity(path: Path) -> dict:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def save_json(path: Path, value: dict):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def git(root: Path, *args, check=True):
    return subprocess.run(("git", "-C", str(root), *args), capture_output=True, check=check).stdout


def save_source(root: Path, run: Path):
    patch = git(root, "diff", "--binary", "HEAD", "--", *SOURCES)
    if patch:
        (run / "working_tree.patch").write_bytes(patch)
    files = git(root, "ls-files", "--others", "--exclude-standard", "-z", "--", *SOURCES).split(b"\0")
    if any(files):
        with tarfile.open(run / "untracked_source.tar.gz", "w:gz") as archive:
            for filename in files:
                if filename:
                    name = filename.decode()
                    archive.add(root / name, arcname=name, recursive=False)


class Tee:
    def __init__(self, stream, log):
        self.stream = stream
        self.log = log

    def write(self, value):
        self.log.write(value)
        return self.stream.write(value)

    def flush(self):
        self.log.flush()
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def interrupt(_signum, _frame):
    raise KeyboardInterrupt


@contextmanager
def record_run(root, *, outputs, preset, seed, device, smoke, resources, argv):
    now = utc_now()
    experiment = "q1_bfm_zero"
    prefix = "q1_bfm_zero_smoke" if smoke else f"seed{seed}"
    run_id = f"{now:%Y%m%dT%H%M%SZ}_{prefix}_{uuid.uuid4().hex[:8]}"
    run = outputs / ("_checks" if smoke else experiment) / run_id
    run.mkdir(parents=True)
    (run / "logs").mkdir()
    dirty = bool(git(root, "status", "--porcelain"))
    metadata = {
        "status": "running", "run_id": run_id, "experiment_name": experiment,
        "operation": "smoke" if smoke else "train", "seed": seed, "variant": str(preset),
        "started_at": now.isoformat(), "git_commit": git(root, "rev-parse", "HEAD").decode().strip(),
        "git_dirty": dirty, "host": socket.gethostname(), "device": device,
        "argv": argv, "output_dir": str(run), "python": platform.python_version(),
        "versions": {name: version(name) for name in ("torch", "isaaclab", "isaacsim", "tensorboard")},
        "resources": resources,
    }
    if smoke:
        metadata["purpose"] = "Verify native Q1 simulation, expert replay, FB-CPR-Aux updates, checkpoint and TensorBoard."
    save_json(run / "metadata.json", metadata)
    prev_handler = signal.signal(signal.SIGTERM, interrupt)
    try:
        if dirty:
            save_source(root, run)
        with (run / "logs" / "train.log").open("a", buffering=1) as log:
            with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
                print(f"[run] {run}", flush=True)
                try:
                    yield run, metadata
                except BaseException:
                    traceback.print_exc(file=log)
                    raise
    except KeyboardInterrupt:
        metadata.update(status="interrupted", exit_code=130)
        raise
    except BaseException as exc:
        metadata.update(status="failed", exit_code=1, error=f"{type(exc).__name__}: {exc}")
        raise
    else:
        metadata.update(status="succeeded", exit_code=0)
    finally:
        metadata["ended_at"] = utc_now().isoformat()
        save_json(run / "metadata.json", metadata)
        signal.signal(signal.SIGTERM, prev_handler)
