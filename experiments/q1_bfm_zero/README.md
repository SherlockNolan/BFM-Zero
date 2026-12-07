# Official BFM-Zero on Q1

The Q1 experiment instantiates `humanoidverse.train.default_train_config()` and its native `FBcprAuxAgent`, including the 256-dimensional latent, F/B maps, expert discriminator, two critics and off-policy replay. The Q1 layer selects a 22-joint articulation, matching motion FK and the LAFAN1 expert pack.

The Q1 run uses 4,096 parallel environments and 100,000 learner updates. It retains 16 learner updates per vector step, ten random-action vector steps (40,960 transitions), batch size 1,024 and seed 4728. The official schedule uses a strict comparison after the seed stage, so this budget consumes 25,645,056 real environment transitions from a fresh start. The paper's Table 1 reports about 192 million environment transitions and 3 million gradient updates. The released `default_train_config()` sets a 384 million transition budget. Tracking evaluation runs at initialization and approximately every 9.6 million transitions, aligned to a vector step. The trainer saves its native rolling checkpoint at this cadence and at the end. Use a separate evaluation of the final checkpoint to measure final tracking. [BFM-Zero paper, Table 1](https://arxiv.org/html/2511.04131#A2.T1)

The expert file is an explicit input. For the paper's corpus, use `datasets/lafan1-q1/lafan_q1_10s-clipped.pkl`. For the data-scale experiment, use `datasets/lafan1-bones-q1/lafan1_bones_train.pkl`. The mixed pack keeps the official LAFAN1 windows and adds a deterministic frame-budgeted selection of available BONES-SEED Q1 motions under the same native expert format. Its manifest specifies the realized budget and source split.

The Q1 run keeps the 5.12M replay capacity on CPU to fit single-GPU memory with explicit successor observations. The original actor, critic, exploration settings, objective weights and gradient updates come from the official config factory. The debug variant uses smaller buffers and batches and turns off compilation.

## Setup and launch

Install into the root `.venv` with Python 3.10 and the committed `uv.lock`.

```bash
UV_DEFAULT_INDEX=https://pypi.org/simple UV_HTTP_TIMEOUT=90 UV_LINK_MODE=copy \
  uv sync --locked --python /usr/bin/python3.10
```

On Mole, use `/data/zhangyu/runtime/scalebfm-plus/uv-0.11.32` as the `uv` executable. Isaac Sim 4.5.0 and Isaac Lab 2.0.2 come from the official dependencies. TensorBoard 2.20.0 is pinned to match this stack's protobuf constraint.

Set `Q1_USD` to the tested preconverted Q1 USD and use the expert converter to create a Q1 motion pack. See [expert data](../../docs/q1_expert_data.md). For a local link:

```bash
mkdir -p datasets
ln -s /absolute/dataset/location/q1_bfm_zero_v3 datasets/lafan1-q1
```

From the repo root on Mole:

```bash
Q1_USD=/data/zhangyu/code/RoboCup/HumanoidSoccer/artifacts/q1/usd/q1.usd
Q1_MOTIONS=datasets/lafan1-q1/lafan_q1_10s-clipped.pkl
.venv/bin/python scripts/train_q1.py --device cuda:2 --robot-usd "$Q1_USD" --motion-file "$Q1_MOTIONS" --validate-only
```

The original motion loader constructs the motion tensors eagerly on the simulation device. The mixed pack is sized as a single-GPU recipe. Use the small debug expert pack for a bounded preflight:

```bash
PYTHONUTF8=1 CUDA_DEVICE_ORDER=PCI_BUS_ID OMNI_KIT_ACCEPT_EULA=YES \
  .venv/bin/python -u scripts/train_q1.py --device cuda:2 --robot-usd "$Q1_USD" \
  --motion-file /data/zhangyu/DATASET/lafan1/q1_bfm_zero_v3_smoke/lafan_q1_smoke.pkl --smoke
```

Use the same environment variables with the full expert pack and `--updates 100000`. `PYTHONUTF8=1` keeps subprocess output decoding consistent after Isaac Kit changes the process locale. Keep the upstream `checkpoint/` and run-level `config.json` together to load a checkpoint via the original workspace. The file describes the available replay and model payloads. Inspect local training event files with this command.

```bash
.venv/bin/tensorboard --logdir outputs/q1_bfm_zero --host 127.0.0.1 --port 6030
```

The initial and periodic tracking evaluator exercises the expert clip set used by the upstream prioritization routine. Full-length playback of those source sequences is useful for another evaluation view and an independently held-out benchmark requires a separate source split.

## Resume with a cumulative environment-step target

Use the parent run directory that contains `config.json`, `metadata.json` and the native checkpoint. The new run keeps the saved training recipe and restores the model, optimizers and full replay. The simulator and random state initialize again, and the native tracking evaluator recomputes expert sampling priorities at the restored step. TensorBoard continues to use cumulative environment transitions and learner updates.

```bash
PYTHONUTF8=1 CUDA_DEVICE_ORDER=PCI_BUS_ID OMNI_KIT_ACCEPT_EULA=YES \
  .venv/bin/python -u scripts/train_q1.py \
  --resume outputs/q1_bfm_zero/20261207T042112Z_seed4728_b5f84066 \
  --env-steps 200000000 --device cuda:2 \
  --outputs /home/mole/.local/share/BFM-Zero/outputs
```

The target rounds up to a complete parallel environment step. The new run records the requested target and source file hashes. Allow room for the two full checkpoints needed when publishing a new snapshot atomically.

To resume with an updated collision USD, add `--robot-usd /absolute/path/to/q1_repaired.usda`. The new run records both assets and changes the single USD override in its own copy of the configuration. The original run and checkpoint stay available. The saved replay includes interactions with the original collision geometry and is replaced as new transitions fill the buffer.
