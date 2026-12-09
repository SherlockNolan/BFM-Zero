# Q1 BFM-Zero Residual Steering

PPO learns a residual around a frozen Q1 BFM-Zero steering prompt. The
experiment uses the existing SMP mjlab simulator, Q1 collision model, steering
command, and style prior. The action term applies the deployment PD parameters,
joint order, and observation history of the 512,528-update BFM export.

The command distribution and PPO settings are recorded in
[train.yaml](configs/train.yaml). Reward is the SMP steering rational velocity
score with 80% trailing-window tracking and 20% instantaneous tracking.
The trailing window lasts 24 control frames, begins at command changes, and
clears on episode resets. SMP style uses the frozen t8/15/22 MSE reference.

Use the SMP Python 3.11 environment and add this repository's `src` to
`PYTHONPATH`. GPU rollout requires CUDA-enabled ONNX Runtime 1.23.2. The
actor runs through the ONNX export directly. Its weights are outside PPO.

`scripts/train_q1_residual_steer.py` runs a bounded rollout by default.
`--train --run-dir DIR` starts the configured PPO budget. To resume, pass
`--resume DIR/checkpoints/model_9999.pt --total-iterations 100000`. This
restores actor, critic and Adam, then starts at iteration index 10000.
See `--help` for the frozen actor, latent tables, prior and device arguments.
Resolved parameters, asset hashes, and run status are saved in the run
directory. TensorBoard events and PPO checkpoints use the existing SMP
runner's directory layout.
