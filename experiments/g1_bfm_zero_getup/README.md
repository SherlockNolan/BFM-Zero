# G1 BFM-Zero get-up

This experiment uses LeCAR-Lab's official 29 DoF G1 ONNX actor and the backward map from the matching release. The actor receives 64 proprioceptive features, 29 previous actions, 372 history features and a 256-dimensional latent. The controller follows the official deployment joint order, scales and gains. The official MuJoCo inference scene runs physics and PD at 200 Hz and the actor at 50 Hz.

## Reward and success

The physical task ends after three consecutive seconds of supported standing or a ten-second timeout. The threshold config covers pelvis and head height, torso uprightness, root velocity, both feet's ground force and planar speed, and the ground force carried by other parts of the body. Forces are averaged across four 5 ms physics steps. The scene head body is a reference point, so head load is estimated from non-foot contact points within 0.16 m of it.

The pose potential is a weighted sum of clipped pelvis height, head height and uprightness. The step reward adds twice its difference, a standing bonus, time cost while unstable, and small torque and foot slip costs. The terminal reward adds 10 for standing without a headstand, subtracts 5 for a timeout, and subtracts 20 for an invalid simulation. The first headstand costs 5 and disables the success bonus. Full weights and physical thresholds are in [eval.yaml](configs/eval.yaml).

Reward inference scores the 1,000 successor observations in the official example bank using a state reward. It combines pelvis height, head height, torso uprightness, root and foot velocity, and estimated foot support from foot height. It computes a latent from the official backward features with weights proportional to \(r(s)\exp(10r(s))\), then normalizes it to length 16. The linear-weighted inference and the first official `move-ego-0-0` latent are evaluated on the same reset poses. Throughout each rollout the latent and ONNX weights are fixed. [BFM-Zero paper](https://arxiv.org/html/2511.04131)

## Run

From the repository root, use a Python environment with NumPy and joblib/PyTorch for preparation. Evaluation uses NumPy, PyYAML, MuJoCo and ONNX Runtime. Video rendering uses Pillow and imageio with FFmpeg. The commands below can use the BFM-Zero uv environment. This checkout's published ONNX artifact is the default and can be overridden with `--actor`.

```bash
.venv/bin/python -m experiments.g1_bfm_zero_getup.prepare

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=disable \
  .venv/bin/python -u -m experiments.g1_bfm_zero_getup.evaluate \
  --seed 4071 --cases-per-pose 8 --workers 6
```

Preparation extracts the official scene, deployment configuration and example bank from the upstream Git objects. It fetches only the backward network and its observation normalization ranges from the published safetensors checkpoint and verifies the published stand-latent file's SHA-256. The inputs are stored in the ignored `scratch/g1_bfm_zero_getup/upstream` directory. Supply `--assets` on both commands to reuse another prepared directory.

The evaluation settles each randomized prone, supine, left-side or right-side pose in MuJoCo with passive joints. It matches the same initial state across policies and starts each rollout at rest. The separate upright control checks that the pipeline preserves basic balance and is excluded from the get-up rate. Each run writes its provenance, effective config, fixed latents, per-episode CSV, summary and saved trajectories under `outputs/g1_bfm_zero_getup/`.

For the paired supine replay from seed 4071, set `RUN` to the evaluation output directory.

```bash
MUJOCO_GL=egl .venv/bin/python -m experiments.g1_bfm_zero_getup.render \
  --run "$RUN" --pose supine --case 5
```

The recorded suite uses static fallen starts on nominal flat ground and a released model trained for G1.
