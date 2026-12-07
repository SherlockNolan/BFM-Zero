# G1 BFM-Zero get-up reward shaping

This experiment adapts the released 29 DoF G1 actor by choosing latent prompts. It uses the official flat-ground MuJoCo scene and the shared get-up evaluator. The physical success condition includes three consecutive seconds of supported standing. The actor runs at 50 Hz and physics runs at 200 Hz.

The state reward sweep favors feet near and under the pelvis as the body rises. The intermediate sweep also weights low targets with compact legs, knee flexion and proximity of the wrist or foot to the floor. It projects those rewards through the released backward map to obtain an early prompt and then switches to a standing prompt. HoST uses foot distance and hip angle style terms. HumanUP encourages transfer of support to both feet. [HoST](https://arxiv.org/html/2502.08378) · [HumanUP](https://arxiv.org/html/2502.12152)

The simulator evaluates excessive low-position foot spread and hip roll, angular speed, and action changes. It gives one-time credit after the wrists and hands carry at least 9% of body weight for 100 ms and the pelvis rises by at least 65 mm. It then credits a transfer when both feet carry load, their combined load reaches 65%, and hand load drops below 9%. The full thresholds are in [sweep.yaml](configs/sweep.yaml).

Latent search evaluates fixed and two-stage prompts on matched resets. It updates the sampling center with the elite latents over three rounds. A three-stage sweep can insert a higher hand-support target before the standing prompt. Candidate selection prioritizes safe standing and then the observed support and stance. The final prompt bank routes by estimated initial orientation from the torso rotation in simulation. Subsequent phase switches use the peak pelvis height and elapsed time.

## Run from the repository root

Use the prepared G1 assets described in the [baseline experiment](../g1_bfm_zero_getup/README.md). For the CUDA path, expose the CUDA and cuDNN libraries required by ONNX Runtime to the process. `--provider cpu` uses the original ONNX export with one input at a time. CUDA inference uses a temporary batch-compatible ONNX graph with the same weights.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=disable

uv run --no-project --python 3.10 --with 'mujoco==3.3.4' \
  --with 'onnxruntime-gpu==1.23.2' --with 'numpy<2.3' --with pyyaml --with onnx \
  python -u -m experiments.g1_bfm_zero_getup_shaping.evaluate \
  --provider cuda --seed 7319 --cases-per-pose 4 --batch-size 48
```

Add `--intermediate --families prone` or `--intermediate --families supine` to test compact intermediate prompts. Use `--sequence --families prone` to run the three-stage sweep. Given a tuning run directory, use the same environment to search within a posture.

```bash
python -m experiments.g1_bfm_zero_getup_shaping.search \
  --sweep "$TUNING_RUN" --family prone --provider cuda
```

Use `evaluate --prompts "$PROMPTS" --record` with the same module path shown above to replay a saved prompt bank. Without `--prompts`, the evaluator runs the state shaping sweep. Results include the effective configuration, model provenance, latent bank, per-case rewards and quality metrics. The first seven columns in each saved scalar trace match the baseline evaluator. Additional wrist and stance signals are in the companion quality trace.

For paired video, use an environment with MuJoCo, Pillow, and imageio with FFmpeg.

```bash
MUJOCO_GL=egl python -m experiments.g1_bfm_zero_getup.render \
  --run "$EVAL_RUN" --pose prone --case 0 \
  --baseline getup_reward --method shaped_getup
```
