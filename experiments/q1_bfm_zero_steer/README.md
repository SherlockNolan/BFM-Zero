# Q1 BFM-Zero Steer

为冻结的 Q1 BFM-Zero actor 从各自训练 replay 推断 256 维 locomotion latent。使用 [BFM-Zero Appendix C](https://arxiv.org/html/2511.04131v2#A3) 的五条代表性行进任务和站立对照。奖励沿用 inference tutorial 的 torso-subtree CoM 速度、方向余弦、站立高度和朝上约束。Q1 的骨盆站立阈值为 0.38 m，朝上目标为竖直方向。从 40,960 个配对后继状态计算 `project_z((r * softmax(10 * r)) @ B)`。

- `ego` 将方向解释为相对当前骨盆朝向的行进方向。0° 向前，90° 向左，180° 向后。
- `world` 的单指令直接给世界系方位角。对照套件用相对起始朝向的角度定义世界目标，reset 后固定该目标，在 50 Hz 控制循环中依据当前骨盆 yaw 查表插值。
- 作业默认用 tutorial reward。`--reward vector` 使用 SMP 风格的平面速度向量误差，继续在 BFM-Zero replay 上推断 latent。

物理和平地接触沿用修复后的 Q1 GetUp MJCF。MuJoCo 和 PD 为 200 Hz，actor 为 50 Hz。每条命令评估 10 秒，默认匹配同样的四个 reset seed。起始骨盆 yaw 随机，关节在默认姿态附近加 ±0.02 rad 扰动。默认评估包含论文的低速指令、正前方最高 5 m/s 的扫描，以及 0.7 和 1.5 m/s 各八个固定世界系方向。

## 执行

使用包含 `actor.onnx`、`deploy_policy.yaml`、`successor_states.npz` 与 `manifest.json` 的导出目录。steer 版 `successor_states.npz` 包含对齐的 `qpos`、`qvel` 和 `embedding`。从训练 run 导出可调用 `python -m experiments.q1_bfm_zero_getup.prepare --run RUN --output EXPORT`。

本机 GPU 3 可使用下面的命令。CPU 环境用 `--device cpu`。CUDA 环境需要 `onnxruntime-gpu`、`onnx` 和对应的 CUDA/cuDNN 运行库。

```bash
cd /pfs/pfs-oHNwH0/zhangyu/code/RoboCup/GeneralTracker/repos/BFM-Zero
q1_cuda_libs=(/pfs/pfs-oHNwH0/zhangyu/code/HumanoidPlayground/.venv/lib/python3.10/site-packages/nvidia/*/lib)
q1_cuda_path=$(IFS=:; printf '%s' "${q1_cuda_libs[*]}")
export LD_LIBRARY_PATH="$q1_cuda_path${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=disable
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3
Q1_SCENE=/pfs/pfs-oHNwH0/zhangyu/code/HumanoidPlayground/assets/robots/q1/q1_bfm_zero_repaired.xml
Q1_EXPORT=artifacts/exports/20261208T100715Z_q1_steer_inputs_7bc1d31c/q1_latest
.venv/bin/python -m experiments.q1_bfm_zero_steer.evaluate \
  --export "$Q1_EXPORT" --scene "$Q1_SCENE" --device cuda --batch-size 56
```

新建轻量评估环境时，可用 `uv venv --python /usr/bin/python3.10 .venv`，再用 `uv pip install --python .venv/bin/python mujoco==3.3.3 numpy==1.26.4 onnx==1.19.1 onnxruntime-gpu==1.23.2 pyyaml matplotlib`。

单指令使用 `--speed 0.7 --direction-deg 90 --frame world`。评估输出包括 `steer_latents.npz`、`metrics/commands.csv`、`metrics/episodes.csv` 和时序 `metrics/rollouts.npz`。

## 指标

速度和方向使用骨盆的世界系速度，另保留 tutorial 所用的上半身 CoM 速度和 500 步回报。跟踪指标评估第 2 至 10 秒，速度误差包含减速和跌倒后的低速时段。角度只在速度达到 0.15 m/s 且尚未摔倒时统计，同时记录方向统计覆盖率。固定世界系目标另记录平均速度向量的净偏角。骨盆低于 0.24 m 或躯干朝上分量低于 0.5 持续 0.2 秒记作跌倒。
