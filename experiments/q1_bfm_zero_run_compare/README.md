# Q1 直线跑步对照

使用同一套 Q1 MuJoCo 场景回放三组闭环轨迹。模型为现有 BFM-Zero `zero_hybrid`、跑步参考驱动的同一个 BFM-Zero actor，以及原 `Smp-Forward-Q1 model_29999.pt`。Viser 额外展示取自 LAFAN1 的重定向参考。

## 指标和选型

沿目标方向平均速度由稳态区间的净位移除以时长计算。完整步态周期的速度波动、2 秒分段均速和瞬时速度另行记录。参考 latent 候选先检查平均速度带宽、侧漂、朝向和存活，再按步频、每步推进、髋膝和肩活动幅度、同侧手脚相位与重定向片段的差异选择。

专家姿态以 BFM-Zero 的 24 个刚体顺序重建 `state` 和 `privileged_state`，用原 `backward.onnx` 生成 latent。推断前使用 256 个已保存的 replay 状态核对 FK 和 embedding。源片段按相同髋关节相位截取连续跑步周期，并保存原始帧区间和播放倍率。纯参考与参考混合分别评估固定 latent 和随相位变化的 latent。

SMP 保留 checkpoint 的观测顺序、动作尺度、默认姿态和 PD 增益。三组共享评估用的修复 Q1 场景。落脚统计使用 200 Hz 的物理接触力。直接播放的重定向参考属于运动学轨迹，它的步频来自参考周期。

## 复跑

从 BFM-Zero 根目录启动。使用 SMP 项目的 uv 环境读取 checkpoint 和 joblib 数据。CUDA 运行库设置见 [Steer 基础评估命令](../q1_bfm_zero_steer/README.md)。控制器评估可选 `--device cuda` 或 `--device cpu-batch`。

```bash
"$SMP_REPO/.venv/bin/python" -m experiments.q1_bfm_zero_run_compare.export_inputs \
  --checkpoint "$SMP_FORWARD_CHECKPOINT" \
  --motions datasets/lafan1-q1/lafan_q1.pkl --output "$PURE_RUN/inputs"

.venv/bin/python -m experiments.q1_bfm_zero_run_compare.compare \
  --baseline "$FORWARD_STUDY" --inputs "$PURE_RUN/inputs" --output "$PURE_RUN"

.venv/bin/python -m experiments.q1_bfm_zero_run_compare.compare \
  --baseline "$FORWARD_STUDY" --inputs "$PURE_RUN/inputs" \
  --pure-reference-screen "$PURE_RUN" --output "$MIXED_RUN"

"$SMP_REPO/.venv/bin/python" -m experiments.q1_bfm_zero_run_compare.style_score "$MIXED_RUN"
.venv/bin/python -m experiments.q1_bfm_zero_run_compare.plot_gait "$MIXED_RUN"

MUJOCO_GL=disable "$PLAYGROUND_REPO/.venv/bin/python" \
  -m experiments.q1_bfm_zero_run_compare.viewer "$MIXED_RUN" \
  --diagnostic "$PURE_RUN" --host 127.0.0.1 --port 8199
```

`FORWARD_STUDY` 指 `zero_hybrid` 的原研究目录。每次对照保存 `summary.json`、`report.md`、`holdout.csv` 和 Viser 用的 `rollouts.npz`。Viser 支持同步播放、慢放、逐帧、seed 切换、同实速对照与纯参考对照切换，以及录制的足部承重标记。

## 直接跟踪实时演示

默认以 1× 速率运行 MuJoCo，左侧 Q1 每 20 ms 用冻结的 BFM-Zero 根据当前物理状态和参考 latent 计算动作，右侧同步显示参考姿态。可切换参考、checkpoint、前瞻窗口及初始化。选择「站姿 · 静止」并点「重置并开始」，即可观察从静止追踪。切换到「评估回放」可查看之前记录的轨迹。

```bash
cd /pfs/pfs-oHNwH0/zhangyu/code/RoboCup/GeneralTracker/repos/BFM-Zero
MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /pfs/pfs-oHNwH0/zhangyu/code/HumanoidPlayground/.venv/bin/python \
  -m experiments.q1_bfm_zero_run_compare.tracking_viewer \
  outputs/_analysis/20261209T142959Z_q1_bfm_zero_tracking --port 8201
```

在浏览器打开 http://127.0.0.1:8201。Controls 下的 Playback 控制运行、暂停和单步，Tracking 选择参考和模型，Camera 控制镜头。实时模式下「单步」执行一次策略推理和四个物理子步。时间轴在评估回放模式可拖动。两种模式均使用 CPU。
