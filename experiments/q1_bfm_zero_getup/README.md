# Q1 BFM-Zero 起身评估

这个实验使用 Q1 原版 FB-CPR-Aux 的冻结 actor 和 backward map。对训练 replay 的后继状态打分，推断站立、撑地和低位蹲姿的 256 维 latent。根据 reset 时实际观测的躯干朝向选择 latent，随后按时间和骨盆高度进入站立阶段。

在筛选样本中用 MuJoCo 测量前臂支撑、重心上升、双脚接替承重和低位两脚跨度。每个朝向先比较无头撑成功次数，再比较撑地且跨度合格的次数、跨度合格的次数和平均轨迹奖励。训练权重在评估中冻结。物理和 PD 为 200 Hz，策略为 50 Hz。

## 生成 latent

在 BFM-Zero 仓库中运行。Q1 的 ONNX 导出使用 BFM-Zero 的 uv 环境，Mole 上的评估与 Viser 使用 GetUp 已有运行时。

```bash
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=disable
Q1_TRAIN_RUN=outputs/q1_bfm_zero/20261207T042112Z_seed4728_b5f84066
Q1_EXPORT=artifacts/exports/20261207T092130Z_q1_bfm_zero_100k_b5f84066

# 已有导出时从 build 命令开始
.venv/bin/python -m experiments.q1_bfm_zero_getup.prepare \
  --run "$Q1_TRAIN_RUN" --output "$Q1_EXPORT"
.venv/bin/python -m experiments.q1_bfm_zero_getup.prompts build \
  --assets "$Q1_EXPORT" --output "$Q1_EXPORT/getup_refined_candidates.npz"
```

使用 `getup.evaluation.bfm_zero_terrain` 在平地 level 2、3 扫描候选 latent。每种姿势取 8 个 reset，每个候选使用相同的 reset。将扫描得到的 `episodes.csv` 传给 `prompts select`，得到按观测朝向选择的方案和 JSON 记录。完整的阈值和 reward 权重见 [站稳配置](configs/eval.yaml) 和 [shaping 配置](configs/shaping.yaml)。

```bash
Q1_EVAL=/data/zhangyu/code/RoboCup/GetUp/getup_workspace/outputs/q1_bfm_zero_terrains/20261207_q1_100k_getup
.venv/bin/python -m experiments.q1_bfm_zero_getup.prompts select \
  --source "$Q1_EXPORT/getup_refined_candidates.npz" \
  --sweep "$Q1_EVAL"/{tune,refine}/group-*/metrics/episodes.csv \
  --output "$Q1_EXPORT/getup_prompts.npz"
```

## Mole 上的 Viser

```bash
ROBOCUP=/data/zhangyu/code/RoboCup
BFM_ROOT="$ROBOCUP/GeneralTracker/repos/BFM-Zero"
GETUP_ROOT="$ROBOCUP/GetUp/getup_workspace"
Q1_EXPORT="$BFM_ROOT/artifacts/exports/20261207T092130Z_q1_bfm_zero_100k_b5f84066"
cd "$BFM_ROOT"

CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=disable \
  ~/.local/bin/uv run --project "$ROBOCUP/smp" --no-sync --index https://pypi.org/simple \
  --with 'onnxruntime==1.23.2' --with-editable "$GETUP_ROOT" \
  python -u -m getup.viser.bfm_zero_live --robot q1 \
  --scene "$ROBOCUP/smp/assets/robots/q1/q1_contact_v2.xml" \
  --actor "$Q1_EXPORT/actor.onnx" --assets "$Q1_EXPORT" \
  --bank "$ROBOCUP/smp/datasets/reset_banks/q1_getup_v1/bank.npz" \
  --prompts "$Q1_EXPORT/getup_prompts.npz" \
  --benchmark "$GETUP_ROOT/outputs/_analysis/20261207_q1_bfm_zero_getup/benchmark.json" \
  --host 127.0.0.1 --port 8173 --terrain flat --level 5
```

同一组模型参数可用于 `getup.evaluation.bfm_zero_terrain`。主要评估使用 `--levels 5 10 --cases-per-pose 8 --methods getup_reward getup_reward_linear shaped_getup`。原始 CSV 在 Mole 的 `$Q1_EVAL/holdout/*/metrics/episodes.csv`。
