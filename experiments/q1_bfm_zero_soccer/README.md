# Q1 BFM-Zero 踢球零样本评估

使用最近一次 Q1 BFM-Zero 转向评估使用的冻结 actor。场景保留修复后的
Q1 MJCF、自碰撞、PD 和动作尺度，按 HumanoidSoccer 的 MuJoCo Q1
设置追加球体。参考轨迹和落球点分别来自 HumanoidSoccer 的
13 条 PAiD 和 4 条 CMU Q1 动作。

## 评估

从 BFM-Zero 根目录执行。可用 `--soccer`、`--export`、`--scene`
显式指定输入。CUDA 的运行库设置沿用
[Q1 转向评估](../q1_bfm_zero_steer/README.md)。CPU 可使用 `--device cpu-batch`。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=disable \
  .venv/bin/python -m experiments.q1_bfm_zero_soccer.evaluate --device cuda

.venv/bin/python -m experiments.q1_bfm_zero_soccer.report outputs/q1_bfm_zero_soccer/<run-id>
```

- `sequence_3` 使用随时间更新的参考 latent，前视 3 帧，折扣 0.8。
  `sequence_10` 以相同方式前视 10 帧。
- `strike_mean` 在参考击球前 0.20 秒至后 0.16 秒求固定 latent。
  `replay_reward` 用目标摆腿脚的相对位置与速度、支撑脚高度、骨盆高度
  和躯干竖直程度，对已导出的训练 replay 后继状态加权。
- `stand` 提供被动碰球对照。每组使用配对的 reset，保存每个回合的接触信息。
- `static_full` 从参考首帧开始，`static_pre` 和 `static_late` 分别从
  预计击球前 0.8 秒和 0.24 秒开始。每次 reset 包含参考根部和关节速度。
- `static_offset` 和 `rolling` 缩小 HumanoidSoccer 的完整 DR 范围，
  用固定目标点和受控的到达位置偏移。来球从 reset 起连续模拟自由滚动，
  以参考击球时间和到达位置反推初始位置。
- `aligned_pre` 和 `aligned_late` 依据参考姿态及当前鞋部碰撞体调整静止球放置。
  在旧球位附近选最接近、指定摆腿脚首次触球、其他部位仍有净空的候选点。
  记录所有可用和不可用的参考，球位选择只使用参考运动学。

第一组带力球体接触须来自指定脚。定向击球还要求 0.12 秒内出球沿目标方向分量
大于 0.2 m/s、前向速度增量至少 0.2 m/s、方向误差不超过 45 度。另记击球后
0.6 秒内的平衡、实际通过 1 米宽目标门线和整个回合的跌倒情况。
含初始机器人和球穿插的回合在表中单列。参考几何可达性由击球窗口内鞋部
碰撞体到球面的距离计算。评估记录只使用冻结模型推断和物理仿真。

结果保存于 `outputs/q1_bfm_zero_soccer/<run-id>/`。
`metrics/episodes.csv` 记录逐回合结果，`metrics/rollouts.npz` 保存
关节姿态、球轨迹及足部负载。

## Viser 回放

从 BFM-Zero 根目录启动。使用已安装 `mujoco`、`mjviser` 和 `viser`
的 HumanoidPlayground 环境。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=disable \
  /pfs/pfs-oHNwH0/zhangyu/code/HumanoidPlayground/.venv/bin/python -u \
  -m experiments.q1_bfm_zero_soccer.viewer \
  outputs/q1_bfm_zero_soccer/20261208T131149Z_seed68821_6ccf4894 \
  --direction-replay outputs/_analysis/20261208T132731Z_q1_bfm_direction_replay_4d3803ca \
  --host 127.0.0.1 --port 8200
```

`Controls → Replay → 对照` 默认并排播放首次由左脚、右脚触球并过门线的
两个回合。还可比较同为预计击球前 0.24 秒接管的左右脚回合，或者同一右脚
以 −30° 和 +30° 为目标的回合。时间轴以各回合首次触球最近的控制帧为零点，
按 20 ms 逐帧查看原始记录。所有模式均为冻结策略物理评估的只读回放。

`Controls → Playback` 提供播放、暂停、逐帧和倍率。
`Controls → Camera` 可切换单侧、双侧和视角。
`Visualization → Shot Overlays` 可开关金色目标、绿色实测出球与球路，
以及记录的首次触球脚标记。出球方向取首次触球后约 0.10 秒的球速度。
