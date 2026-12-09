# 官方 G1 BFM-Zero 踢球评估

使用官方 G1 29 DoF ONNX actor、配套 backward model、部署控制配置和 MuJoCo
场景。动作来自 HumanoidSoccer 的 10 条标准和 3 条风格化 PAiD 原生 G1 参考。
保留原生关节角，将整个场景（轨迹、球和目标）统一旋转 90°，使原任务的 −Y
射门方向对应本评估的 +X。

球半径 0.11 m、质量 0.4 kg，与 Q1 评估一致。静止球使用参考几何对齐，
门线为 X = 5 m、宽 1 m。比较参考开头、预计击球前 0.8 秒和 0.24 秒接管。
最后一组同时比较 3 帧前视、官方 8 帧均值、参考击球窗的固定 latent、
replay reward 推断及站立 latent。当球位在 reset 时与机器人穿插，该回合在
统计中单列。所有结果使用冻结权重。

## 运行

从 BFM-Zero 根目录执行。首次准备官方输入可使用
[G1 起身实验的官方输入准备命令](../g1_bfm_zero_getup/README.md)。

```bash
g1_soccer_cuda_libs=(/pfs/pfs-oHNwH0/zhangyu/code/HumanoidPlayground/.venv/lib/python3.10/site-packages/nvidia/*/lib)
g1_soccer_cuda_path=$(IFS=:; printf '%s' "${g1_soccer_cuda_libs[*]}")
export LD_LIBRARY_PATH="$g1_soccer_cuda_path${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=disable
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
.venv/bin/python -m experiments.g1_bfm_zero_soccer.evaluate --device cuda
```

输出在 `outputs/g1_bfm_zero_soccer/<run-id>/`。 `metrics/episodes.csv`
记录首次接触部位、出球、门线和跌倒结果。 `metrics/summary.json` 按接管
时刻、latent 和脚别汇总。 `metrics/rollouts.npz` 保留 50 Hz 的 MuJoCo
姿态、球运动、足端位置和载荷。

## Viser

```bash
MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /pfs/pfs-oHNwH0/zhangyu/code/HumanoidPlayground/.venv/bin/python \
  -m experiments.g1_bfm_zero_soccer.viewer \
  outputs/g1_bfm_zero_soccer/<run-id> --port 8204
```

`Controls → Replay` 切换左右脚代表回合、不同接管时刻和同初态的站立对照。
回放以首次真实触球为零点。未触球的回合按参考击球时刻对齐，若提前结束则用
最后记录帧。 `Controls → Playback` 在同一时间轴播放或以 20 ms 逐帧查看。
`Controls → Camera` 可切换单栏和观察视角。 `Controls → Status` 显示实际
回放所用的发布版本、回合编号和出球数据。

`Visualization → Shot Overlays` 可开关金色目标方向、绿色实际出球方向、
录制球路及实测触球脚标记。Viser 只读物理回放，无需 GPU。
