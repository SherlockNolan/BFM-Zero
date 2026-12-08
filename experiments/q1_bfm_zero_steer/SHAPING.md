# Q1 Steer 的 reward 和 latent 调度

本实验固定 Q1 BFM-Zero 512,528 updates actor，在相同的 40,960 个后继状态上生成速度与骨盆相对方向的 latent 表。控制目标为固定世界系方向，方向命令可在回合中更新。推理使用 50 Hz 控制步，物理为 200 Hz。

七个候选包括原 Tutorial、原速度向量、加正向推进门控的 Tutorial、两组沿目标与横向速度带宽、速度乘方向以及带单帧髋关节反相和躯干稳定性代理的速度奖励。真正的 Q1 SMP 分数在连续 10 帧的闭环轨迹上计算，并结合原始指令的推进和速度误差门控。

## 选择与复跑

1. 使用 `study --phase screen` 在同一批 reset seed 上比较固定 latent 表，构建仅用固定奖励或允许跨奖励选择的速度标定表。
2. 使用 `study --phase validate` 在独立初态上比较原始插值、平滑查表、速度混合、标定调度和有界速度反馈。
3. 使用 `style_select` 在跟踪质量接近的候选之间检查真实 SMP 风格项，确定名称后传给 `study --phase holdout --winner NAME`。留出结果用于复核已选组合。

`screen`、`validate`、`holdout` 共用 `--output`、`--scene`、`--export` 和 `--device cuda`。从本仓库根目录用 `.venv/bin/python -m experiments.q1_bfm_zero_steer.study` 运行，CUDA 环境见 [基础评估命令](README.md)。风格评分运行时使用 SMP 项目的 Python 环境。

每段的损失为二维速度 RMSE 除以 `0.4+目标速度`，加上 `0.35×低推进占比` 和 `0.9×跌倒标记`。正速度指令下，沿目标方向的速度小于一半目标值计作低推进。固定与变化指令的权重分别为 0.55 和 0.45。

部署时把导出的名义速度和 latent 表加载到 `SteeringLatents`，使用 `Schedule` 的参数为每个回合生成独立控制器。每个 20 ms 的控制步传入目标速度、世界系目标方位、骨盆 yaw 和沿目标方向的实测速度。角度单位为度。调度器返回的一条 256 维 latent 可送入现有 Q1 actor。

发布包包含与 actor 哈希绑定的 `manifest.json`、速度 latent 表以及调度配置。可使用 `study --phase probe --schedule-directory BUNDLE --speed 1.5 --direction 90` 回放四个重置初态。该命令另需传入同样的 `--export`、`--scene` 和新的 `--output`。方向参数是相对重置朝向的世界系目标偏角，回合开始后目标在世界系保持固定。
