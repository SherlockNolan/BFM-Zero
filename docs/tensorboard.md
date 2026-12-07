# Q1 原版 BFM-Zero 的训练监控

Q1 入口把事件写到 `<run>/tensorboard/`，用 `<run>/metrics/scalars.jsonl` 保留同一批标量。官方的 learner 更新均值和逐动作评估仍以 CSV 写入 `<run>/metrics/`。运行 `uv run tensorboard --logdir outputs/q1_bfm_zero` 可以查看该实验的多次训练。

所有标量横轴统一为**累计真实环境转移数**。一次有 (N) 个并行环境的仿真调用计入 (N) 步，评估不增加训练步数。训练标量在原 trainer 的日志周期和最后一个有数据的窗口写出，评估在完成时写出。GPU 上的 rollout 值每个窗口聚合后传回主机，TensorBoard 由 rank 0 写入。非有限值会打印告警并跳过，窗口内没有完成 episode 时暂不写入 episode 标量。

| 分类 | Tag 与口径 |
| --- | --- |
| `Train/` | `mean_reward` 是窗口内完成的 episode 的环境累计奖励均值，`mean_episode_length` 是其平均控制步数。环境奖励用于监控，在本任务中主要由物理惩罚构成。FB-CPR-Aux 使用自身的 (F/B)、判别和辅助价值目标。 |
| `Loss/` | `forward_backward_loss`、`orthogonality_loss`、`discriminator_loss`、`discriminator_expert_loss`、`discriminator_replay_loss`、`discriminator_gradient_penalty`、`policy_loss`、`discriminator_critic_loss`、`aux_critic_loss` 是官方 learner 返回值在日志窗口内按更新次数取均值。 |
| `Policy/` | `action_norm_mean` 是实际裁剪后、控制延迟前的动作向量 L2 范数，对窗口内全部环境步取均值。`action_saturation_rate` 是同一动作中达到裁剪上下限的元素占比。热身的随机动作计入这些采样统计。 |
| `Episode/termination/` | `timeout_rate` 和 `terminated_rate` 以窗口内真实完成的 episode 为分母，沿用环境的 timeout 分类。评估引发的共享环境重置会丢弃未完成的 episode 统计。 |
| `Reward/` | `total_step_mean` 与 `step/<component>_mean` 来自环境实际每步返回值及其加权分项，分母为当窗的环境步数。`episode/<component>_sum` 是该分项在完成 episode 中的累计值再取均值。环境终止项或正奖励裁剪只在对应功能开启时出现。 |
| `Reward/replay/` | `discriminator_step_mean` 与 `normalized_aux_step_mean` 是 learner 在 replay 中报告的判别奖励均值和归一化后的辅助奖励均值。`<component>_weighted_step_mean` 用该项 replay 原始均值乘官方辅助权重，在归一化之前计算。 |
| `Metrics/Task/tracking/` | 官方 evaluator 的 `emd`、`proximity`、`distance` 及 `obs_state_*` 与关节角误差指标。关节角、角速度、角加速度 L2 的单位分别是 rad、rad/s、rad/s²，按时间再按动作取均值。`_std` 是跨动作标准差。 |
| `Rollout/` | `replay_size` 为在线 buffer 内的真实环境转移条数。`fb_value_mean`、`discriminator_value_mean`、`aux_value_mean` 来自 actor 更新使用的 replay batch。 |
| `Perf/` | `learner_updates` 是累计 learner 更新数，续训从来源 checkpoint 的计数开始。`log_window_time`、`collection_time`、`learning_time` 为窗口内墙钟秒数，采集包含策略推理、仿真和写 replay。`total_fps` 是环境步数除以整个窗口耗时，`env_steps_per_second` 仅除以采集耗时。计时沿用运行中的同步行为。 |

旧的训练日志把 `fb_loss`、`actor_loss`、`critic_loss` 等 learner 字段直接打印和落 CSV，评估汇总供 W&B 使用。Q1 TensorBoard 将它们映射到上面的命名空间。对 checkpoint 和进度用实际计数，训练与评估共用同一横轴。当前 evaluator 提供跟踪误差和 proximity，图中记录这些原生指标。

`tests/test_monitoring.py` 读取写出的事件文件和 JSONL，校验跨窗口累计奖励、评估重置、非有限值处理和环境步数对齐。
