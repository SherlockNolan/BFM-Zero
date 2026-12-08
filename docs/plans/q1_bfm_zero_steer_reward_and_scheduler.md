# Q1 BFM-Zero Steering 奖励与调度实验计划

冻结 512,528 次更新的 Q1 BFM-Zero actor，比较 reward 推断、latent 调度和推断样本对跟踪的影响。任务指令为目标速度、世界系行进方向 `target_dir` 和独立的身体朝向 `face_dir`。评估沿用平地 MuJoCo 和 50 Hz 控制，分别看稳定跟踪、指令切换和高速能力。

## 已有基线

- `calibrated_mix` 作为纯行进基线。上一轮固定指令和变指令的 pelvis 二维速度 RMSE 分别为 0.501 和 0.545 m/s。纵向积分反馈使开发集综合损失从 0.402 升到 0.494。 [行进评估](../../outputs/_analysis/20261208T103948Z_q1_bfm_zero_steer_shaping_8a852e5b/report.md)
- `turn_delta` 作为双方向闭环基线，保留直接查速度与 yaw rate 表的 `joint_yaw_rate` 对照。双方向留出集上，`turn_delta` 将固定指令的朝向 MAE 从 90.0° 降到 38.3°，同时达标帧占比从 5.5% 升到 23.2%，二维速度 RMSE 从 0.468 升到 0.528 m/s。朝向与行进方向平行、相差 90°、相差 180° 时，同时达标分别为 50.2%、19.0%、8.2%。 [双方向评估](../../outputs/_analysis/20261208T105530Z_q1_bfm_zero_steer_face/report.md) · [现有控制器](../../experiments/q1_bfm_zero_steer/face_control.py)
- 当前推断包的 40,960 条后继样本中，pelvis 平面速度达到 2 m/s 的有 18 条，达到 2.5 m/s 的有 0 条，最大值为 2.41 m/s。`calibrated_mix` 的查表上限为 2.5 m/s，3、4、5 m/s 直行指令的实测平均速度均约为 2.13 m/s。冻结 actor 的高速能力需要用覆盖更广的候选复测。 [推断样本](../../artifacts/exports/20261208T100715Z_q1_steer_inputs_7bc1d31c/q1_latest/successor_states.npz) · [调度配置](../../artifacts/exports/20261208T103948Z_q1_bfm_zero_steer_shaping_8a852e5b/calibrated_mix_schedule.json)

## Reward 对照

| 对照 | 方案 |
| --- | --- |
| 速度信号 | 用同一批样本和同一调度器对比原 Tutorial 的 torso 子树质心速度与 pelvis 平面速度。评估统一用 pelvis 平面速度。 |
| 速度误差 | 沿 `target_dir` 计算纵向误差 $e_\parallel=v_\parallel-v^*$，沿正交方向计算横向误差 $e_\perp=v_\perp$。对比联合高斯、两项分别打分再加权求和，以及在大误差段改用 Huber 损失。扫横向权重和速度容差，分开汇报低速与高速表现。 |
| 推进门 | 对正速度指令比较原速度项与软推进门 $g=\operatorname{clip}(v_\parallel/\max(0.11,0.45v^*),0,1)$。零速度使用平移抑制项，并保留跟踪非零转速的能力。 |
| 速度与转速组合 | 对比 $R_{\rm up}\,g\,R_v R_\omega$ 和 $R_{\rm up}\,g\,[aR_v+(1-a)R_\omega]$，其中 $R_\omega$ 由实际 yaw rate 与期望 yaw rate 的偏差给分。加法初筛取 $a=0.5,0.7$，另保留纯速度对照。分别记录低推进、漂移和朝向误差，检查加权项之间的取舍。 |

联合高斯的速度项可取 $R_v=\exp[-\tfrac12((e_\parallel/\sigma_\parallel)^2+(e_\perp/\sigma_\perp)^2)]$，站姿项沿用骨盆高度和躯干直立度。HOMIE 分开计算 x、y 和 yaw rate 追踪。GPC 和 SMP 的 Steering 任务项分别以 70/30 和 50/50 组合行进与身体朝向分数，可作为权重起点。这里的 yaw rate 打分用于状态级 latent 推断，闭环评估直接测身体朝向角误差。 [HOMIE 附录 A](https://arxiv.org/html/2502.13013v1) · [GPC 附录 D.1](https://arxiv.org/html/2606.29148v1) · [SMP 附录 D.2](https://arxiv.org/html/2512.03028v3)

Reward 初筛固定逆温度 $\beta=10$，以 $w_i=r_i e^{\beta r_i}$ 加权后继状态的 backward embedding，再投影到范数 16。确定候选后可单独比较 $\beta\in\{0,3,10,20\}$，记录各指令下的有效样本数 $(\sum_i w_i)^2/\sum_i w_i^2$。 [当前聚合实现](../../experiments/q1_bfm_zero_steer/shaped_reward.py) · [BFM-Zero §2.2](https://arxiv.org/html/2511.04131v2)

## Pelvis 状态反馈与调度

- 用实测 pelvis yaw 把世界系速度指令转换到当前局部系。朝向闭环使用 $\omega^*=\operatorname{clip}(k_\psi\,\operatorname{wrap}(\psi^*-\psi),-\omega_{\max},\omega_{\max})$，比较联合 latent 表与 `turn_delta` 的旋转增量。零平移时用相同朝向环生成原地转向指令。 [Isaac Lab 朝向命令实现](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab/isaaclab/envs/mdp/commands/velocity_command.py) · [Q1 转速 latent 实现](../../experiments/q1_bfm_zero_steer/face_control.py)
- 固定 latent 表，比较现有速度大小与方向分别限幅、对二维速度向量做加速度限幅、以及向量限幅加上 pelvis 速度反馈。反馈使用滤波后的 pelvis 平面速度和限幅比例补偿，并分开检查纵向补速和横向纠偏。误差和响应时间始终用原始外部指令计算。
- 在同一批切换初态上比较 latent 滤波和目标向量限幅的影响，记录响应时间、超调和滑移。保留现有滤波参数作为对照。

## SMP 风格分可选

**主实验默认按任务指标筛 latent，SMP 权重为 0。** 选型指标包括速度、行进角、身体朝向、响应时间和稳定性。

- **只记录风格分。** 对同一批候选的连续 10 帧 rollout 窗口，用已核对的 Q1 Steering diffusion prior 打分，保留风格分与有效窗口覆盖率。将风格分与同指令下的步态回放一起检查。
- **可选重排。** 在每个速度、行进方向和身体朝向组合内，仅对跟踪、推进和跌倒表现相近的候选用风格分重排。比较同一批候选下的任务指标选优和 SMP 重排，检查最终留出集与回放是否有可复现收益。上一轮整套调度比较只有一个方案通过风格排序门槛，当前证据不足以确认提分。
- **可选 replay 加权。** 只有取得按环境和回合对齐的连续帧时，才考虑把窗口分数作为后继状态的额外权重。对照使用相同 replay 和聚合温度，保留 SMP 权重为 0 的基线。 [已有风格记录](../../outputs/_analysis/20261208T103948Z_q1_bfm_zero_steer_shaping_8a852e5b/style.json) · [SMP 官方实现](https://github.com/xbpeng/MimicKit)

## 高速验证

1. 从现有 Q1 跑步策略的 rollout、Q1 重定向动作和原 replay 中统计速度、行进角与 yaw rate 覆盖。按来源单独生成候选，再比较混合来源，使用相同 Q1 backward encoder 和冻结 actor。
2. 先测同向直线 2.5、3、4、5 m/s，再扩到侧向、倒走和转弯。按指令报告可持续的实际速度、沿目标推进、稳定性和查表饱和情况。
3. 高速样本的加权推断达不到预期时，从最快且稳定的候选出发做 CEM latent 搜索，并用独立初态复核。BFM-Zero 的实验显示，专家动作和自采 replay 对常规行进与旋转提供不同的样本覆盖。 [BFM-Zero §3.3 与附录 F.1](https://arxiv.org/html/2511.04131v2)

## 评估和选型

- **固定指令。** 沿用双方向评估，按速度与 `target_dir`、`face_dir` 的夹角展开结果，比较同向、侧移和倒走。报告二维速度 RMSE、行进角 MAE 及统计覆盖率、朝向 MAE、低推进占比、跌倒率和两条指令同时达标的帧比例。
- **指令切换。** 测起步、制动、只变行进方向、只变身体朝向和同时切换。统计切换后首次同时达标并持续 0.2 s 的时间，记录超调和失败率。完整计入切换后的前 0.4 s，稳态指标继续沿用既有窗口便于比较。
- **原地转向。** 从相同初态测不同朝向跳变，报告朝向误差、达标时间和平移漂移。
- **选择顺序。** 配对相同初态和外部指令，先做 reward 对照，再固定候选比较调度，用开发集选择并用独立留出集复核。在跌倒率相近的候选间，优先比较双方向同时达标率、切换响应和速度误差，再检查可选的风格对照。记录 actor、样本来源、seed、reward 参数、聚合温度和调度配置，便于按结果复跑。 [现有双方向评估入口](../../experiments/q1_bfm_zero_steer/face_evaluate.py)
