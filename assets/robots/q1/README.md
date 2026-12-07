# Q1 assets for the official BFM-Zero pipeline

`q1_bfm_zero_fk.xml` supplies the articulated kinematic tree to HumanoidVerse's native motion loader. Its 22 hinge axes and link frames come from the Q1 GMR retargeting model, `smp/assets/robots/q1/q1_contact_v2.xml`. The root pose comes from each expert frame. The native `extend_config` reconstructs the fixed head from its torso attachment at 0.2625 m. Expert `pose_aa` arrays therefore contain 23 physical body frames before extension.

The Isaac simulation uses the separate converted Q1 USD. Point `robot.asset.usd_file` at that USD and keep its relative `configuration/` references available. The previously validated Mole asset is `/data/zhangyu/code/RoboCup/HumanoidSoccer/artifacts/q1/usd/q1.usd`.

The Q1 Hydra configuration sets joint names and limits, nominal pose, PD gains, actuator limits, foot and contact links, and the matching motion skeleton. FB-CPR-Aux uses its original action normalization and targets the Q1 joints through the configured PD controller.
