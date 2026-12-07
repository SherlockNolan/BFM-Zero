# Q1 LAFAN1 expert data

The Q1 experiment uses the existing GMR v3 full-sequence Q1 retargets of the 40 LAFAN1 motions listed in the official release's `humanoidverse/data/lafan_29dof.pkl`. All source lengths match the release. The converter uses the Q1 robot's physical-body order from `assets/robots/q1/q1_bfm_zero_fk.xml` and aligns the 22 joint angles by name. It writes the axis-angle pose, XYZW root rotation, root translation, and 30 Hz source rate expected by the native motion loader.

| File | Coverage |
| --- | --- |
| `lafan_q1_10s-clipped.pkl` | 862 training clips, 258,600 frames at 30 Hz. IDs and frame ranges match the official G1 `lafan_29dof_10s-clipped.pkl` exactly. |
| `lafan_q1.pkl` | 40 full source motions, 264,705 frames at 30 Hz. |
| `manifest.json` | Source GMR and BVH fingerprints, skeleton and reference fingerprints, per-clip source bounds, and output checksums. |

The training file contains complete nonoverlapping 300-frame windows. End remainders are omitted as in the official training pack. Online training evaluations used for sampling priority run on the training clips. The full-sequence file provides the same source motions at their original lengths for separate tracking checks.

The retargeting manifest marks 22 of the 40 source sequences for kinematic review. It reports two relaxed foot-contact frames and 2,482 frames with non-foot contact mismatch across the full sequences. The converter retains the released frame boundaries and records these motion-level annotations without further quality filtering.

## Prepare the bundle

Use the original BFM-Zero G1 files materialized under `humanoidverse/data/` and the existing GMR v3 Q1 full `pkl/` directory. Set `LAFAN1_Q1_RETARGETS` to that `pkl/` directory and `LAFAN1_Q1_BUNDLE` to a new directory in shared dataset storage.

```bash
.venv/bin/python scripts/prepare_q1_expert.py \
  --q1-motions "$LAFAN1_Q1_RETARGETS" \
  --output-dir "$LAFAN1_Q1_BUNDLE"
mkdir -p datasets
ln -s "$LAFAN1_Q1_BUNDLE" datasets/lafan1-q1
```

For the staged bundle on Mole, use `/data/zhangyu/DATASET/lafan1/q1_bfm_zero_v3` as the symlink target. Pass `datasets/lafan1-q1/lafan_q1_10s-clipped.pkl` as the experiment's `--motion-file`.

## Optional BONES-SEED mixture

The mixed experiment appends Q1 motions from the existing all-frame-QC BONES-SEED packs prepared for `supermimic_q1`. Their retarget model checksum matches `q1_contact_v2.xml` from SMP. The converter uses only the packed pelvis world translation, WXYZ root orientation and 22 hinge angles. It samples original trajectories at 30 Hz using linear interpolation for positions and hinge angles and quaternion SLERP for orientation. Joint names are aligned with the same Q1 FK tree as in the LAFAN1 baseline.

The default seed selects one window per original/mirror source family. Each window contains 156 to 300 frames at 30 Hz, enough for the native 250-step expert-conditioned rollout at 50 Hz. The frame budget matches the LAFAN1 training duration. The existing BONES-SEED training and validation packs retain their original split and quality exclusions. The converter checks that mirror families are disjoint and excludes any training source with the same content hash as a validation source. Each output manifest records the source and retarget fingerprint, crop offset, budget, seed, and output checksums.

| File | Q1 clips | Frames at 30 Hz | Duration |
| --- | ---: | ---: | ---: |
| `lafan1_bones_train.pkl` | 1,954 (862 LAFAN1 + 1,092 BONES-SEED) | 517,200 | 4.79 h |
| `bones_validation.pkl` | 76 BONES-SEED | 18,000 | 10 min |

The training mix is 50/50 by source frames, about 44/56 by clip count. Native evaluation and motion-priority updates during training still use the training file. The BONES-SEED validation file is for separate held-out evaluation.

```bash
.venv/bin/python scripts/prepare_q1_lafan_bones.py \
  --bones-training "$BONES_Q1_PACKS/packed_train" \
  --bones-validation "$BONES_Q1_PACKS/packed_validation" \
  --output-dir "$LAFAN_BONES_Q1_BUNDLE"
ln -s "$LAFAN_BONES_Q1_BUNDLE" datasets/lafan1-bones-q1
```

Set `BONES_Q1_PACKS` and `LAFAN_BONES_Q1_BUNDLE` before running preparation. On Mole, the sources are under `/data/zhangyu/DATASET/bones-seed/q1_supermimic_fsq`. The staged bundle is `/data/zhangyu/DATASET/lafan1/q1_bfm_zero_lafan_bones_v1` and can be passed as `--motion-file datasets/lafan1-bones-q1/lafan1_bones_train.pkl`.
