"""Score average travel and inspect gait timing from recorded physical rollouts."""

import numpy as np

from .references import yaw_quaternion


WARMUP_S = 2.0
CONTACT_LOAD = 0.05
CONTACT_DWELL_S = .04


def contiguous(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def posture_features(qpos):
    hip = qpos[:, [7, 13]]
    knee = qpos[:, [10, 16]]
    shoulder = qpos[:, [21, 25]]

    def range_deg(value):
        limits = np.percentile(value, (5, 95), axis=0)
        return float(np.rad2deg((limits[1] - limits[0]).mean()))

    correlations = []
    for limb in range(2):
        h, a = hip[:, limb], shoulder[:, limb]
        correlations.append(np.corrcoef(h, a)[0, 1] if min(h.std(), a.std()) > .02 else 0.)
    return dict(hip_rom_deg=range_deg(hip), knee_rom_deg=range_deg(knee), shoulder_rom_deg=range_deg(shoulder),
                same_side_arm_leg_corr=float(np.mean(correlations)),
                pelvis_height_range_cm=float(100*np.diff(np.percentile(qpos[:, 2], [5, 95]))[0]))


def reference_features(clip):
    values = posture_features(clip.qpos)
    values["cadence_hz"] = 2 / clip.cycle_seconds
    values["advance_per_step_m"] = float(clip.cycle_displacement[0] / 2)
    return values


def gait_distance(measured, reference):
    if measured["cadence_hz"] <= 0:
        return 10.0
    keys = ("cadence_hz", "advance_per_step_m", "hip_rom_deg", "knee_rom_deg", "shoulder_rom_deg")
    floors = (.1, .03, 5., 5., 5.)
    log_error = [
        np.log((max(0., measured[key]) + floor) / (max(0., reference[key]) + floor))
        for key, floor in zip(keys, floors, strict=True)
    ]
    corr = measured["same_side_arm_leg_corr"] - reference["same_side_arm_leg_corr"]
    return float(np.sqrt(np.average(np.square(log_error), weights=[2., 2., 1., 1., .65])) + .18*abs(corr))


def foot_strikes(contact, physics_dt):
    dwell = round(CONTACT_DWELL_S / physics_dt)
    strikes = []
    for foot in contact.T:
        steps = []
        for start, end in contiguous(foot):
            if start >= dwell and not foot[start-dwell:start].any() and end-start >= dwell:
                if not steps or (start - steps[-1]) * physics_dt >= .14:
                    steps.append(start)
        strikes.append(np.array(steps, dtype=int))
    return strikes


def gait_metrics(trace, dt, physics_dt, target):
    qpos, qvel, loads = trace["qpos"], trace["qvel"], trace["loads"]
    remaining = len(qpos) - 1
    start = min(remaining - 1, round(WARMUP_S / dt))
    p = qpos[start:]
    v = qvel[start:]
    duration = (len(p) - 1)*dt
    forward = float((p[-1, 0] - p[0, 0]) / duration)
    sideways = float((p[-1, 1] - p[0, 1]) / duration)
    heading = np.abs(np.rad2deg(yaw_quaternion(p[:, 3:7])))
    stride_samples = trace["substeps"]
    valid_loads = loads[start*stride_samples:]
    contact = valid_loads[:, :2] >= CONTACT_LOAD
    flight = (valid_loads < .02).all(axis=1)
    strikes = foot_strikes(contact, physics_dt)
    stance_duration = len(contact)*physics_dt
    cadence = sum(len(foot) for foot in strikes) / stance_duration
    phase_speed = []
    for left, right in (strikes, strikes[::-1]):
        for lo, hi in zip(left, left[1:]):
            lo_q, hi_q = start + lo//stride_samples, start + hi//stride_samples
            if hi_q > lo_q and ((lo < right) & (right < hi)).any() and .18 <= (hi_q-lo_q)*dt <= 1.25:
                phase_speed.append((qpos[hi_q, 0]-qpos[lo_q, 0])/((hi_q-lo_q)*dt))
    width = round(2/dt)
    segment = [(p[i + width, 0] - p[i, 0])/2 for i in range(0, len(p)-width, width)]
    durations = np.diff(contiguous(flight), axis=1).ravel()*physics_dt
    durations = durations[durations >= .025]
    stance_speed = trace["foot_speed"][start:]
    foot_on = contact.reshape(-1, stride_samples, 2).mean(axis=1) >= .5
    stance = stance_speed[foot_on]
    fwd_percentiles = np.percentile(v[:, 0], (10, 90))
    return dict(
        survived=not trace["fell"], horizon_s=remaining*dt, along_m_s=forward, cross_m_s=sideways,
        avg_speed_error_m_s=abs(forward - target), world_face_mae_deg=float(heading.mean()),
        min_2s_along_m_s=float(min(segment or [forward])), max_2s_along_m_s=float(max(segment or [forward])),
        stride_avg_speed_std_m_s=float(np.std(phase_speed)) if phase_speed else None,
        stride_avg_speed_m_s=float(np.mean(phase_speed)) if phase_speed else None, stride_count=len(phase_speed),
        speed_p10_m_s=float(fwd_percentiles[0]), speed_p90_m_s=float(fwd_percentiles[1]),
        cadence_hz=float(cadence), advance_per_step_m=forward/cadence if cadence else 0.0,
        flight_fraction=float(durations.sum()/stance_duration), double_support_fraction=float(contact.all(axis=1).mean()),
        left_support_fraction=float(contact[:, 0].mean()), right_support_fraction=float(contact[:, 1].mean()),
        loaded_ankle_speed_m_s=float(stance.mean()) if len(stance) else None,
        **posture_features(p),
    )


def aggregate(rows):
    values = {"episodes": len(rows), "survived": sum(r["survived"] for r in rows)}
    for key in rows[0]:
        if key == "survived":
            continue
        present = [float(row[key]) for row in rows if row[key] is not None]
        values[key] = float(np.mean(present)) if present else None
    return values


def feasible(metrics, target, tolerance):
    return (
        metrics["survived"] == metrics["episodes"]
        and abs(metrics["along_m_s"] - target) <= tolerance
        and abs(metrics["cross_m_s"]) <= .25
        and metrics["world_face_mae_deg"] <= 30
        and metrics["min_2s_along_m_s"] >= target - .38
        and metrics["max_2s_along_m_s"] <= target + .38
    )
