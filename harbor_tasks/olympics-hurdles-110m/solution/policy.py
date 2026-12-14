"""110m hurdles controller with phased takeoff, lead-leg extension and trailing-leg tuck."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper

_L_THIGH = 0.336
_L_SHIN = 0.300

_RUN_UP: dict[str, float] = {
    "z_stand": 0.5750551047413449,
    "z_run": 0.564,
    "ramp_s": 0.7800374814181938,
    "freq_start": 2.5589889928769,
    "freq": 2.8071366181028807,
    "vx_des": 3.403932997407133,
    "pitch_des": 0.12822438963020555,
    "lift": 0.14316048399037135,
    "push_z": 0.02926706227875419,
    "k_rx": 0.15,
    "k_vx": 0.045034602773449735,
    "k_p_td": 0.20079323118761286,
    "k_d_td": 0.014074092509877227,
    "x_td_bias": -0.021271324875634767,
    "rear_k": 0.2,
    "x_push": 0.18,
    "k_ry": 0.3685981947954685,
    "k_vy": 0.0426486229172841,
    "k_r_td": 0.026528059444803336,
    "sw_width": 0.016856894446988617,
    "sw_p_comp": 0.5,
    "ank_dorsi": 0.04,
    "ank_push": 0.15356326963929726,
    "ank_bias": -0.0300910695905223,
    "k_ap": 0.11811319971752887,
    "k_p_st": 0.22110289536703256,
    "k_d_st": 0.04654238195453736,
    "sway": 0.046076355095367304,
    "k_r_st": 0.1613522287388119,
    "k_dr_st": 0.03408944514838114,
    "ar_ratio": 0.4742896119093486,
    "k_y_vy": 0.2787947014562494,
    "k_y_yaw": 0.7595305170937882,
    "k_vy_yaw": 0.06080632657018851,
    "k_yaw": 0.29434693629199415,
    "k_wz": 0.006600757064230616,
    "waist_p": 0.11026326887838275,
    "k_wr": 0.0,
    "waist_yaw_amp": -0.141789457445993,
    "arm_amp": 0.4,
    "arm_bias": 0.2254697218346776,
    "elbow_bend": 1.0273153490560503,
    "k_plock": 0.75,
    "d_to": 0.405,
    "ph_tgt": 0.16,
    "df_max": 0.29,
}


# The run-up starts from rest. Between barriers the runner needs shorter
# steps to recover balance after a late takeoff, or a stronger push-off
# when the lead leg has the whole swing available.
_REALIGN = {
    **_RUN_UP,
    "vx_des": 3.15215,
    "x_push": 0.17583,
    "z_run": 0.56288,
    "freq": 2.86704,
    "k_plock": 0.0,
    "k_vy": 0.04372,
    "k_ry": 0.36717,
    "k_p_td": 0.16953,
    "k_p_st": 0.21907,
    "k_d_td": 0.01375,
    "k_d_st": 0.04685,
    "k_r_st": 0.13944,
    "k_dr_st": 0.0353,
    "k_yaw": 0.29273,
    "sw_width": 0.02486,
    "ank_push": 0.147,
    "k_rx": 0.15028,
    "k_vx": 0.05349,
    "waist_p": 0.10971,
}

# Once the runner has settled into the lane, increase the lateral velocity
# correction to damp the side-to-side motion from successive impacts.
_CRUISE = {
    **_REALIGN,
    "vx_des": 3.22026,
    "x_push": 0.1735,
    "z_run": 0.56125,
    "freq": 2.86279,
    "k_vy": 0.04669,
    "k_ry": 0.3672,
    "k_p_td": 0.17776,
    "k_p_st": 0.21472,
    "k_d_td": 0.01392,
    "k_d_st": 0.04656,
    "k_r_st": 0.13904,
    "k_dr_st": 0.03556,
    "k_yaw": 0.28992,
    "sw_width": 0.02375,
    "ank_push": 0.16091,
    "k_rx": 0.1516,
    "k_vx": 0.05239,
    "waist_p": 0.10618,
}

_STRIDE = {
    **_RUN_UP,
    "vx_des": 3.46281,
    "x_push": 0.195,
    "z_run": 0.56178,
    "freq": 2.74284,
    "k_plock": 0.72058,
    "ph_tgt": 0.05727,
    "k_vy": 0.0246,
    "k_ry": 0.42376,
    "k_p_td": 0.21736,
    "k_p_st": 0.19638,
    "k_d_td": 0.01532,
    "k_d_st": 0.04754,
    "k_r_st": 0.11255,
    "k_dr_st": 0.02934,
    "k_yaw": 0.25577,
    "sw_width": 0.0036,
    "ank_push": 0.18701,
    "k_rx": 0.13626,
    "k_vx": 0.04723,
    "waist_p": 0.13605,
}

# Keep touchdown placement conservative when the torso is still upright
# at landing. Accelerating in that posture can pitch the runner backwards.
_SOFT_LANDING = {
    **_RUN_UP,
    "vx_des": 3.24604,
    "x_push": 0.18033,
    "z_run": 0.55903,
    "freq": 2.79435,
    "k_plock": 0.94592,
    "ph_tgt": 0.19275,
    "k_vy": 0.03605,
    "k_ry": 0.36156,
    "k_p_td": 0.22049,
    "k_p_st": 0.16589,
    "k_d_td": 0.01773,
    "k_d_st": 0.0516,
    "k_r_st": 0.13204,
    "k_dr_st": 0.03841,
    "k_yaw": 0.28606,
    "sw_width": 0.02222,
    "ank_push": 0.12274,
    "k_rx": 0.16992,
    "k_vx": 0.03851,
    "waist_p": 0.11366,
}

_RECOVERY = {
    **_RUN_UP,
    "vx_des": 3.77248,
    "x_push": 0.18886,
    "z_run": 0.5589,
    "freq": 2.8342,
    "k_plock": 0.92292,
    "ph_tgt": 0.17684,
    "k_vy": 0.03494,
    "k_ry": 0.36068,
    "k_p_td": 0.21055,
    "k_p_st": 0.15687,
    "k_d_td": 0.01803,
    "k_d_st": 0.05335,
    "k_r_st": 0.12782,
    "k_dr_st": 0.03863,
    "k_yaw": 0.29962,
    "sw_width": 0.02387,
    "ank_push": 0.13161,
    "k_rx": 0.16789,
    "k_vx": 0.04366,
    "waist_p": 0.11465,
}

# Joint offsets (rad) added to the feedback-controlled running gait every
# 40 ms. Columns are hip pitch, knee and ankle pitch for lead, then trail.
# Lift the lead thigh, extend the stance leg, tuck the trailing knee, then
# return to the running targets. Interpolate from and back to zero.
_FULL_SWING = (
    (-0.1342, 0.8023, -0.3701, 0.0220, -0.1193, 0.0575),
    (-0.8651, 1.3923, -0.1116, -0.1568, -0.1076, 0.5941),
    (-0.6356, 0.9450, 0.4068, 0.3204, -0.5552, 0.3521),
    (-0.4512, 0.1482, 0.0248, -0.0486, 0.2147, 0.0779),
    (-0.4713, -0.1042, -0.1264, -0.0707, 0.1517, 0.4417),
    (-0.1839, -0.5880, -0.1765, -0.2099, 1.0497, 0.3094),
    (-0.6634, -0.4495, -0.5592, 0.1693, 0.0376, 0.1415),
    (-0.2063, -0.3349, 0.0164, -0.3645, 0.7276, -0.0810),
)

_SHORT_SWING = (
    (-0.1458, 0.8467, -0.4215, -0.0004, -0.1359, 0.1789),
    (-0.9103, 1.2797, -0.1626, -0.2187, -0.1363, 0.6159),
    (-0.6289, 0.8869, 0.3198, 0.2896, -0.5212, 0.3446),
    (-0.4651, 0.1958, 0.0656, -0.1316, 0.2442, 0.0309),
    (-0.5077, -0.1618, -0.1229, -0.0653, 0.1937, 0.4199),
    (-0.1887, -0.5461, -0.1914, -0.2059, 1.0767, 0.2754),
    (-0.6914, -0.5123, -0.5564, 0.2087, 0.0164, 0.1819),
    (-0.2446, -0.3086, -0.0134, -0.4400, 0.7730, -0.1108),
)

# With a more upright approach, bring the lead foot back under the hip
# earlier. Keep the initial lift and vary the extension and trailing tuck.
_UPRIGHT_SWING = (
    *_SHORT_SWING[:3],
    (0.2981, 0.4757, 0.2543, -0.0098, 0.4454, -0.0416),
    (0.2993, -0.1593, -0.6368, 0.3926, -0.2706, 0.3867),
    (-0.0853, -0.8526, -0.5552, -0.4623, 1.0543, 0.4754),
    (-0.8664, -0.2837, -0.3636, 0.6147, -0.0998, 0.0310),
    (0.1492, -0.2316, 0.0450, -0.2681, 0.3338, -0.2162),
)

_LANDING_STEP = 15  # 300 ms after takeoff the lead leg is supporting the runner.


def _swing_frames(keyframes: tuple[tuple[float, ...], ...]) -> np.ndarray:
    """Interpolate 40 ms joint targets at the event's 20 ms control interval."""
    zero = (0.0,) * 6
    knots = np.array((zero, *keyframes, zero))
    frames = np.empty((2 * (len(knots) - 1), 6))
    frames[::2] = knots[:-1]
    frames[1::2] = (knots[:-1] + knots[1:]) * 0.5
    return frames


_FULL_FRAMES = _swing_frames(_FULL_SWING)
_SHORT_FRAMES = _swing_frames(_SHORT_SWING)
_UPRIGHT_FRAMES = _swing_frames(_UPRIGHT_SWING)


def _smoothstep(x: float) -> float:
    c = max(0.0, min(1.0, x))
    return c * c * (3.0 - 2.0 * c)


def _ik_leg(x: float, z: float) -> tuple[float, float]:
    """Planar 2-link sagittal leg IK returning (hip_pitch, knee) in radians."""
    r_max = _L_THIGH + _L_SHIN - 0.005
    r_min = 0.16
    r = math.sqrt(max(r_min * r_min, min(r_max * r_max, x * x + z * z)))
    cos_k = max(
        -1.0,
        min(1.0, (r * r - _L_THIGH * _L_THIGH - _L_SHIN * _L_SHIN) / (2.0 * _L_THIGH * _L_SHIN)),
    )
    knee = math.acos(cos_k)
    hip_pitch = -(
        math.atan2(x, max(1e-4, z))
        + math.atan2(_L_SHIN * math.sin(knee), _L_THIGH + _L_SHIN * math.cos(knee))
    )
    return hip_pitch, knee


def _quat_to_euler(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


class ReferencePolicy(AthletePolicy):
    """Rhythmic closed-loop fast gait with phase-locked hurdle cadence and lane lock."""

    name = "hurdles_110m_reference"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self.dt: float = 0.02
        self.phase: float = 0.0
        self.go_elapsed: float = 0.0
        self.wait_elapsed: float = 0.0
        self._wx_f: float = 0.0
        self._wy_f: float = 0.0
        self._wz_f: float = 0.0

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        # Set the gait's calibrated start pose independently of SDK defaults.
        self.helper.stand_action = self.helper.set_joints(
            self.helper.stand_action,
            {"left_shoulder_pitch_joint": 0.0, "right_shoulder_pitch_joint": 0.0,
             "right_hand_thumb_1_joint": 0.724312},
        )
        self.dt = float(meta["control_dt"])
        self.phase = 0.0
        self.go_elapsed = 0.0
        self.wait_elapsed = 0.0
        self._wx_f = 0.0
        self._wy_f = 0.0
        self._wz_f = 0.0
        self._gait = _RUN_UP
        self._swing = _SHORT_FRAMES
        self._jump_step = len(self._swing)
        self._armed = True
        self._lead = "left"
        self._settle_start: float | None = None

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None
        z_stand = _RUN_UP["z_stand"]

        # Smoothly coil into athletic start crouch before the starting gun without false-starting
        if float(obs["gun_fired"][0]) < 0.5:
            self.wait_elapsed += self.dt
            alpha = min(1.0, self.wait_elapsed / 0.25)
            z_cur = 0.625 + (z_stand - 0.625) * alpha
            hp0, kn0 = _ik_leg(0.0, z_cur)
            ap0 = -(hp0 + kn0)
            return self.helper.set_joints(
                self.helper.stand_action,
                {
                    "left_hip_pitch_joint": hp0,
                    "right_hip_pitch_joint": hp0,
                    "left_knee_joint": kn0,
                    "right_knee_joint": kn0,
                    "left_ankle_pitch_joint": ap0,
                    "right_ankle_pitch_joint": ap0,
                },
            )

        roll, pitch, yaw = _quat_to_euler(obs["root_quat"])
        vx_w, vy_w, _ = obs["root_linvel"]
        wx, wy, wz = obs["root_angvel"]
        y_pos = float(obs["pelvis_pos"][1])
        d_h = float(obs["next_hurdle_dist"][0])

        if self._gait is _SOFT_LANDING:
            if self._settle_start is None:
                self._settle_start = self.go_elapsed
        else:
            self._settle_start = None

        if self._jump_step == _LANDING_STEP and self._swing is _SHORT_FRAMES:
            self._gait = _SOFT_LANDING if pitch < 0.10 else _RECOVERY
        self._approach(d_h, y_pos, yaw, pitch, float(vx_w), float(vy_w), roll)
        p = self._gait
        if p is _REALIGN and float(obs["finish_dist"][0]) <= 12.0:
            p = _CRUISE
        elif p is _SOFT_LANDING and self._settle_start is not None:
            # The soft landing protects the first support phase. Restore
            # the faster recovery gait gradually once the trailing leg lands.
            elapsed = self.go_elapsed - self._settle_start
            if elapsed >= 0.26:
                weight = 0.9 * min(1.0, (elapsed - 0.26) / 0.30)
                p = {k: (1 - weight) * v + weight * _RECOVERY[k] for k, v in p.items()}

        self._wx_f = 0.65 * self._wx_f + 0.35 * float(wx)
        self._wy_f = 0.65 * self._wy_f + 0.35 * float(wy)
        self._wz_f = 0.65 * self._wz_f + 0.35 * float(wz)

        cy, sy = math.cos(yaw), math.sin(yaw)
        vx = cy * float(vx_w) + sy * float(vy_w)
        vy = -sy * float(vx_w) + cy * float(vy_w)

        self.go_elapsed += self.dt
        ramp = min(1.0, self.go_elapsed / p["ramp_s"])
        z_nom = z_stand + (p["z_run"] - z_stand) * ramp

        # High-cadence sprinting with smooth phase-locking on hurdle approach
        freq = p["freq_start"] + (p["freq"] - p["freq_start"]) * ramp
        if 0.20 < d_h < 2.6:
            w_pl = _smoothstep((d_h - 0.20) / 0.30) * _smoothstep((2.6 - d_h) / 0.40)
            d_to = d_h - p["d_to"]
            t_rem = max(0.0, d_to / max(1.0, vx))
            ph_pred = (self.phase + freq * t_rem) % 0.5
            err = (p["ph_tgt"] % 0.5 - ph_pred + 0.25) % 0.5 - 0.25
            df = max(-p["df_max"], min(p["df_max"], p["k_plock"] * err / max(0.25, t_rem)))
            freq += df * w_pl

        self.phase = (self.phase + freq * self.dt) % 1.0
        step_period = 0.5 / freq

        v_tgt = p["vx_des"] * ramp
        p_tgt = p["pitch_des"] * ramp

        # Tight lane centering and heading regulation over every hurdle plane
        vy_des = max(-0.30, min(0.30, -p["k_y_vy"] * y_pos))
        yaw_des = max(-0.30, min(0.30, -p["k_y_yaw"] * y_pos - p["k_vy_yaw"] * float(vy_w)))
        yaw_err = math.atan2(math.sin(yaw_des - yaw), math.cos(yaw_des - yaw))
        hy_cmd = max(-0.22, min(0.22, p["k_yaw"] * yaw_err - p["k_wz"] * self._wz_f))

        # Closed-loop Raibert capture-point touchdown placement
        x_td = (
            p["k_rx"] * vx * step_period
            + p["k_vx"] * (vx - v_tgt)
            + p["k_p_td"] * (pitch - p_tgt)
            + p["k_d_td"] * self._wy_f
            + p["x_td_bias"] * ramp
        )
        x_td = max(-0.30, min(0.46, x_td))

        y_td = p["k_ry"] * vy * step_period + p["k_vy"] * (vy - vy_des) - p["k_r_td"] * roll
        y_td = max(-0.18, min(0.18, y_td))

        x_rear = max(-0.46, min(0.05, -x_td * p["rear_k"] - p["x_push"] * ramp))

        targets: dict[str, float] = {}
        for side, sign, phase_off in (("left", 1.0, 0.0), ("right", -1.0, 0.5)):
            pl = (self.phase + phase_off) % 1.0
            if pl < 0.5:
                u = pl / 0.5
                s_h = 0.5 * (1.0 - math.cos(math.pi * u))
                su = math.sin(math.pi * u)
                xf = x_rear + (x_td - x_rear) * s_h
                zf = max(0.22, z_nom - p["lift"] * su)
                hp, kn = _ik_leg(xf, zf)
                hp -= pitch * p["sw_p_comp"]
                ap = -(hp + kn) - p["ank_dorsi"] * su
                hr = math.atan2(y_td + sign * p["sw_width"], max(0.2, zf)) - roll
                ar = -hr
            else:
                u = (pl - 0.5) / 0.5
                su = math.sin(math.pi * u)
                xf = x_td + (x_rear - x_td) * u
                ext = (
                    p["push_z"]
                    * (math.sin(math.pi * max(0.0, (u - 0.2) / 0.8)) if u > 0.2 else 0.0)
                    * ramp
                )
                zf = z_nom + ext
                hp, kn = _ik_leg(xf, zf)
                hp += p["k_p_st"] * (pitch - p_tgt) + p["k_d_st"] * self._wy_f
                push = (
                    p["ank_push"]
                    * (math.sin(math.pi * max(0.0, (u - 0.25) / 0.75)) if u > 0.25 else 0.0)
                    * ramp
                )
                ap = -(hp + kn) + p["ank_bias"] * ramp + push + p["k_ap"] * (pitch - p_tgt)
                hr = -sign * p["sway"] * su + p["k_r_st"] * roll + p["k_dr_st"] * self._wx_f
                ar = -hr * p["ar_ratio"]

            targets[f"{side}_hip_pitch_joint"] = hp
            targets[f"{side}_knee_joint"] = kn
            targets[f"{side}_ankle_pitch_joint"] = ap
            targets[f"{side}_hip_roll_joint"] = hr
            targets[f"{side}_ankle_roll_joint"] = ar
            targets[f"{side}_hip_yaw_joint"] = hy_cmd

        c0 = math.cos(2.0 * math.pi * self.phase)
        targets["waist_pitch_joint"] = p["waist_p"] * ramp
        targets["waist_roll_joint"] = -p["k_wr"] * roll
        targets["waist_yaw_joint"] = p["waist_yaw_amp"] * ramp * c0
        targets["left_shoulder_pitch_joint"] = p["arm_bias"] - p["arm_amp"] * ramp * c0
        targets["right_shoulder_pitch_joint"] = p["arm_bias"] + p["arm_amp"] * ramp * c0
        targets["left_shoulder_roll_joint"] = 0.22
        targets["right_shoulder_roll_joint"] = -0.22
        targets["left_elbow_joint"] = p["elbow_bend"]
        targets["right_elbow_joint"] = p["elbow_bend"]

        action = self.helper.set_joints(self.helper.stand_action, targets)
        if self._jump_step < len(self._swing):
            self._apply_swing(action)
        return action

    def _approach(
        self, distance: float, y: float, yaw: float, pitch: float, vx: float, vy: float, roll: float
    ) -> None:
        # Make one decision per barrier. The sensor still reports the same
        # one until the pelvis has gone 35 cm past it.
        if distance > 0.65:
            self._armed = True
        if not self._armed or not 0.30 < distance < 0.50:
            return
        self._armed = False

        # Swing starts at phase 0 (left) or 0.5 (right). A runner already
        # in stride can keep the longer flight even at higher speed.
        phase_error = (self.phase + 0.25) % 0.5 - 0.25
        recovering = self._gait is _RECOVERY or self._gait is _SOFT_LANDING
        on_time = -0.10 <= phase_error <= 0.025 and not recovering
        in_stride = on_time and self._gait is _STRIDE and abs(y) < 0.32 and abs(yaw) < 0.28
        # With lateral drift the first landing needs more forward lean to
        # keep the supporting foot under the runner.
        drifting = self._gait is _RUN_UP and abs(vy) >= 0.12
        min_pitch = 0.065 if drifting else 0.03
        # Distinguish lateral motion down the lane from slip across the
        # supporting foot. Avoid the long swing if roll cannot counter it.
        slip = abs(math.cos(yaw) * vy - math.sin(yaw) * vx)
        short_step = self._gait is _RUN_UP and slip > 0.45 and abs(roll) < 0.10
        brisk = short_step and slip > 0.68 and 0.03 < phase_error < 0.06
        # Avoid a late takeoff with a rapidly drifting torso. A little
        # extra forward speed on a short approach can exhaust the landing
        # margin, so wait for a stable stride before jumping again.
        rushed = (
            drifting and (
                abs(vy) > 0.28 or pitch > 0.105
                or (phase_error < 0.03 and vx > 2.4)
                or (slip > 0.70 and not brisk)
            )
        )
        balanced = (
            not rushed
            and abs(y) < 0.20
            and abs(yaw) < 0.25
            and min_pitch < pitch < 0.12
            and vx < 2.52
            and abs(phase_error) < 0.07
        )
        if not (in_stride or balanced):
            # Avoid forcing takeoff from a misaligned start. Keep the lane
            # controller active and reassess at the next approach.
            if self._gait is _RUN_UP:
                self._gait = _REALIGN
            return

        self._lead = "right" if 0.25 < self.phase < 0.75 else "left"
        phase_offset = 0.025 if brisk else 0.043
        self.phase = (0.5 if self._lead == "right" else 0.0) + phase_offset
        # The first takeoff is sensitive to lateral drift from the start.
        # Reserve the longer flight for a steady approach.
        if brisk or (short_step and not drifting):
            self._swing = _SHORT_FRAMES
        elif drifting:
            tuck_early = on_time or pitch < 0.075 or abs(vy) > 0.30
            self._swing = _UPRIGHT_FRAMES if tuck_early else _SHORT_FRAMES
        else:
            self._swing = _FULL_FRAMES if on_time else _SHORT_FRAMES
        self._jump_step = 0

    def _apply_swing(self, action: np.ndarray) -> None:
        assert self.helper is not None
        offsets = self._swing[self._jump_step]
        trail = "right" if self._lead == "left" else "left"
        for leg, side in enumerate((self._lead, trail)):
            for joint, name in enumerate(("hip_pitch", "knee", "ankle_pitch")):
                action[self.helper.idx(f"{side}_{name}_joint")] += offsets[3 * leg + joint]
        np.clip(action, self.helper.low, self.helper.high, out=action)
        self._jump_step += 1
        if self._jump_step == _LANDING_STEP:
            self._gait = _STRIDE if self._swing is _FULL_FRAMES else _RECOVERY


SubmittedPolicy = ReferencePolicy
