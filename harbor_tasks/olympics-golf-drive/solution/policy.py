"""A timed golf drive with a pitch-rate-dependent recovery step."""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper

# The swing starts after a quiet half-second at address. The recovery step
# uses only the body-frame pitch rate of the pelvis.
ADDRESS_S = 0.50

_STANCE = {
    "left_hip_roll_joint": 0.08,
    "right_hip_roll_joint": -0.08,
    "left_ankle_roll_joint": -0.08,
    "right_ankle_roll_joint": 0.08,
    "left_hip_pitch_joint": -0.11,
    "right_hip_pitch_joint": -0.11,
    "left_knee_joint": 0.22,
    "right_knee_joint": 0.22,
    "left_ankle_pitch_joint": -0.13,
    "right_ankle_pitch_joint": -0.13,
}


# Joint offsets in radians, fitted offline in the public simulator.
_SWING_JOINTS = (
    "waist_yaw",
    "waist_roll",
    "waist_pitch",
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_shoulder_yaw",
    "right_elbow",
    "right_wrist_roll",
    "right_wrist_pitch",
    "right_wrist_yaw",
)
_STEP_JOINTS = (
    tuple(
        f"{side}_{joint}"
        for side in ("left", "right")
        for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
    )
    + _SWING_JOINTS[:3]
    + (
        "left_shoulder_pitch",
        "left_shoulder_roll",
        "right_shoulder_pitch",
        "right_shoulder_roll",
    )
)

# Coil, start the downswing, and square the face before impact.
_SWING = np.array(
    [
        [
            0.63177193,
            0.38814881,
            0.12971593,
            -0.37754107,
            -0.63489373,
            -0.38770969,
            0.12225015,
            0.45628835,
            0.23062748,
            -0.05332539,
        ],
        [
            0.74998480,
            0.45900222,
            0.12730977,
            0.22713817,
            -0.17165995,
            0.62817473,
            0.54649028,
            -0.75220040,
            0.50007021,
            0.24345761,
        ],
        [
            0.79467516,
            -0.12911927,
            0.05619841,
            -0.23677107,
            -0.20787247,
            -0.24252459,
            -0.73331150,
            0.13288097,
            -0.05153869,
            0.13473251,
        ],
    ]
)

# Weight transfer and recovery, in _STEP_JOINTS order.
_STEP = np.array(
    [
        [
            -0.23730810,
            -0.05142899,
            -0.69526376,
            -1.00157476,
            0.33458121,
            -0.13294389,
            0.02602869,
            -0.65070362,
            1.41050729,
            -0.25782299,
            0.06996929,
            -0.02999894,
            0.54968550,
            0.31494708,
            -0.00760156,
            0.98904666,
            0.25853498,
            -0.28723245,
            -0.38024749,
        ],
        [
            0.17230449,
            0.41480319,
            -0.43752763,
            -0.16226350,
            0.09038046,
            -0.06404242,
            0.31572759,
            0.09028705,
            -0.10433405,
            -0.43177493,
            0.16757522,
            -0.67072373,
            0.32642871,
            0.00662621,
            0.36483481,
            -0.35341082,
            -0.81896802,
            0.53229944,
            0.21436668,
        ],
    ]
)


# Follow-through corrections in radians, tuned with the swing held fixed.
# Order: shoulder yaw and elbow after impact, waist yaw and pitch,
# shoulder yaw and elbow during recovery, then hip angles for the four joints below.
_BALANCED = (0.042, 0.075, -0.113, -0.091, -0.4, 0.052, 0.0, 0.0, 0.0, 0.0)
_BRACED = (0.171, -0.119, -0.319, -0.025, -0.121, -0.334, 0.296, 0.287, -0.122, 0.01)
_BRACE_JOINTS = (
    "left_hip_yaw",
    "right_hip_roll",
    "left_hip_pitch",
    "right_hip_pitch",
)


class ReferencePolicy(AthletePolicy):
    name = "golf_drive_reference"

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = h = G1StandingHelper(meta)
        self._swing_ids = [h.idx(n + "_joint") for n in _SWING_JOINTS]
        self._step_ids = [h.idx(n + "_joint") for n in _STEP_JOINTS]
        self._brace_ids = [h.idx(n + "_joint") for n in _BRACE_JOINTS]
        self._recovery: tuple[float, ...] | None = None
        self._lead_ankle = h.idx("left_ankle_pitch_joint")
        self._plant = 0.0
        self.base = h.set_joints(
            h.stand_action,
            {
                "left_shoulder_pitch_joint": 0.0,
                "right_shoulder_pitch_joint": 0.0,
                "right_hand_thumb_1_joint": 0.724312,
            },
        )
        self.address = h.set_joints(self.base, {"right_wrist_pitch_joint": -0.14})
        self.finish = h.set_joints(self.base, _STANCE)
        self.back = h.set_joints(
            self.finish,
            {
                "waist_yaw_joint": -0.80,
                "right_shoulder_roll_joint": -1.05,
                "right_shoulder_yaw_joint": -0.55,
                "right_shoulder_pitch_joint": 0.018,
                "right_wrist_yaw_joint": -0.85,
            },
        )
        self.follow = h.set_joints(
            self.finish,
            {
                "waist_yaw_joint": 0.68,
                "right_shoulder_roll_joint": 1.05,
                "right_shoulder_yaw_joint": 0.65,
                "right_shoulder_pitch_joint": 0.018,
                "right_wrist_yaw_joint": 0.90,
            },
        )

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        # Keep phase boundaries independent of floating-point accumulation
        # when the simulator subdivides a control tick around impact.
        t = round(float(obs["time"][0]) - ADDRESS_S, 9)
        h = self.helper
        if t < 0.0:
            return self.address.copy()
        if t < 0.56:
            a = h.blend(self.base, self.back, t / 0.476)
        elif t < 0.78:
            a = h.blend(self.back, self.follow, (t - 0.56) / 0.06)
        else:
            a = h.blend(self.follow, self.finish, (t - 0.78) / 0.60)

        if 0.40 < t < 0.76:
            phase = np.interp(t, [0.40, 0.54, 0.62, 0.72], [0, 1, 2, 3])
            i = min(int(phase), 2)
            start = _SWING[i - 1] if i else 0.0
            a[self._swing_ids] += start + (phase - i) * (_SWING[i] - start)
        elif 0.76 <= t < 1.44:
            times = [0.74, 0.80, 0.94, 1.12, 1.44]
            lead = np.interp(t, times, [0.0, 1.0, 0.60, 0.15, 0.0])
            trail = np.interp(t, times, [0.0, 0.0, 0.40, 0.85, 0.0])
            a[self._step_ids] += lead * _STEP[0] + trail * _STEP[1]

            # Sample the backward pitch rate (rad/s) once after impact so
            # the recovery does not switch mid-stride as the body turns.
            if self._recovery is None:
                gyro = obs.get("root_angvel", obs.get("pelvis_gyro"))
                backward_rate = -float(gyro[1]) if gyro is not None else 0.0
                self._recovery = _BRACED if backward_rate > 1.75 else _BALANCED
                # Increase plantar flexion as backward pitch grows to
                # keep the lead foot planted during the weight transfer.
                self._plant = float(np.interp(backward_rate, [1.15, 1.65], [0.0, 0.225]))
            if t < 1.0:
                yaw, bend, twist, pitch, exit_yaw, exit_bend, *legs = self._recovery
                waist_yaw, _, waist_pitch, _, _, shoulder_yaw, elbow, *_ = self._swing_ids
                brake = np.interp(t, [0.78, 0.82], [1.0, 0.0])
                a[waist_yaw] += twist * brake
                a[waist_pitch] += pitch * brake
                # Reduce hand contact with the lead hip, then relax the arm.
                if t < 0.80:
                    a[shoulder_yaw] += yaw
                    a[elbow] += bend
                else:
                    ease = max(0.0, (0.88 - t) / 0.08)
                    a[shoulder_yaw] += exit_yaw * ease
                    a[elbow] += exit_bend * ease
                weight = np.interp(t, [0.80, 0.88, 1.0], [1.0, 0.5, 0.0])
                a[self._brace_ids] += weight * np.asarray(legs)
                a[self._lead_ankle] += weight * self._plant
        return np.clip(a, self.helper.low, self.helper.high)


SubmittedPolicy = ReferencePolicy
