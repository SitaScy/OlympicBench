"""Reference baseline for Golf Long Drive: pose-adjusted drive with a recovery step."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper

_NOMINAL_GOLFER_XY = np.array([0.359139, 0.473940], dtype=np.float64)
_NOMINAL_GOLFER_YAW = -1.980949
_NOMINAL_REACH = float(
    np.dot(
        -_NOMINAL_GOLFER_XY,
        np.array([math.cos(_NOMINAL_GOLFER_YAW), math.sin(_NOMINAL_GOLFER_YAW)]),
    )
)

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
            0.6219546,
            0.4052228,
            0.0390353,
            -0.2998371,
            -0.5650753,
            -0.3658927,
            0.1793884,
            0.3068966,
            0.1132202,
            0.0029796,
        ],
        [
            0.8590741,
            0.3650308,
            0.0705455,
            0.1864030,
            -0.0932139,
            0.6579074,
            0.5459522,
            -0.7545272,
            0.4920704,
            0.1433388,
        ],
        [
            0.7257291,
            -0.1762264,
            0.0708465,
            -0.1392676,
            -0.2182064,
            -0.3933539,
            -0.7326446,
            0.0616849,
            -0.1998451,
            0.3900582,
        ],
    ]
)
# Transfer weight to the lead foot, then bring the trailing foot under the pelvis.
_STEP = np.array(
    [
        [
            -0.0679405,
            -0.4910664,
            -0.1031473,
            -0.9455985,
            0.3040932,
            -0.0037002,
            0.0133131,
            -1.2068463,
            1.2326281,
            -0.1264837,
            0.0843881,
            -0.1983676,
            -0.4636011,
            0.3887440,
            0.1044558,
            0.4456391,
            -0.2755330,
            0.0856892,
            -0.0355716,
        ],
        [
            0.2959209,
            0.4012584,
            -0.3058517,
            -0.3258935,
            0.0503245,
            -0.0318549,
            -0.3791052,
            0.2945216,
            -0.0623477,
            -0.4938518,
            0.3747702,
            -0.4172484,
            -0.0662051,
            -0.0205408,
            0.2471213,
            -0.2806959,
            0.0201885,
            0.4559618,
            -0.0070330,
        ],
    ]
)


class ReferencePolicy(AthletePolicy):
    name = "golf_drive_reference"

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        self._poses = None
        self._swing_ids = [self.helper.idx(n + "_joint") for n in _SWING_JOINTS]
        self._step_ids = [self.helper.idx(n + "_joint") for n in _STEP_JOINTS]

    def _prepare(self, obs: dict[str, np.ndarray]) -> None:
        rpos = obs["root_pos"][:2]
        qw, qx, qy, qz = obs["root_quat"]
        yaw_now = math.atan2(
            2.0 * (qw * qz + qx * qy),
            1.0 - 2.0 * (qy * qy + qz * qz),
        )
        bpos = obs["ball_pos"][:2]
        rel = bpos - rpos
        fwd = np.array([math.cos(yaw_now), math.sin(yaw_now)], dtype=np.float64)
        reach_now = float(np.dot(rel, fwd))
        d_reach = reach_now - _NOMINAL_REACH
        # A full drive puts the ball near the toe of the club face. When
        # initial alignment is off by about half a ball radius, use a
        # shorter, flatter swing that keeps both feet planted.
        offset = obs["clubhead_pos"][:2] - bpos
        self._drive = (
            abs(d_reach) <= 0.010
            and abs(offset[0] + 0.14) <= 0.015
            and abs(offset[1]) <= 0.012
            and abs(yaw_now - _NOMINAL_GOLFER_YAW) <= 0.012
        )

        # Aim relative to the ball. Corrections for lateral wind at the
        # waist can move the face off the ball before the flight even starts.
        yaw_adj = _NOMINAL_GOLFER_YAW - yaw_now if self._drive else 0.0
        reach = 0.018 + d_reach if self._drive else 0.045
        # The swing starts with neutral shoulders and an open right thumb.
        base = self.helper.set_joints(
            self.helper.stand_action,
            {
                "left_shoulder_pitch_joint": 0.0,
                "right_shoulder_pitch_joint": 0.0,
                "right_hand_thumb_1_joint": 0.724312,
                "right_wrist_pitch_joint": 0.0 if self._drive else -0.12,
            },
        )
        finish = self.helper.set_joints(base, _STANCE)

        # Deep full-body coil: waist yaw + shoulder roll/yaw + wrist cock
        back = self.helper.set_joints(
            finish,
            {
                "waist_yaw_joint": -0.80 + yaw_adj if self._drive else -0.78,
                "right_shoulder_roll_joint": -1.05 if self._drive else -1.03,
                "right_shoulder_yaw_joint": -0.55 if self._drive else -0.52,
                "right_shoulder_pitch_joint": reach,
                "right_wrist_yaw_joint": -0.85 if self._drive else -0.80,
                "right_wrist_pitch_joint": 0.0 if self._drive else -0.07,
            },
        )

        # Explosive kinetic-chain downswing: waist -> shoulder -> wrist release
        follow = self.helper.set_joints(
            finish,
            {
                "waist_yaw_joint": 0.68 + yaw_adj if self._drive else 0.632,
                "right_shoulder_roll_joint": 1.05 if self._drive else 1.123,
                "right_shoulder_yaw_joint": 0.65 if self._drive else 0.642,
                "right_shoulder_pitch_joint": reach,
                "right_wrist_yaw_joint": 0.90 if self._drive else 0.86,
                "right_wrist_pitch_joint": 0.0 if self._drive else -0.117,
            },
        )

        self._poses = (base, back, follow, finish)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        if self._poses is None:
            self._prepare(obs)
        base, back, follow, finish = self._poses
        t = float(obs["time"][0])
        if t < 0.56:
            a = self.helper.blend(base, back, t / 0.476)
        elif t < 0.78:
            a = self.helper.blend(back, follow, (t - 0.56) / (0.06 if self._drive else 0.064))
        else:
            a = self.helper.blend(follow, finish, (t - 0.78) / 0.60)

        if not self._drive:
            return a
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
        return np.clip(a, self.helper.low, self.helper.high)


SubmittedPolicy = ReferencePolicy
