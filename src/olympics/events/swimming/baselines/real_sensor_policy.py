"""Standalone open-loop swim baseline for all observation modes.

Only the local clock is read. Without a lane sensor, cross-current and
initial heading error may accumulate into a lane violation.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class RealSensorPolicy(AthletePolicy):
    name = "swimming_real_sensor"

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        self.base = self.helper.set_joints(
            np.zeros(self.helper.action_dim),
            {
                "left_shoulder_roll_joint": 0.55,
                "right_shoulder_roll_joint": -0.55,
                "left_elbow_joint": 1.4,
                "right_elbow_joint": 1.4,
            },
        )

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        t = float(obs["time"][0])
        phase = math.tau * 2.22 * t
        kick = math.tau * 4.94 * t
        c, s = math.cos(phase), math.sin(phase)
        cmd = self.base.copy()
        cmd[self.helper.idx("waist_pitch_joint")] = -0.01
        for side, sign in (("left", 1.0), ("right", -1.0)):
            cmd[self.helper.idx(f"{side}_shoulder_roll_joint")] = sign * (1.62 + 1.12 * c + 0.10 * s)
            cmd[self.helper.idx(f"{side}_shoulder_yaw_joint")] = sign * 2.51 * c
            cmd[self.helper.idx(f"{side}_shoulder_pitch_joint")] = 2.24 - 0.87 * s + 0.8 * c
            cmd[self.helper.idx(f"{side}_elbow_joint")] = 0.16 if s > 0.0 else 1.30
            cmd[self.helper.idx(f"{side}_hip_pitch_joint")] = 0.17 * math.sin(kick) - 0.116
            cmd[self.helper.idx(f"{side}_knee_joint")] = 0.29 * (1.0 + math.cos(kick))
            cmd[self.helper.idx(f"{side}_ankle_pitch_joint")] = 0.45
        return self.helper.blend(self.base, cmd, t / 0.30)


SubmittedPolicy = RealSensorPolicy
