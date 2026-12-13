"""Naive baseline for Swimming: symmetric pull with a gentle dolphin kick."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class NaivePolicy(AthletePolicy):
    name = "swimming_naive"

    def __init__(self) -> None:
        self.helper: G1StandingHelper | None = None
        self._base_pose: np.ndarray | None = None

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        zero = np.zeros(self.helper.action_dim, dtype=np.float64)
        self._base_pose = self.helper.set_joints(
            zero,
            {
                "left_shoulder_roll_joint": 0.55,
                "right_shoulder_roll_joint": -0.55,
                "left_elbow_joint": 1.40,
                "right_elbow_joint": 1.40,
            },
        )
        self._heading = 0.0

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        assert self.helper is not None and self._base_pose is not None
        # Smooth trunk yaw across strokes before adjusting differential arm sweep.
        t = float(obs["time"][0])
        heading = obs["torso_xmat"].reshape(3, 3)[:, 2]
        yaw = math.atan2(float(heading[1]), max(0.1, float(heading[0])))
        self._heading = 0.9 * self._heading + 0.1 * yaw
        y = float(obs["pelvis_pos"][1])
        vy = float(obs["root_linvel"][1])
        steer = float(np.clip(-self._heading - 0.4 * y - 0.5 * vy, -0.42, 0.42))

        # Symmetric pull with an above-water recovery and a dolphin kick.
        phase = 2.0 * math.pi * 1.93 * t
        kick = 2.0 * math.pi * 2.99 * t
        c, s = math.cos(phase), math.sin(phase)
        targets = {"waist_roll_joint": steer, "waist_pitch_joint": 0.47}
        for side, sign in (("left", 1.0), ("right", -1.0)):
            targets[f"{side}_shoulder_roll_joint"] = sign * 1.18
            targets[f"{side}_shoulder_yaw_joint"] = sign * 2.13 * c * (1 + sign * 0.5 * steer)
            targets[f"{side}_shoulder_pitch_joint"] = 1.87 - 1.22 * s
            targets[f"{side}_elbow_joint"] = 0.47 if s > 0.0 else 0.72
            targets[f"{side}_hip_pitch_joint"] = 0.38 * math.sin(kick) - 0.132
            targets[f"{side}_knee_joint"] = 0.33 * (1.0 + math.cos(kick))
            targets[f"{side}_ankle_pitch_joint"] = 0.45

        cmd = self._base_pose.copy()
        for name, angle in targets.items():
            cmd[self.helper.idx(name)] = angle
        return self.helper.blend(self._base_pose, cmd, min(1.0, t / 0.30))
