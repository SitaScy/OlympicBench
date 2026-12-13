"""High jump with a speed-triggered two-foot takeoff and a progressive tuck."""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class ReferencePolicy(AthletePolicy):
    name = "high_jump_reference"

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        self._init_yaw: float | None = None
        self._push_time: float | None = None

    def _pose(
        self,
        *,
        hip: float,
        knee: float,
        ankle: float,
        waist: float,
        shoulder: float,
        shoulder_roll: float,
        elbow: float,
        hip_roll: float = 0.0,
    ) -> np.ndarray:
        assert self._init_yaw is not None
        targets = {"waist_pitch_joint": waist, "waist_yaw_joint": -0.60 * self._init_yaw}
        for side, sign in (("left", 1.0), ("right", -1.0)):
            targets[f"{side}_hip_pitch_joint"] = hip
            targets[f"{side}_hip_roll_joint"] = sign * hip_roll
            targets[f"{side}_knee_joint"] = knee
            targets[f"{side}_ankle_pitch_joint"] = ankle
            targets[f"{side}_shoulder_pitch_joint"] = shoulder
            targets[f"{side}_shoulder_roll_joint"] = sign * shoulder_roll
            targets[f"{side}_elbow_joint"] = elbow
        return self.helper.set_joints(self.helper.stand_action, targets)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        if self._init_yaw is None:
            qw, qx, qy, qz = obs["root_quat"]
            self._init_yaw = float(
                np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            )
            self._crouch = self._pose(
                hip=-0.899,
                knee=1.45,
                ankle=-0.87,
                waist=0.52,
                shoulder=1.80,
                shoulder_roll=0.50,
                elbow=1.20,
            )
            self._push = self._pose(
                hip=-0.20,
                knee=-0.08,
                ankle=0.52,
                waist=-0.46,
                shoulder=2.50,
                shoulder_roll=2.10,
                elbow=0.86,
            )
            self._tuck = self._pose(
                hip=-1.78,
                knee=2.18,
                ankle=-0.87,
                waist=0.52,
                shoulder=2.50,
                shoulder_roll=2.20,
                elbow=0.20,
                hip_roll=0.18,
            )

        t = float(obs["time"][0])
        # Let the first crouch rebound settle. Slower starts need a little more
        # forward momentum to keep the torso clear of the bar on landing.
        if self._push_time is None:
            if t < 0.64 or (t < 0.72 and obs["root_linvel"][0] < 0.575):
                return self.helper.blend(self.helper.stand_action, self._crouch, t / 0.32)
            self._push_time = t

        elapsed = t - self._push_time
        if elapsed < 0.12:
            return self.helper.blend(self._crouch, self._push, elapsed / 0.04)
        # Open the knees slightly and fold gradually to keep the thighs clear of the torso.
        return self.helper.blend(self._push, self._tuck, (elapsed - 0.12) / 0.16)


SubmittedPolicy = ReferencePolicy
