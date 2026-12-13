"""A two-handed vault with a controlled plant, leg extension and in-air tuck."""

from __future__ import annotations

from typing import Any

import numpy as np

from olympics.sdk import AthletePolicy, G1StandingHelper


class NaivePolicy(AthletePolicy):
    name = "pole_vault_naive"

    def reset(self, meta: dict[str, Any]) -> None:
        self.helper = G1StandingHelper(meta)
        self.release_idx = int(meta["nu"])
        self.dt = float(meta["control_dt"])
        # Pose parameters are hip, knee, ankle, waist, shoulder and elbow pitch in radians.
        self.ready = self._pose(0, 0, 0, 0, -1.428199, -1.0)
        self.load = self._pose(-0.888139, 0.801978, -0.58, 0.5, -0.605889, 0.880518)
        self.coil = self._pose(-1.334683, 2.70799, -0.867221, 0.340306, -0.492417, -0.926861)
        self.drive = self._pose(0.27, 0.17, 0.31, -0.27, 0.186251, 0.609213)
        self.lift = self._pose(-2.3, 2.88, -0.60, 0.3, -0.347945, 1.469751)
        self.tuck = self._pose(-2.5, 2.88, -0.8, 0.55, -2.48, -1.0, roll=-0.35)
        self.tuck[self.release_idx] = 1.0

    def _pose(
        self, hip: float, knee: float, ankle: float, waist: float,
        shoulder: float, elbow: float, roll: float = 0.05,
    ) -> np.ndarray:
        targets = {"waist_pitch_joint": waist, "right_hand_thumb_1_joint": -1.0472}
        for side, sign in (("left", 1.0), ("right", -1.0)):
            targets.update({
                f"{side}_hip_pitch_joint": hip,
                f"{side}_knee_joint": knee,
                f"{side}_ankle_pitch_joint": ankle,
                f"{side}_shoulder_pitch_joint": shoulder,
                f"{side}_elbow_joint": elbow,
                f"{side}_shoulder_roll_joint": -sign * roll,
            })
        return self.helper.set_joints(self.helper.stand_action, targets)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        step = round(float(obs["time"][0]) / self.dt)
        if step < 16:
            return self.helper.blend(self.ready, self.load, step / 16)
        if step < 41:
            return self.helper.blend(self.load, self.coil, (step - 16) / 25)
        if step < 54:
            return self.drive.copy()
        if step < 58:
            return self.lift.copy()
        return self.tuck.copy()
