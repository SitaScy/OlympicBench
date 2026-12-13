"""Shared swimming model for the pool sprint and triathlon swim leg."""

import mujoco
import numpy as np

from olympics.core.physics_hooks import HydrodynamicsHook, body_velocity


class SwimHydrodynamics(HydrodynamicsHook):
    """Reduced-order hull, paddle and fin loads, applied at the respective links."""

    def __init__(self, model, water_z, x_range, y_range, current):
        super().__init__(
            water_z=water_z,
            water_x_range=x_range,
            water_y_range=y_range,
            water_density=1000.0,
            buoyancy_ratio=1.04,
            linear_damping=0.06,
            angular_damping=0.8,
            current_vec=current,
        )
        self._torso_id = model.body("torso_link").id
        self._pelvis_id = model.body("pelvis").id
        self._wrists = [model.body(f"{side}_wrist_yaw_link").id for side in ("left", "right")]
        self._feet = [model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]

    def apply(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        super().apply(model, data)
        r_torso = data.xmat[self._torso_id].reshape(3, 3)
        heading = r_torso[:, 2].copy()
        chest = r_torso[:, 0].copy()
        subm_torso = self.submersion(float(data.xipos[self._torso_id][2]))

        if subm_torso > 0.0:
            # Hydrostatic roll righting (dorsal lung buoyancy relative to spine)
            down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            desired_chest = down - float(np.dot(down, heading)) * heading
            dn = float(np.linalg.norm(desired_chest))
            if dn > 0.2:
                desired_chest /= dn
                data.xfrc_applied[self._torso_id, 3:6] += (
                    8.0 * subm_torso * np.cross(chest, desired_chest)
                )
            # Hydrostatic longitudinal pitch-righting moment: strong against pitching vertical nose-up
            # during deep underwater arm pulls, lighter nose-down so deliberate diving reaches pool floor
            h_horiz = np.array([heading[0], heading[1], 0.0], dtype=np.float64)
            hh = float(np.linalg.norm(h_horiz))
            if hh > 0.25:
                h_horiz /= hh
                k_pitch = 18.0 if heading[2] >= 0.0 else 2.0
                data.xfrc_applied[self._torso_id, 3:6] += (
                    k_pitch * subm_torso * np.cross(heading, h_horiz)
                )
            # Rotational fluid damping on heavy trunk bodies
            for bid, k_ang in ((self._torso_id, 4.5), (self._pelvis_id, 3.0)):
                subm = self.submersion(float(data.xipos[bid][2]))
                data.xfrc_applied[bid, 3:6] += -k_ang * subm * data.cvel[bid, 0:3]

        # One drag law in both directions. Recovery costs less only when the
        # hand exits the water. All reactions act locally through the joints.
        for bid in self._wrists:
            wet = self.submersion(data.xipos[bid, 2])
            if wet == 0:
                continue
            vel = body_velocity(model, data, bid)[3:] - self.current_vec
            along = float(vel @ heading)
            lateral = vel - along * heading
            drag = np.clip(14.0 * along * abs(along), -55.0, 55.0)
            data.xfrc_applied[bid, :3] -= wet * (drag * heading + 4.0 * lateral)

        # Pressure and wave-making resistance at the trunk. Keep hull drag
        # active when just the torso rises above the surface.
        pelvis = self._pelvis_id
        wet = self.submersion(data.xipos[pelvis, 2])
        pel_v = body_velocity(model, data, pelvis)
        forward = float((pel_v[3:] - self.current_vec) @ heading)
        resistance = 6.0 * forward**2 + 40.0 * max(0.0, abs(forward) - 1.55)**3
        data.xfrc_applied[pelvis, :3] -= wet * np.copysign(min(450.0, resistance), forward) * heading

        slip = np.clip(1.0 - forward / 1.40, 0.0, 1.0)
        for bid in self._feet:
            pos = data.xipos[bid]
            wet = self.submersion(pos[2])
            if wet == 0:
                continue
            foot = body_velocity(model, data, bid)[3:] - self.current_vec
            rigid = pel_v[3:] - self.current_vec + np.cross(pel_v[:3], pos - data.xipos[pelvis])
            kick = foot - rigid
            perp = kick - (kick @ heading) * heading
            thrust = min(32.0, 65.0 * float(perp @ perp)) * slip
            # Limit propulsive work to a fraction of transverse drag loss.
            # A leg locked to the torso cannot generate thrust.
            lateral = foot - (foot @ heading) * heading
            load = 7.0 * lateral
            power = 0.8 * float(load @ lateral)
            thrust = min(thrust, power / max(0.01, float(foot @ heading)))
            data.xfrc_applied[bid, :3] += wet * (thrust * heading - load)
