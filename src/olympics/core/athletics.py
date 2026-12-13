"""Contact and bar-plane measurements shared by athletics events."""

from __future__ import annotations

from collections.abc import Iterator

import mujoco
import numpy as np

from olympics.core.physics_hooks import G1_FOOT_BODY_NAMES


def ground_contacts(
    model: mujoco.MjModel, data: mujoco.MjData
) -> Iterator[tuple[str, int, np.ndarray]]:
    """Yield G1 body, static geom and actual touch point (including toes, heels and hands)."""
    pelvis = model.body("pelvis").id
    for contact in data.contact:
        if contact.dist > 0:
            continue
        g1, g2 = contact.geom1, contact.geom2
        if model.geom_bodyid[g2] == 0:
            g1, g2 = g2, g1
        if model.geom_bodyid[g1] != 0:
            continue
        body = model.geom_bodyid[g2]
        if model.body_rootid[body] == pelvis:
            yield model.body(body).name, g1, contact.pos


def circle_violation(
    model: mujoco.MjModel, data: mujoco.MjData, radius: float
) -> tuple[str, str] | None:
    for body, ground, point in ground_contacts(model, data):
        if model.geom(ground).name == "stopboard" or np.hypot(*point[:2]) > radius:
            code = "CIRCLE_FOUL" if body in G1_FOOT_BODY_NAMES else "CIRCLE_FALL_FOUL"
            return code, f"{body} touched the board or outside the circle at {point[:2]} m"
    return None


class BarClearance:
    """Conservative swept bounds of G1 collision geoms, including reverse crossings.

    Transform MuJoCo's local collision boxes into world AABBs and take the union
    of both endpoints per physics step. Thin parts cannot skip the plane between
    2 ms samples. This deliberately underestimates clearance for oblique meshes.
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        robot = model.body_rootid[model.geom_bodyid] == model.body("pelvis").id
        physical = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        self.gids = np.flatnonzero(robot & physical)
        self.boxes = model.geom_aabb[self.gids]
        self.low, self.high = self._bounds(data)

    def _bounds(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        rotations = data.geom_xmat[self.gids].reshape(-1, 3, 3)
        center = data.geom_xpos[self.gids] + np.einsum("ijk,ik->ij", rotations, self.boxes[:, :3])
        radius = np.einsum("ijk,ik->ij", np.abs(rotations), self.boxes[:, 3:])
        return center - radius, center + radius

    def update(self, data: mujoco.MjData, plane_x: float) -> tuple[int, float, float] | None:
        """Return lowest geom id, its lower z bound and maximum lateral reach at the plane."""
        low, high = self._bounds(data)
        swept_low = np.minimum(low, self.low)
        swept_high = np.maximum(high, self.high)
        self.low, self.high = low, high
        overlap = (swept_low[:, 0] <= plane_x) & (swept_high[:, 0] >= plane_x)
        if not overlap.any():
            return None
        i = np.argmin(np.where(overlap, swept_low[:, 2], np.inf))
        reach = max(-swept_low[overlap, 1].min(), swept_high[overlap, 1].max())
        return int(self.gids[i]), float(swept_low[i, 2]), float(reach)
