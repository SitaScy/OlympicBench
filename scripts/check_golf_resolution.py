"""Measure sensitivity to the integration step around a golf strike.

The nominal outer step is 2 ms. Refine it from 720 to 800 ms after the
address phase, covering the strike and start of recovery. Independently
halve the contact step to distinguish collision and gait sensitivity.
"""

from __future__ import annotations

import json
from dataclasses import replace

from olympics.core.runner import run_attempt
from olympics.events.golf_drive.baselines.reference_policy import ADDRESS_S, ReferencePolicy
from olympics.events.golf_drive.event import GolfDriveEvent


class ResolutionProbe(GolfDriveEvent):
    def __init__(self, refinement: int, contact_refinement: int = 1) -> None:
        super().__init__()
        self.refinement = refinement
        self.impact_dt /= contact_refinement

    def step(self, action, policy_elapsed_ms=0.0):
        assert self.model is not None
        # Use an instance-local copy of the
        # metadata so the verifier and other events never change their clock.
        nominal = GolfDriveEvent.META
        tick = self.step_count - round(ADDRESS_S / nominal.control_dt)
        factor = self.refinement if 36 <= tick < 40 else 1
        self.META = replace(nominal, physics_dt=nominal.physics_dt / factor)
        self.model.opt.timestep = self.META.physics_dt
        return super().step(action, policy_elapsed_ms)


def probe(seed: int, refinement: int, contact_refinement: int = 1) -> dict:
    event = ResolutionProbe(refinement, contact_refinement)
    result = run_attempt(event, ReferencePolicy(), seed)
    m = result.metrics
    return {
        "seed": seed,
        "outer_step_ms": 1000 * GolfDriveEvent.META.physics_dt / refinement,
        "contact_step_us": 1e6 * event.impact_dt,
        "valid": result.valid,
        "integrity_ok": result.integrity_ok,
        "fouls": [f.code for f in result.fouls],
        "carry_m": result.raw_score if result.valid else None,
        "impact_xy": m["impact_xy"],
        "strike_time": m["strike_time"],
        "launch_speed_mps": m["launch_speed_mps"],
        "launch_angle_deg": m["launch_angle_deg"],
        "smash_factor": m["smash_factor"],
        "club_ball_mm": m["max_club_ball_penetration_mm"],
        "club_turf_mm": m["max_club_turf_penetration_mm"],
    }


if __name__ == "__main__":
    rows = [
        probe(s, k, c)
        for s in GolfDriveEvent.META.eval_seeds
        for k, c in ((1, 1), (2, 1), (4, 1), (8, 1), (1, 2))
    ]
    print(json.dumps(rows, indent=2, allow_nan=False))
