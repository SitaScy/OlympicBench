"""Measure sensitivity to the integration step around a golf strike.

The public grade always uses 2 ms. This diagnostic keeps the same 50 Hz
controller and refines the entire simulation from 720 to 800 ms, covering
the reference policy's strike and the start of its recovery step.
"""

from __future__ import annotations

import json
from dataclasses import replace

from olympics.core.runner import run_attempt
from olympics.events.golf_drive.baselines.reference_policy import ReferencePolicy
from olympics.events.golf_drive.event import GolfDriveEvent


class ResolutionProbe(GolfDriveEvent):
    def __init__(self, refinement: int) -> None:
        super().__init__()
        self.refinement = refinement

    def step(self, action, policy_elapsed_ms=0.0):
        assert self.model is not None
        # Intervals 36..39 at 20 ms each. Use an instance-local copy of the
        # metadata so the verifier and other events never change their clock.
        nominal = GolfDriveEvent.META
        factor = self.refinement if 36 <= self.step_count < 40 else 1
        self.META = replace(nominal, physics_dt=nominal.physics_dt / factor)
        self.model.opt.timestep = self.META.physics_dt
        return super().step(action, policy_elapsed_ms)


def probe(seed: int, refinement: int) -> dict:
    result = run_attempt(ResolutionProbe(refinement), ReferencePolicy(), seed)
    m = result.metrics
    return {
        "seed": seed,
        "impact_step_ms": 1000 * GolfDriveEvent.META.physics_dt / refinement,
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
    rows = [probe(s, k) for s in GolfDriveEvent.META.eval_seeds for k in (1, 2, 4, 8)]
    print(json.dumps(rows, indent=2, allow_nan=False))
