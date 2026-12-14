"""Compare hammer impact resolution without changing the control clock."""

from __future__ import annotations

import json
import os

from olympics.core.runner import run_attempt
from olympics.events.hammer_throw.baselines.reference_policy import ReferencePolicy
from olympics.events.hammer_throw.event import HammerThrowEvent


class ImpactProbe(HammerThrowEvent):
    def __init__(self, slices: int):
        super().__init__()
        self.slices = slices

    def physics_subdivisions(self, model, data):
        if super().physics_subdivisions(model, data) > 1:
            return self.slices
        return 1


def probe(seed: int, slices: int) -> dict:
    event = ImpactProbe(slices)
    result = run_attempt(event, ReferencePolicy(), seed)
    return {
        "seed": seed,
        "step_ms": event.META.physics_dt * 1000 / slices,
        "valid": result.valid,
        "distance_m": result.raw_score if result.valid else None,
        "first_contact_s": event.impact_time,
        "peak_abs_qvel": round(float(event.guard.report.max_qvel_seen), 3),
        "integrity_ok": result.integrity_ok,
        "errors": result.integrity_errors,
        "fouls": [f.code for f in result.fouls],
    }


if __name__ == "__main__":
    if os.getenv("OLYMPICS_SEED_SALT"):
        raise SystemExit("Unset OLYMPICS_SEED_SALT to reproduce the contact comparison")
    # Include the five extra trials where a 2 ms collision produced a speed warning.
    seeds = (*HammerThrowEvent.META.eval_seeds, 32811, 32818, 32820, 32828, 32834)
    print(json.dumps([probe(s, k) for s in seeds for k in (1, 4, 8)], indent=2, allow_nan=False))
