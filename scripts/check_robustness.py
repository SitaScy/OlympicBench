"""Repeat a frozen five-attempt evaluation outside the public schedule.

The seed list was generated after the reference controllers were selected.
It is now public and is suitable for regression testing, not a private holdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from olympics.core.registry import discover_events
from olympics.core.runner import evaluate_event
from olympics.core.scoring import aggregate_event_attempts, passes_event


def schedule() -> list[int]:
    return [
        1
        + int.from_bytes(
            hashlib.sha256(f"OB-independent-20261214/{i}".encode()).digest()[:4], "big"
        )
        % 2_000_000_000
        for i in range(50)
    ]


def check(event: str, workers: int) -> dict:
    seeds = schedule()
    meta = discover_events()[event].META
    policy = Path(__file__).resolve().parents[1] / "src/olympics/events" / event
    policy /= "baselines/reference_policy.py"
    digest = hashlib.sha256(policy.read_bytes()).hexdigest()
    assert len(set(seeds)) == 50 and not set(seeds).intersection(meta.eval_seeds)
    batches = []
    attempts = []
    for start in range(0, len(seeds), 10):
        result = evaluate_event(
            event,
            f"{policy}:ReferencePolicy",
            seeds=seeds[start : start + 10],
            sensor_mode="standard",
            isolated=True,
            max_workers=workers,
        )
        for a in result.attempts:
            attempts.append(
                {
                    "seed": a.seed,
                    "valid": a.valid,
                    "mark": a.raw_score if a.valid else None,
                    "integrity_ok": a.integrity_ok,
                    "errors": a.integrity_errors,
                    "fouls": [f.code for f in a.fouls],
                    "metrics": a.metrics,
                }
            )
        for i in (0, 5):
            batch = aggregate_event_attempts(meta, "reference", result.attempts[i : i + 5])
            batches.append(
                {
                    "valid": batch.valid_attempts,
                    "points": batch.normalized_score,
                    "passed": passes_event(batch),
                }
            )
        if digest != hashlib.sha256(policy.read_bytes()).hexdigest():
            raise RuntimeError("Reference policy changed during evaluation")
    return {
        "event": event,
        "policy_sha256": digest,
        "schedule": seeds,
        "batches": batches,
        "attempts": attempts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event", choices=("golf_drive", "hurdles_110m"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if os.getenv("OLYMPICS_SEED_SALT"):
        parser.error("Unset OLYMPICS_SEED_SALT to reproduce the fixed schedule")
    print(json.dumps(check(args.event, args.workers), indent=2, allow_nan=False))
