"""Repeat a frozen five-attempt evaluation outside the public schedule.

The seed list was generated after the reference controllers were selected.
It is now public and is suitable for regression testing, not a private holdout.
Use --schedule-file to repeat an independently committed 50-seed JSON list.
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


def read_schedule(path: Path | None, public: tuple[int, ...]) -> list[int]:
    seeds = schedule() if path is None else json.loads(path.read_bytes())
    if not isinstance(seeds, list) or len(seeds) != 50:
        raise ValueError("Expected a JSON array of exactly 50 seeds")
    if any(type(s) is not int or not 0 < s < 2**31 for s in seeds):
        raise ValueError("Seeds must be positive signed 32-bit integers")
    if len(set(seeds)) != 50 or not set(seeds).isdisjoint(public):
        raise ValueError("Use distinct seeds outside the public schedule")
    return seeds


def check(event: str, workers: int, schedule_file: Path | None = None) -> dict:
    meta = discover_events()[event].META
    policy = Path(__file__).resolve().parents[1] / "src/olympics/events" / event
    policy /= "baselines/reference_policy.py"
    digest = hashlib.sha256(policy.read_bytes()).hexdigest()
    seeds = read_schedule(schedule_file, meta.eval_seeds)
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
        if [a.seed for a in result.attempts] != seeds[start : start + 10]:
            raise RuntimeError("Attempt order differs from the frozen seed schedule")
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
    qualified = sum(
        a["valid"] and a["integrity_ok"] and (
            a["mark"] >= meta.silver_threshold if meta.higher_is_better
            else a["mark"] <= meta.silver_threshold
        )
        for a in attempts
    )
    return {
        "event": event,
        "silver_attempts": qualified,
        "qualified_groups": sum(batch["passed"] for batch in batches),
        "schedule_sha256": hashlib.sha256((json.dumps(seeds) + "\n").encode()).hexdigest(),
        "policy_sha256": digest,
        "schedule": seeds,
        "batches": batches,
        "attempts": attempts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event", choices=("golf_drive", "hurdles_110m"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--schedule-file", type=Path, help="JSON list of 50 distinct non-public seeds")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if os.getenv("OLYMPICS_SEED_SALT"):
        parser.error("Unset OLYMPICS_SEED_SALT to reproduce the fixed schedule")
    print(json.dumps(check(args.event, args.workers, args.schedule_file), indent=2, allow_nan=False))
