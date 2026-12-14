"""Check the Linux smoke run and report the grade separately from test success."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

from olympics.core.base_event import derive_salted_seed
from olympics.core.registry import get_event_class
from olympics.core.scoring import compute_medal, compute_normalized_score

SCHEDULES = {"public": "", "salted": "ci-smoke-only"}
SEEDS = [0, 101, 202, 303, 404]


def check_oracle(event: str, schedule: str, directory: Path, silver: float) -> None:
    if not __debug__:
        raise RuntimeError("Oracle checks require Python assertions")
    assert schedule in SCHEDULES and os.getenv("OLYMPICS_SEED_SALT", "") == SCHEDULES[schedule], (
        "Verifier salt does not match the requested schedule"
    )
    event_id = event.replace("-", "_")
    meta = get_event_class(event_id).META
    assert meta.silver_threshold == silver, "Sealed silver threshold differs from checkout"
    payload = (directory / "review.json").read_bytes()
    review = json.loads(payload)
    metrics = review["metrics"]
    result = review.get("result", {})
    attempts = result.get("attempts", [])
    # Preserve the schedule and failed attempts in the job log, even on a failed grade.
    report = {
        "schedule": schedule,
        "event": event,
        "review_sha256": hashlib.sha256(payload).hexdigest(),
        "effective_seeds": [derive_salted_seed(s, meta.nominal_seed) for s in SEEDS],
        "silver_threshold": silver,
        "reward": metrics["reward"],
        "medal": metrics["medal"],
        "raw_score": metrics["raw_score"],
        "success": metrics["success"],
        "points": metrics["normalized_score"],
        "valid": metrics["valid_attempts"],
        "attempts": [
            {
                "seed": a["seed"],
                "valid": a["valid"],
                "mark": a["raw_score"] if a["valid"] else None,
                "fouls": [f["code"] for f in a["fouls"]],
                "integrity_ok": a["integrity_ok"],
                "integrity_errors": a["integrity_errors"],
                "warnings": a["metrics"].get("integrity_warnings", []),
            }
            for a in attempts
        ],
    }
    print("OLYMPICBENCH_GRADE " + json.dumps(report, allow_nan=False), flush=True)
    assert metrics["eligible"] is True and metrics["integrity_ok"] is True, metrics
    for filename in ("metrics.json", "instance_details.json"):
        assert json.loads((directory / filename).read_text()) == metrics, filename
    assert json.loads((directory / "reward.json").read_text()) == {
        "reward": metrics["reward"],
        "normalized_score": metrics["normalized_score"],
    }, "reward.json"
    assert metrics["event_id"] == result["event_id"] == event_id
    assert metrics["total_attempts"] == result["total_attempts"] == len(SEEDS)
    assert [a["seed"] for a in attempts] == SEEDS
    marks = []
    for a in attempts:
        assert a["event_id"] == event_id and a["unit"] == metrics["unit"] == meta.unit
        assert a["higher_is_better"] is meta.higher_is_better
        assert a["integrity_ok"] is True and not a["integrity_errors"]
        assert isinstance(a["valid"], bool)
        if a["valid"]:
            assert math.isfinite(a["raw_score"]) and not a["fouls"]
            marks.append(a["raw_score"])
    assert len(marks) == result["valid_attempts"] == metrics["valid_attempts"] >= 3, metrics
    best = (max if meta.higher_is_better else min)(marks)
    assert best == result["best_raw_score"] == metrics["raw_score"]
    assert best >= silver if meta.higher_is_better else best <= silver, metrics
    points = round(compute_normalized_score(best, meta, valid=True), 2)
    assert points == result["normalized_score"] == metrics["normalized_score"] >= 650, metrics
    assert compute_medal(best, meta, valid=True) == result["medal"] == metrics["medal"]
    assert metrics["medal"] in {"SILVER", "GOLD", "WORLD_RECORD"}, metrics
    assert metrics["success"] is True and metrics["reward"] == 1.0, metrics
    if event == "golf-drive":
        carries = []
        for a in attempts:
            m = a["metrics"]
            print(
                schedule,
                a["seed"],
                a["valid"],
                m["smash_factor"],
                a["raw_score"],
                m["max_club_ball_penetration_mm"],
                m["max_club_turf_penetration_mm"],
            )
            if a["valid"]:
                assert 0 < m["smash_factor"] <= 1.48
                assert 0 < m["max_club_ball_penetration_mm"] < 5
                assert m["club_ball_contact_steps"] >= 10
                assert m["max_club_turf_penetration_mm"] < 10.0
                assert abs(m["impact_xy"][1]) <= 12
                carries.append(a["raw_score"])
        assert len(carries) == metrics["valid_attempts"]
        qualified = len(carries) >= 3 and max(carries) >= 80
        assert metrics["success"] == qualified
        assert metrics["reward"] == float(qualified)
        assert qualified, metrics
        assert any(a["seed"] != 0 and a["valid"] and a["raw_score"] >= 80 for a in attempts)
        return
    if event != "hurdles-110m":
        assert metrics["success"], metrics
        return

    # Both schedules must qualify. At least one public run must clear all bars.
    times = []
    for a in attempts:
        m = a["metrics"]
        print(schedule, a["seed"], a["valid"], m["hurdles_knocked"], a["raw_score"])
        if a["valid"]:
            assert m["hurdles_passed"] == 5
            assert m["knock_penalty_s"] == 1.5 * m["hurdles_knocked"]
            assert abs(a["raw_score"] - m["race_time_s"] - m["knock_penalty_s"]) < 1e-4
            times.append(a["raw_score"])
    assert len(times) == metrics["valid_attempts"]
    qualified = len(times) >= 3 and min(times) <= 16.0
    assert metrics["success"] == qualified
    assert metrics["reward"] == float(qualified)
    assert qualified, metrics
    if schedule == "public":
        assert any(a["valid"] and a["metrics"]["hurdles_cleared"] == 5 for a in attempts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event")
    parser.add_argument("schedule", choices=SCHEDULES)
    parser.add_argument("--silver", required=True, type=float)
    parser.add_argument("--directory", type=Path, default=Path("/logs/verifier"))
    args = parser.parse_args()
    check_oracle(args.event, args.schedule, args.directory, args.silver)
