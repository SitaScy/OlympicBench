"""Check the Linux smoke run and report the grade separately from test success."""

import json
import sys
from pathlib import Path


def check_oracle(event: str, schedule: str, directory: Path) -> None:
    review = json.loads((directory / "review.json").read_text())
    metrics = review["metrics"]
    assert metrics["event_id"].replace("_", "-") == event
    assert schedule in {"public", "salted"}
    assert metrics["eligible"], metrics
    attempts = review["result"]["attempts"]
    # Preserve the schedule and failed attempts in the job log, even on a failed grade.
    report = {
        "schedule": schedule,
        "event": event,
        "success": metrics["success"],
        "points": metrics["normalized_score"],
        "valid": metrics["valid_attempts"],
        "attempts": [
            {
                "seed": a["seed"],
                "mark": a["raw_score"] if a["valid"] else None,
                "fouls": [f["code"] for f in a["fouls"]],
                "integrity_ok": a["integrity_ok"],
                "warnings": a["metrics"].get("integrity_warnings", []),
            }
            for a in attempts
        ],
    }
    print("OLYMPICBENCH_GRADE " + json.dumps(report, allow_nan=False), flush=True)
    assert metrics["integrity_ok"], metrics
    assert sum(a["valid"] for a in attempts) == metrics["valid_attempts"] >= 3, metrics
    assert metrics["normalized_score"] >= 650 and metrics["reward"] == 1.0, metrics
    assert metrics["medal"] in {"SILVER", "GOLD", "WORLD_RECORD"}, metrics
    assert len(attempts) == metrics["total_attempts"] == 5
    assert [a["seed"] for a in attempts] == [0, 101, 202, 303, 404]
    assert all(a["integrity_ok"] for a in attempts)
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
    check_oracle(sys.argv[1], sys.argv[2], Path("/logs/verifier"))
