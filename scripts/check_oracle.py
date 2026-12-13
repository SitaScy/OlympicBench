"""Check the Linux smoke run and report the grade separately from test success."""

import json
import sys
from pathlib import Path


def check_oracle(event: str, schedule: str, directory: Path) -> None:
    review = json.loads((directory / "review.json").read_text())
    metrics = review["metrics"]
    assert metrics["event_id"].replace("_", "-") == event
    assert metrics["eligible"] and metrics["integrity_ok"], metrics
    attempts = review["result"]["attempts"]
    assert len(attempts) == metrics["total_attempts"] == 5
    assert [a["seed"] for a in attempts] == [0, 101, 202, 303, 404]
    assert all(a["integrity_ok"] for a in attempts)
    if event != "hurdles-110m":
        assert metrics["success"], metrics
        return

    # For hurdles, check the scoring contract even on platforms where the
    # controller fails to repeat its best macOS trajectory.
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
    if schedule == "public":
        assert qualified, metrics
        assert any(a["valid"] and a["metrics"]["hurdles_cleared"] == 5 for a in attempts)
    elif not qualified:
        print(f"::warning::Hurdles oracle did not qualify on the {schedule} schedule")


if __name__ == "__main__":
    check_oracle(sys.argv[1], sys.argv[2], Path("/logs/verifier"))
