"""Compare archived single-seed recordings to displayed v1 best marks.

Run from the repository with python scripts/audit_replays.py. Missing seeds
cannot establish failure, eligibility, or the provenance of an attempt.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from olympics.replay.format import read_olyr

ROOT = Path(__file__).resolve().parents[1]
EVENTS = {
    "100m Sprint": "sprint_100m",
    "110m Hurdles": "hurdles_110m",
    "Long Jump": "long_jump",
    "High Jump": "high_jump",
    "Pole Vault": "pole_vault",
    "Race Walk": "race_walk",
    "Shot Put": "shot_put",
    "Discus Throw": "discus_throw",
    "Hammer Throw": "hammer_throw",
    "Javelin Throw": "javelin_throw",
    "Swimming": "swimming",
    "Track Cycling": "cycling",
    "Triathlon": "triathlon",
}
TELEMETRY = ("max_rigid_penetration_mm", "action_jitter_rms", "cost_of_transport")


def archived_marks() -> dict[tuple[str, str], float]:
    scores = {}
    for line in (ROOT / "docs/leaderboard.md").read_text().splitlines():
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if cells[0] == "Event":
            names = cells[2:]
        if cells[0] in EVENTS:
            for name, value in zip(names, cells[2:], strict=True):
                scores[EVENTS[cells[0]], name] = float(value.strip("*").split()[0])
    return scores


def audit() -> list[dict]:
    rows = []
    scores = archived_marks()
    for path in sorted((ROOT / "web/public/replays").rglob("*.olyr")):
        h, frames = read_olyr(path)
        if len(frames) != h["timing"]["n_frames"] or not np.isfinite(frames).all():
            raise ValueError(f"Invalid replay trajectory: {path}")
        result = h["result"]
        event = h["event"]["id"]
        agent = h["agent"]["display_name"]
        submitted = h["agent"]["source"] == "agent_submission"
        published = scores[event, agent] if submitted else None
        delta = result["normalized_score"] - published if submitted else 0
        finding = "baseline"
        if submitted:
            if not result["valid"] or not result["integrity_ok"]:
                finding = "invalid_attempt"
            elif delta > 0.055:  # rounded to hundredths vs published tenths
                finding = "above_published_best"
            elif delta < -0.055:
                finding = "below_published_best"
            else:
                finding = "consistent_with_rounding"
        rows.append(
            {
                "file": path.name,
                "event": event,
                "agent": agent,
                "seed": h["seed"],
                "frames": len(frames),
                "version": h.get("benchmark_version"),
                "telemetry": all(result["metrics"].get(k) is not None for k in TELEMETRY),
                "points": result["normalized_score"],
                "raw": result["raw_score"],
                "published": published,
                "finding": finding,
            }
        )
    return rows


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
