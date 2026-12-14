"""Compare archived single-seed recordings to displayed v1 best marks.

Run from the repository with python scripts/audit_replays.py. Missing seeds
cannot establish failure, eligibility, or the provenance of an attempt.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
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

# Frozen from e4ad1b2, benchmark_manifest.json and core/scoring.py. The
# first column is the zero-point mark (max(time limit, 1.6 * bronze) for
# races). Importing today's score function would silently change the audit.
V1_MARKS = {
    "sprint_100m": (35.2, 22.0, 15.0, 11.0, 7.5),
    "hurdles_110m": (40.0, 24.0, 16.0, 11.5, 8.5),
    "race_walk": (41.6, 26.0, 21.0, 18.0, 14.5),
    "long_jump": (0, 0.6, 1.15, 1.65, 2.4),
    "high_jump": (0, 0.48, 0.68, 0.86, 1.72),
    "pole_vault": (0, 0.65, 0.88, 1.0, 1.2),
    "shot_put": (0, 1.5, 3.0, 4.8, 16.5),
    "discus_throw": (0, 2.0, 6.0, 11.5, 52.9),
    "hammer_throw": (0, 4.0, 7.5, 11.0, 16.5),
    "javelin_throw": (0, 1.6, 3.2, 4.6, 25.0),
    "swimming": (45.0, 26.5, 20.5, 17.5, 10.44),
    "cycling": (35.0, 13.0, 9.2, 7.2, 5.2),
    "triathlon": (65.0, 35.0, 26.0, 20.0, 15.0),
}


def v1_points(event: str, raw: float) -> float:
    """Check normalization of a valid mark, without rejudging the trajectory."""
    marks = V1_MARKS[event]
    direction = 1 if marks[0] == 0 else -1
    if raw <= 0 or not np.isfinite(raw):
        raise ValueError(f"Invalid raw mark for {event}: {raw}")
    anchors = zip(marks, (0, 400, 650, 850, 1000), strict=True)
    for (x0, y0), (x1, y1) in itertools.pairwise(anchors):
        if direction * (raw - x1) <= 0 or y1 == 1000:
            score = y0 + (raw - x0) * (y1 - y0) / (x1 - x0)
            return round(min(1200.0, max(0.0, score)), 2)
    raise ValueError(f"Incomplete v1 scoring anchors for {event}")


def archived_marks() -> dict[tuple[str, str], float]:
    scores = {}
    names = []
    for line in (ROOT / "docs/leaderboard.md").read_text().splitlines():
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if cells[:2] == ["Event", "Human world record"]:
            names = cells[2:]
        if names and not line.strip():
            break
        if names and cells[0] in EVENTS:
            for name, value in zip(names, cells[2:], strict=True):
                scores[EVENTS[cells[0]], name] = float(value.strip("*").split()[0])
    return scores


def audit() -> list[dict]:
    rows = []
    scores = archived_marks()
    root = ROOT / "web/public/replays"
    entries = json.loads((root / "index.json").read_text())["entries"]
    index = {entry["path"]: entry for entry in entries}
    if len(index) != len(entries):
        raise ValueError("Duplicate replay path in index")
    for path in sorted(root.rglob("*.olyr")):
        h, frames = read_olyr(path)
        if len(frames) != h["timing"]["n_frames"] or not np.isfinite(frames).all():
            raise ValueError(f"Invalid replay trajectory: {path}")
        result = h["result"]
        event = h["event"]["id"]
        agent = h["agent"]["display_name"]
        submitted = h["agent"]["source"] == "agent_submission"
        entry = index.pop(path.relative_to(root).as_posix(), None)
        expected = {
            "event": event,
            "agent_id": h["agent"]["id"],
            "display_name": agent,
            "seed": h["seed"],
            "source": h["agent"]["source"],
            "valid": result["valid"],
            "raw_score": result["raw_score"],
            "normalized_score": result["normalized_score"],
            "bytes": path.stat().st_size,
        }
        if entry is None or any(entry[k] != v for k, v in expected.items()):
            raise ValueError(f"Replay index mismatch: {path}")
        published = scores[event, agent] if submitted else None
        delta = result["normalized_score"] - published if submitted else 0
        finding = "baseline"
        if submitted:
            if not result["valid"] or not result["integrity_ok"]:
                finding = "invalid_attempt"
            elif v1_points(event, result["raw_score"]) != result["normalized_score"]:
                raise ValueError(f"Replay score differs from v1 normalization: {path}")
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
    if index:
        raise ValueError(f"Missing replay files: {sorted(index)}")
    return rows


def check_export(rows: list[dict], export: dict) -> None:
    """Compare all published model cells and replay links with a saved site export."""
    if export["benchmark"] != "OlympicBench" or export["version"] != "v1.3.0":
        raise ValueError("Expected the OlympicBench v1.3.0 leaderboard export")
    names = {m["id"]: m["name"] for m in export["models"] if m["kind"] == "agent"}
    scores = {k: v for k, v in archived_marks().items() if k[1] != "Reference policy"}
    links = {
        (r["event"], r["agent"]): f"/watch/replays/{r['event']}/{r['file']}"
        for r in rows
        if r["published"] is not None
    }
    for event in export["events"]:
        for agent_id, name in names.items():
            key = event["id"], name
            cell = event["results"][agent_id]
            if key not in scores or cell["points"] != scores.pop(key):
                raise ValueError(f"Published points mismatch: {key}")
            if cell["replay"] != links.pop(key, None):
                raise ValueError(f"Published replay link mismatch: {key}")
    if scores or links:
        raise ValueError("Incomplete leaderboard export")


def discrepancies(rows: list[dict]) -> list[dict]:
    evidence = []
    for row in rows:
        if row["finding"] != "above_published_best":
            continue
        path = ROOT / "web/public/replays" / row["event"] / row["file"]
        evidence.append(
            {
                **row,
                "delta": round(row["points"] - row["published"], 2),
                "recomputed_v1_points": v1_points(row["event"], row["raw"]),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    return evidence


def verify_reconciliation(differences: list[dict], evidence: dict) -> None:
    """Compare the supplied rerun marks with the archived summary, without running policies."""
    if evidence["seeds"] != [0, 101, 202, 303, 404] or evidence["salted"]:
        raise ValueError("Expected the public rerun schedule")
    snapshots = evidence["featured_replays"]
    if set(snapshots) != {r["event"] for r in differences}:
        raise ValueError("Featured replay coverage changed")
    published = {}
    for row in differences:
        event = row["event"]
        snapshot = snapshots[event]
        path = ROOT / "web/public/replays" / event / row["file"]
        _, frames = read_olyr(path)
        digest = hashlib.sha256(frames.astype("<f4", copy=False).tobytes()).hexdigest()
        if (
            snapshot["file"] != row["file"]
            or snapshot["file_sha256"] != row["sha256"]
            or snapshot["shared_frames_sha256"] != digest
        ):
            raise ValueError(f"Changed replay evidence for {event}")
        published[event, row["agent"]] = row["published"]

    for candidate in evidence["candidates"]:
        event = candidate["event"]
        raw = candidate["rerun_raw"]
        points = candidate["rerun_points"]
        if len(raw) != len(points) or len(raw) != len(evidence["seeds"]):
            raise ValueError(f"Incomplete rerun for {event}")
        for mark, score in zip(raw, points, strict=True):
            if mark is not None and v1_points(event, mark) != score:
                raise ValueError(f"Incorrect rerun points for {event}")
        valid = [x for x in raw if x is not None]
        best = (max if V1_MARKS[event][0] == 0 else min)(valid, default=None)
        # All-invalid runs retain the best partial credit, including the earlier sprint.
        score = v1_points(event, best) if valid else max(points)
        summary = candidate["historical_summary"]
        expected = {
            "raw_score": best,
            "normalized_score": score,
            "valid_attempts": len(valid),
            "mean_normalized_score": round(float(np.mean(points)), 2),
            "std_normalized_score": round(float(np.std(points)), 2),
            "mean_raw_score": round(float(np.mean(valid)), 4) if valid else None,
            "std_raw_score": round(float(np.std(valid)), 4) if valid else None,
            "integrity_ok": candidate["rerun_integrity_ok"],
            "success": score >= 650 and len(valid) >= 3 and candidate["rerun_integrity_ok"],
        }
        if any(summary[k] != value for k, value in expected.items()):
            raise ValueError(f"Rerun and historical summary differ for {event}")
        if (
            candidate["role"] == "standings"
            and published.pop((event, candidate["agent"]), None) != round(score, 1)
        ):
            raise ValueError(f"Rerun and published score differ for {event}")
    if published:
        raise ValueError(f"Missing reruns: {sorted(published)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--discrepancies", action="store_true", help="Show only higher scores with hashes"
    )
    parser.add_argument("--leaderboard-json", type=Path, help="Check a saved v1.3.0 site export")
    args = parser.parse_args()
    records = audit()
    if args.leaderboard_json:
        check_export(records, json.loads(args.leaderboard_json.read_text()))
    output = discrepancies(records) if args.discrepancies else records
    if args.discrepancies:
        verify_reconciliation(
            output, json.loads((ROOT / "docs/leaderboard-reconciliation.json").read_text())
        )
    print(json.dumps(output, indent=2, allow_nan=False))
