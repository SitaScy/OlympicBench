"""Evidence checks for v1 single-attempt recordings and the archived leaderboard."""

import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("audit_replays", ROOT / "scripts/audit_replays.py")
assert SPEC is not None and SPEC.loader is not None
archive = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(archive)


@pytest.fixture(scope="module")
def rows():
    return archive.audit()


def test_v1_archive_inventory_and_discrepancies(rows):
    assert len(archive.archived_marks()) == 13 * 5
    assert sum(row["frames"] for row in rows) == 30019
    assert Counter(row["finding"] for row in rows) == {
        "baseline": 38,
        "invalid_attempt": 10,
        "consistent_with_rounding": 25,
        "below_published_best": 3,
        "above_published_best": 4,
    }
    expected = {
        "high_jump": ("Gemini 4 Neon", 0, 1.4429, 951.67, 951.3, 0.37, "36f36d3cd98e"),
        "pole_vault": ("GPT 6 Astra", 101, 0.9304, 734.0, 726.0, 8.0, "cb44097b8366"),
        "sprint_100m": ("GPT 6.1 Sol", 202, 16.6349, 591.61, 0.0, 591.61, "de8a5f4acab4"),
        "swimming": ("GPT 6 Astra", 303, 16.594, 869.25, 869.1, 0.15, "dc31ce54fc92"),
    }
    for item in archive.discrepancies(rows):
        assert item["recomputed_v1_points"] == item["points"]
        assert expected.pop(item["event"]) == (
            item["agent"],
            item["seed"],
            item["raw"],
            item["points"],
            item["published"],
            item["delta"],
            item["sha256"][:12],
        )
    assert not expected


def test_saved_export_must_match_every_model_score_and_recording(rows):
    # No network dependency. Reconstruct the website's model-cell schema from the archive.
    index = json.loads((ROOT / "web/public/replays/index.json").read_text())
    agents = {
        item["agent_id"]: item["display_name"]
        for item in index["entries"]
        if item["source"] == "agent_submission"
    }
    scores = archive.archived_marks()
    links = {
        (item["event"], item["agent_id"]): "/watch/replays/" + item["path"]
        for item in index["entries"]
        if item["source"] == "agent_submission"
    }
    export = {
        "benchmark": "OlympicBench",
        "version": "v1.3.0",
        "models": [{"id": key, "name": name, "kind": "agent"} for key, name in agents.items()],
        "events": [
            {
                "id": event,
                "results": {
                    key: {"points": scores[event, name], "replay": links.get((event, key))}
                    for key, name in agents.items()
                },
            }
            for event in archive.EVENTS.values()
        ],
    }
    archive.check_export(rows, export)
    sprint = export["events"][0]["results"]["gpt-6.1-sol_reasoning_high"]
    sprint["points"] = 591.61
    with pytest.raises(ValueError, match="points mismatch"):
        archive.check_export(rows, export)
    sprint["points"] = 0.0
    sprint["replay"] = None
    with pytest.raises(ValueError, match="replay link mismatch"):
        archive.check_export(rows, export)
    export["events"].pop(0)
    with pytest.raises(ValueError, match="Incomplete"):
        archive.check_export(rows, export)


def test_missing_archive_recording_fails_closed(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "leaderboard.md").write_text((ROOT / "docs/leaderboard.md").read_text())
    replay_dir = tmp_path / "web/public/replays"
    replay_dir.mkdir(parents=True)
    (replay_dir / "index.json").write_text('{"entries":[{"path":"example.olyr"}]}')
    monkeypatch.setattr(archive, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="Missing replay files"):
        archive.audit()


def test_reconciliation_ties_new_runs_to_original_summaries_and_frames(rows):
    evidence = json.loads((ROOT / "docs/leaderboard-reconciliation.json").read_text())
    diffs = archive.discrepancies(rows)
    archive.verify_reconciliation(diffs, evidence)
    assert len({row["policy_sha256"] for row in evidence["candidates"]}) == 5
    assert {row["role"] for row in evidence["candidates"]} == {"standings", "earlier_sprint"}
    (earlier,) = (r for r in evidence["candidates"] if r["role"] == "earlier_sprint")
    assert earlier["event"] == "sprint_100m"
    assert earlier["historical_summary"]["normalized_score"] == 11.93
    earlier["rerun_points"][2] = 0.0
    with pytest.raises(ValueError, match="historical summary"):
        archive.verify_reconciliation(diffs, evidence)
    evidence["featured_replays"]["swimming"]["shared_frames_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Changed replay"):
        archive.verify_reconciliation(diffs, evidence)
