"""Check source fingerprints and optionally every regenerated reference replay."""

import argparse
import json
from pathlib import Path

import numpy as np

from olympics import __version__
from olympics.core.registry import discover_events
from olympics.replay.format import read_olyr

if __package__:
    from .build_report import TIERS, sha256_tree
else:
    from build_report import TIERS, sha256_tree

ROOT = Path(__file__).resolve().parents[1]


def verify(with_replays: bool) -> None:
    manifest = json.loads((ROOT / "benchmark_manifest.json").read_text())
    source = ROOT / "src/olympics"
    assert manifest["version"] == __version__
    assert manifest["assets_sha256"] == sha256_tree(ROOT / "assets/menagerie/unitree_g1")
    hashes = {key: sha256_tree(source / key) for key in ("core", "sdk")}
    for key, digest in hashes.items():
        assert manifest[f"{key}_sha256"] == digest, key
    events = discover_events()
    assert set(events) == set(manifest["events"])
    count = 0
    for eid, cls in events.items():
        row = manifest["events"][eid]
        hashes["event"] = sha256_tree(source / "events" / eid)
        assert hashes["event"] == row["code_sha256"], eid
        assert row["eval_seeds"] == list(cls.META.eval_seeds), eid
        for tier in TIERS:
            scores = row[tier]
            tries = scores["attempts"]
            assert [a["seed"] for a in tries] == row["eval_seeds"], (eid, tier)
            assert sum(a["valid"] for a in tries) == scores["valid"], (eid, tier)
            points = [a["pts"] for a in tries]
            assert max(points) == scores["pts"], (eid, tier)
            assert abs(np.mean(points) - scores["mean_pts"]) < 0.011, (eid, tier)
            assert abs(np.std(points) - scores["std_pts"]) < 0.011, (eid, tier)
        if not with_replays:
            continue
        for attempt in row["reference"]["attempts"]:
            path = ROOT / "artifacts/replays" / eid / f"reference__s{attempt['seed']}.olyr"
            header, frames = read_olyr(path)
            result = header["result"]
            assert header["source_sha256"] == hashes, path
            assert header["benchmark_version"] == manifest["version"], path
            assert header["scoring_revision"] == manifest["scoring_revision"], path
            assert header["event"]["id"] == eid and header["seed"] == attempt["seed"], path
            assert np.isfinite(frames).all() and len(frames) == header["timing"]["n_frames"], path
            assert result["valid"] == attempt["valid"], path
            assert result["normalized_score"] == attempt["pts"], path
            assert [f["code"] for f in result["fouls"]] == attempt["fouls"], path
            finish = [m for m in header["marks"] if m["kind"] == "finish"]
            if attempt["valid"]:
                assert result["raw_score"] == attempt["raw"], path
                if not cls.META.higher_is_better:
                    assert [m["value"] for m in finish] == [attempt["raw"]], path
                if eid == "javelin_throw":
                    marks = [m["value"] for m in header["marks"] if m["kind"] == "landing_mark"]
                    assert marks == [attempt["raw"]], path
            else:
                assert not finish, path
            count += 1
    print(f"Verified {len(events)} event calibrations and {count} reference replays.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replays", action="store_true")
    verify(parser.parse_args().replays)
