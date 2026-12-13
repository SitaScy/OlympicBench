"""Generate OlympicBench scoring calibration, highlight reel, HTML leaderboard, and manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from olympics import __version__
from olympics.core.human_records import (
    compare_agent_to_human,
    export_human_records_dict,
)
from olympics.core.registry import discover_events
from olympics.core.runner import evaluate_event, load_policy_from_spec, run_attempt
from olympics.core.scoring import aggregate_event_attempts, compute_normalized_score, passes_event
from olympics.replay.format import write_olyr
from olympics.replay.recorder import TrajectoryRecorder

REPO_ROOT = Path(__file__).resolve().parents[1]
DECATHLON_IDS = {
    "shot_put",
    "javelin_throw",
    "discus_throw",
    "hammer_throw",
    "sprint_100m",
    "hurdles_110m",
    "race_walk",
    "long_jump",
    "high_jump",
    "pole_vault",
}


def sha256_tree(root: Path) -> str:
    h = hashlib.sha256()
    if not root.exists():
        return ""
    for p in sorted(root.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
            rel = p.relative_to(root).as_posix().encode("utf-8")
            h.update(rel)
            h.update(b"\x00")
            h.update(p.read_bytes())
            h.update(b"\x00")
    return h.hexdigest()


def make_title_card(
    title: str,
    subtitle: str,
    width: int = 640,
    height: int = 368,
) -> np.ndarray:
    img = Image.new("RGB", (width, height), (14, 22, 38))
    draw = ImageDraw.Draw(img)
    draw.rectangle([(24, 24), (width - 24, height - 24)], outline=(240, 196, 60), width=3)
    draw.text((48, height // 2 - 44), "OLYMPICBENCH  |  UNITREE G1 (43-DoF)", fill=(160, 195, 240))
    draw.text((48, height // 2 - 12), title, fill=(255, 255, 255))
    draw.text((48, height // 2 + 24), subtitle, fill=(245, 210, 80))
    return np.asarray(img)


def stitch_highlight_reel(
    entries: list[tuple[str, str, str, Path]],
    out_path: Path,
    fps: int = 25,
) -> Path | None:
    frames: list[np.ndarray] = []
    for title, subtitle, _, mp4_path in entries:
        if not mp4_path.exists():
            continue
        card = make_title_card(title, subtitle)
        for _ in range(fps):  # 1.0s title card
            frames.append(card)
        reader = imageio.get_reader(str(mp4_path))
        try:
            for idx, frame in enumerate(reader):
                if idx > fps * 8:  # cap each event clip at ~8s so reel stays crisp
                    break
                if frame.shape[0] != 368 or frame.shape[1] != 640:
                    frame = np.asarray(Image.fromarray(frame).resize((640, 368)))
                frames.append(frame)
        finally:
            reader.close()
    if not frames:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out_path), frames, fps=fps)
    return out_path


def render_scoring_markdown(rows: list[dict[str, Any]], totals: dict[str, Any]) -> str:
    lines = [
        "# OlympicBench — Development calibration",
        "",
        f"Generated: `{datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%SZ')}`",
        f"Total registered events: **{len(rows)}** (Unitree G1 43-DoF full-body humanoid, 5 seeds per event, standard mode, local in-process runs, public seeds).",
        "",
        "## Per-Event 3-Tier Baseline Results vs. Historical Reference Marks",
        "",
        "| Event ID (Course Scale) | Category | Unit | Null | Naive (Pts / Medal) | Reference (Best / Mean±Std / CoT / Medal) | Historical mark (OR) | Course index (Raw / Stature-Norm) |",
        "| :--- | :--- | :---: | :---: | :--- | :--- | :--- | :---: |",
    ]
    for r in rows:
        u = r["unit"]
        nu = f"{r['null']['pts']:.0f} pts"
        naive_mark = f"{r['naive']['best']:.2f}{u}" if r["naive"]["valid"] else "DNF"
        na = (
            f"{naive_mark} "
            f"({r['naive']['pts']:.0f}, {r['naive']['medal']}, {r['naive']['valid']}/{r['naive']['total']})"
        )
        ref_d = r["reference"]
        m_raw = ref_d.get("mean_raw")
        s_raw = ref_d.get("std_raw")
        ms_str = (
            f", μ={m_raw:.2f}±{s_raw:.2f}{u}" if (m_raw is not None and s_raw is not None) else ""
        )
        cot = ref_d.get("mean_cot")
        cot_str = f", CoT={cot:.2f}" if cot is not None else ""
        best = f"{ref_d['best']:.2f}{u}" if ref_d["valid"] else "DNF"
        rf = (
            f"**{best}** "
            f"(**{ref_d['pts']:.0f}**, {ref_d['medal']}, {ref_d['valid']}/{ref_d['total']}{ms_str}{cot_str})"
        )
        hcmp = r.get("human_comparison", {})
        scale_lbl = hcmp.get("scaled_course_label") or r["name"]
        h_str = f"{hcmp.get('human_wr_display', '—')} *(OR: {hcmp.get('human_or_display', '—')})*"
        pct_str = (
            f"{hcmp.get('pct_of_human_wr', 0.0):.1f}% / {hcmp.get('stature_scaled_pct', 0.0):.1f}%"
        )
        if not hcmp["comparable"]:
            h_str = pct_str = "Simulation rubric only"
        elif not ref_d["valid"]:
            pct_str = "—"
        lines.append(
            f"| `{r['event_id']}` *{scale_lbl}* | {r['category']} | {u} | {nu} | {na} | {rf} | {h_str} | {pct_str} |"
        )

    lines.extend(
        [
            "",
            "## Aggregate All-Around & Decathlon Totals",
            "",
            "These are sums of best scores, including below-pass scores. The archived v1 leaderboard used passed events only. See the manifest for separate pass counts, passed totals, individual seeds and population standard deviations.",
            "",
            f"| Tier | 10-Event Athletics Decathlon Pts | {len(rows)}-Event Full Olympics All-Around Pts |",
            "| :--- | :---: | :---: |",
            f"| `NullPolicy` | {totals['decathlon']['null']:.1f} | {totals['all']['null']:.1f} |",
            f"| `NaivePolicy` | {totals['decathlon']['naive']:.1f} | {totals['all']['naive']:.1f} |",
            f"| `ReferencePolicy` | **{totals['decathlon']['reference']:.1f}** | **{totals['all']['reference']:.1f}** |",
            "",
        ]
    )
    return "\n".join(lines)


def render_html_leaderboard(rows: list[dict[str, Any]], totals: dict[str, Any]) -> str:
    table_rows = []
    for r in rows:
        u = r["unit"]
        hcmp = r.get("human_comparison", {})
        if not hcmp["comparable"] or not r["reference"]["valid"]:
            hcmp = {}
        table_rows.append(
            f"<tr>"
            f"<td><code>{r['event_id']}</code></td>"
            f"<td>{r['name']}</td>"
            f"<td>{r['category']}</td>"
            f"<td>{r['naive']['best']:.2f} {u} ({r['naive']['pts']:.0f} pts, {r['naive']['medal']})</td>"
            f"<td><b>{r['reference']['best']:.2f} {u}</b> (<b>{r['reference']['pts']:.0f} pts</b>, {r['reference']['medal']})</td>"
            f"<td>{hcmp.get('human_wr_display', '—')}<br/><small style='color:#64748b'>{hcmp.get('human_wr_athlete', '')}</small></td>"
            + (
                f"<td>{hcmp.get('pct_of_human_wr', 0.0):.1f}% raw / <b>{hcmp.get('stature_scaled_pct', 0.0):.1f}%</b> scaled</td>"
                if hcmp
                else "<td>—</td>"
            )
            + "</tr>"
        )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="color-scheme" content="light" />
<title>OlympicBench development Leaderboard</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #f8fafc; color: #0f172a; margin: 32px; }}
  h1 {{ color: #0f172a; margin-bottom: 4px; }}
  .sub {{ color: #475569; margin-bottom: 24px; }}
  .cards {{ display: flex; gap: 16px; margin-bottom: 24px; flex-wrap: wrap; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px 20px; min-width: 220px; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04); }}
  .card .label {{ font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: 0.04em; }}
  .card .val {{ font-size: 28px; font-weight: 700; color: #1d4ed8; margin-top: 6px; }}
  table {{ width: 100%; border-collapse: collapse; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; overflow: hidden; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid #e2e8f0; text-align: left; font-size: 14px; }}
  th {{ background: #f1f5f9; color: #334155; font-weight: 600; }}
  code {{ background: #f1f5f9; color: #0f172a; padding: 2px 6px; border-radius: 4px; border: 1px solid #e2e8f0; }}
</style>
</head>
<body>
  <h1>OlympicBench development — 3D Full-Body Humanoid Leaderboard</h1>
  <div class="sub">MuJoCo + Unitree G1 (43 DoF with Dex3 Hands) &bull; {len(rows)} Olympic Events &bull; 5 Evaluation Seeds</div>
  <div class="cards">
    <div class="card"><div class="label">NullPolicy (All-Around)</div><div class="val">{totals["all"]["null"]:.1f} pts</div></div>
    <div class="card"><div class="label">NaivePolicy (All-Around)</div><div class="val">{totals["all"]["naive"]:.1f} pts</div></div>
    <div class="card"><div class="label">ReferencePolicy (All-Around)</div><div class="val">{totals["all"]["reference"]:.1f} pts</div></div>
    <div class="card"><div class="label">ReferencePolicy (Decathlon 10)</div><div class="val">{totals["decathlon"]["reference"]:.1f} pts</div></div>
  </div>
  <table>
    <thead>
      <tr><th>Event ID</th><th>Name</th><th>Category</th><th>Naive Baseline</th><th>Reference Baseline</th><th>Historical mark</th><th>Course index</th></tr>
    </thead>
    <tbody>
      {"".join(table_rows)}
    </tbody>
  </table>
</body>
</html>
"""


TIERS = ("null", "naive", "reference")


def _evaluate_tier(job: tuple[str, str, bool]):
    """Record every reference seed during grading, preserving its actual score."""
    eid, tier, videos = job
    spec = f"olympics.events.{eid}.baselines.{tier}_policy:{tier.capitalize()}Policy"
    if tier != "reference":
        return evaluate_event(eid, spec)
    event = discover_events()[eid]()
    attempts = []
    out = REPO_ROOT / "artifacts" / "replays" / eid
    out.mkdir(parents=True, exist_ok=True)
    hashes = {
        "core": sha256_tree(REPO_ROOT / "src/olympics/core"),
        "sdk": sha256_tree(REPO_ROOT / "src/olympics/sdk"),
        "event": sha256_tree(REPO_ROOT / "src/olympics/events" / eid),
    }
    for seed in event.META.eval_seeds:
        recorder = TrajectoryRecorder()
        policy = load_policy_from_spec(spec)
        result = run_attempt(event, policy, seed, recorder)
        header, frames = recorder.finish(event, result, {"id": tier, "policy_name": policy.name})
        header["source_sha256"] = hashes
        write_olyr(out / f"{tier}__s{seed}.olyr", header, frames)
        attempts.append(result)
    if videos:
        evaluate_event(eid, spec, seeds=[0], video_dir=REPO_ROOT / "artifacts" / "videos" / eid)
    return aggregate_event_attempts(event.META, policy.name, attempts)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build OlympicBench calibration report and manifest."
    )
    parser.add_argument(
        "--skip-videos", action="store_true", help="Skip MP4 video rendering for faster calibration"
    )
    parser.add_argument("--workers", type=int, default=1, help="Local CPU workers for baselines")
    args = parser.parse_args()

    if (
        os.getenv("OLYMPICS_SEED_SALT")
        or os.getenv("OLYMPICS_SENSOR_MODE", "standard") != "standard"
    ):
        parser.error("Public calibration requires unsalted seeds and standard sensor mode")
    events = discover_events()
    video_root = REPO_ROOT / "artifacts" / "videos"
    rows: list[dict[str, Any]] = []
    reel_entries: list[tuple[str, str, str, Path]] = []

    totals = {
        "all": {"null": 0.0, "naive": 0.0, "reference": 0.0},
        "decathlon": {"null": 0.0, "naive": 0.0, "reference": 0.0},
    }

    totals["passed_points"] = dict.fromkeys(TIERS, 0.0)
    totals["passed_events"] = dict.fromkeys(TIERS, 0)
    jobs = [(eid, tier, not args.skip_videos) for eid in events for tier in TIERS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = {job[:2]: pool.submit(_evaluate_tier, job) for job in jobs}

    for eid, cls in events.items():
        m = cls.META
        print(f"Evaluating {eid} ({m.name})...", flush=True)
        tier_data: dict[str, Any] = {}
        ref_mp4: Path | None = None
        for tier in TIERS:
            vdir = (video_root / eid) if (tier == "reference" and not args.skip_videos) else None
            res = results[eid, tier].result()
            passed = passes_event(res)
            if passed:
                totals["passed_points"][tier] += res.normalized_score
                totals["passed_events"][tier] += 1
            tier_data[tier] = {
                "best": float(res.best_raw_score) if np.isfinite(res.best_raw_score) else 0.0,
                "mean_raw": res.mean_raw_score,
                "std_raw": res.std_raw_score,
                "pts": float(res.normalized_score),
                "mean_pts": float(res.mean_normalized_score),
                "std_pts": float(res.std_normalized_score),
                "mean_cot": res.mean_cost_of_transport,
                "medal": res.medal,
                "valid": int(res.valid_attempts),
                "total": int(res.total_attempts),
                "passed": passed,
                "attempts": [
                    {
                        "seed": a.seed,
                        "valid": a.valid,
                        "raw": a.raw_score if a.valid else None,
                        "pts": round(
                            compute_normalized_score(a.raw_score, m, a.valid, a.partial_progress), 2
                        )
                        if a.integrity_ok
                        else 0.0,
                        "fouls": [f.code for f in a.fouls],
                        "integrity_errors": a.integrity_errors,
                    }
                    for a in res.attempts
                ],
            }
            totals["all"][tier] += float(res.normalized_score)
            if eid in DECATHLON_IDS:
                totals["decathlon"][tier] += float(res.normalized_score)
            if tier == "reference" and vdir is not None:
                mp4s = sorted(vdir.glob("*.mp4"))
                if mp4s:
                    ref_mp4 = mp4s[0]

        hcmp = compare_agent_to_human(
            eid,
            tier_data["reference"]["best"],
            valid=tier_data["reference"]["valid"] > 0,
        )
        row = {
            "event_id": eid,
            "name": m.name,
            "category": m.category,
            "unit": m.unit,
            "higher_is_better": m.higher_is_better,
            "bronze": m.bronze_threshold,
            "silver": m.silver_threshold,
            "gold": m.gold_threshold,
            "wr": m.world_record_anchor,
            "eval_seeds": list(m.eval_seeds),
            "human_comparison": hcmp,
            **tier_data,
        }
        rows.append(row)
        if ref_mp4 is not None:
            sub = f"Reference: {tier_data['reference']['best']:.2f} {m.unit} | {tier_data['reference']['pts']:.0f} pts ({tier_data['reference']['medal']})"
            reel_entries.append((f"{m.name} ({eid})", sub, eid, ref_mp4))

    for bucket in ("all", "decathlon", "passed_points"):
        totals[bucket] = {tier: round(v, 2) for tier, v in totals[bucket].items()}

    # Write docs/SCORING.md
    scoring_md = REPO_ROOT / "docs" / "SCORING.md"
    scoring_md.write_text(render_scoring_markdown(rows, totals), encoding="utf-8")
    print(f"Wrote {scoring_md}")

    # Write artifacts/baselines_leaderboard.html
    html_path = REPO_ROOT / "artifacts" / "baselines_leaderboard.html"
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(render_html_leaderboard(rows, totals), encoding="utf-8")
    print(f"Wrote {html_path}")

    # Stitch highlight reel
    reel_path = stitch_highlight_reel(reel_entries, REPO_ROOT / "artifacts" / "highlight_reel.mp4")
    if reel_path is not None:
        print(f"Wrote {reel_path}")

    # Write benchmark_manifest.json
    menagerie_commit = ""
    mc_file = REPO_ROOT / "assets" / "menagerie" / "MENAGERIE_COMMIT.txt"
    if mc_file.exists():
        menagerie_commit = mc_file.read_text(encoding="utf-8").strip()

    manifest = {
        "benchmark": "olympicbench",
        "version": __version__,
        "scoring_revision": "course-anchors-v2",
        "runtime": {"mujoco": mujoco.__version__, "numpy": np.__version__},
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "humanoid_model": "assets/menagerie/unitree_g1/g1_with_hands.xml",
        "menagerie_commit": menagerie_commit,
        "core_sha256": sha256_tree(REPO_ROOT / "src" / "olympics" / "core"),
        "sdk_sha256": sha256_tree(REPO_ROOT / "src" / "olympics" / "sdk"),
        "assets_sha256": sha256_tree(REPO_ROOT / "assets" / "menagerie" / "unitree_g1"),
        "event_count": len(rows),
        "totals": totals,
        "certified_human_records": export_human_records_dict(),
        "events": {
            r["event_id"]: {
                **r,
                "code_sha256": sha256_tree(
                    REPO_ROOT / "src" / "olympics" / "events" / r["event_id"]
                ),
            }
            for r in rows
        },
    }
    manifest_path = REPO_ROOT / "benchmark_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
