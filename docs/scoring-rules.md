# Scoring rules

Development revision `course-anchors-v2` preserves the bronze (400), silver (650) and gold (850) thresholds. The 1000-point target for metres and seconds uses the project's [course reference](HUMAN_RECORDS.md), including estimated splits. Judged points use simulation-specific targets. The legacy enum `WORLD_RECORD` denotes reaching the simulation target.

- A valid timed finish earns at least 351 points. From the slower of the episode limit and 1.6 times the bronze time, the curve rises linearly from 351 to 400. Field events start at zero. Freestyle skiing also protects completed jumps from being outranked by partial attempts.
- Medal intervals through gold are linear. Let x be the improvement beyond gold divided by the gold-to-target gap. The score is 850 + 150 × log(1 + kx) / log(1 + k), capped at 1200. We choose k so the marginal points at gold match the silver-to-gold slope whenever the linear slope would drop. Otherwise the interval stays linear (k = 0).
- Best valid points determine the medal. With no valid attempt, seven timed events and freestyle skiing may award up to 350 points from eligible partial progress. Integrity failures get zero.
- A pass requires at least 650 points, at least three valid attempts in five seeds and no integrity violations. Points and pass status are separate. The [manifest](../benchmark_manifest.json) records each seed, the mean and population standard deviation of all five scores, and raw statistics for valid attempts only.
- All-Around sums all 19 best scores. Decathlon sums ten athletics events. The manifest also gives passed-event totals separately. The [archived 13-event leaderboard](leaderboard.md) and its Elo used passed-event points only.

## Integrity checks

The verifier measures round-trip action time including IPC. More than five steps over 25 ms invalidate an attempt. Non-finite values, velocity explosions and rigid contact penetration above 65 mm also invalidate attempts. The warning threshold is 35 mm. Only the named compliant landing mat and sand pit are excluded from the contact check.

## Baseline calibration

Run `python scripts/build_report.py --skip-videos --workers 4` in a source install to regenerate [the three-tier results](SCORING.md), manifest and all 95 reference replays in `artifacts/replays/`. The local run uses standard observations and public unsalted seeds. An event’s reference policy can fail under stricter rules. It is not an automatic pass.
