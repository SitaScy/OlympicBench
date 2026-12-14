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

### Contact and airflow resolution

The hammer wire uses the inertia of its five passive links. Its first contact with the floor sets the mark. The simulator refines the 2 ms integration interval to 0.5 ms when the released head is below 0.22 m to resolve the impulse reaching the handle. Run `python scripts/check_hammer_resolution.py` to compare 2, 0.5 and 0.25 ms on the same 10 trajectories. Ski jumping computes each ski’s incidence angle and dynamic pressure from that ski’s velocity relative to the wind.

### Golf impact resolution

At 28 m/s a clubhead moves 56 mm during one nominal physics interval, farther than the ball diameter. The event checks the gap and relative speed, including rotation, and subdivides nearby steps to at most 15.625 μs. Control remains at 50 Hz. All contact, integrity and mechanical work checks run at the integration rate. The MuJoCo contact time constant and damping ratio are 0.0015 s and 0.08. These are simulation parameters, pending physical validation. The 1.48 launch speed ratio and 35/65 mm warning and disqualification thresholds are unchanged.

The first turf contact sets the carry. The solver uses at most 31.25 μs per step near first contact and for 32 ms afterward. This distinguishes the depth at first contact from the peak compression during rebound. The latter can still trigger a warning.

Run `python scripts/check_golf_resolution.py` to vary the outer integration interval around impact and early recovery, 720–800 ms after the initial half-second at address. An independent check halves the contact step. These diagnostics do not count toward the benchmark grade. Inspect both validity and landing position, since a golfer can lose balance after the ball has left the club.

### Additional perturbations

Run `python scripts/check_robustness.py golf_drive` or `python scripts/check_robustness.py hurdles_110m` in a source install. Each run evaluates the same 50 nonzero seeds in order. Grade ten separate groups of five under the original pass rule. Report both the individual silver count and the number of passing groups. The public seed, CI salt, and extra perturbations measure different things. In particular, the salted CI schedule includes unchanged seed 0.


To repeat a separate evaluation, append `--schedule-file seeds.json`. Use an ordered JSON array of 50 distinct positive signed 32-bit integers outside the five public seeds. The output includes the policy digest, the digest of the seed list serialized with Python's default `json.dumps` followed by a newline, all attempt marks and ten group results. Use the same list for both controller revisions. Keep the list out of development until both controllers are frozen.
