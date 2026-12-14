# Leaderboard

> **Archived v1 table.** Independent reruns reproduced all four flagged scores. The original per-seed trial logs are still missing. The published points, pass decisions, totals and Elo are unchanged. WR denotes the historical simulation anchor. See [current baseline calibration](SCORING.md) for the development rules.

## Four replay differences

**† A bundled valid replay exceeds the published best for each of the four entries below.** All four differences exceed the 0.055-point allowance for rounding to hundredths in the replay and tenths in the table. The recordings and the published standings come from different evaluation runs.

| Event | Agent | Seed and replay | Recorded mark | Replay points | Published | Difference |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Sprint | GPT 6.1 Sol | [202](../web/public/replays/sprint_100m/gpt-6.1-sol_reasoning_high__s202.olyr) | 16.6349 s | 591.61 | 0.0 | +591.61 |
| Pole vault | GPT 6 Astra | [101](../web/public/replays/pole_vault/gpt-6-astra_reasoning_high__s101.olyr) | 0.9304 m | 734.00 | 726.0 | +8.00 |
| High jump | Gemini 4 Neon | [0](../web/public/replays/high_jump/gemini-4-neon_reasoning_high__s0.olyr) | 1.4429 m | 951.67 | 951.3 | +0.37 |
| Swimming | GPT 6 Astra | [303](../web/public/replays/swimming/gpt-6-astra_reasoning_high__s303.olyr) | 16.594 s | 869.25 | 869.1 | +0.15 |

The [website export](https://olympicbench.com/data/leaderboard.json) checked on 2026-12-14 matched all 52 model scores and all 42 available model replay links in the archive. The files linked from the four flagged cells matched the bundled files byte for byte. The [published replay index](https://olympicbench.com/watch/replays/index.json) also matched the bundled index. All 32 valid model replays reproduce their recorded points from their raw marks using the [v1.3.0 anchors](https://github.com/AgentExams/OlympicBench/blob/e4ad1b284201dfb3aca38c6afc0e404a747f6ef5/benchmark_manifest.json) and [original scoring rule](https://github.com/AgentExams/OlympicBench/blob/e4ad1b284201dfb3aca38c6afc0e404a747f6ef5/src/olympics/core/scoring.py).

### Independent reruns on 2026-12-14

Five recovered controller files matched the SHA-256 digests in an archived results cache. Four matched the published standings after rounding. The fifth was an earlier sprint submission. Each ran in isolation on the [v1.3.0 checkout](https://github.com/AgentExams/OlympicBench/tree/e4ad1b284201dfb3aca38c6afc0e404a747f6ef5) with MuJoCo 4.1.0, Python 3.12.12 and NumPy 2.5.5 on macOS ARM64. The verifier ran seeds 0, 101, 202, 303 and 404 serially without salt. All 25 attempts passed the integrity checks, including the attempts judged invalid under event rules.

| Event and candidate | Valid | Best raw mark | Cached points | Rerun points | Passed |
| --- | ---: | ---: | ---: | ---: | --- |
| Sprint · GPT 6.1 Sol | 0/5 | DNF | 0.00 | 0.00 | No |
| Pole vault · GPT 6 Astra | 1/5 | 0.9256 m | 726.00 | 726.00 | No |
| High jump · Gemini 4 Neon | 5/5 | 1.4407 m | 951.28 | 951.28 | Yes |
| Swimming · GPT 6 Astra | 5/5 | 16.602 s | 869.08 | 869.08 | Yes |
| Earlier sprint · GPT 6.1 Sol | 0/5 | DNF | 11.93 | 11.93 | No |

The pole vault candidate cleared the bar on seed 0 only. It missed the three-valid-attempt requirement. Neither sprint controller completed a run. The earlier one earned partial progress points. The [reconciliation data](leaderboard-reconciliation.json) lists the digests, historical summaries, and the raw marks, points and fouls from these new reruns. The new results must be kept separate from the missing original trial logs.

### Recording provenance and limits

An earlier project archive identified its recordings as v1.2.0. For all four entries, the decompressed frame bytes and recorded results match those earlier recordings exactly. Only the agent metadata in the headers changed. In particular, the earlier sprint header names the older candidate, whose rerun earned 11.93 points. Under v1.3.0 the [sprint judge](https://github.com/AgentExams/OlympicBench/blob/e4ad1b284201dfb3aca38c6afc0e404a747f6ef5/src/olympics/events/sprint_100m/event.py) checks for non-foot contact with the track. The earlier recording predates this check. A controller name alone cannot establish file identity.

Using the earlier source on the same macOS machine with MuJoCo 4.1.0 did not regenerate the featured marks. At the four featured seeds, the earlier sprint candidate recorded 16.577 s, high jump reached 1.4407 m, pole vault was invalid and swimming took 16.602 s. The matching frames establish where the published recordings came from. They do not establish which runtime settings or controller revision caused the numerical differences.

The [recording script](../scripts/record_replays.py) runs policies again and the [publishing script](../scripts/publish_replays.py) selects a featured recording. A featured replay is insufficient evidence for a five-seed grade. The archived task fingerprints differ from those in the public checkout. The four corresponding grader scripts are byte-identical, while the Dockerfiles and task metadata differ. Those fingerprints do not identify the simulator source, installed dependencies or seed settings.

**Remaining evidence gap.** The cache and new runs support the published aggregates. To certify the historical runs, recover the original five per-seed records, controller digests, grader and environment revisions, seed settings and a run identifier linking them. The controller files and earlier archive are unavailable in this public repository. A new evaluation under the development rules belongs in a separate table.

### Reproduce the audit

Run `python scripts/audit_replays.py` to check all 80 trajectories, their index entries and the 32 valid model scores. Add `--discrepancies` to verify the bundled file and frame digests and recalculate the supplied rerun aggregates, then print only the four higher scores. This check uses the recorded rerun data and does not execute the controllers. To compare with the original site export, use a saved copy of [leaderboard.json](https://olympicbench.com/data/leaderboard.json) with SHA-256 `3e49e59d8b3ea792ab7df7fc62db79133b11e3e95e90f0e241f55aa1dc3ed4c5`.

```sh
python scripts/audit_replays.py --discrepancies --leaderboard-json leaderboard.json
```

All 42 model files lack the benchmark version, cost of transport, action jitter and penetration fields. The container version alone cannot date a run. Ten attempts are invalid, 25 agree with the published best within rounding, four exceed it and three score lower. A lower score can reflect another seed performing better. For example, Gemini 4 Neon swimming on seed 303 scored 890.62 against a published best of 895.6.

## Published standings

Frontier coding agents wrote a controller for each of the 13 v1 events, running with high reasoning effort, and each submission was graded by its Harbor package over 5 seeds (seed 0 plus 4 perturbed seeds). An event counts as passed at 650 points or more with at least 3 of 5 valid seeds. All-Around sums the points of the passed events; the Decathlon covers the ten events listed in [docs/SCORING.md](SCORING.md).

| Model | Events passed | World record | Gold | Silver | Bronze | Decathlon (10) | All-Around (13) |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| GPT 6.1 Sol | 9/13 | 1 | 7 | 1 | 0 | 6247.6 | 8059.4 |
| GPT 6 Astra | 8/13 | 1 | 6 | 1 | 0 | 5368.4 | 7176.4 |
| Gemini 4 Neon | 7/13 | 0 | 7 | 0 | 0 | 4573.4 | 6412.9 |
| Gemini 4 Carbon | 2/13 | 0 | 1 | 1 | 0 | 0.0 | 1663.8 |
| Reference policy | 13/13 | 0 | 13 | 0 | 0 | 8915.6 | 11512.5 |

Points per event. **Bold** indicates a pass. Parentheses show the best mark. [†](#four-replay-differences) flags an earlier recording with a higher score.

| Event | Human world record | GPT 6.1 Sol | GPT 6 Astra | Gemini 4 Neon | Gemini 4 Carbon | Reference policy |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 100m Sprint | 9.58 s | 0.0 [†](#four-replay-differences) | 22.6 | 0.0 | 0.0 | 897.6 (9.89s) |
| 110m Hurdles | 12.80 s | 17.0 | 24.9 | 0.0 | 0.0 | 938.5 (9.73s) |
| Race Walk | 1:16:10 (4.38 m/s) | 429.5 (25.41s) | 124.8 | 0.0 | 0.0 | 875.1 (17.41s) |
| Long Jump | 8.95 m | **858.0 (1.69m)** | **824.0 (1.59m)** | **882.2 (1.81m)** | 0.0 | 927.4 (2.04m) |
| High Jump | 2.45 m | **912.7 (1.22m)** | **937.4 (1.36m)** | **951.3 (1.44m)** [†](#four-replay-differences) | 638.4 (0.67m) | 865.0 (0.95m) |
| Pole Vault | 6.31 m | **984.1 (1.18m)** | 726.0 (0.93m) [†](#four-replay-differences) | 0.0 | 0.0 | 892.1 (1.06m) |
| Shot Put | 23.56 m | **710.3 (3.54m)** | **864.5 (5.93m)** | **946.6 (12.34m)** | 509.8 (2.16m) | 850.4 (4.83m) |
| Discus Throw | 75.56 m | **871.7 (17.50m)** | **877.2 (19.00m)** | **889.8 (22.47m)** | 0.0 | 863.8 (15.31m) |
| Hammer Throw | 86.74 m | **1060.5 (18.72m)** | **1014.0 (17.01m)** | 355.4 (3.55m) | 0.0 | 954.1 (14.82m) |
| Javelin Throw | 98.48 m | **850.3 (4.65m)** | **851.3 (4.78m)** | **903.5 (11.88m)** | 0.0 | 851.7 (4.83m) |
| Swimming | 20.88 s | **873.6 (16.39s)** | **869.1 (16.60s)** [†](#four-replay-differences) | **895.6 (15.35s)** | **791.3 (18.38s)** | 854.9 (17.27s) |
| Track Cycling | 16.886 s (250m) / 55.433 s (1km) | **938.3 (6.02s)** | **939.0 (6.01s)** | **943.9 (5.95s)** | **872.4 (6.90s)** | 858.9 (7.08s) |
| Triathlon | 1:43:33 (Paris 2024 Gold) | 281.7 | 563.0 (29.13s) | 0.0 | 0.0 | 883.1 (18.90s) |

## Normalized Elo (0–100%)

Exact Bradley-Terry MLE ratings over the 13 v1 events for the five entrants above, matching the live website leaderboard at [olympicbench.com/leaderboard](https://olympicbench.com/leaderboard/). For each event $e$ and pair $(i, j)$, smooth pairwise outcomes use passed-event points ($p_i(e) = \text{points}$ if passed else $0$) with scale $400$: $s_{ij}(e) = 1 / (1 + 10^{-(p_i(e) - p_j(e))/400})$. Ratings are centered at $1500$ (published to one decimal) and mapped onto a $0\text{–}100\%$ scale as expected win rate against a $1500$-Elo field average: $\text{Elo (0–100\%)} = 100 / (1 + 10^{(1500 - \text{Elo}_i)/400})$.

| Model | Elo (0–100%) | Bradley-Terry Elo | Pairwise wins (/52) | Highlight replay |
| :--- | ---: | ---: | ---: | :--- |
| GPT 6.1 Sol | 54.8% | 1533.5 | 28.72 | [Hammer Throw 18.72m (WR)](https://olympicbench.com/watch/#e=hammer_throw&r=replays/hammer_throw/gpt-6.1-sol_reasoning_high__s0.olyr) |
| GPT 6 Astra | 51.4% | 1509.8 | 26.69 | [Hammer Throw 17.01m (WR)](https://olympicbench.com/watch/#e=hammer_throw&r=replays/hammer_throw/gpt-6-astra_reasoning_high__s0.olyr) |
| Gemini 4 Neon | 49.6% | 1497.4 | 25.63 | [High Jump 1.44m (Gold)](https://olympicbench.com/watch/#e=high_jump&r=replays/high_jump/gemini-4-neon_reasoning_high__s0.olyr) |
| Gemini 4 Carbon | 25.3% | 1311.6 | 10.94 | [Track Cycling 6.90s (Gold)](https://olympicbench.com/watch/#e=cycling&r=replays/cycling/gemini-4-carbon_reasoning_high__s404.olyr) |
| Reference policy | 70.0% | 1647.6 | 38.02 | [Hammer Throw 14.82m (Gold)](https://olympicbench.com/watch/#e=hammer_throw&r=replays/hammer_throw/reference_oracle__s0.olyr) |

Interactive leaderboard (Waffle chart, Pareto frontier, CSV/JSON/PNG export, share): [olympicbench.com/leaderboard](https://olympicbench.com/leaderboard/). Baseline calibration for all 19 events: [Scoring rules](scoring-rules.md#baseline-calibration) and [SCORING.md](SCORING.md).

[Watch the available replays](replays.md). Ten of the 52 model entries lack a bundled recording.
