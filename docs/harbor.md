# Harbor task packages

Each event in `harbor_tasks/` has a Harbor / Terminal-Bench package. The local development packages include the isolation changes below. The public [Harbor registry](https://hub.harborframework.com/orgs/olympicbench/datasets/OlympicBench) serves its own published versions. A local export does not update the registry.

```
harbor_tasks/
├── dataset.toml           # 19 local task content digests
└── olympics-<event>/
    ├── task.toml          # schema 1.4, resource limits and network policies
    ├── instruction.md
    ├── instruction.zh.md
    ├── environment/       # Dockerfile, sealed.zip, starter and nominal evaluator
    ├── solution/          # oracle only
    ├── tests/             # separate verifier only
    └── FINGERPRINT.sha256
```

## Run the local task

Install Harbor and start Docker, then run the local package from the repository root.

```bash
uv tool install harbor
harbor run --path harbor_tasks/olympics-long-jump --agent oracle
```

Docker needs network access to build the image. At runtime, Harbor applies `no-network` to the agent and both environments. The agent gets 2 CPUs, 4 GB memory, no GPU and 3600 seconds. Only `/app/policy.py` transfers to a separate grading environment.

In the agent environment, run `python3 /app/public_eval.py /app/policy.py` for nominal seed 0. Add `--keyframes /app/debug_frames --camera side` for stills or `--video /app/attempt.mp4` for video.

## What is included

The exporter snapshots the current working tree into each task's deterministic `environment/sealed.zip`. Both environments use that event's runtime, including the public simulator, rule code, SDK and event-specific kinematics. The archive holds only nominal seed 0 and excludes other events, baseline policies, tests and solutions. This is a white-box physics benchmark.

The Dockerfile verifies the archive hash and pins the Python image digest and direct Python dependency versions. A separate build stage checks the SHA-256 of the published 1.3.0 wheel and supplies only the unchanged G1 model assets. Its Python code never enters the runtime image. Changes to the local asset tree require an updated asset pin. System packages and transitive dependencies can still vary across builds.

## Grading boundary

The Linux verifier starts as root in the disposable grading container. Its launcher restricts access to `/tests` and `/logs/verifier`. Each seed runs sequentially in a fresh policy process with UID/GID 65534, no supplementary groups and a restricted environment. The policy receives no seed field in `reset(meta)`. Replies are bounded byte frames with numeric actions. The verifier measures each request and response, including IPC, against 25 ms. The sixth overrun invalidates the attempt. A 2 s watchdog handles a stalled step.

The verifier writes `metrics.json`, `reward.json`, `instance_details.json` and `review.json` under `/logs/verifier`. The task ranks by success, then normalized points, then the best physical mark.

For a private evaluation, set `OLYMPICS_SEED_SALT` only in the verifier and retain it privately for reproducible reruns. Without it the perturbations follow the public, deterministic seed schedule. Seed 0 always stays nominal. `OLYMPICS_EVAL_SEEDS` overrides the schedule for diagnostics. Do not include either variable in the agent environment or image.

Use a disposable, resource-limited environment when running submissions from others. The local development command below runs against the packages installed on your machine. A non-root process keeps your local user permissions and can read the checkout, including its baselines. Reserve this command for trusted policies.

```bash
work=$(mktemp -d)
cp my_policy.py "$work/policy.py"
OLYMPICS_APP_DIR="$work" OLYMPICS_VERIFIER_OUT="$work/results" \
    .venv/bin/python -I harbor_tasks/olympics-long-jump/tests/grade.py
```

## Re-export and verify

After a core, SDK, event or grader change, run these commands from the repository root. The exporter refreshes each task's SHA-256 fingerprint. Harbor computes separate registry-format digests for the local dataset. Neither command publishes anything.

```bash
.venv/bin/python scripts/export_harbor.py --event all
harbor sync harbor_tasks/dataset.toml
.venv/bin/python -m pytest tests/core/test_harbor_packages.py tests/core/test_runner_isolation.py
```

For a standalone local simulator, run `.venv/bin/python scripts/build_sealed_package.py --event long_jump --out /tmp/ob-long-jump` with a fresh output directory. Add its `src` directory to the Python import path. To reuse a prebuilt image, export just that event with `--event long_jump --docker-image <repository>@sha256:<digest>`. The image must be built from that event's sealed environment. Verify its contents and digest before use.
