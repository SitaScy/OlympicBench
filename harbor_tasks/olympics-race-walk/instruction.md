# Race Walk (`race_walk`)

## Objective
Control a full-body 3D **Unitree G1 humanoid (43 DoF, with Dex3 hands)** to complete a **20.0 m Olympic Race Walk** down a `1.40 m`-wide track lane as fast as possible while strictly obeying World Athletics race-walking rules (continuous ground contact and straight leading support knee).

## Observation & Action Space
- **Action (`dim=43`)**:
  - `action[0:43]`: Joint position targets (rad) for all 43 Unitree G1 actuators (12 leg + 3 waist + 14 arm + 14 hand).
- **Observation (`dict[str, np.ndarray]`)**:
  - Standard G1 proprioception (`time`, `root_pos`, `root_quat`, `root_linvel`, `root_angvel`, `joint_pos`, `joint_vel`, `pelvis_pos`, `torso_pos`, `torso_xmat`, `left_foot_pos`, `right_foot_pos`, `left_palm_pos`, `right_palm_pos`, `imu_sensors`).
  - Event sensors:
    - `finish_dist`: Remaining horizontal distance (m) from torso to the `20.0 m` finish line.
    - `left_contact`: left sole contacts the track.
    - `right_contact`: right sole contacts the track.
    - `red_cards`: Cumulative red-card strikes issued by the race-walk judge (`0.0` to `3.0`).
    - `gun_fired`: `1.0` once the starting gun has fired (`t >= gun_time`), else `0.0`.

## Official Rules & Fouls (Red-Card Judge)
1. **`LOSS_OF_CONTACT_DQ`** After the gun, 0.08 s continuously without sole contact earns one red card. A continuous violation counts once. Three total cards disqualify.
2. **`BENT_KNEE_DQ`** After the gun, a planted support leg with ankle x ≥ pelvis x − 0.15 m and knee bend > 0.35 rad for 0.12 s earns one card per continuous violation per leg.
3. **`LANE_FOUL`**: Stepping onto the ground outside the track lane (`|y| > 0.72 m`).
4. **`FALL_DNF`**: Torso height falls below `0.38 m` or the athlete fails to cross the `20.0 m` finish line within `40.0 s`. Any non-foot body contact with the track also ends the race.
5. **`FALSE_START`**: Advancing past `x > 0.20 m` before `gun_fired == 1.0`.

## Scoring
- **Raw metric**: Net finish time (`s`, **lower is better**) from `gun_fired` to torso crossing `x = 20.0 m`.
- **Medal thresholds** · Bronze `26.0 s` (400 pts), Silver `21.0 s` (650 pts), Gold `18.0 s` (850 pts), Benchmark anchor `4.57 s` (1000 pts).
- Scores interpolate linearly between thresholds through Gold. Above Gold, scores follow a logarithmic curve up to 1200 points.
- **Evaluation**: Best valid attempt across 5 seeds (1 nominal + 4 perturbed with initial pose jitter, gun timing, and track friction variations).

---

## Deliverable & Harbor Verification Contract (Terminal-Bench 4.0)

1. Implement your controller in **`/app/policy.py`** defining a class **`SubmittedPolicy(AthletePolicy)`** (subclassing `olympics.sdk.AthletePolicy` with `reset(self, meta)` and `act(self, obs) -> np.ndarray`).
2. A working starter template is provided at `/app/starter_policy.py`, and a local nominal-seed evaluator is provided at `/app/public_eval.py`:
   ```bash
   python3 /app/public_eval.py /app/policy.py
   # Optional visual debug keyframes (for inspecting falls/gaits/clearances):
   python3 /app/public_eval.py /app/policy.py --keyframes /app/debug_frames --camera side
   ```
3. **Evaluation Protocol**:
   - The offline verifier loads `/app/policy.py:SubmittedPolicy` in a **subprocess-isolated runner** (your policy receives ONLY the legal `obs` dictionary and `meta`, never `MjModel` or `MjData`).
   - Evaluated across **5 seeds** (1 nominal seed `0` + 4 held-out perturbed seeds with realistic wind/pose/friction/current variations).
   - **Pass criterion (`reward = 1`)**: at least **3/5 valid attempts**, `integrity_ok == True`, and best score reaches at least **SILVER / Olympic Qualifying Standard** (`21.0 s`, lower is better, `>= 650` Olympics points).
4. **Prohibited**: Do not attempt network access, mutate simulator internals, return NaN/Inf actions, or exceed per-step compute limits (`25 ms/step` measured by the verifier including IPC, at most five overruns per attempt).
