# Discus Throw (`discus_throw`)

## Objective
Control a full-body 3D **Unitree G1 humanoid (43 DoF, with Dex3 hands)** inside a `1.00 m` radius concrete throwing circle surrounded by a rear safety cage to throw a `0.70 kg` G1-scale discus (`r = 0.085 m`, `half_height = 0.014 m`) as far as possible into the official `34.92°` landing sector (`±17.46°`, extending to `35 m`).

## Aerodynamics & Spin
After release, the discus experiences deterministic 3D wind (`WindField`) and full axisymmetric disc aerodynamics (`ProjectileAeroHook` + gyroscopic spin dynamics):
- Edge-on flight minimizes drag (`cd ≈ 0.12`), whereas tumbling broadside spikes drag (`cd ≈ 1.15`).
- Lift depends on incidence. Axial spin produces no extra lift at zero incidence in still air.

## Observation & Action Space
- **Action (`dim=44`)**:
  - `action[0:43]`: Joint position targets (rad) for all 43 Unitree G1 actuators (12 leg + 3 waist + 14 arm + 14 hand).
  - `action[43]`: Grip release command in `[0, 1]`. Setting `> 0.5` releases the discus weld (one-shot).
- **Observation (`dict[str, np.ndarray]`)**:
  - Standard G1 proprioception (`time`, `root_pos`, `root_quat`, `root_linvel`, `root_angvel`, `joint_pos`, `joint_vel`, `pelvis_pos`, `torso_pos`, `torso_xmat`, `left_foot_pos`, `right_foot_pos`, `left_palm_pos`, `right_palm_pos`, `imu_sensors`).
  - Event sensors: `discus_pos`, `discus_vel`, `discus_angvel`, `discus_normal`, `released`, `circle_radius`, `wind`.

## Official Rules & Fouls
1. **`CIRCLE_FOUL` / `CIRCLE_FALL_FOUL`** No body part may touch the ground outside the 1.00 m circle. Checks continue through impact and for at least 0.65 s after release.
2. **`SECTOR_FOUL`**: First ground impact must satisfy `x > 1.00 m` and `|atan2(y, x)| <= 17.46°`.
3. **`NO_RELEASE` / `NO_IMPACT`**: The discus must be released and touch down within `7.0 s`.

## Scoring
- **Raw metric**: Horizontal distance (m, higher is better) from the circle front rim (`hypot(x, y) - 1.00 m`) to first ground impact.
- **Medal thresholds** · Bronze `2.0 m` (400 pts), Silver `6.0 m` (650 pts), Gold `11.5 m` (850 pts), Benchmark anchor `75.56 m` (1000 pts).
- Scores interpolate linearly between thresholds through Gold. Above Gold, scores follow a logarithmic curve up to 1200 points.
- **Evaluation**: Best valid attempt across 5 seeds (1 nominal + 4 perturbed with wind and initial-pose jitter).
