# 奥运短距离铁人三项（`triathlon`）

## 任务目标
控制完整 3D 全身 **Unitree G1 人形机器人（43 自由度，含 Dex3 灵巧手）** 沿 `+X` 方向依次完成三赛段奥运短距离铁人三项（`游泳 -> T1 换项 -> 自行车 -> T2 换项 -> 跑步`），在 `4.0 m` 宽赛道走廊（`|y| <= 2.0 m`）内遵守各赛段规则，以最短总用时冲过 `x = 56.0 m` 奥运终点拱门。

## 三赛段统一赛道与物理模型
1. **第一赛段 — 游泳（`x ∈ [0.0, 12.0 m]`，水面 `z = 1.40 m`）**：
   - 运动员俯卧出发，最靠前的有效触壁部位对齐 `x = 0 m`，骨盆高度为 `1.35 m`，由 `HydrodynamicsHook` 提供浮力、流体阻力、划臂桨叶推力、打腿推进力与确定性水流。
   - **T1 换项（`x >= 12.0 m`）**：抵达 T1 出水坡道后记录游泳分段成绩 `swim_split_s` / `t1_time_s`，直接切换到停在 `x = 13.0 m` 处的 3D 多关节自行车，`stage` 切换为 `BIKE`。
2. **第二赛段 — 自行车（`x ∈ [13.0, 43.0 m]`，`30.0 m` 公路冲刺）**：
   - 按 G1 比例构建的真实 3D 多关节自行车（车架 `bike_frame`、`72°` 头管转向叉 `bike_fork`、前后车轮及死飞链条传动 `rear_wheel = 2.8 × crank`，车体零作动器）。
   - 受确定性顺/逆/侧风（`WindField`）及作用于车架与躯干的二次空气阻力（`ProjectileAeroHook`）影响，躯干前倾伏趴可真实降低风阻、提升巡航速度。
   - **T2 换项（`x >= 43.0 m`）**：驶过 T2 下车线后记录自行车分段成绩 `bike_split_s` / `t2_time_s`，自行车停入 T2 车架区，运动员直立下车进入 `x = 44.0 m` 跑道起点，`stage` 切换为 `RUN`。
3. **第三赛段 — 跑步（`x ∈ [44.0, 56.0 m]`，`12.0 m` 终点冲刺）**：
   - 塑胶田径跑道直通 `x = 56.0 m` 奥运终点拱门；躯干冲过 `x >= 56.0 m` 记录跑步分段成绩 `run_split_s` 与总完赛时间 `finish_time_s`。

铁三游泳段与自由泳项目共用手腕和脚踝受力模型、打腿速度限制及兴波阻力。T1、T2 均瞬间重置姿态并清零速度，两次 1 m 换项均不计入全程 54 m 的比赛距离。

## 观测与动作空间
- **动作空间（43 维）**：
  - `action[0:43]`：Unitree G1 全身 43 个执行器的目标关节角（rad）。
- **观测空间（`dict[str, np.ndarray]`）**：
  - 标准 G1 本体感知（`time`、`root_pos`、`root_quat`、`root_linvel`、`root_angvel`、`joint_pos`、`joint_vel`、`pelvis_pos`、`torso_pos`、`torso_xmat`、`left_foot_pos`、`right_foot_pos`、`left_palm_pos`、`right_palm_pos`、`imu_sensors`）。
  - 核心铁三传感：`stage`（独热编码 `[swim, bike, run]`）、`stage_progress`（当前赛段进度 `[0, 1]`）、`total_progress`（全程进度 `[0, 1]`）、`bike_state`（`[roll, yaw, speed]`）、`wind`（三维风速）、`dist_to_next_transition`（距下一换项/终点距离）。
  - 辅助合法传感：`stage_time`、`corridor_half_width`、`water_surface_z`、`pool_current`、`bike_pos`、`bike_linvel`、`bike_rpy`、`bike_roll_rate`、`crank_angle`、`crank_vel`、`steer_angle`、`steer_vel`、`front_wheel_vel`、`rear_wheel_vel`。
  - 真实传感模式移除 `bike_state`、真实车速与全局朝向。轮速、曲柄和转向编码器含噪声与延迟。换项时用新姿态重新初始化观测队列，控制时钟始终显示当前时间。

## 规则与犯规判定
1. **`CORRIDOR_FOUL`**：任意赛段偏离赛道走廊（`|y| > 2.0 m`）。
2. **`BOTTOM_WALK_FOUL`**：游泳赛段身体任一部位触碰或蹬踏池底（`z < 0.25 m`）。
3. **`BIKE_CRASH_FOUL`**：自行车赛段车身侧倾角超过 `±55°`（或躯干高度低于 `0.35 m`）。
4. **`RUN_FALL_DNF`**：跑步赛段摔倒（`torso_z < 0.36 m`）或超过 `65.0 s` 最大限时未冲过 `x = 56.0 m` 终点线。

## 评分方式
- 未完赛进度在首次犯规时冻结。摔倒后继续回放的 0.25 秒不再计分。游泳、骑行、跑步最多分别计入 12、30、12 米，两次换项不计距离。越界或触底犯规不计部分分。
- **原始指标**：三项总完赛时间（秒 `s`，**越短越好**），`metrics` 同步记录 `swim_split_s`、`bike_split_s`、`run_split_s`、`t1_time_s`、`t2_time_s`。
- **奖牌与计分**　铜牌 `35.0 s`（400 分）、银牌 `26.0 s`（650 分）、金牌 `20.0 s`（850 分）、基准锚点 `13.6 s`（1000 分）。
- 金牌及以下各档之间采用线性插值。超过金牌后按对数曲线计分，最高 1200 分。
- **评测赛制**：在 5 组种子（1 名义 + 4 水流/风场/摩擦与换项姿态微扰）上取最快有效完赛成绩。

---

## 交付物与 Harbor / Terminal-Bench 4.0 评测契约

1. 请在 **`/app/policy.py`** 中实现 **`SubmittedPolicy(AthletePolicy)`**（继承 `olympics.sdk.AthletePolicy`，实现 `reset(self, meta)` 与 `act(self, obs) -> np.ndarray`）。
2. `/app/starter_policy.py` 提供了可运行的起步模板，可使用本地名义种子评测脚本自测（支持导出关键帧截图排查步态/摔倒原因）：
   ```bash
   python3 /app/public_eval.py /app/policy.py
   # 可选：导出 6 张关键帧 PNG 用于视觉调试
   python3 /app/public_eval.py /app/policy.py --keyframes /app/debug_frames --camera side
   ```
3. **评测标准**：
   - 离线验证器在**独立隔离进程**中加载 `/app/policy.py:SubmittedPolicy`，只传入合法观测 `obs` 和 `meta`。
   - 共评测 **5 组种子**（1 组名义种子 `0` + 4 组留出扰动种子）。
   - **通过门槛（`reward = 1`）**：至少 **3/5 次有效成绩**、无物理完整性异常，且最佳成绩达到 **银牌奥运达标线**（`26.0 s`，越低越好，`>= 650` 奥运分）。
4. 验证器按每步往返时间计时，含进程间通信。每次试跑允许最多 5 步超过 25 ms。
